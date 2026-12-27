# Derived from Zyphra/ZONOS3-Mini-hf (e39d30d, MIT): modeling_zonos3.py (Zonos3MiniSpeakerEncoder and its blocks, a
# re-implementation of AntSpeaker's MECT-B2 VPR, Apache-2.0, Copyright (c) 2026 Ant Group Co., Ltd.), and
# Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/models/mect_speaker.py (MECTFbankSpeakerEmbedding).
# Modified: ported onto this pack's layers.
"""ZONOS3-Mini's speaker encoder (ownmect_s2): 16 kHz mono speech -> the raw (unnormalised) 192-d speaker embedding
its language model's speaker row projects, in float32 as Zyphra runs it.

The front end is Kaldi's log mel filter bank (libs.mel.kaldi_fbank: the wave scaled to 16-bit range, 80 mels, 25 ms
frames every 10 ms, a Hamming window) of at most MAX_SECONDS, its mean over time removed per mel band. The MECT-B2
backbone: a 3x3 conv stem, then four stages of MECT blocks, each a stack of depthwise-separable residual 2-D convs
(strided in frequency or time) beside a small transformer over time (a 113-tap positional conv, 4-head attention, a
4-expert soft token-MoE feed-forward, post-norm); a learned softmax mix of the four stages' outputs; attentive
statistics pooling (mean and standard deviation); BatchNorm; a linear projection to 192.

Parameter names are those of the ZONOS3-Mini-hf bundle below `speaker_encoder.` (AntSpeaker's)."""
import torch
import torch.nn.functional as F

from ...libs.mel import kaldi_fbank

SAMPLE_RATE = 16000
MAX_SECONDS = 60  # the encoder reads at most the clip's first minute
WAVE_SCALE = 32768.0  # Kaldi's features are computed on 16-bit sample values
# ownmect_s2's MECT-B2 (the ZONOS3-Mini-hf config's speaker_encoder): per stage, per block (convs, out channels,
# frequency stride, time stride, channel expansion)
OWNMECT_S2 = dict(channels=32, mels=80, hidden=64, experts=4, bottleneck=128, embedding=192, stages=(
    ((3, 32, 1, 1, 4), (3, 32, 1, 1, 4)),
    ((3, 64, 2, 1, 2), (3, 64, 1, 2, 2), (3, 64, 1, 2, 2), (3, 64, 1, 2, 2)),
    ((3, 128, 2, 1, 2), (3, 128, 1, 2, 2), (3, 128, 1, 2, 2), (3, 128, 1, 2, 2), (3, 128, 1, 2, 2)),
    ((3, 256, 2, 1, 1), (2, 256, 1, 2, 1), (2, 256, 1, 2, 1))))


class BatchNorm(torch.nn.Module):
    """Eval-mode BatchNorm over dim 1 (1-d or 2-d inputs), its running statistics fixed parameters (the release
    stores no batch count)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(channels), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.empty(channels), requires_grad=False)
        self.running_mean = torch.nn.Parameter(torch.empty(channels), requires_grad=False)
        self.running_var = torch.nn.Parameter(torch.empty(channels), requires_grad=False)

    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)


class ChannelNorm(torch.nn.Module):
    """AntSpeaker's channels-first LayerNorm: over dim 1 of [b, channels, t], eps 1e-6."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(channels), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.empty(channels), requires_grad=False)

    def forward(self, x):
        return F.layer_norm(x.transpose(1, 2), self.weight.shape, self.weight, self.bias, self.eps).transpose(1, 2)


class ResBlock(torch.nn.Module):
    """AntSpeaker's BasicResBlock: two depthwise 3x3 convs (the first strided), each followed by a pointwise conv,
    BatchNorm and ReLU; a 1x1 conv + BatchNorm shortcut when the shape changes."""

    def __init__(self, cin, cout, stride, operations):
        super().__init__()
        self.conv1 = operations.Conv2d(cin, cout, 3, stride=stride, groups=cin, bias=False)
        self.conv_pw1 = operations.Conv2d(cout, cout, 1)
        self.bn1 = BatchNorm(cout)
        self.conv2 = operations.Conv2d(cout, cout, 3, groups=cin, bias=False)
        self.conv_pw2 = operations.Conv2d(cout, cout, 1)
        self.bn2 = BatchNorm(cout)
        self.shortcut = torch.nn.Sequential()
        if stride != (1, 1) or cin != cout:
            self.shortcut = torch.nn.Sequential(operations.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                                BatchNorm(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv_pw1(self.conv1(F.pad(x, (1, 1, 1, 1))))))
        out = F.relu(self.bn2(self.conv_pw2(self.conv2(F.pad(out, (1, 1, 1, 1))))))
        return out + self.shortcut(x)


class Attention(torch.nn.Module):
    def __init__(self, dim, heads, operations):
        super().__init__()
        self.heads = heads
        self.k_proj = operations.Linear(dim, dim)
        self.v_proj = operations.Linear(dim, dim)
        self.q_proj = operations.Linear(dim, dim)
        self.out_proj = operations.Linear(dim, dim)

    def forward(self, x):  # [b, t, d]
        b, t, d = x.shape
        q, k, v = (proj(x).view(b, t, self.heads, d // self.heads).transpose(1, 2)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d))


class TokenMoE(torch.nn.Module):
    """Every token through every expert (tanh GELU), the outputs mixed by the token's softmax gate."""

    def __init__(self, dim, experts, operations):
        super().__init__()
        self.count = experts
        self.gate = operations.Linear(dim, experts, bias=False)
        self.experts = operations.Linear(dim, dim * experts, bias=False)

    def forward(self, x):
        weights = F.softmax(self.gate(x), dim=-1, dtype=torch.float)
        out = F.gelu(self.experts(x), approximate="tanh").unflatten(-1, (self.count, -1))
        return (out * weights[..., None]).sum(-2)


class HybridMoE(torch.nn.Module):
    """AntSpeaker's MoE holder: the release holds its token MoE only."""

    def __init__(self, dim, experts, operations):
        super().__init__()
        self.token_moe = TokenMoE(dim, experts, operations)


class FeedForward(torch.nn.Module):
    def __init__(self, dim, experts, operations):
        super().__init__()
        self.intermediate_dense = HybridMoE(dim, experts, operations)
        self.output_dense = operations.Linear(dim, dim)

    def forward(self, x):
        return self.output_dense(F.gelu(self.intermediate_dense.token_moe(x), approximate="tanh"))


class Transformer(torch.nn.Module):
    """A post-norm transformer layer over channels-first [b, d, t]."""

    def __init__(self, dim, experts, operations):
        super().__init__()
        self.attention = Attention(dim, 4, operations)
        self.layer_norm = operations.LayerNorm(dim, eps=1e-6)
        self.feed_forward = FeedForward(dim, experts, operations)
        self.final_layer_norm = operations.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.layer_norm(x + self.attention(x))
        return self.final_layer_norm(x + self.feed_forward(x)).transpose(1, 2)


class PositionalConv(torch.nn.Module):
    def __init__(self, dim, operations, kernel=113):
        super().__init__()
        self.kernel = kernel
        self.pos_conv = torch.nn.Sequential(operations.Conv1d(dim, dim, kernel, groups=dim), BatchNorm(dim),
                                            torch.nn.GELU(), operations.Conv1d(dim, dim, 1))

    def forward(self, x):
        return self.pos_conv(F.pad(x, (self.kernel // 2, self.kernel // 2)))


class MECTBlock(torch.nn.Module):
    """A conv branch (residual blocks, the first strided, then a 1x1 reduction back to cin * frequency stride
    channels) and, on its frequency-flattened output, a transformer at `hidden` channels added back; the time stride
    is undone by repetition and the block's input added."""

    def __init__(self, convs, cin, cout, mels, hidden, stride, expansion, experts, operations):
        super().__init__()
        self.time_stride = stride[1]
        blocks, channels = [], cin
        for i in range(convs):
            blocks.append(ResBlock(channels, cout * expansion, stride if i == 0 else (1, 1), operations))
            channels = cout * expansion
        self.cnn_block = torch.nn.Sequential(*blocks)
        self.reduce_conv = torch.nn.Identity()
        if expansion > 1:
            self.reduce_conv = torch.nn.Sequential(operations.Conv2d(channels, cin * stride[0], 1),
                                                   BatchNorm(cin * stride[0]))
        flat = mels * cout // stride[0]
        self.reduce_project = torch.nn.Sequential(operations.Conv1d(flat, hidden, 1), ChannelNorm(hidden))
        self.pos_conv = PositionalConv(hidden, operations)
        self.transformer = Transformer(hidden, experts, operations)
        self.expansion_project = torch.nn.Sequential(operations.Conv1d(hidden, flat, 1))

    def forward(self, x):  # [b, c, f, t]
        frames = x.shape[-1]
        out = self.reduce_conv(self.cnn_block(x))
        b, c, f, _ = out.shape
        flat = out.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        out = self.reduce_project(flat)
        out = self.expansion_project(self.transformer(out + self.pos_conv(out))) + flat
        out = (out.repeat_interleave(self.time_stride, -1)[..., :frames]
               + x.permute(0, 2, 1, 3).reshape(b, c * f, -1))
        return out.reshape(b, f, c, frames).permute(0, 2, 1, 3)


class StageMix(torch.nn.Module):
    """AntSpeaker's DenseWeight: the weights of a softmax mix (over the stages, per channel) of the stages' outputs."""

    def __init__(self, stages, dim):
        super().__init__()
        self.inputs_weights = torch.nn.Parameter(torch.empty(1, stages, dim, 1), requires_grad=False)


class MECT(torch.nn.Module):
    def __init__(self, config, operations):
        super().__init__()
        channels, mels = config["channels"], config["mels"]
        self.head = torch.nn.Sequential(operations.Conv2d(1, channels, 3, padding=1), BatchNorm(channels))
        self.stages = len(config["stages"])
        for s, stage in enumerate(config["stages"]):
            blocks = []
            for convs, cout, stride_f, stride_t, expansion in stage:
                blocks.append(MECTBlock(convs, channels, cout, mels, config["hidden"], (stride_f, stride_t), expansion,
                                        config["experts"], operations))
                channels, mels = cout, mels // stride_f
            setattr(self, f"mect_block{s + 1}", torch.nn.Sequential(*blocks))
        self.dense3 = StageMix(self.stages, config["channels"] * config["mels"])

    def forward(self, x):  # [b, mels, t] -> [b, channels * mels, t]
        x = self.head(x.unsqueeze(1))
        b, t = x.shape[0], x.shape[-1]
        mix = F.softmax(self.dense3.inputs_weights, dim=1)
        out = None
        for s in range(self.stages):
            x = getattr(self, f"mect_block{s + 1}")(x)
            part = mix[:, s] * x.permute(0, 2, 1, 3).reshape(b, -1, t)
            out = part if out is None else out + part
        return out


class AttentiveStatistics(torch.nn.Module):
    """Attentive statistics pooling: the attention-weighted mean and standard deviation over time."""

    def __init__(self, dim, bottleneck, operations):
        super().__init__()
        self.linear1 = operations.Conv1d(dim, bottleneck, 1)
        self.linear2 = operations.Conv1d(bottleneck, dim, 1)

    def forward(self, x):
        alpha = torch.softmax(self.linear2(torch.tanh(self.linear1(x))), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * x ** 2, dim=2) - mean ** 2
        return torch.cat((mean, torch.sqrt(var.clamp(min=1e-7))), dim=1)


class SpeakerEncoder(torch.nn.Module):
    def __init__(self, config, operations):
        super().__init__()
        self.mels = config["mels"]
        self.feature_extractor = MECT(config, operations)
        dim = config["channels"] * config["mels"]
        self.encoding_layers = AttentiveStatistics(dim, config["bottleneck"], operations)
        self.bn = BatchNorm(2 * dim)
        self.linear = operations.Linear(2 * dim, config["embedding"], bias=False)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """The speaker embedding [embedding] float32 of `wave` [samples], mono at SAMPLE_RATE in [-1, 1] (its first
        MAX_SECONDS read)."""
        wave = wave[:MAX_SECONDS * SAMPLE_RATE].to(self.linear.weight.device, torch.float32)
        with torch.autocast(wave.device.type, enabled=False):
            feats = kaldi_fbank(wave * WAVE_SCALE, SAMPLE_RATE, self.mels, 25.0, 10.0, "hamming").T[None]
            feats = feats - feats.mean(-1, keepdim=True)
            return self.linear(self.bn(self.encoding_layers(self.feature_extractor(feats))))[0]
