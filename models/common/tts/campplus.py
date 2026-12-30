# Derived from 3D-Speaker (alibaba-damo-academy/3D-Speaker) speakerlab/models/campplus/DTDNN.py and layers.py
# (CAMPPlus, FCM, the TDNN, CAM and dense layers), as index-tts/index-tts (d9e41aa) carries them in
# indextts/s2mel/modules/campplus/ (and Plachtaa/seed-vc in modules/campplus/), Apache-2.0; the input as
# indextts/infer_v2_5.py (IndexTTS2.infer_generator) and seed-vc's inference.py make it.
# Modified: ported onto this pack's layers.
"""CAM++ (CAMPPlus), the speaker encoder IndexTTS-2.5 conditions its GPT and its S2M on, and Seed-VC its S2M: 80-band
Kaldi fbank frames -> one 192-d embedding (`style`). Its parameter names are funasr/campplus campplus_cn_common.bin's,
so that state dict loads as it is. Inference only (batch norm on its running statistics).

Its file is beycanai/tts-models' safetensors copy of campplus_cn_common.bin, in IndexTTS-2.5's folder
(tts/indextts2/funasr--campplus/: FOLDER, REPO, FILE), which both engines read."""
import torch
import torch.nn.functional as F

FEATURES, EMBEDDING = 80, 192
# the engine folder its file is downloaded into (models/common/engine.fetch), its repository and file
FOLDER, REPO, FILE = "indextts2", "funasr/campplus", "campplus_cn_common_fp32.safetensors"


class _Nonlinear(torch.nn.Module):
    """3D-Speaker's 'batchnorm-relu' (affine) or 'batchnorm_' (statistics only, no ReLU)."""

    def __init__(self, channels, relu=True):
        super().__init__()
        self.batchnorm = torch.nn.BatchNorm1d(channels, affine=relu)
        self.relu = relu

    def forward(self, x):
        x = self.batchnorm(x)
        return F.relu(x) if self.relu else x


class _ResBlock(torch.nn.Module):
    def __init__(self, ops, channels, stride):
        super().__init__()
        self.conv1 = ops.Conv2d(channels, channels, 3, stride=(stride, 1), padding=1, bias=False)
        self.bn1 = ops.BatchNorm2d(channels)
        self.conv2 = ops.Conv2d(channels, channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = ops.BatchNorm2d(channels)
        self.shortcut = torch.nn.Sequential()
        if stride != 1:
            self.shortcut = torch.nn.Sequential(ops.Conv2d(channels, channels, 1, stride=(stride, 1), bias=False),
                                                ops.BatchNorm2d(channels))

    def forward(self, x):
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(out + self.shortcut(x))


class _Head(torch.nn.Module):
    """FCM: 2-D convolutions over (frequency, time), the frequency axis down by 8, folded into the channels."""

    def __init__(self, ops, channels=32):
        super().__init__()
        self.conv1 = ops.Conv2d(1, channels, 3, stride=1, padding=1, bias=False)
        self.bn1 = ops.BatchNorm2d(channels)
        self.layer1 = torch.nn.Sequential(_ResBlock(ops, channels, 2), _ResBlock(ops, channels, 1))
        self.layer2 = torch.nn.Sequential(_ResBlock(ops, channels, 2), _ResBlock(ops, channels, 1))
        self.conv2 = ops.Conv2d(channels, channels, 3, stride=(2, 1), padding=1, bias=False)
        self.bn2 = ops.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x.unsqueeze(1))))
        out = F.relu(self.bn2(self.conv2(self.layer2(self.layer1(out)))))
        return out.flatten(1, 2)


class _Linear(torch.nn.Module):
    """A 1-D convolution and its nonlinearity, in either order (3D-Speaker's TDNN, transit and dense layers)."""

    def __init__(self, ops, channels_in, channels_out, kernel=1, stride=1, padding=0, first=True, relu=True):
        super().__init__()
        self.linear = ops.Conv1d(channels_in, channels_out, kernel, stride=stride, padding=padding, bias=False)
        self.nonlinear = _Nonlinear(channels_out if first else channels_in, relu)
        self.first = first

    def forward(self, x):
        return self.nonlinear(self.linear(x)) if self.first else self.linear(self.nonlinear(x))


class _CAMLayer(torch.nn.Module):
    """A local convolution gated by the context of its whole input plus that of its 100-frame segment."""

    def __init__(self, ops, channels, out, dilation):
        super().__init__()
        self.linear_local = ops.Conv1d(channels, out, 3, padding=dilation, dilation=dilation, bias=False)
        self.linear1 = ops.Conv1d(channels, channels // 2, 1)
        self.linear2 = ops.Conv1d(channels // 2, out, 1)

    def forward(self, x):
        frames = x.shape[-1]
        segments = F.avg_pool1d(x, kernel_size=100, stride=100, ceil_mode=True)
        segments = segments.repeat_interleave(100, dim=-1)[..., :frames]
        context = F.relu(self.linear1(x.mean(-1, keepdim=True) + segments))
        return self.linear_local(x) * torch.sigmoid(self.linear2(context))


class _DenseLayer(torch.nn.Module):
    def __init__(self, ops, channels, dilation, growth=32, bottleneck=128):
        super().__init__()
        self.nonlinear1 = _Nonlinear(channels)
        self.linear1 = ops.Conv1d(channels, bottleneck, 1, bias=False)
        self.nonlinear2 = _Nonlinear(bottleneck)
        self.cam_layer = _CAMLayer(ops, bottleneck, growth, dilation)

    def forward(self, x):
        return self.cam_layer(self.nonlinear2(self.linear1(self.nonlinear1(x))))


class _DenseBlock(torch.nn.ModuleDict):
    """Densely connected layers: each adds `growth` channels computed from all before it."""

    def __init__(self, ops, layers, channels, dilation, growth=32):
        super().__init__({f"tdnnd{i + 1}": _DenseLayer(ops, channels + i * growth, dilation) for i in range(layers)})

    def forward(self, x):
        for layer in self.values():
            x = torch.cat([x, layer(x)], dim=1)
        return x


class _Stats(torch.nn.Module):
    """Each channel's mean and (unbiased) standard deviation over the frames: [batch, 2 * channels, 1]."""

    def forward(self, x):
        return torch.cat([x.mean(dim=-1), x.std(dim=-1, unbiased=True)], dim=-1).unsqueeze(-1)


class CAMPPlus(torch.nn.Module):
    """[batch, frames, 80] fbank -> [batch, 192] speaker embedding."""

    def __init__(self, operations):
        super().__init__()
        ops = operations
        self.head = _Head(ops)
        channels = 128
        xvector: dict[str, torch.nn.Module] = {"tdnn": _Linear(ops, 32 * (FEATURES // 8), channels, kernel=5, stride=2,
                                                               padding=2)}
        for i, (layers, dilation) in enumerate(((12, 1), (24, 2), (16, 2))):
            xvector[f"block{i + 1}"] = _DenseBlock(ops, layers, channels, dilation)
            channels += layers * 32
            xvector[f"transit{i + 1}"] = _Linear(ops, channels, channels // 2, first=False)
            channels //= 2
        xvector |= {"out_nonlinear": _Nonlinear(channels), "stats": _Stats(),
                    "dense": _Linear(ops, channels * 2, EMBEDDING, relu=False)}
        self.xvector = torch.nn.ModuleDict(xvector)

    def forward(self, feats):
        x = self.head(feats.transpose(1, 2))
        for layer in self.xvector.values():
            x = layer(x)
        return x.squeeze(-1)


def build(state, operations):
    """CAMPPlus holding the tensors of campplus_cn_common's state dict `state`, in eval mode."""
    from . import weights

    return weights.build(lambda: CAMPPlus(operations), state).eval()


def style(model, wave):
    """[1, 192] speaker embedding of a 16 kHz mono wave [samples]: its 80-band Kaldi fbank (libs/mel.kaldi_fbank), each
    band's mean over the clip removed, through `model`."""
    from ....libs.mel import kaldi_fbank

    feats = kaldi_fbank(wave, 16000, n_mels=FEATURES)
    return model((feats - feats.mean(dim=0, keepdim=True)).unsqueeze(0))
