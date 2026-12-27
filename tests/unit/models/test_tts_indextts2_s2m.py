"""IndexTTS-2.5's S2M stage (models/indextts2/s2m.py) against its upstream code written out here as it reads
(index-tts/index-tts d9e41aa indextts/s2mel/modules/, seed-vc's code: diffusion_transformer.py DiT, gpt_fast/model.py,
wavenet.py WN with encodec.py SConv1d, length_regulator.py InterpolateRegulator, flow_matching.py BASECFM.inference /
solve_euler, and the S2M steps of infer_v2_5.py), on tiny random weights loaded from the upstream modules' own state
dicts as s2mel.pth's `net` holds them; the released config builds s2mel.pth's tensors.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_indextts2_s2m.py
"""
import math

import comfy.ops
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm

from names import Names, Ref

ix = Names("indextts2_s2m", {"s2m": Ref("models.indextts2.s2m")})

OPS = comfy.ops.disable_weight_init
S2MEL = {"DiT": {"hidden_dim": 32, "num_heads": 2, "depth": 5, "in_channels": 6, "content_dim": 24,
                 "content_codebook_size": 16, "class_dropout_prob": 0.1, "style_condition": True,
                 "final_layer_type": "wavenet", "is_causal": False, "long_skip_connection": True,
                 "uvit_skip_connection": True, "time_as_token": False, "style_as_token": False},
         # the final layer takes the DiT's time embedding: upstream's WaveNet width is the DiT's
         "wavenet": {"hidden_dim": 32, "num_layers": 3, "kernel_size": 5, "dilation_rate": 2, "style_condition": True},
         "style_encoder": {"dim": 8},
         "length_regulator": {"channels": 24, "in_channels": 12, "content_codebook_size": 20, "sampling_ratios": [1, 1]}}


def randomize(module, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in module.named_parameters():
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.2 + (0.5 if name.endswith("_g") else 0))
    return module.eval()


def ref_sequence_mask(length, max_length=None):
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


class RefInterpolateRegulator(nn.Module):
    """Continuous input, one codebook, no f0, no VQ (s2mel's length_regulator)."""

    def __init__(self, channels, sampling_ratios, in_channels, codebook_size):
        super().__init__()
        model = nn.ModuleList([])
        for _ in sampling_ratios:
            model.extend([nn.Conv1d(channels, channels, 3, 1, 1), nn.GroupNorm(1, channels), nn.Mish()])
        model.append(nn.Conv1d(channels, channels, 1, 1))
        self.model = nn.Sequential(*model)
        self.embedding = nn.Embedding(codebook_size, channels)
        self.mask_token = nn.Parameter(torch.zeros(1, channels))
        self.content_in_proj = nn.Linear(in_channels, channels)

    def forward(self, x, ylens):
        x = self.content_in_proj(x)
        mask = ref_sequence_mask(ylens).unsqueeze(-1)
        x = F.interpolate(x.transpose(1, 2).contiguous(), size=ylens.max(), mode="nearest")
        return self.model(x).transpose(1, 2).contiguous() * mask


class RefTimestepEmbedder(nn.Module):
    freqs: torch.Tensor

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size, bias=True), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size, bias=True))
        half = frequency_embedding_size // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000) * torch.arange(start=0, end=half,
                                                                                dtype=torch.float32) / half))

    def forward(self, t):
        args = 1000 * t[:, None].float() * self.freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class RefFinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = weight_norm(nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


class RefNormConv1d(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv = weight_norm(nn.Conv1d(*args, **kwargs))


class RefSConv1d(nn.Module):
    """SConv1d with norm='weight_norm' (WN's `padding` lands in its unused **kwargs)."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kwargs):
        super().__init__()
        self.kernel_size, self.dilation = kernel_size, dilation
        self.conv = RefNormConv1d(in_channels, out_channels, kernel_size, 1, dilation=dilation)

    def forward(self, x):
        stride = 1
        kernel_size = (self.kernel_size - 1) * self.dilation + 1
        padding_total = kernel_size - stride
        length = x.shape[-1]
        n_frames = (length - kernel_size + padding_total) / stride + 1
        extra_padding = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total) - length
        padding_right = padding_total // 2
        x = F.pad(x, (padding_total - padding_right, padding_right + extra_padding), "reflect")
        return self.conv.conv(x)


class RefWN(nn.Module):
    def __init__(self, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels):
        super().__init__()
        self.hidden_channels, self.n_layers = hidden_channels, n_layers
        self.in_layers, self.res_skip_layers = nn.ModuleList(), nn.ModuleList()
        self.cond_layer = RefSConv1d(gin_channels, 2 * hidden_channels * n_layers, 1)
        for i in range(n_layers):
            dilation = dilation_rate ** i
            self.in_layers.append(RefSConv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation,
                                             padding=int((kernel_size * dilation - dilation) / 2)))
            res_skip_channels = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            self.res_skip_layers.append(RefSConv1d(hidden_channels, res_skip_channels, 1))

    def forward(self, x, x_mask, g):
        output = torch.zeros_like(x)
        g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            g_l = g[:, i * 2 * self.hidden_channels:(i + 1) * 2 * self.hidden_channels, :]
            t_act, s_act = torch.split(x_in + g_l, self.hidden_channels, dim=1)
            res_skip_acts = self.res_skip_layers[i](torch.tanh(t_act) * torch.sigmoid(s_act))
            if i < self.n_layers - 1:
                x = (x + res_skip_acts[:, :self.hidden_channels, :]) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels:, :]
            else:
                output = output + res_skip_acts
        return output * x_mask


class RefRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(torch.mean(y * y, dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class RefAdaptiveLayerNorm(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.project_layer = nn.Linear(d_model, 2 * d_model)
        self.norm = RefRMSNorm(d_model)
        self.d_model = d_model

    def forward(self, x, embedding):
        weight, bias = torch.split(self.project_layer(embedding), split_size_or_sections=self.d_model, dim=-1)
        return weight * self.norm(x) + bias


def ref_precompute_freqs_cis(seq_len, n_elem, base=10000, dtype=torch.float32):
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    freqs = torch.outer(torch.arange(seq_len, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1).to(dtype=dtype)


def ref_apply_rotary_emb(x, freqs_cis):
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    x_out2 = torch.stack([xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
                          xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1]], -1)
    return x_out2.flatten(3).type_as(x)


class RefAttention(nn.Module):
    def __init__(self, dim, n_head):
        super().__init__()
        self.n_head, self.head_dim = n_head, dim // n_head
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x, freqs_cis, mask):
        bsz, seqlen, _ = x.shape
        kv_size = self.n_head * self.head_dim
        q, k, v = self.wqkv(x).split([kv_size, kv_size, kv_size], dim=-1)
        q = ref_apply_rotary_emb(q.view(bsz, seqlen, self.n_head, self.head_dim), freqs_cis)
        k = ref_apply_rotary_emb(k.view(bsz, seqlen, self.n_head, self.head_dim), freqs_cis)
        v = v.view(bsz, seqlen, self.n_head, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        k, v = k.repeat_interleave(1, dim=1), v.repeat_interleave(1, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return self.wo(y.transpose(1, 2).contiguous().view(bsz, seqlen, self.head_dim * self.n_head))


class RefFeedForward(nn.Module):
    def __init__(self, dim, intermediate_size):
        super().__init__()
        self.w1 = nn.Linear(dim, intermediate_size, bias=False)
        self.w3 = nn.Linear(dim, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RefTransformerBlock(nn.Module):
    def __init__(self, dim, n_head, intermediate_size):
        super().__init__()
        self.attention = RefAttention(dim, n_head)
        self.feed_forward = RefFeedForward(dim, intermediate_size)
        self.ffn_norm = RefAdaptiveLayerNorm(dim)
        self.attention_norm = RefAdaptiveLayerNorm(dim)
        self.skip_in_linear = nn.Linear(dim * 2, dim)

    def forward(self, x, c, freqs_cis, mask, skip_in_x):
        if skip_in_x is not None:
            x = self.skip_in_linear(torch.cat([x, skip_in_x], dim=-1))
        h = x + self.attention(self.attention_norm(x, c), freqs_cis, mask)
        return h + self.feed_forward(self.ffn_norm(h, c))


class RefTransformer(nn.Module):
    def __init__(self, dim, n_head, n_layer):
        super().__init__()
        n_hidden = int(2 * 4 * dim / 3)
        intermediate_size = n_hidden if n_hidden % 256 == 0 else n_hidden + 256 - (n_hidden % 256)
        self.layers = nn.ModuleList(RefTransformerBlock(dim, n_head, intermediate_size) for _ in range(n_layer))
        self.norm = RefAdaptiveLayerNorm(dim)
        self.freqs_cis = ref_precompute_freqs_cis(16384, dim // n_head, 10000, torch.float32)
        self.layers_emit_skip = [i for i in range(n_layer) if i < n_layer // 2]
        self.layers_receive_skip = [i for i in range(n_layer) if i > n_layer // 2]

    def forward(self, x, c, input_pos, mask):
        freqs_cis = self.freqs_cis[input_pos]
        skip_in_x_list = []
        for i, layer in enumerate(self.layers):
            skip_in_x = skip_in_x_list.pop(-1) if i in self.layers_receive_skip else None
            x = layer(x, c, freqs_cis, mask, skip_in_x)
            if i in self.layers_emit_skip:
                skip_in_x_list.append(x)
        return self.norm(x, c)


class RefDiT(nn.Module):
    input_pos: torch.Tensor

    def __init__(self, args):
        super().__init__()
        dit, wn = args["DiT"], args["wavenet"]
        self.transformer = RefTransformer(dit["hidden_dim"], dit["num_heads"], dit["depth"])
        self.in_channels = dit["in_channels"]
        self.x_embedder = weight_norm(nn.Linear(dit["in_channels"], dit["hidden_dim"], bias=True))
        self.cond_embedder = nn.Embedding(dit["content_codebook_size"], dit["hidden_dim"])
        self.cond_projection = nn.Linear(dit["content_dim"], dit["hidden_dim"], bias=True)
        self.t_embedder = RefTimestepEmbedder(dit["hidden_dim"])
        self.register_buffer("input_pos", torch.arange(16384))
        self.t_embedder2 = RefTimestepEmbedder(wn["hidden_dim"])
        self.conv1 = nn.Linear(dit["hidden_dim"], wn["hidden_dim"])
        self.conv2 = nn.Conv1d(wn["hidden_dim"], dit["in_channels"], 1)
        self.wavenet = RefWN(wn["hidden_dim"], wn["kernel_size"], wn["dilation_rate"], wn["num_layers"],
                             wn["hidden_dim"])
        self.final_layer = RefFinalLayer(wn["hidden_dim"], 1, wn["hidden_dim"])
        self.res_projection = nn.Linear(dit["hidden_dim"], wn["hidden_dim"])
        self.content_mask_embedder = nn.Embedding(1, dit["hidden_dim"])
        self.skip_linear = nn.Linear(dit["hidden_dim"] + dit["in_channels"], dit["hidden_dim"])
        self.cond_x_merge_linear = nn.Linear(dit["hidden_dim"] + dit["in_channels"] * 2 + args["style_encoder"]["dim"],
                                             dit["hidden_dim"])

    def forward(self, x, prompt_x, x_lens, t, style, cond):
        B, _, T = x.size()
        t1 = self.t_embedder(t)
        cond = self.cond_projection(cond)
        x = x.transpose(1, 2)
        x_in = torch.cat([x, prompt_x.transpose(1, 2), cond], dim=-1)
        x_in = torch.cat([x_in, style[:, None, :].repeat(1, T, 1)], dim=-1)
        x_in = self.cond_x_merge_linear(x_in)
        x_mask = ref_sequence_mask(x_lens, max_length=x_in.size(1)).unsqueeze(1)
        input_pos = self.input_pos[:x_in.size(1)]
        x_mask_expanded = x_mask[:, None, :].repeat(1, 1, x_in.size(1), 1)
        x_res = self.transformer(x_in, t1.unsqueeze(1), input_pos, x_mask_expanded)
        x_res = self.skip_linear(torch.cat([x_res, x], dim=-1))
        x = self.conv1(x_res).transpose(1, 2)
        t2 = self.t_embedder2(t)
        x = self.wavenet(x, x_mask, g=t2.unsqueeze(2)).transpose(1, 2) + self.res_projection(x_res)
        x = self.final_layer(x, t1).transpose(1, 2)
        return self.conv2(x)


def ref_solve_euler(estimator, z, x_lens, prompt, mu, style, n_timesteps, inference_cfg_rate):
    """BASECFM.inference (from its noise z, temperature 1) and solve_euler."""
    x = z * 1.0
    t_span = torch.linspace(0, 1, n_timesteps + 1)
    t = t_span[0]
    sol = []
    prompt_len = prompt.size(-1)
    prompt_x = torch.zeros_like(x)
    prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
    x[..., :prompt_len] = 0
    for step in range(1, len(t_span)):
        dt = t_span[step] - t_span[step - 1]
        stacked = estimator(torch.cat([x, x], dim=0), torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0), x_lens,
                            torch.cat([t.unsqueeze(0), t.unsqueeze(0)], dim=0),
                            torch.cat([style, torch.zeros_like(style)], dim=0), torch.cat([mu, torch.zeros_like(mu)]))
        dphi_dt, cfg_dphi_dt = stacked.chunk(2, dim=0)
        dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
        x = x + dt * dphi_dt
        t = t + dt
        sol.append(x)
        x[:, :, :prompt_len] = 0
    return sol[-1]


def upstream(seed):
    """s2mel.pth's `net` as the upstream modules hold it: cfm (its estimator), length_regulator, gpt_layer."""
    lr = S2MEL["length_regulator"]
    dit = randomize(RefDiT(S2MEL), seed)
    regulator = randomize(RefInterpolateRegulator(lr["channels"], lr["sampling_ratios"], lr["in_channels"],
                                                  lr["content_codebook_size"]), seed + 1)
    gpt_layer = nn.Sequential(nn.Linear(10, 4), nn.Linear(4, 3), nn.Linear(3, 12))
    state = ({f"cfm.estimator.{k}": v for k, v in dit.state_dict().items()}
             | {f"length_regulator.{k}": v for k, v in regulator.state_dict().items()}
             | {f"gpt_layer.{k}": v for k, v in gpt_layer.state_dict().items()})
    return dit, regulator, state


def test_estimator_is_seed_vcs_dit_on_s2mels_tensors():
    dit, _, state = upstream(1)
    ours = ix.s2m.build(state, S2MEL, OPS)
    generator = torch.Generator().manual_seed(2)
    frames = 21
    x, prompt_x = torch.randn(2, 6, frames, generator=generator), torch.randn(2, 6, frames, generator=generator)
    style, mu = torch.randn(2, 8, generator=generator), torch.randn(2, frames, 24, generator=generator)
    t = torch.tensor([0.3, 0.3])
    with torch.no_grad():
        expected = dit(x, prompt_x, torch.LongTensor([frames]), t, style, mu)
        assert torch.equal(ours.estimator(x, prompt_x, t, style, mu), expected)


def test_length_regulator_is_interpolate_regulator():
    _, regulator, state = upstream(3)
    ours = ix.s2m.build(state, S2MEL, OPS)
    features = torch.randn(1, 10, 12, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        assert torch.equal(ours.length_regulator(features, 17), regulator(features, torch.LongTensor([17])))


def test_generate_is_infer_v2_5s_s2m_steps():
    """The line's features regulated to int(n * 1.72) frames after the prompt condition, the CFM solve (25 steps, rate
    0.7) from the same noise after the reference mel, the reference's frames cut."""
    dit, regulator, state = upstream(5)
    ours = ix.s2m.build(state, S2MEL, OPS)
    generator = torch.Generator().manual_seed(6)
    features, reference = torch.randn(1, 8, 12, generator=generator), torch.randn(1, 9, 12, generator=generator)
    prompt_mel, style = torch.randn(1, 6, 11, generator=generator), torch.randn(1, 8, generator=generator)
    with torch.no_grad():
        prompt = regulator(reference, torch.LongTensor([prompt_mel.size(2)]))
        cond = regulator(features, torch.LongTensor([int(features.shape[1] * 1.72 * 1.0)]))
        cat_condition = torch.cat([prompt, cond], dim=1)
        z = torch.randn([1, 6, cat_condition.size(1)], generator=torch.Generator().manual_seed(7))
        expected = ref_solve_euler(dit, z, torch.LongTensor([cat_condition.size(1)]), prompt_mel, cat_condition, style,
                                   25, 0.7)[:, :, prompt_mel.size(-1):]
        mel = ix.s2m.generate(ours, features, ours.length_regulator(reference, prompt_mel.shape[-1]), prompt_mel,
                              style, torch.Generator().manual_seed(7))
    assert mel.shape == (1, 6, int(8 * 1.72))
    assert torch.equal(mel, expected)


def test_the_released_config_builds_s2mels_tensors():
    """config.yaml's s2mel builds s2mel.pth's `net` (252 tensors, 101535568 elements from its header, after the unused
    ones and with weight-norm pairs counted as one weight)."""
    config = {"DiT": {"hidden_dim": 512, "num_heads": 8, "depth": 13, "in_channels": 80, "content_dim": 512},
              "wavenet": {"hidden_dim": 512, "num_layers": 8, "kernel_size": 5, "dilation_rate": 1},
              "style_encoder": {"dim": 192},
              "length_regulator": {"channels": 512, "in_channels": 1024, "sampling_ratios": [1, 1, 1, 1]}}
    with torch.device("meta"):
        state = ix.s2m.S2M(config, OPS).state_dict()
    assert (len(state), sum(t.numel() for t in state.values())) == (252, 101535568)
