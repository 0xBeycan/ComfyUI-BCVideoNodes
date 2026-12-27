"""models/voxcpm2's modules outside the AR loop (audiovae.py, locdit.py, text.py) against VoxCPM2's own code at the
version the pack pins (OpenBMB/VoxCPM 2.0.3), written out below as its files read (voxcpm is not installed in the test
environment), on tiny random-weight models: the AudioVAE V2's encode and decode (audio_vae_v2.py) and the patches
of a clip (model/voxcpm2.py, _encode_wav); LocEnc, LocDiT v2, the CFM solve with CFG-Zero* and the layers between them
and the LMs (local_encoder.py, local_dit_v2.py, unified_cfm.py, scalar_quantization_layer.py, minicpm4/model.py,
model/voxcpm2.py); the prompt of each mode (model/voxcpm2.py, _generate_with_prompt_cache, _make_ref_prefix,
_inference); the tokenizer against transformers' LlamaTokenizerFast wrapped by voxcpm's mask_multichar_chinese_tokens
(model/utils.py) on a tokenizer.json of VoxCPM2's layout. The parameter names and shapes against the released files'
headers (openbmb/VoxCPM2 model.safetensors and audiovae.pth).

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_voxcpm2_modules.py
"""
import json
import math

import comfy.ops
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm

from names import Names, refs

voxcpm2 = Names("voxcpm2_modules", {**refs("models.voxcpm2.audiovae", "AudioVAE"),
                                    **refs("models.voxcpm2.locdit", "Local", "minicpm4", "sinusoid"),
                                    **refs("models.voxcpm2.text", "Tokenizer", "line", "prompt")})

OPS = comfy.ops.disable_weight_init


def randomize(module, seed, positive=()):
    """Random parameters (1-D ones around 1, those whose name holds one of `positive` in [0.5, 1.5)), so a wrong
    mapping shows."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if any(part in name for part in positive):
                p.copy_(torch.rand(p.shape, generator=generator) + 0.5)
            else:
                p.copy_(torch.randn(p.shape, generator=generator) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return module


def randn(seed, *shape, dtype=torch.float32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


# --- AudioVAE V2: voxcpm/modules/audiovae/audio_vae_v2.py, its inference path -------------------------------

class CausalConv1d(nn.Conv1d):
    def __init__(self, *args, padding: int = 0, output_padding: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.__padding = padding
        self.__output_padding = output_padding

    def forward(self, input):
        x_pad = F.pad(input, (self.__padding * 2 - self.__output_padding, 0))
        return super().forward(x_pad)


class CausalTransposeConv1d(nn.ConvTranspose1d):
    def __init__(self, *args, padding: int = 0, output_padding: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.__padding = padding
        self.__output_padding = output_padding

    def forward(self, input, output_size=None):
        return super().forward(input)[..., : -(self.__padding * 2 - self.__output_padding)]


def WNCausalConv1d(*args, **kwargs):
    return weight_norm(CausalConv1d(*args, **kwargs))


def WNCausalTransposeConv1d(*args, **kwargs):
    return weight_norm(CausalTransposeConv1d(*args, **kwargs))


def snake(x, alpha):  # torch.jit.script upstream
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


class CausalResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1, kernel: int = 7, groups: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            WNCausalConv1d(dim, dim, kernel_size=kernel, dilation=dilation, padding=pad, groups=groups),
            Snake1d(dim),
            WNCausalConv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        assert pad == 0
        return x + y


class CausalEncoderBlock(nn.Module):
    def __init__(self, output_dim: int = 16, input_dim=None, stride: int = 1, groups=1):
        super().__init__()
        input_dim = input_dim or output_dim // 2
        self.block = nn.Sequential(
            CausalResidualUnit(input_dim, dilation=1, groups=groups),
            CausalResidualUnit(input_dim, dilation=3, groups=groups),
            CausalResidualUnit(input_dim, dilation=9, groups=groups),
            Snake1d(input_dim),
            WNCausalConv1d(input_dim, output_dim, kernel_size=2 * stride, stride=stride,
                           padding=math.ceil(stride / 2), output_padding=stride % 2),
        )

    def forward(self, x):
        return self.block(x)


class CausalEncoder(nn.Module):
    def __init__(self, d_model: int = 64, latent_dim: int = 32, strides: list = [2, 4, 8, 8], depthwise: bool = False):
        super().__init__()
        block = [WNCausalConv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            groups = d_model // 2 if depthwise else 1
            block += [CausalEncoderBlock(output_dim=d_model, stride=stride, groups=groups)]
        self.fc_mu = WNCausalConv1d(d_model, latent_dim, kernel_size=3, padding=1)
        self.fc_logvar = WNCausalConv1d(d_model, latent_dim, kernel_size=3, padding=1)
        self.block = nn.Sequential(*block)

    def forward(self, x):
        hidden_state = self.block(x)
        return {"hidden_state": hidden_state, "mu": self.fc_mu(hidden_state), "logvar": self.fc_logvar(hidden_state)}


class CausalDecoderBlock(nn.Module):
    def __init__(self, input_dim: int = 16, output_dim: int = 8, stride: int = 1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            WNCausalTransposeConv1d(input_dim, output_dim, kernel_size=2 * stride, stride=stride,
                                    padding=math.ceil(stride / 2), output_padding=stride % 2),
            CausalResidualUnit(output_dim, dilation=1, groups=groups),
            CausalResidualUnit(output_dim, dilation=3, groups=groups),
            CausalResidualUnit(output_dim, dilation=9, groups=groups),
        )
        self.input_channels = input_dim

    def forward(self, x):
        return self.block(x)


class SampleRateConditionLayer(nn.Module):  # cond_type "scale_bias", out_layer False
    def __init__(self, input_dim: int, sr_bin_buckets: int):
        super().__init__()
        self.scale_embed = nn.Embedding(sr_bin_buckets, input_dim)
        self.bias_embed = nn.Embedding(sr_bin_buckets, input_dim)
        self.out_layer = nn.Identity()

    def forward(self, x, sr_cond):
        x = x * self.scale_embed(sr_cond).unsqueeze(-1) + self.bias_embed(sr_cond).unsqueeze(-1)
        return self.out_layer(x)


class CausalDecoder(nn.Module):  # depthwise, no noise block, sr_bin_boundaries given
    sr_bin_boundaries: torch.Tensor

    def __init__(self, input_channel, channels, rates, sr_bin_boundaries):
        super().__init__()
        layers = [WNCausalConv1d(input_channel, input_channel, kernel_size=7, padding=3, groups=input_channel),
                  WNCausalConv1d(input_channel, channels, kernel_size=1)]
        for i, stride in enumerate(rates):
            input_dim = channels // 2**i
            output_dim = channels // 2 ** (i + 1)
            layers += [CausalDecoderBlock(input_dim, output_dim, stride, groups=output_dim)]
        layers += [Snake1d(output_dim), WNCausalConv1d(output_dim, 1, kernel_size=7, padding=3), nn.Tanh()]
        self.model = nn.ModuleList(layers)
        self.register_buffer("sr_bin_boundaries", torch.tensor(sr_bin_boundaries, dtype=torch.int32))
        self.sr_bin_buckets = len(sr_bin_boundaries) + 1
        cond_layers = []
        for layer in self.model:
            if isinstance(layer, CausalDecoderBlock):  # upstream compares the class name
                cond_layers.append(SampleRateConditionLayer(layer.input_channels, self.sr_bin_buckets))
            else:
                cond_layers.append(None)
        self.sr_cond_model = nn.ModuleList(cond_layers)  # ty: ignore[invalid-argument-type]  upstream holds None for the layers without a condition

    def forward(self, x, sr_cond: torch.Tensor):
        sr_cond = torch.bucketize(sr_cond, self.sr_bin_boundaries)
        for layer, sr_cond_layer in zip(self.model, self.sr_cond_model):
            if sr_cond_layer is not None:
                x = sr_cond_layer(x, sr_cond)
            x = layer(x)
        return x


class UpstreamAudioVAE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.latent_dim = c["latent_dim"]
        self.hop_length = math.prod(c["encoder_rates"])
        self.encoder = CausalEncoder(c["encoder_dim"], c["latent_dim"], c["encoder_rates"], depthwise=True)
        self.decoder = CausalDecoder(c["latent_dim"], c["decoder_dim"], c["decoder_rates"], c["sr_bin_boundaries"])
        self.sample_rate, self.out_sample_rate = c["sample_rate"], c["out_sample_rate"]
        self.chunk_size = math.prod(c["encoder_rates"])

    def preprocess(self, audio_data, sample_rate):
        assert sample_rate == self.sample_rate
        pad_to = self.hop_length
        length = audio_data.shape[-1]
        right_pad = math.ceil(length / pad_to) * pad_to - length
        return nn.functional.pad(audio_data, (0, right_pad))

    def decode(self, z):
        sr_cond = torch.tensor([self.out_sample_rate], device=z.device, dtype=torch.int32)
        return self.decoder(z, sr_cond)

    def encode(self, audio_data, sample_rate):
        if audio_data.ndim == 2:
            audio_data = audio_data.unsqueeze(1)
        audio_data = self.preprocess(audio_data, sample_rate)
        return self.encoder(audio_data)["mu"]


def encode_wav(vae, audio, patch_size, padding_mode="right"):
    """VoxCPM2Model._encode_wav after its librosa.load (the 16 kHz mono clip `audio` [T])."""
    audio = audio.unsqueeze(0)
    patch_len = patch_size * vae.chunk_size
    if audio.size(1) % patch_len != 0:
        padding_size = patch_len - audio.size(1) % patch_len
        pad = (padding_size, 0) if padding_mode == "left" else (0, padding_size)
        audio = torch.nn.functional.pad(audio, pad)
    feat = vae.encode(audio, vae.sample_rate)
    return feat.view(vae.latent_dim, -1, patch_size).permute(1, 2, 0)


# an odd stride (5) exercises the causal output padding, an even one (2) its absence
TINY_VAE = {"encoder_dim": 4, "encoder_rates": [2, 5], "latent_dim": 6, "decoder_dim": 16, "decoder_rates": [5, 2],
            "sr_bin_boundaries": [20000, 30000, 40000], "sample_rate": 16000, "out_sample_rate": 48000}


def vaes():
    """(the upstream AudioVAE at TINY_VAE with random weights, the port holding them: strict, the same names)."""
    upstream = randomize(UpstreamAudioVAE(TINY_VAE), 0, positive=("alpha", "weight_g", "scale_embed")).eval()
    port = voxcpm2.AudioVAE(TINY_VAE).eval()
    port.load_state_dict(upstream.state_dict())
    return upstream, port


def test_audiovae_encodes_and_decodes_as_voxcpm2():
    upstream, port = vaes()
    audio = randn(1, 2, 57)  # not a whole latent: the right padding
    z = randn(2, 2, TINY_VAE["latent_dim"], 5)
    with torch.no_grad():
        assert torch.equal(port.encode(audio), upstream.encode(audio, 16000))
        assert torch.equal(port.encode(audio.unsqueeze(1)), upstream.encode(audio, 16000))
        decoded = port.decode(z)
        assert torch.equal(decoded, upstream.decode(z))
    assert decoded.shape == (2, 1, 5 * port.out_hop) and port.hop == 10 and port.out_hop == 10


@pytest.mark.parametrize("left", [False, True])
def test_audiovae_patches_are_encode_wavs(left):
    upstream, port = vaes()
    audio = randn(3, 93)  # 93 samples: 3 patches of 4 latents x 10 after the padding
    with torch.no_grad():
        patches = port.patches(audio, 4, left=left)
        assert torch.equal(patches, encode_wav(upstream, audio, 4, "left" if left else "right"))
    assert patches.shape == (3, 4, TINY_VAE["latent_dim"])


def test_audiovae_only_takes_the_released_options():
    with pytest.raises(ValueError, match="use_noise_block"):
        voxcpm2.AudioVAE({"use_noise_block": True})


# openbmb/VoxCPM2 config.json, audio_vae_config
RELEASED_VAE = {"encoder_dim": 128, "encoder_rates": [2, 5, 8, 8], "latent_dim": 64, "decoder_dim": 2048,
                "decoder_rates": [8, 6, 5, 2, 2, 2], "sr_bin_boundaries": [20000, 30000, 40000], "sample_rate": 16000,
                "out_sample_rate": 48000}
# openbmb/VoxCPM2 audiovae.pth: rows of its state_dict (312 tensors)
AUDIOVAE_HEADER = {
    "encoder.block.0.weight_v": (128, 1, 7), "encoder.block.1.block.0.block.0.alpha": (1, 128, 1),
    "encoder.block.1.block.0.block.1.weight_v": (128, 1, 7), "encoder.block.1.block.0.block.3.weight_v": (128, 128, 1),
    "encoder.block.1.block.4.weight_g": (256, 1, 1), "encoder.block.1.block.4.weight_v": (256, 128, 4),
    "encoder.block.2.block.4.weight_v": (512, 256, 10), "encoder.block.4.block.0.block.1.weight_v": (1024, 1, 7),
    "encoder.fc_mu.weight_v": (64, 2048, 3), "encoder.fc_logvar.bias": (64,), "decoder.sr_bin_boundaries": (3,),
    "decoder.model.0.weight_v": (64, 1, 7), "decoder.model.1.weight_v": (2048, 64, 1),
    "decoder.model.2.block.1.weight_g": (2048, 1, 1), "decoder.model.2.block.1.weight_v": (2048, 1024, 16),
    "decoder.model.2.block.1.bias": (1024,), "decoder.model.2.block.2.block.1.weight_v": (1024, 1, 7),
    "decoder.model.8.alpha": (1, 32, 1), "decoder.model.9.weight_v": (1, 32, 7), "decoder.model.9.bias": (1,),
    "decoder.sr_cond_model.2.scale_embed.weight": (4, 2048), "decoder.sr_cond_model.7.bias_embed.weight": (4, 64),
}


def test_audiovae_has_the_released_names():
    with torch.device("meta"):
        state = voxcpm2.AudioVAE(RELEASED_VAE).state_dict()
    got = {key: tuple(value.shape) for key, value in state.items()}
    assert {key: got.get(key) for key in AUDIOVAE_HEADER} == AUDIOVAE_HEADER
    assert len(got) == 312


# --- the local modules: voxcpm/modules/minicpm4/model.py (the bidirectional forward), locenc/local_encoder.py,
# locdit/local_dit_v2.py, locdit/unified_cfm.py, layers/scalar_quantization_layer.py, model/voxcpm2.py ---------

def rms_layernorm(hidden, weight, eps):
    old_dtype = hidden.dtype
    variance = hidden.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    hidden = (hidden * torch.rsqrt(variance + eps)).to(old_dtype)
    return hidden * weight


class MiniCPMRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return rms_layernorm(hidden_states, self.weight, self.variance_epsilon)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    orig_dtype = q.dtype
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


def longrope(c):
    """MiniCPMLongRoPE's cos_cached, sin_cached (float32, max_position_embeddings positions)."""
    dim = c["kv_channels"] if c["kv_channels"] else c["hidden_size"] // c["num_attention_heads"]
    scaling = c["rope_scaling"]
    original, maximum = scaling["original_max_position_embeddings"], c["max_position_embeddings"]
    scaling_factor = math.sqrt(1 + math.log(maximum / original) / math.log(original))
    inv_freq = 1.0 / (c["rope_theta"] ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(maximum, dtype=inv_freq.dtype)
    ext_factors = torch.tensor(scaling["long_factor"] if maximum > original else scaling["short_factor"],
                               dtype=torch.float32)
    freqs = torch.mul(torch.outer(t, 1.0 / ext_factors), inv_freq.to(torch.float32))
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos() * scaling_factor, emb.sin() * scaling_factor


class MiniCPMAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.num_heads = c["num_attention_heads"]
        self.head_dim = c["hidden_size"] // self.num_heads if c["kv_channels"] is None else c["kv_channels"]
        self.num_key_value_heads = c["num_key_value_heads"]
        self.q_proj = nn.Linear(c["hidden_size"], self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(c["hidden_size"], self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(c["hidden_size"], self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, c["hidden_size"], bias=False)

    def forward(self, hidden_states, position_emb, is_causal):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.transpose(1, 2)
        cos, sin = position_emb
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        attn_output = F.scaled_dot_product_attention(query_states.contiguous(), key_states.contiguous(),
                                                     value_states.contiguous(), is_causal=is_causal, enable_gqa=True)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class MiniCPMMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MiniCPMDecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = MiniCPMAttention(c)
        self.mlp = MiniCPMMLP(c)
        self.input_layernorm = MiniCPMRMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.post_attention_layernorm = MiniCPMRMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.scale_depth, self.num_hidden_layers, self.use_mup = c["scale_depth"], c["num_hidden_layers"], c["use_mup"]

    def forward(self, hidden_states, position_emb, is_causal):
        residual = hidden_states
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), position_emb, is_causal)
        if self.use_mup:
            hidden_states = residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))
        else:
            hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        if self.use_mup:
            hidden_states = residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))
        else:
            hidden_states = residual + hidden_states
        return hidden_states


class MiniCPMModel(nn.Module):  # vocab_size 0, with RoPE
    def __init__(self, c):
        super().__init__()
        self.layers = nn.ModuleList([MiniCPMDecoderLayer(c) for _ in range(c["num_hidden_layers"])])
        self.norm = MiniCPMRMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.rope = longrope(c)

    def forward(self, inputs_embeds, is_causal=True):
        position_ids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long)
        position_emb = (self.rope[0][position_ids], self.rope[1][position_ids])
        hidden_states = inputs_embeds
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, position_emb, is_causal)
        return self.norm(hidden_states)


class VoxCPMLocEnc(nn.Module):
    def __init__(self, c, input_dim=64):
        super().__init__()
        self.special_token = nn.Parameter(torch.randn(1, 1, 1, c["hidden_size"]))
        self.in_proj = nn.Linear(input_dim, c["hidden_size"], bias=True)
        self.encoder = MiniCPMModel(c)

    def forward(self, x):
        B, T, P, D = x.shape
        x = self.in_proj(x)
        special_tokens = self.special_token.expand(B, T, 1, -1)
        x = torch.cat([special_tokens, x], dim=2)
        x = x.reshape(B * T, P + 1, -1)  # rearrange "b t p c -> (b t) p c"
        outputs = self.encoder(x, is_causal=False)
        return outputs[:, 0, :].reshape(B, T, -1)  # rearrange "(b t) c -> b t c"


class SinusoidalPosEmb(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, scale=1000):
        if x.ndim < 1:
            x = x.unsqueeze(0)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=x.dtype, device=x.device) * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, time_embed_dim):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=True)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


class VoxCPMLocDiTV2(nn.Module):
    def __init__(self, c, in_channels=64):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, c["hidden_size"], bias=True)
        self.cond_proj = nn.Linear(in_channels, c["hidden_size"], bias=True)
        self.out_proj = nn.Linear(c["hidden_size"], in_channels, bias=True)
        self.time_embeddings = SinusoidalPosEmb(c["hidden_size"])
        self.time_mlp = TimestepEmbedding(c["hidden_size"], c["hidden_size"])
        self.delta_time_mlp = TimestepEmbedding(c["hidden_size"], c["hidden_size"])
        self.decoder = MiniCPMModel(c)

    def forward(self, x, mu, t, cond, dt):
        x = self.in_proj(x.transpose(1, 2).contiguous())
        cond = self.cond_proj(cond.transpose(1, 2).contiguous())
        prefix = cond.size(1)
        t = self.time_embeddings(t).to(x.dtype)
        t = self.time_mlp(t)
        dt = self.time_embeddings(dt).to(x.dtype)
        dt = self.delta_time_mlp(dt)
        t = t + dt
        mu = mu.view(x.size(0), -1, x.size(-1))
        x = torch.cat([mu, (t).unsqueeze(1), cond, x], dim=1)
        hidden = self.decoder(x, is_causal=False)
        hidden = hidden[:, prefix + mu.size(1) + 1:, :]
        hidden = self.out_proj(hidden)
        return hidden.transpose(1, 2).contiguous()


class UnifiedCFM(torch.nn.Module):  # mean_mode False
    def __init__(self, in_channels, estimator):
        super().__init__()
        self.in_channels = in_channels
        self.estimator = estimator

    def forward(self, mu, n_timesteps, patch_size, cond, temperature=1.0, cfg_value=1.0, sway_sampling_coef=1.0,
                use_cfg_zero_star=True):
        b, _ = mu.shape
        t = patch_size
        z = torch.randn((b, self.in_channels, t), device=mu.device, dtype=mu.dtype) * temperature
        t_span = torch.linspace(1, 0, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        t_span = t_span + sway_sampling_coef * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)
        return self.solve_euler(x=z, t_span=t_span, mu=mu, cond=cond, cfg_value=cfg_value,
                                use_cfg_zero_star=use_cfg_zero_star)

    def optimized_scale(self, positive_flat, negative_flat):
        dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
        squared_norm = torch.sum(negative_flat**2, dim=1, keepdim=True) + 1e-8
        return dot_product / squared_norm

    def solve_euler(self, x, t_span, mu, cond, cfg_value=1.0, use_cfg_zero_star=True):
        t, _, dt = t_span[0], t_span[-1], t_span[0] - t_span[1]
        sol = []
        zero_init_steps = max(1, int(len(t_span) * 0.04))
        for step in range(1, len(t_span)):
            if use_cfg_zero_star and step <= zero_init_steps:
                dphi_dt = torch.zeros_like(x)
            else:
                b = x.size(0)
                x_in = torch.zeros([2 * b, self.in_channels, x.size(2)], device=x.device, dtype=x.dtype)
                mu_in = torch.zeros([2 * b, mu.size(1)], device=x.device, dtype=x.dtype)
                t_in = torch.zeros([2 * b], device=x.device, dtype=x.dtype)
                dt_in = torch.zeros([2 * b], device=x.device, dtype=x.dtype)
                cond_in = torch.zeros([2 * b, self.in_channels, cond.size(2)], device=x.device, dtype=x.dtype)
                x_in[:b], x_in[b:] = x, x
                mu_in[:b] = mu
                t_in[:b], t_in[b:] = t.unsqueeze(0), t.unsqueeze(0)
                dt_in[:b], dt_in[b:] = dt.unsqueeze(0), dt.unsqueeze(0)
                dt_in = torch.zeros_like(dt_in)
                cond_in[:b], cond_in[b:] = cond, cond
                dphi_dt = self.estimator(x_in, mu_in, t_in, cond_in, dt_in)
                dphi_dt, cfg_dphi_dt = torch.split(dphi_dt, [x.size(0), x.size(0)], dim=0)
                if use_cfg_zero_star:
                    st_star = self.optimized_scale(dphi_dt.view(b, -1), cfg_dphi_dt.view(b, -1))
                    st_star = st_star.view(b, *([1] * (len(dphi_dt.shape) - 1)))
                else:
                    st_star = 1.0
                dphi_dt = cfg_dphi_dt * st_star + cfg_value * (dphi_dt - cfg_dphi_dt * st_star)
            x = x - dt * dphi_dt
            t = t - dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t - t_span[step + 1]
        return sol[-1]


class ScalarQuantizationLayer(nn.Module):  # eval
    def __init__(self, in_dim, out_dim, latent_dim=64, scale=9):
        super().__init__()
        self.scale = scale
        self.in_proj = nn.Linear(in_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, out_dim)

    def forward(self, hidden):
        hidden = torch.tanh(self.in_proj(hidden))
        hidden = torch.round(hidden * self.scale) / self.scale
        return self.out_proj(hidden)


class UpstreamLocal(nn.Module):
    """VoxCPM2Model.__init__'s modules outside the two LMs, each stack's config copied from lm_config as it copies it."""

    def __init__(self, config):
        super().__init__()
        lm = config["lm_config"]
        hidden = lm["hidden_size"]

        def copied(local):
            return {**lm, "hidden_size": local["hidden_dim"], "intermediate_size": local["ffn_dim"],
                    "num_attention_heads": local["num_heads"], "num_hidden_layers": local["num_layers"],
                    "kv_channels": local["kv_channels"], "vocab_size": 0}

        encoder, dit = config["encoder_config"], config["dit_config"]
        self.feat_encoder = VoxCPMLocEnc(copied(encoder), input_dim=config["feat_dim"])
        self.feat_decoder = UnifiedCFM(config["feat_dim"], VoxCPMLocDiTV2(copied(dit), in_channels=config["feat_dim"]))
        self.fsq_layer = ScalarQuantizationLayer(hidden, hidden, config["scalar_quantization_latent_dim"],
                                                 config["scalar_quantization_scale"])
        self.enc_to_lm_proj = nn.Linear(encoder["hidden_dim"], hidden)
        self.lm_to_dit_proj = nn.Linear(hidden, dit["hidden_dim"])
        self.res_to_dit_proj = nn.Linear(hidden, dit["hidden_dim"])
        self.fusion_concat_proj = nn.Linear(hidden * 2, hidden)
        self.stop_proj = nn.Linear(hidden, hidden)
        self.stop_actn = nn.SiLU()
        self.stop_head = nn.Linear(hidden, 2, bias=False)


def tiny(use_mup=True):
    """A VoxCPM2 config.json at a tiny shape: local stacks of 2 layers, 4 heads of 8 over 2 key/value heads."""
    lm = {"hidden_size": 24, "intermediate_size": 40, "num_attention_heads": 4, "num_hidden_layers": 2,
          "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "kv_channels": 8,
          "max_position_embeddings": 64,
          "rope_scaling": {"type": "longrope", "short_factor": [1.0, 1.3, 1.9, 2.6],
                           "long_factor": [2.0, 3.0, 4.0, 5.0], "original_max_position_embeddings": 64},
          "vocab_size": 16, "use_mup": use_mup, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4}
    local = {"hidden_dim": 16, "ffn_dim": 32, "num_heads": 4, "num_layers": 2, "kv_channels": 8}
    return {"lm_config": lm, "patch_size": 4, "feat_dim": 6, "scalar_quantization_latent_dim": 10,
            "scalar_quantization_scale": 9, "residual_lm_num_layers": 2, "residual_lm_no_rope": True,
            "encoder_config": local, "dit_config": dict(local, mean_mode=False)}


def local_pair(config, dtype=torch.float32):
    """(the upstream modules with random weights, the port holding them: strict, the same names), in `dtype`."""
    upstream = randomize(UpstreamLocal(config), 0).to(dtype).eval()
    port = voxcpm2.Local(config, OPS, dtype=dtype).eval()
    port.load_state_dict(upstream.state_dict())
    return upstream, port


@pytest.mark.parametrize("use_mup", [False, True])  # the released config has use_mup false
def test_local_modules_compute_what_voxcpm2_computes(use_mup):
    config = tiny(use_mup)
    upstream, port = local_pair(config)
    hidden, dit_hidden = 24, 16
    patches, lm_hidden, residual_hidden, embeds = randn(1, 2, 3, 4, 6), randn(2, 2, hidden), randn(3, 2, hidden), \
        randn(4, 2, hidden)
    x, t, mu, cond = randn(5, 2, 6, 4), torch.tensor([0.9, 0.3]), randn(6, 2, 2 * dit_hidden), randn(7, 2, 6, 4)
    with torch.no_grad():
        torch.testing.assert_close(port.encode_patch(patches),
                                   upstream.enc_to_lm_proj(upstream.feat_encoder(patches)), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(port.velocity(x, t, mu, cond),
                                   upstream.feat_decoder.estimator(x, mu, t, cond, torch.zeros(2)), rtol=1e-5, atol=1e-5)
        assert torch.equal(port.fsq_layer(lm_hidden), upstream.fsq_layer(lm_hidden))
        assert torch.equal(port.fuse(lm_hidden, embeds),
                           upstream.fusion_concat_proj(torch.cat((lm_hidden, embeds), dim=-1)))
        assert torch.equal(port.condition(lm_hidden, residual_hidden),
                           torch.cat((upstream.lm_to_dit_proj(lm_hidden), upstream.res_to_dit_proj(residual_hidden)),
                                     dim=-1))
        stop_logits = upstream.stop_head(upstream.stop_actn(upstream.stop_proj(lm_hidden)))
        assert torch.equal(port.stop(lm_hidden), stop_logits.argmax(dim=-1) == 1)


@pytest.mark.parametrize("dtype, tolerance", [(torch.float32, 1e-5), (torch.bfloat16, 5e-2)])
@pytest.mark.parametrize("steps", [10, 50])  # 1 and 2 steps without velocity
def test_diffuse_is_unified_cfms_solve_from_the_same_noise(dtype, tolerance, steps):
    """The port draws its noise from the line's generator, upstream from torch's global one: seeded alike, they draw
    the same numbers."""
    upstream, port = local_pair(tiny(), dtype)
    mu, previous = randn(1, 2, 32, dtype=dtype), randn(2, 2, 4, 6, dtype=dtype)
    with torch.no_grad(), torch.random.fork_rng():
        torch.manual_seed(7)
        expected = upstream.feat_decoder(mu=mu, patch_size=4, cond=previous.transpose(1, 2).contiguous(),
                                         n_timesteps=steps, cfg_value=2.0).transpose(1, 2)
        got = port.diffuse(mu, previous, steps, 2.0, torch.Generator().manual_seed(7))
    assert got.shape == (2, 4, 6) and got.dtype == dtype
    torch.testing.assert_close(got, expected, rtol=tolerance, atol=tolerance)


def test_bfloat16_local_modules_match_voxcpm2_in_bfloat16():
    upstream, port = local_pair(tiny(), torch.bfloat16)
    patches, x, mu, cond = (randn(1, 2, 3, 4, 6, dtype=torch.bfloat16), randn(5, 2, 6, 4, dtype=torch.bfloat16),
                            randn(6, 2, 32, dtype=torch.bfloat16), randn(7, 2, 6, 4, dtype=torch.bfloat16))
    t = torch.tensor([0.9, 0.3], dtype=torch.bfloat16)
    with torch.no_grad():
        torch.testing.assert_close(port.encode_patch(patches),
                                   upstream.enc_to_lm_proj(upstream.feat_encoder(patches)), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(port.velocity(x, t, mu, cond),
                                   upstream.feat_decoder.estimator(x, mu, t, cond, torch.zeros_like(t)),
                                   rtol=2e-2, atol=2e-2)


def test_the_time_embedding_is_computed_in_ts_dtype_as_upstream():
    """bfloat16 t (VoxCPM2's schedule): the frequency index itself is bfloat16, inexact past 256."""
    t = torch.linspace(1, 0, 11, dtype=torch.bfloat16)
    assert torch.equal(voxcpm2.sinusoid(t, 1024), SinusoidalPosEmb(1024)(t))
    assert torch.equal(voxcpm2.sinusoid(t.float(), 1024), SinusoidalPosEmb(1024)(t.float()))


def test_comfy_manual_cast_computes_with_the_weights_cast_to_the_input():
    """bfloat16 weights under comfy.ops.manual_cast on float32 input: the float32 modules holding the same values (their
    parameters without grad, as the cast weights are: torch's matmul of a non-contiguous input, LocDiT's output
    positions, folds it otherwise for a weight that requires grad, a last-bit difference)."""
    upstream, _ = local_pair(tiny())
    rounded = {key: value.bfloat16().float() for key, value in upstream.state_dict().items()}
    cast = voxcpm2.Local(tiny(), comfy.ops.manual_cast, dtype=torch.bfloat16).eval()
    cast.load_state_dict(rounded)
    plain = voxcpm2.Local(tiny(), OPS).eval().requires_grad_(False)
    plain.load_state_dict(rounded)
    assert torch.bfloat16 == cast.feat_encoder.special_token.dtype
    patches, x, mu, cond = randn(1, 2, 3, 4, 6), randn(5, 2, 6, 4), randn(6, 2, 32), randn(7, 2, 6, 4)
    t = torch.tensor([0.9, 0.3])
    with torch.no_grad():
        torch.testing.assert_close(cast.encode_patch(patches), plain.encode_patch(patches), rtol=0, atol=0)
        torch.testing.assert_close(cast.velocity(x, t, mu, cond), plain.velocity(x, t, mu, cond), rtol=0, atol=0)


# openbmb/VoxCPM2 config.json (lm_config's longrope factors: 64 numbers, here placeholders of the same count)
RELEASED_LM = {"bos_token_id": 1, "eos_token_id": 2, "hidden_size": 2048, "intermediate_size": 6144,
               "max_position_embeddings": 32768, "num_attention_heads": 16, "num_hidden_layers": 28,
               "num_key_value_heads": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000, "kv_channels": 128,
               "rope_scaling": {"type": "longrope", "long_factor": [1.0] * 64, "short_factor": [1.0] * 64,
                                "original_max_position_embeddings": 32768},
               "vocab_size": 73448, "use_mup": False, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4}
RELEASED = {"lm_config": RELEASED_LM, "patch_size": 4, "feat_dim": 64, "scalar_quantization_latent_dim": 512,
            "scalar_quantization_scale": 9, "residual_lm_num_layers": 8, "residual_lm_no_rope": True,
            "encoder_config": {"hidden_dim": 1024, "ffn_dim": 4096, "num_heads": 16, "num_layers": 12, "kv_channels": 128},
            "dit_config": {"hidden_dim": 1024, "ffn_dim": 4096, "num_heads": 16, "num_layers": 12, "kv_channels": 128,
                           "mean_mode": False}}
# openbmb/VoxCPM2 model.safetensors: rows outside base_lm.* and residual_lm.* (250 tensors)
LOCAL_HEADER = {
    "feat_encoder.special_token": (1, 1, 1, 1024), "feat_encoder.in_proj.weight": (1024, 64),
    "feat_encoder.encoder.layers.11.self_attn.q_proj.weight": (2048, 1024),
    "feat_encoder.encoder.layers.0.self_attn.k_proj.weight": (256, 1024), "feat_encoder.encoder.norm.weight": (1024,),
    "feat_decoder.estimator.in_proj.bias": (1024,), "feat_decoder.estimator.cond_proj.weight": (1024, 64),
    "feat_decoder.estimator.out_proj.weight": (64, 1024), "feat_decoder.estimator.time_mlp.linear_1.weight": (1024, 1024),
    "feat_decoder.estimator.delta_time_mlp.linear_2.bias": (1024,),
    "feat_decoder.estimator.decoder.layers.0.self_attn.o_proj.weight": (1024, 2048),
    "feat_decoder.estimator.decoder.layers.11.mlp.down_proj.weight": (1024, 4096),
    "fsq_layer.in_proj.weight": (512, 2048), "fsq_layer.out_proj.bias": (2048,), "enc_to_lm_proj.weight": (2048, 1024),
    "lm_to_dit_proj.weight": (1024, 2048), "res_to_dit_proj.bias": (1024,), "fusion_concat_proj.weight": (2048, 4096),
    "stop_proj.weight": (2048, 2048), "stop_head.weight": (2, 2048),
}


def test_local_has_the_released_names():
    port = voxcpm2.Local(RELEASED, OPS, device="meta")
    got = {key: tuple(value.shape) for key, value in port.state_dict().items()}
    assert {key: got.get(key) for key in LOCAL_HEADER} == LOCAL_HEADER
    assert len(got) == 250


def test_minicpm4_gives_the_lms_their_released_blocks():
    """VoxCPM2's base LM (lm_config as it is) and residual LM (8 layers, no RoPE); use_mup false: no residual scale."""
    base = voxcpm2.minicpm4(RELEASED_LM, 8192)
    assert (base.hidden, base.layers, base.heads, base.kv_heads, base.head_dim, base.ffn, base.eps, base.causal,
            base.residual_scale, base.rope.kind) == (2048, 28, 16, 2, 128, 6144, 1e-5, True, 1.0, "longrope")
    residual = voxcpm2.minicpm4(RELEASED_LM, 8192, rope=False, num_hidden_layers=8)
    assert (residual.layers, residual.rope) == (8, None)
    assert voxcpm2.minicpm4(dict(RELEASED_LM, use_mup=True), 8).residual_scale == 1.4 / math.sqrt(28)


# --- text: voxcpm/core.py (VoxCPM._generate), model/utils.py, model/voxcpm2.py --------------------------------

def mask_multichar_chinese_tokens(tokenizer):
    """voxcpm/model/utils.py: the wrapper's __call__ (tokenize, split, convert_tokens_to_ids)."""
    multichar_tokens = {
        token for token in tokenizer.vocab.keys() if len(token) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in token)
    }

    def call(text):
        processed = []
        for token in tokenizer.tokenize(text):
            clean_token = token.replace("▁", "")
            if clean_token in multichar_tokens:
                processed.extend(list(clean_token))
            else:
                processed.append(token)
        return tokenizer.convert_tokens_to_ids(processed)

    return call


# VoxCPM2's tokenizer.json layout (openbmb/VoxCPM2): Llama's "▁" normaliser, no pre-tokenizer, BPE with byte fallback
# and fused unknowns, <s> before a sequence; a vocabulary with a CJK pair under its own text and with "▁" ("你好",
# "▁你好", "世界"), one with "▁" alone ("▁中国"), one from another CJK block ("㐀㐁"), merged English
CHARS = ["▁", "h", "e", "l", "o", "w", "r", "d", "(", ")", ",", "你", "好", "世", "界", "中", "国", "㐀", "㐁"]
MERGES = [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("▁", "hello"), ("▁", "w"), ("o", "r"), ("▁w", "or"),
          ("▁wor", "l"), ("▁worl", "d"), ("你", "好"), ("▁", "你好"), ("世", "界"), ("▁", "中"), ("▁中", "国"),
          ("㐀", "㐁")]


def write_tokenizer(folder):
    """tokenizer.json and tokenizer_config.json in `folder`; returns the vocabulary."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, processors

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"<0x{i:02X}>": 3 + i for i in range(256)}}
    for token in CHARS + ["".join(pair) for pair in MERGES]:
        vocab[token] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=MERGES, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    tokenizer.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A", pair="<s> $A <s> $B",
                                                             special_tokens=[("<s>", 1)])
    tokenizer.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
                                           decoders.Strip(" ", 1, 0)])
    tokenizer.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in ("<unk>", "<s>", "</s>")])
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "add_bos_token": True, "add_eos_token": False, "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
        "legacy": True, "clean_up_tokenization_spaces": False, "tokenizer_class": "LlamaTokenizer"}))
    return vocab


TEXTS = ["hello world", "你好世界", "中国", "㐀㐁", "(calm)你好, hello", "héllo", "你好</s>world", "", " 世界 ",
         "  hello", "</s> hello"]


@pytest.mark.parametrize("text", TEXTS)
def test_the_tokenizer_gives_voxcpms_ids(tmp_path, text):
    from transformers import LlamaTokenizerFast

    write_tokenizer(tmp_path)
    expected = mask_multichar_chinese_tokens(LlamaTokenizerFast.from_pretrained(tmp_path))(text)
    assert voxcpm2.Tokenizer(tmp_path / "tokenizer.json")(text) == expected


def test_the_tokenizer_by_hand(tmp_path):
    """"你好" and "世界" are split into characters, "▁" dropped; "▁中国" (no "中国" in the vocabulary) and "㐀㐁" (outside
    U+4E00..U+9FFF) are kept whole; an unknown character falls back to its UTF-8 bytes; a leading space is the "▁"
    every text gets (transformers 5; tokenizer.json's own normaliser would add a second)."""
    vocab = write_tokenizer(tmp_path)
    tokenizer = voxcpm2.Tokenizer(tmp_path / "tokenizer.json")
    assert tokenizer("你好世界") == [vocab["你"], vocab["好"], vocab["世"], vocab["界"]]
    assert tokenizer("中国") == [vocab["▁中国"]]
    assert tokenizer("㐀㐁") == [vocab["▁"], vocab["㐀㐁"]]
    assert tokenizer("hé") == [vocab["▁"], vocab["h"], vocab["<0xC3>"], vocab["<0xA9>"]]
    assert tokenizer(" hello") == tokenizer("hello") == [vocab["▁hello"]]


def test_line_is_the_control_convention_and_voxcpms_cleaning():
    assert voxcpm2.line("Hello\n  there,\tfriend.") == "Hello there, friend."
    assert voxcpm2.line("Hi  you", "warm, slow") == "(warm, slow)Hi you"
    assert voxcpm2.line("Hi", "") == "Hi"


def generate_with_prompt_cache_prompt(tokenizer, target_text, prompt_cache, patch_size, latent_dim):
    """VoxCPM2Model._generate_with_prompt_cache's prompt (with _make_ref_prefix), from a cache as build_prompt_cache
    returns it (None: zero-shot), and _inference's context patches (streaming_prefix_len 4)."""
    if prompt_cache is None:
        mode, text = "zero_shot", target_text
    else:
        mode = prompt_cache.get("mode", "continuation")
        if mode in ("continuation", "ref_continuation"):
            text = prompt_cache.get("prompt_text", "") + target_text
        else:
            text = target_text
    text_token = torch.LongTensor(tokenizer(text))
    text_token = torch.cat([text_token, torch.tensor([101], dtype=torch.int32)], dim=-1)
    text_length = text_token.shape[0]

    def make_ref_prefix(ref_feat):
        ref_len = ref_feat.size(0)
        z1 = torch.zeros((1, patch_size, latent_dim), dtype=torch.float32)
        tokens = torch.cat([torch.tensor([103], dtype=torch.int32), torch.zeros(ref_len, dtype=torch.int32),
                            torch.tensor([104], dtype=torch.int32)])
        feats = torch.cat([z1, ref_feat, z1], dim=0)
        t_mask = torch.cat([torch.tensor([1], dtype=torch.int32), torch.zeros(ref_len, dtype=torch.int32),
                            torch.tensor([1], dtype=torch.int32)])
        a_mask = torch.cat([torch.tensor([0], dtype=torch.int32), torch.ones(ref_len, dtype=torch.int32),
                            torch.tensor([0], dtype=torch.int32)])
        return tokens, feats, t_mask, a_mask

    text_pad_feat = torch.zeros((text_length, patch_size, latent_dim), dtype=torch.float32)
    if mode in ("zero_shot", "continuation"):
        prompt_audio_feat = (prompt_cache["audio_feat"] if prompt_cache
                             else torch.empty((0, patch_size, latent_dim), dtype=torch.float32))
        audio_length = prompt_audio_feat.size(0)
        text_token = torch.cat([text_token, torch.zeros(audio_length, dtype=torch.int32)])
        audio_feat = torch.cat([text_pad_feat, prompt_audio_feat], dim=0)
        text_mask = torch.cat([torch.ones(text_length, dtype=torch.int32), torch.zeros(audio_length, dtype=torch.int32)])
        audio_mask = torch.cat([torch.zeros(text_length, dtype=torch.int32), torch.ones(audio_length, dtype=torch.int32)])
    elif mode == "reference":
        ref_tokens, ref_feats, ref_t_mask, ref_a_mask = make_ref_prefix(prompt_cache["ref_audio_feat"])
        text_token = torch.cat([ref_tokens, text_token])
        audio_feat = torch.cat([ref_feats, text_pad_feat], dim=0)
        text_mask = torch.cat([ref_t_mask, torch.ones(text_length, dtype=torch.int32)])
        audio_mask = torch.cat([ref_a_mask, torch.zeros(text_length, dtype=torch.int32)])
    else:
        prompt_audio_feat = prompt_cache["audio_feat"]
        prompt_audio_length = prompt_audio_feat.size(0)
        ref_tokens, ref_feats, ref_t_mask, ref_a_mask = make_ref_prefix(prompt_cache["ref_audio_feat"])
        text_token = torch.cat([ref_tokens, text_token, torch.zeros(prompt_audio_length, dtype=torch.int32)])
        audio_feat = torch.cat([ref_feats, text_pad_feat, prompt_audio_feat], dim=0)
        text_mask = torch.cat([ref_t_mask, torch.ones(text_length, dtype=torch.int32),
                               torch.zeros(prompt_audio_length, dtype=torch.int32)])
        audio_mask = torch.cat([ref_a_mask, torch.zeros(text_length, dtype=torch.int32),
                                torch.ones(prompt_audio_length, dtype=torch.int32)])
    context = audio_feat[:0]
    if audio_mask[-1].item() == 1:  # _inference: has_continuation_audio
        audio_indices = audio_mask.nonzero(as_tuple=True)[0]
        context_len = min(4 - 1, len(audio_indices))
        context = audio_feat[audio_indices[-context_len:]]
    return text_token, audio_feat, text_mask, audio_mask, len(tokenizer(target_text)), context


def char_ids(text):
    return [200 + ord(c) % 50 for c in text]


@pytest.mark.parametrize("mode", ["design", "controlled_clone", "ultimate_clone", "ultimate_clone_no_reference"])
@pytest.mark.parametrize("prompt_patches", [1, 5])  # fewer prompt patches than the context: the reference's join it
def test_the_prompt_of_each_mode_is_voxcpm2s(mode, prompt_patches):
    reference, prompt_audio = randn(1, 3, 4, 6), randn(2, prompt_patches, 4, 6)
    target, prompt_text = "a line to say", "what the clip says "
    cache, kwargs = {
        "design": (None, {}),
        "controlled_clone": ({"mode": "reference", "ref_audio_feat": reference}, {"reference": reference}),
        "ultimate_clone": ({"mode": "ref_continuation", "ref_audio_feat": reference, "prompt_text": prompt_text,
                            "audio_feat": prompt_audio},
                           {"reference": reference, "prompt_text": prompt_text, "prompt_audio": prompt_audio}),
        "ultimate_clone_no_reference": ({"mode": "continuation", "prompt_text": prompt_text, "audio_feat": prompt_audio},
                                        {"prompt_text": prompt_text, "prompt_audio": prompt_audio}),
    }[mode]
    got = voxcpm2.prompt(char_ids, target, 4, 6, **kwargs)
    tokens, feats, text_mask, audio_mask, target_tokens, context = generate_with_prompt_cache_prompt(
        char_ids, target, cache, 4, 6)
    for name, value, expected in [("tokens", got.tokens, tokens), ("feats", got.feats, feats),
                                  ("text_mask", got.text_mask, text_mask), ("audio_mask", got.audio_mask, audio_mask),
                                  ("context", got.context, context)]:
        assert value.dtype == expected.dtype and torch.equal(value, expected), name
    assert got.target_tokens == target_tokens == len(target)
