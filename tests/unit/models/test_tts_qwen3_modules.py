"""Qwen3-TTS's standalone modules (models/qwen3_tts/speaker.py, codec.py, text.py) against the upstream code they
port, which the test environment cannot install (qwen_tts, librosa): QwenLM/Qwen3-TTS 0.1.1's speaker encoder, mel
and 12 Hz codec decoder copied below as references (each names its file and class; the decoder transformer's
transformers plumbing written out, its sliding-window mask from transformers' own mask function), on random weights;
its talker-prompt code copied and run on a stub talker whose embeddings spell out their ids, for every mode;
transformers' own Qwen2Tokenizer on a tiny vocabulary; the key names and shapes against the released files'
headers; comfy.ops manual cast.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_qwen3_modules.py
"""
import hashlib
import inspect
import json
import math
import types
from typing import Any

import comfy.ops
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from names import Names, Ref

qwen3 = Names("qwen3_tts_modules", {"speaker": Ref("models.qwen3_tts.speaker"), "codec": Ref("models.qwen3_tts.codec"),
                                    "text": Ref("models.qwen3_tts.text"), "mel": Ref("libs.mel")})

OPS = comfy.ops.disable_weight_init


def randomize(module, seed):
    """Random weights at a scale that keeps the activations moderate: matrices over the square root of their fan,
    norm weights and codebook usage counts around 1, every other vector small."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            noise = torch.randn(p.shape, generator=generator)
            if name.endswith("cluster_usage"):
                p.copy_(1 + noise.abs())
            elif p.ndim > 1:
                p.copy_(noise / math.sqrt(p[0].numel()))
            elif "norm" in name:
                p.copy_(1 + 0.1 * noise)
            else:
                p.copy_(0.1 * noise)
    return module


def loaded(factory, state):
    """The module `factory()` makes, built on the meta device and given `state`'s tensors, as the core's
    weights.build loads a model file."""
    with torch.device("meta"):
        module = factory()
    module.load_state_dict(state, assign=True)
    return module.eval()


def shapes(factory):
    with torch.device("meta"):
        module = factory()
    return module, {key: tuple(value.shape) for key, value in module.state_dict().items()}


def digest(table):
    return hashlib.sha256("\n".join(sorted(f"{k} {tuple(s)}" for k, s in table.items())).encode()).hexdigest()


# --- reference: QwenLM/Qwen3-TTS 0.1.1, qwen_tts/core/models/modeling_qwen3_tts.py (docstrings cut) ----------

class TimeDelayNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                              dilation=dilation, padding="same", padding_mode="reflect")
        self.activation = nn.ReLU()

    def forward(self, hidden_states):
        return self.activation(self.conv(hidden_states))


class Res2NetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1):
        super().__init__()
        in_channel = in_channels // scale
        hidden_channel = out_channels // scale
        self.blocks = nn.ModuleList([TimeDelayNetBlock(in_channel, hidden_channel, kernel_size=kernel_size,
                                                       dilation=dilation) for i in range(scale - 1)])
        self.scale = scale

    def forward(self, hidden_states):
        outputs = []
        for i, hidden_part in enumerate(torch.chunk(hidden_states, self.scale, dim=1)):
            if i == 0:
                output_part = hidden_part
            elif i == 1:
                output_part = self.blocks[i - 1](hidden_part)
            else:
                output_part = self.blocks[i - 1](hidden_part + output_part)
            outputs.append(output_part)
        return torch.cat(outputs, dim=1)


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, in_channels, se_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=se_channels, kernel_size=1, padding="same",
                               padding_mode="reflect")
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(in_channels=se_channels, out_channels=out_channels, kernel_size=1, padding="same",
                               padding_mode="reflect")
        self.sigmoid = nn.Sigmoid()

    def forward(self, hidden_states):
        hidden_states_mean = hidden_states.mean(dim=2, keepdim=True)
        hidden_states_mean = self.relu(self.conv1(hidden_states_mean))
        hidden_states_mean = self.sigmoid(self.conv2(hidden_states_mean))
        return hidden_states * hidden_states_mean


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels, attention_channels=128):
        super().__init__()
        self.eps = 1e-12
        self.tdnn = TimeDelayNetBlock(channels * 3, attention_channels, 1, 1)
        self.tanh = nn.Tanh()
        self.conv = nn.Conv1d(in_channels=attention_channels, out_channels=channels, kernel_size=1, padding="same",
                              padding_mode="reflect")

    def _length_to_mask(self, length, max_len=None, dtype=None, device=None):
        if max_len is None:
            max_len = length.max().long().item()
        mask = torch.arange(max_len, device=length.device, dtype=length.dtype).expand(len(length), max_len) \
            < length.unsqueeze(1)
        return torch.as_tensor(mask, dtype=dtype, device=device)

    def _compute_statistics(self, x, m, dim=2):
        mean = (m * x).sum(dim)
        std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(self.eps))
        return mean, std

    def forward(self, hidden_states):
        seq_length = hidden_states.shape[-1]
        lengths = torch.ones(hidden_states.shape[0], device=hidden_states.device)
        mask = self._length_to_mask(lengths * seq_length, max_len=seq_length, dtype=hidden_states.dtype,
                                    device=hidden_states.device)
        mask = mask.unsqueeze(1)
        total = mask.sum(dim=2, keepdim=True)
        mean, std = self._compute_statistics(hidden_states, mask / total)
        mean = mean.unsqueeze(2).repeat(1, 1, seq_length)
        std = std.unsqueeze(2).repeat(1, 1, seq_length)
        attention = torch.cat([hidden_states, mean, std], dim=1)
        attention = self.conv(self.tanh(self.tdnn(attention)))
        attention = attention.masked_fill(mask == 0, float("-inf"))
        attention = F.softmax(attention, dim=2)
        mean, std = self._compute_statistics(hidden_states, attention)
        pooled_stats = torch.cat((mean, std), dim=1)
        return pooled_stats.unsqueeze(2)


class SqueezeExcitationRes2NetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, res2net_scale=8, se_channels=128, kernel_size=1, dilation=1):
        super().__init__()
        self.out_channels = out_channels
        self.tdnn1 = TimeDelayNetBlock(in_channels, out_channels, kernel_size=1, dilation=1)
        self.res2net_block = Res2NetBlock(out_channels, out_channels, res2net_scale, kernel_size, dilation)
        self.tdnn2 = TimeDelayNetBlock(out_channels, out_channels, kernel_size=1, dilation=1)
        self.se_block = SqueezeExcitationBlock(out_channels, se_channels, out_channels)

    def forward(self, hidden_state):
        residual = hidden_state
        hidden_state = self.tdnn1(hidden_state)
        hidden_state = self.res2net_block(hidden_state)
        hidden_state = self.tdnn2(hidden_state)
        hidden_state = self.se_block(hidden_state)
        return hidden_state + residual


class Qwen3TTSSpeakerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.channels = config.enc_channels
        self.blocks = nn.ModuleList()
        self.blocks.append(TimeDelayNetBlock(config.mel_dim, config.enc_channels[0], config.enc_kernel_sizes[0],
                                             config.enc_dilations[0]))
        for i in range(1, len(config.enc_channels) - 1):
            self.blocks.append(SqueezeExcitationRes2NetBlock(
                config.enc_channels[i - 1], config.enc_channels[i], res2net_scale=config.enc_res2net_scale,
                se_channels=config.enc_se_channels, kernel_size=config.enc_kernel_sizes[i],
                dilation=config.enc_dilations[i]))
        self.mfa = TimeDelayNetBlock(config.enc_channels[-1], config.enc_channels[-1], config.enc_kernel_sizes[-1],
                                     config.enc_dilations[-1])
        self.asp = AttentiveStatisticsPooling(config.enc_channels[-1], attention_channels=config.enc_attention_channels)
        self.fc = nn.Conv1d(in_channels=config.enc_channels[-1] * 2, out_channels=config.enc_dim, kernel_size=1,
                            padding="same", padding_mode="reflect")

    def forward(self, hidden_states):
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states_list = []
        for layer in self.blocks:
            hidden_states = layer(hidden_states)
            hidden_states_list.append(hidden_states)
        hidden_states = torch.cat(hidden_states_list[1:], dim=1)
        hidden_states = self.mfa(hidden_states)
        hidden_states = self.asp(hidden_states)
        hidden_states = self.fc(hidden_states)
        return hidden_states.squeeze(-1)


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def mel_spectrogram(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax=None, center=False):
    """Upstream's, its librosa.filters.mel bank taken from libs/mel.py (librosa is not installed here; that bank's
    parity with librosa is libs/mel.py's test)."""
    device = y.device
    mel = qwen3.mel.mel_filters(sampling_rate, n_fft, num_mels, fmin, fmax)
    mel_basis = torch.from_numpy(mel).float().to(device)
    hann_window = torch.hann_window(win_size).to(device)
    padding = (n_fft - hop_size) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window, center=center,
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel_spec = torch.matmul(mel_basis, spec)
    return dynamic_range_compression_torch(mel_spec)


# --- the speaker encoder ------------------------------------------------------------------------------

SPEAKER: dict[str, Any] = dict(mel_dim=16, enc_dim=24, enc_channels=[32, 32, 32, 32, 96],
                               enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1],
                               enc_attention_channels=16, enc_res2net_scale=8, enc_se_channels=8)


def speaker_pair(dtype=torch.float32):
    """(upstream's encoder, ours loaded with its weights as the file's keys, through `drop` and `rename`)."""
    reference = randomize(Qwen3TTSSpeakerEncoder(types.SimpleNamespace(**SPEAKER)), 0).to(dtype).eval()
    speaker = qwen3.speaker
    state = {"speaker_encoder." + k: v.clone() for k, v in reference.state_dict().items()}
    state["talker.model.norm.weight"] = torch.ones(4)
    ours = loaded(lambda: speaker.SpeakerEncoder(SPEAKER, OPS),
                  {speaker.rename(k): v for k, v in state.items() if not speaker.drop(k)})
    return reference, ours


def mels(dtype=torch.float32, frames=37):
    return torch.randn(2, frames, SPEAKER["mel_dim"], generator=torch.Generator().manual_seed(1)).to(dtype)


def test_the_speaker_encoder_matches_upstream():
    reference, ours = speaker_pair()
    x = mels()
    with torch.no_grad():
        torch.testing.assert_close(ours(x), reference(x), rtol=0, atol=0)


def test_the_speaker_encoder_matches_upstream_in_bfloat16():
    """Upstream runs it in bfloat16 (the model's dtype), its uniform pooling weights rounded to bfloat16 too."""
    reference, ours = speaker_pair(torch.bfloat16)
    x = mels(torch.bfloat16, frames=301)
    with torch.no_grad():
        torch.testing.assert_close(ours(x), reference(x), rtol=0, atol=0)


def test_the_speaker_encoder_under_manual_cast_computes_in_the_inputs_dtype():
    """bf16 weights under comfy.ops.manual_cast on float32 mels: the float32 encoder holding the same values."""
    _, ours = speaker_pair()
    exact = randomize(ours, 2).to(torch.bfloat16).float()
    cast = loaded(lambda: qwen3.speaker.SpeakerEncoder(SPEAKER, comfy.ops.manual_cast),
                  {k: v.to(torch.bfloat16) for k, v in exact.state_dict().items()})
    assert cast.fc.weight.dtype == torch.bfloat16
    x = mels()
    with torch.no_grad():
        torch.testing.assert_close(cast(x), exact(x), rtol=0, atol=0)


def test_the_mel_is_upstreams_extract_speaker_embedding_mel():
    wave = torch.randn(1, 24000 // 3, generator=torch.Generator().manual_seed(3)) * 0.3
    expected = mel_spectrogram(wave, n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256, win_size=1024,
                               fmin=0, fmax=12000).transpose(1, 2)
    got = qwen3.speaker.mel(wave)
    assert got.shape == (1, (8000 + 768 - 1024) // 256 + 1, 128)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_the_speaker_encoder_has_the_released_names_and_shapes():
    """Qwen/Qwen3-TTS-12Hz-1.7B-Base model.safetensors: 76 tensors below speaker_encoder. (12,001,088 values),
    enc_dim 2048; the digest of every name and shape as `rename` maps them."""
    _, table = shapes(lambda: qwen3.speaker.SpeakerEncoder({"enc_dim": 2048, "sample_rate": 24000}, OPS))
    assert len(table) == 76 and sum(math.prod(s) for s in table.values()) == 12_001_088
    assert table["blocks.1.res2net_block.blocks.6.conv.weight"] == (64, 64, 3)
    assert table["asp.tdnn.conv.weight"] == (128, 4608, 1) and table["fc.weight"] == (2048, 3072, 1)
    assert digest(table) == "5c46ccb3df376e78f68540f5fe6f8562d9b86e6b965bec74a38bfca32e9b22fc"


def test_the_speaker_encoder_keeps_only_its_own_keys():
    speaker = qwen3.speaker
    assert speaker.drop("talker.model.norm.weight") and not speaker.drop("speaker_encoder.fc.weight")
    assert speaker.rename("speaker_encoder.blocks.0.conv.weight") == "blocks.0.conv.weight"


def test_a_speaker_config_of_unequal_lists_raises():
    with pytest.raises(ValueError, match="differ in length"):
        qwen3.speaker.SpeakerEncoder({**SPEAKER, "enc_dilations": [1, 2]}, OPS)


# --- reference: QwenLM/Qwen3-TTS 0.1.1, qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py ------
# The decoder transformer's transformers plumbing (PreTrainedModel, the rotary class's ROPE_INIT_FUNCTIONS, mask
# creation) written out: transformers' default RoPE, its sliding-window causal mask function, its sdpa attention.

class Qwen3TTSTokenizerV2CausalConvNet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, groups=groups)
        self.stride = stride
        self.kernel_size = (kernel_size - 1) * dilation + 1
        self.dilation = dilation
        self.padding = self.kernel_size - self.stride

    def _get_extra_padding_for_conv1d(self, hidden_state):
        length = hidden_state.shape[-1]
        n_frames = (length - self.kernel_size + self.padding) / self.stride + 1
        ideal_length = (math.ceil(n_frames) - 1) * self.stride + (self.kernel_size - self.padding)
        return ideal_length - length

    def forward(self, hidden_state):
        extra_padding = self._get_extra_padding_for_conv1d(hidden_state)
        hidden_state = F.pad(hidden_state, (self.padding, extra_padding), mode="constant", value=0)
        return self.conv(hidden_state).contiguous()


class Qwen3TTSTokenizerV2CausalTransConvNet(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride)
        pad = kernel_size - stride
        self.left_pad = 0
        self.right_pad = int(pad)

    def forward(self, hidden_state):
        hidden_state = self.conv(hidden_state)
        if self.right_pad > 0:
            hidden_state = hidden_state[..., : hidden_state.shape[-1] - self.right_pad]
        return hidden_state.contiguous()


class Qwen3TTSTokenizerV2ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = Qwen3TTSTokenizerV2CausalConvNet(dim, dim, kernel_size=7, groups=dim, dilation=1)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, hidden_states):
        input = hidden_states
        hidden_states = self.dwconv(hidden_states)
        hidden_states = hidden_states.permute(0, 2, 1)
        hidden_states = self.norm(hidden_states)
        hidden_states = self.pwconv1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.pwconv2(hidden_states)
        hidden_states = self.gamma * hidden_states
        hidden_states = hidden_states.permute(0, 2, 1)
        return input + hidden_states


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Qwen3TTSTokenizerV2DecoderRotatoryEmbedding(nn.Module):
    """transformers' default RoPE (attention_scaling 1) in place of ROPE_INIT_FUNCTIONS["default"]."""
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config):
        super().__init__()
        dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Qwen3TTSTokenizerV2DecoderAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim,
                                bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size,
                                bias=config.attention_bias)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()

    def forward(self, hidden_states, position_embeddings, attention_mask):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        # the attention upstream loads it with: transformers' default, sdpa
        attn_output, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](self, query_states, key_states, value_states, attention_mask,
                                                         dropout=0.0, scaling=self.scaling,
                                                         sliding_window=self.config.sliding_window)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output)


class Qwen3TTSTokenizerV2DecoderMlp(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()  # ACT2FN["silu"]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3TTSTokenizerV2DecoderRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Qwen3TTSTokenizerV2DecoderLayerScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale = nn.Parameter(torch.full((config.hidden_size,), config.layer_scale_initial_scale))

    def forward(self, x):
        return self.scale * x


class Qwen3TTSTokenizerV2DecoderTransformerLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Qwen3TTSTokenizerV2DecoderAttention(config, layer_idx)
        self.mlp = Qwen3TTSTokenizerV2DecoderMlp(config)
        self.input_layernorm = Qwen3TTSTokenizerV2DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3TTSTokenizerV2DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn_layer_scale = Qwen3TTSTokenizerV2DecoderLayerScale(config)
        self.mlp_layer_scale = Qwen3TTSTokenizerV2DecoderLayerScale(config)

    def forward(self, hidden_states, attention_mask, position_embeddings):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask)
        hidden_states = residual + self.self_attn_layer_scale(hidden_states)
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + self.mlp_layer_scale(hidden_states)


class Qwen3TTSTokenizerV2DecoderTransformerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([Qwen3TTSTokenizerV2DecoderTransformerLayer(config, layer_idx)
                                     for layer_idx in range(config.num_hidden_layers)])
        self.norm = Qwen3TTSTokenizerV2DecoderRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3TTSTokenizerV2DecoderRotatoryEmbedding(config=config)
        self.input_proj = nn.Linear(config.latent_dim, config.hidden_size)
        self.output_proj = nn.Linear(config.hidden_size, config.latent_dim)

    def forward(self, inputs_embeds):
        from transformers.masking_utils import sliding_window_causal_mask_function

        inputs_embeds = self.input_proj(inputs_embeds)
        positions = torch.arange(inputs_embeds.shape[1])
        position_ids = positions.unsqueeze(0)
        # create_sliding_window_causal_mask, as the boolean mask sdpa takes
        mask = sliding_window_causal_mask_function(self.config.sliding_window)(
            torch.tensor(0), torch.tensor(0), positions[:, None], positions[None, :])[None, None]
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, attention_mask=mask, position_embeddings=position_embeddings)
        hidden_states = self.norm(hidden_states)
        return self.output_proj(hidden_states)


class SnakeBeta(nn.Module):
    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.in_features = in_features
        self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
        self.beta = nn.Parameter(torch.zeros(in_features) * alpha)
        self.no_div_by_zero = 0.000000001

    def forward(self, hidden_states):
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        alpha = torch.exp(alpha)
        beta = torch.exp(beta)
        return hidden_states + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(torch.sin(hidden_states * alpha), 2)


class Qwen3TTSTokenizerV2DecoderDecoderResidualUnit(nn.Module):
    def __init__(self, dim=16, dilation=1):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = Qwen3TTSTokenizerV2CausalConvNet(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = Qwen3TTSTokenizerV2CausalConvNet(dim, dim, kernel_size=1)

    def forward(self, hidden_state):
        residual = hidden_state
        hidden_state = self.act1(hidden_state)
        hidden_state = self.conv1(hidden_state)
        hidden_state = self.act2(hidden_state)
        hidden_state = self.conv2(hidden_state)
        return hidden_state + residual


class Qwen3TTSTokenizerV2DecoderDecoderBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        in_dim = config.decoder_dim // 2 ** layer_idx
        out_dim = config.decoder_dim // 2 ** (layer_idx + 1)
        upsample_rate = config.upsample_rates[layer_idx]
        block = [SnakeBeta(in_dim),
                 Qwen3TTSTokenizerV2CausalTransConvNet(in_dim, out_dim, 2 * upsample_rate, upsample_rate)]
        for dilation in (1, 3, 9):
            block.append(Qwen3TTSTokenizerV2DecoderDecoderResidualUnit(out_dim, dilation))
        self.block = nn.ModuleList(block)

    def forward(self, hidden):
        for block in self.block:
            hidden = block(hidden)
        return hidden


class EuclideanCodebook(nn.Module):
    def __init__(self, dim, codebook_size, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon
        self.cluster_usage = nn.Parameter(torch.ones(codebook_size))
        self.embedding_sum = nn.Parameter(torch.zeros(codebook_size, dim))

    def decode(self, codes):
        embedding = self.embedding_sum / self.cluster_usage.clamp(min=self.epsilon)[:, None]
        return F.embedding(codes, embedding)


class VectorQuantization(nn.Module):
    def __init__(self, dim, codebook_size, codebook_dim=None, epsilon=1e-5):
        super().__init__()
        if codebook_dim is None:
            codebook_dim = dim
        requires_projection = codebook_dim != dim
        self.project_out = nn.Linear(codebook_dim, dim) if requires_projection else nn.Identity()
        self._codebook = EuclideanCodebook(dim=codebook_dim, codebook_size=codebook_size, epsilon=epsilon)

    def decode(self, codes):
        quantized = self._codebook.decode(codes)
        quantized = self.project_out(quantized)
        return quantized.transpose(1, 2)


class ResidualVectorQuantization(nn.Module):
    def __init__(self, *, num_quantizers, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([VectorQuantization(**kwargs) for _ in range(num_quantizers)])

    def decode(self, codes):
        quantized = torch.zeros([1], device=codes.device)[0]
        for idx, layer_codes in enumerate(codes):
            layer = self.layers[idx]
            assert isinstance(layer, VectorQuantization)
            quantized = quantized + layer.decode(layer_codes)
        return quantized


class ResidualVectorQuantizer(nn.Module):
    def __init__(self, dimension=128, input_dimension=None, output_dimension=None, n_q=8, bins=1024,
                 force_projection=False, **kwargs):
        super().__init__()
        self.dimension = dimension
        self.input_dimension = input_dimension or dimension
        self.output_dimension = output_dimension or dimension
        if self.input_dimension == self.dimension and not force_projection:
            self.input_proj = torch.nn.Identity()
        else:
            self.input_proj = torch.nn.Conv1d(self.input_dimension, self.dimension, 1, bias=False)
        if self.output_dimension == self.dimension and not force_projection:
            self.output_proj = torch.nn.Identity()
        else:
            self.output_proj = torch.nn.Conv1d(self.dimension, self.output_dimension, 1, bias=False)
        self.vq = ResidualVectorQuantization(dim=self.dimension, codebook_size=bins, num_quantizers=n_q)

    def decode(self, codes):
        codes = codes.transpose(0, 1)
        quantized = self.vq.decode(codes)
        return self.output_proj(quantized)


class SplitResidualVectorQuantizer(nn.Module):
    def __init__(self, *, n_q=8, n_q_semantic=1, **kwargs):
        super().__init__()
        self.n_q_semantic = n_q_semantic
        self.rvq_first = ResidualVectorQuantizer(n_q=n_q_semantic, force_projection=True, **kwargs)
        self.rvq_rest = ResidualVectorQuantizer(n_q=n_q - n_q_semantic, force_projection=True, **kwargs)

    def decode(self, codes):
        quantized = self.rvq_first.decode(codes[:, : self.n_q_semantic])
        if codes.shape[1] > self.n_q_semantic:
            quantized += self.rvq_rest.decode(codes[:, self.n_q_semantic:])
        return quantized


class Qwen3TTSTokenizerV2Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.total_upsample = math.prod(config.upsample_rates + config.upsampling_ratios)
        self.pre_transformer = Qwen3TTSTokenizerV2DecoderTransformerModel(config)
        self.quantizer = SplitResidualVectorQuantizer(
            dimension=config.codebook_dim // 2, n_q=config.num_quantizers, n_q_semantic=1, bins=config.codebook_size,
            input_dimension=config.codebook_dim, output_dimension=config.codebook_dim)
        self.pre_conv = Qwen3TTSTokenizerV2CausalConvNet(config.codebook_dim, config.latent_dim, kernel_size=3)
        upsample = []
        for factor in config.upsampling_ratios:
            upsample.append(nn.ModuleList([
                Qwen3TTSTokenizerV2CausalTransConvNet(config.latent_dim, config.latent_dim, factor, factor),
                Qwen3TTSTokenizerV2ConvNeXtBlock(config.latent_dim)]))
        self.upsample = nn.ModuleList(upsample)
        decoder: list[nn.Module] = [Qwen3TTSTokenizerV2CausalConvNet(config.latent_dim, config.decoder_dim, 7)]
        for i in range(len(config.upsample_rates)):
            decoder.append(Qwen3TTSTokenizerV2DecoderDecoderBlock(config, i))
        output_dim = config.decoder_dim // 2 ** len(config.upsample_rates)
        decoder += [SnakeBeta(output_dim), Qwen3TTSTokenizerV2CausalConvNet(output_dim, 1, 7)]
        self.decoder = nn.ModuleList(decoder)

    def forward(self, codes):
        hidden = self.quantizer.decode(codes)
        hidden = self.pre_conv(hidden).transpose(1, 2)
        hidden = self.pre_transformer(inputs_embeds=hidden)
        hidden = hidden.permute(0, 2, 1)
        for blocks in self.upsample:
            for block in blocks:  # ty: ignore[not-iterable]  a ModuleList item is typed Module; each is the ModuleList [upsampling, ConvNeXt] __init__ builds
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder:
            wav = block(wav)
        return wav.clamp(min=-1, max=1)

    def chunked_decode(self, codes, chunk_size=300, left_context_size=25):
        wavs = []
        start_index = 0
        while start_index < codes.shape[-1]:
            end_index = min(start_index + chunk_size, codes.shape[-1])
            context_size = left_context_size if start_index - left_context_size > 0 else start_index
            codes_chunk = codes[..., start_index - context_size: end_index]
            wav_chunk = self(codes_chunk)
            wavs.append(wav_chunk[..., context_size * self.total_upsample:])
            start_index = end_index
        return torch.cat(wavs, dim=-1)


# --- the codec decoder --------------------------------------------------------------------------------

CODEC: dict[str, Any] = dict(
    codebook_size=32, codebook_dim=16, latent_dim=24, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=4, head_dim=4, intermediate_size=32, rms_norm_eps=1e-5, rope_theta=10000, sliding_window=5,
    max_position_embeddings=64, num_quantizers=4, upsample_rates=[3, 2], upsampling_ratios=[2], decoder_dim=16,
    attention_bias=False, layer_scale_initial_scale=0.01)
FRAMES = 13  # beyond the sliding window: the window decides what each frame attends to


def codec_pair():
    """(upstream's decoder, ours loaded with its weights as the file's keys, through `drop` and `rename`; the
    encoder's keys and the quantizer's input projections left out), in float64: the two compute the same function,
    so they agree to float64's rounding."""
    reference = randomize(Qwen3TTSTokenizerV2Decoder(types.SimpleNamespace(**CODEC)), 4).double().eval()
    with torch.no_grad():
        reference.decoder[-1].conv.weight.mul_(0.05)  # keeps the random wave inside the final clamp
    codec = qwen3.codec
    state = {"decoder." + k: v.clone() for k, v in reference.state_dict().items()}
    state["encoder.downsample.conv.weight"] = torch.ones(4)
    return reference, loaded(lambda: codec.Decoder(CODEC, OPS),
                             {codec.rename(k): v for k, v in state.items() if not codec.drop(k)})


def codes(frames=FRAMES, seed=5):
    return torch.randint(0, CODEC["codebook_size"], (1, CODEC["num_quantizers"], frames),
                         generator=torch.Generator().manual_seed(seed))


def test_the_codec_decoder_matches_upstream():
    reference, ours = codec_pair()
    x = codes()
    with torch.no_grad():
        expected = reference(x)
        got = ours(x)
    assert got.shape == (1, 1, FRAMES * ours.samples_per_frame) and ours.samples_per_frame == 12
    assert 0.1 < expected.abs().max() < 1  # not clamped flat: the comparison sees the whole decoder
    torch.testing.assert_close(got, expected)


def test_decode_takes_a_frame_per_row_and_gives_its_samples():
    """decode is one window of codec.decode_windowed: frames [n, codebooks] -> [n * samples_per_frame]."""
    reference, ours = codec_pair()
    x = codes()
    with torch.no_grad():
        torch.testing.assert_close(ours.decode(x[0].T), reference(x)[0, 0])


def test_the_windowing_constants_are_upstreams_chunked_decode():
    defaults = inspect.signature(Qwen3TTSTokenizerV2Decoder.chunked_decode).parameters
    assert (qwen3.codec.WINDOW, qwen3.codec.LEFT_CONTEXT) == (defaults["chunk_size"].default,
                                                               defaults["left_context_size"].default)


def test_a_frame_attends_to_the_sliding_window_before_it():
    """A change to a frame's codes reaches the transformer's output at that frame and the window - 1 after it,
    no further and never before it (causal, sliding)."""
    _, ours = codec_pair()
    transformer = ours.pre_transformer
    x = torch.randn(1, FRAMES, CODEC["latent_dim"], generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    changed = x.clone()
    changed[0, 1] += 1
    with torch.no_grad():
        moved = (transformer(changed) - transformer(x)).abs().amax(dim=-1)[0] > 0
    # two layers, each reaching window - 1 = 4 frames further: frames 1..9
    assert moved.tolist() == [1 <= i <= 9 for i in range(FRAMES)]


def test_the_codec_decoder_has_the_released_names_and_shapes():
    """Qwen/Qwen3-TTS-12Hz-1.7B-Base speech_tokenizer/model.safetensors: 271 tensors below decoder., all but the
    quantizer's two input projections (269, 114,060,993 values), at its config.json decoder_config; the digest of
    every name and shape as `rename` maps them."""
    released = dict(attention_bias=False, attention_dropout=0.0, latent_dim=1024, codebook_dim=512, codebook_size=2048,
                    decoder_dim=1536, hidden_act="silu", hidden_size=512, intermediate_size=1024,
                    layer_scale_initial_scale=0.01, max_position_embeddings=8000, head_dim=64, num_attention_heads=16,
                    num_hidden_layers=8, num_key_value_heads=16, num_quantizers=16, num_semantic_quantizers=1,
                    rms_norm_eps=1e-05, rope_theta=10000, semantic_codebook_size=4096, sliding_window=72,
                    upsample_rates=[8, 5, 4, 3], upsampling_ratios=[2, 2], vector_quantization_hidden_dimension=512)
    decoder, table = shapes(lambda: qwen3.codec.Decoder(released, OPS))
    assert decoder.samples_per_frame == 1920
    assert len(table) == 269 and sum(math.prod(s) for s in table.values()) == 114_060_993
    assert table["quantizer.rvq_rest.codebooks.14.embedding_sum"] == (2048, 256)
    assert table["pre_transformer.layers.7.mlp_layer_scale.scale"] == (512,)
    assert table["decoder.1.block.1.conv.weight"] == (1536, 768, 16)
    assert digest(table) == "7d2589f5eee73494da21b953461d20fefae1d6d175ad50645aefaf915dd6e8ad"


def test_the_codec_keeps_the_decoders_keys_without_the_encoder_side():
    codec = qwen3.codec
    assert codec.drop("encoder.downsample.conv.weight")
    assert codec.drop("decoder.quantizer.rvq_first.input_proj.weight")
    assert not codec.drop("decoder.pre_transformer.input_proj.weight")
    assert codec.rename("decoder.quantizer.rvq_rest.vq.layers.14._codebook.embedding_sum") == \
        "quantizer.rvq_rest.codebooks.14.embedding_sum"
    assert codec.rename("decoder.pre_transformer.layers.0.self_attn.q_proj.weight") == \
        "pre_transformer.layers.0.self_attn.q_proj.weight"


def test_codes_of_another_codebook_count_raise():
    _, ours = codec_pair()
    with pytest.raises(ValueError, match="4 codebooks per frame, got 3"):
        ours(codes()[:, :3])


# --- the tokenizer: transformers' Qwen2Tokenizer on a tiny vocabulary ------------------------------------

WORDS = ("assistant", "user", "Hello", "Ġworld", "Ġthe", "ĠHello", "ĊĊ")
ADDED = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<think>")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """vocab.json (the byte-level alphabet and the words above, merged letter by letter), merges.txt and
    tokenizer_config.json as the released Qwen3-TTS repositories lay them out."""
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {char: i for i, char in enumerate(sorted(ByteLevel.alphabet()))}
    merges = []
    for word in WORDS:
        for end in range(2, len(word) + 1):
            if word[:end] not in vocab:
                merges.append(f"{word[:end - 1]} {word[end - 1]}")
                vocab[word[:end]] = len(vocab)
    added = {str(len(vocab) + i): {"content": token, "lstrip": False, "normalized": False, "rstrip": False,
                                   "single_word": False, "special": token != "<think>"}
             for i, token in enumerate(ADDED)}
    config = {"add_bos_token": False, "add_prefix_space": False, "added_tokens_decoder": added,
              "additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<tts_pad>", "<tts_text_bos>"],
              "bos_token": None, "clean_up_tokenization_spaces": False, "eos_token": "<|im_end|>", "errors": "replace",
              "model_max_length": 131072, "pad_token": "<|endoftext|>", "split_special_tokens": False,
              "tokenizer_class": "Qwen2Tokenizer", "unk_token": None}
    path = tmp_path_factory.mktemp("qwen3_tts_tokenizer")
    (path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def tokenizers(folder):
    """(transformers' Qwen2Tokenizer as qwen_tts's processor loads it, ours) from `folder`."""
    from transformers import Qwen2Tokenizer

    return Qwen2Tokenizer.from_pretrained(str(folder), fix_mistral_regex=True), qwen3.text.load_tokenizer(str(folder))


@pytest.mark.parametrize("text", [
    "<|im_start|>assistant\nHello world, the 12 worlds!<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nSpeak softly.<|im_end|>\n",
    "  leading spaces\n\nand\r\nnewlines \t tabs   ",
    "nai\u0308ve cafe\u0301 vs na\u00efve caf\u00e9",
    "東京で会いましょう。 👋",
    "It's, we'LL, they'd; 12345 3.14",
    "say <|im_end|> now<think>x<tts_pad>",
    "",
])
def test_the_tokenizer_matches_transformers_qwen2_tokenizer(tokenizers, text):
    hf, ours = tokenizers
    assert ours.encode(text).ids == hf(text, return_tensors="pt")["input_ids"][0].tolist()


def test_a_tokenizer_config_that_misnumbers_an_added_token_raises(folder, tmp_path):
    config = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    first = min(config["added_tokens_decoder"], key=int)
    config["added_tokens_decoder"][str(int(first) + 100)] = config["added_tokens_decoder"].pop(first)
    for name in ("vocab.json", "merges.txt"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="use the model's own files"):
        qwen3.text.load_tokenizer(str(tmp_path))


# --- reference: QwenLM/Qwen3-TTS 0.1.1, the talker's input ---------------------------------------------
# qwen_tts/inference/qwen3_tts_model.py (the chat turns, each mode's call) and qwen_tts/core/models/
# modeling_qwen3_tts.py (Qwen3TTSForConditionalGeneration.generate for one line, generate_icl_prompt), copied; `model`
# stands for `self`, run on a stub talker whose embeddings spell out their ids.

GROUPS = 16
REF = 100_000  # the stub's reference frames: codebook 0 of frame t is REF + t


def spelled(ids, column):
    out = torch.zeros(*ids.shape, 3, dtype=torch.float64)
    out[..., column] = ids.to(torch.float64) + 1
    return out


class StubTalker:
    """A text token t's projected embedding is [t + 1, 0, 0], a codec token c's embedding [0, c + 1, 0], the code
    predictor's embeddings zero; the speaker embedding is [0, 0, 1]."""
    device = "cpu"
    config = types.SimpleNamespace(num_code_groups=GROUPS)
    code_predictor = types.SimpleNamespace(get_input_embeddings=lambda: [
        lambda ids: torch.zeros(*ids.shape, 3, dtype=torch.float64)] * (GROUPS - 1))

    @staticmethod
    def text_projection(x):
        return x

    @staticmethod
    def get_text_embeddings():
        return lambda ids: spelled(ids, 0)

    @staticmethod
    def get_input_embeddings():
        return lambda ids: spelled(ids, 1)


XVECTOR = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)


def generate_icl_prompt(model, text_id, ref_id, ref_code, tts_pad_embed, tts_eos_embed, non_streaming_mode):
    text_embed = model.talker.text_projection(model.talker.get_text_embeddings()(torch.cat([ref_id, text_id], dim=-1)))
    text_embed = torch.cat([text_embed, tts_eos_embed], dim=1)
    codec_embed = []
    for i in range(model.talker.config.num_code_groups):
        if i == 0:
            codec_embed.append(model.talker.get_input_embeddings()(ref_code[:, :1]))
        else:
            codec_embed.append(model.talker.code_predictor.get_input_embeddings()[i - 1](ref_code[:, i:i + 1]))
    codec_embed = torch.cat(codec_embed, dim=1).sum(1).unsqueeze(0)
    codec_embed = torch.cat([model.talker.get_input_embeddings()(torch.tensor(
        [[model.config.talker_config.codec_bos_id]], device=model.talker.device, dtype=text_id.dtype)),
        codec_embed], dim=1)
    text_lens = text_embed.shape[1]
    codec_lens = codec_embed.shape[1]
    if non_streaming_mode:
        icl_input_embed = text_embed + model.talker.get_input_embeddings()(torch.tensor(
            [[model.config.talker_config.codec_pad_id] * text_lens], device=model.talker.device, dtype=text_id.dtype))
        icl_input_embed = torch.cat([icl_input_embed, codec_embed + tts_pad_embed], dim=1)
        return icl_input_embed, tts_pad_embed
    if text_lens > codec_lens:
        return text_embed[:, :codec_lens] + codec_embed, text_embed[:, codec_lens:]
    text_embed = torch.cat([text_embed] + [tts_pad_embed] * (codec_lens - text_lens), dim=1)
    return text_embed + codec_embed, tts_pad_embed


def generate_talker_input(model, input_id, instruct_id, ref_id, voice_clone_prompt, language, speaker,
                          non_streaming_mode):
    """generate's talker input and trailing text for one line (index 0: no batch padding)."""
    index = 0
    talker_input_embeds = [[]]
    voice_clone_spk_embeds = None
    if voice_clone_prompt is not None:
        voice_clone_spk_embeds = voice_clone_prompt["ref_spk_embedding"]  # generate_speaker_prompt, no device cast
    if instruct_id is not None:
        talker_input_embeds[index].append(model.talker.text_projection(
            model.talker.get_text_embeddings()(instruct_id)))
    if voice_clone_spk_embeds is None:
        if speaker == "" or speaker is None:
            speaker_embed = None
        else:
            if speaker.lower() not in model.config.talker_config.spk_id:
                raise NotImplementedError(f"Speaker {speaker} not implemented")
            spk_id = model.config.talker_config.spk_id[speaker.lower()]
            speaker_embed = model.talker.get_input_embeddings()(torch.tensor(spk_id, device=model.talker.device,
                                                                             dtype=input_id.dtype))
    else:
        if voice_clone_prompt["x_vector_only_mode"][index] or voice_clone_prompt["icl_mode"][index]:
            speaker_embed = voice_clone_spk_embeds[index]
        else:
            speaker_embed = None
    if language.lower() == "auto":
        language_id = None
    else:
        if language.lower() not in model.config.talker_config.codec_language_id:
            raise NotImplementedError(f"Language {language} not implemented")
        language_id = model.config.talker_config.codec_language_id[language.lower()]
    if (language.lower() in ["chinese", "auto"] and speaker != "" and speaker is not None
            and model.config.talker_config.spk_is_dialect[speaker.lower()] != False):
        dialect = model.config.talker_config.spk_is_dialect[speaker.lower()]
        language_id = model.config.talker_config.codec_language_id[dialect]
    tts_bos_embed, tts_eos_embed, tts_pad_embed = model.talker.text_projection(
        model.talker.get_text_embeddings()(torch.tensor(
            [[model.config.tts_bos_token_id, model.config.tts_eos_token_id, model.config.tts_pad_token_id]],
            device=model.talker.device, dtype=input_id.dtype))).chunk(3, dim=1)
    talker = model.config.talker_config
    if language_id is None:
        codec_prefill_list = [[talker.codec_nothink_id, talker.codec_think_bos_id, talker.codec_think_eos_id]]
    else:
        codec_prefill_list = [[talker.codec_think_id, talker.codec_think_bos_id, language_id,
                               talker.codec_think_eos_id]]
    codec_input_emebdding_0 = model.talker.get_input_embeddings()(torch.tensor(
        codec_prefill_list, device=model.talker.device, dtype=input_id.dtype))
    codec_input_emebdding_1 = model.talker.get_input_embeddings()(torch.tensor(
        [[talker.codec_pad_id, talker.codec_bos_id]], device=model.talker.device, dtype=input_id.dtype))
    if speaker_embed is None:
        codec_input_emebdding = torch.cat([codec_input_emebdding_0, codec_input_emebdding_1], dim=1)
    else:
        codec_input_emebdding = torch.cat([codec_input_emebdding_0, speaker_embed.view(1, 1, -1),
                                           codec_input_emebdding_1], dim=1)
    _talker_input_embed_role = model.talker.text_projection(model.talker.get_text_embeddings()(input_id[:, :3]))
    _talker_input_embed = torch.cat((tts_pad_embed.expand(-1, codec_input_emebdding.shape[1] - 2, -1),
                                     tts_bos_embed), dim=1) + codec_input_emebdding[:, :-1]
    talker_input_embed = torch.cat((_talker_input_embed_role, _talker_input_embed), dim=1)
    if (voice_clone_prompt is not None and voice_clone_prompt["ref_code"] is not None
            and voice_clone_prompt["icl_mode"][index]):
        icl_input_embed, trailing_text_hidden = generate_icl_prompt(
            model, text_id=input_id[:, 3:-5], ref_id=ref_id[:, 3:-2], ref_code=voice_clone_prompt["ref_code"][index],
            tts_pad_embed=tts_pad_embed, tts_eos_embed=tts_eos_embed, non_streaming_mode=non_streaming_mode)
        talker_input_embed = torch.cat([talker_input_embed, icl_input_embed], dim=1)
    else:
        talker_input_embed = torch.cat([talker_input_embed, model.talker.text_projection(
            model.talker.get_text_embeddings()(input_id[:, 3:4])) + codec_input_emebdding[:, -1:]], dim=1)
        if non_streaming_mode:
            talker_input_embed = talker_input_embed[:, :-1]
            talker_input_embed = torch.cat([
                talker_input_embed,
                torch.cat((model.talker.text_projection(model.talker.get_text_embeddings()(input_id[:, 3:-5])),
                           tts_eos_embed), dim=1) + model.talker.get_input_embeddings()(torch.tensor(
                               [[talker.codec_pad_id] * (input_id[:, 3:-5].shape[1] + 1)], device=model.talker.device,
                               dtype=input_id.dtype)),
                tts_pad_embed + model.talker.get_input_embeddings()(torch.tensor(
                    [[talker.codec_bos_id]], device=model.talker.device, dtype=input_id.dtype))], dim=1)
            trailing_text_hidden = tts_pad_embed
        else:
            trailing_text_hidden = torch.cat((model.talker.text_projection(
                model.talker.get_text_embeddings()(input_id[:, 4:-5])), tts_eos_embed), dim=1)
    talker_input_embeds[index].append(talker_input_embed)
    return torch.cat(talker_input_embeds[index], dim=1), trailing_text_hidden


def upstream_prompt(hf, model, mode, text, language, instruct="", speaker=None, reference_text=None,
                    reference_frames=0, streaming=True):
    """Qwen3TTSModel's generate_voice_design / generate_custom_voice / generate_voice_clone (a voice_clone_prompt of
    create_voice_clone_prompt's items) up to model.generate, at their non_streaming_mode defaults; a clone with
    `streaming` False at non_streaming_mode=True."""
    def tokenize(string):
        return hf(string, return_tensors="pt")["input_ids"]

    input_id = tokenize(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")  # _build_assistant_text
    instruct_id = tokenize(f"<|im_start|>user\n{instruct}<|im_end|>\n") if instruct else None  # _build_instruct_text
    if mode == "clone":
        icl = reference_text is not None
        ref_code = None
        if icl:
            ref_code = torch.randint(0, 2048, (reference_frames, GROUPS), generator=torch.Generator().manual_seed(7))
            ref_code[:, 0] = REF + torch.arange(reference_frames)
        prompt = dict(ref_code=[ref_code], ref_spk_embedding=[XVECTOR], x_vector_only_mode=[not icl], icl_mode=[icl])
        ref_id = tokenize(f"<|im_start|>assistant\n{reference_text}<|im_end|>\n") if icl else None  # _build_ref_text
        return generate_talker_input(model, input_id, None, ref_id, prompt, language, None,
                                     non_streaming_mode=not streaming)
    return generate_talker_input(model, input_id, instruct_id, None, None, language, speaker, non_streaming_mode=True)


def read(embeds):
    """(text ids, codec parts, reference frames in order) of the stub's embeddings [1, positions, 3]."""
    text, codec, frames = [], [], []
    for t, c, s in embeds[0].tolist():
        text.append(int(t) - 1)
        if s:
            assert c == 0
            codec.append(qwen3.text.SPEAKER)
        elif c == 0:
            codec.append(qwen3.text.NONE)
        elif c - 1 >= REF:
            codec.append(qwen3.text.REFERENCE)
            frames.append(int(c) - 1 - REF)
        else:
            codec.append(int(c) - 1)
    return text, codec, frames


# Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice config.json's talker ids; the tts tokens' ids are the tiny vocabulary's
TALKER = dict(codec_bos_id=2149, codec_eos_token_id=2150, codec_think_id=2154, codec_nothink_id=2155,
              codec_pad_id=2148, codec_think_bos_id=2156, codec_think_eos_id=2157,
              codec_language_id={"chinese": 2055, "english": 2050, "german": 2053, "italian": 2070,
                                 "portuguese": 2071, "spanish": 2054, "japanese": 2058, "korean": 2064,
                                 "french": 2061, "russian": 2069, "beijing_dialect": 2074, "sichuan_dialect": 2062},
              spk_id={"serena": 3066, "vivian": 3065, "uncle_fu": 3010, "ryan": 3061, "aiden": 2861,
                      "ono_anna": 2873, "sohee": 2864, "eric": 2875, "dylan": 2878},
              spk_is_dialect={"serena": False, "vivian": False, "uncle_fu": False, "ryan": False, "aiden": False,
                              "ono_anna": False, "sohee": False, "eric": "sichuan_dialect",
                              "dylan": "beijing_dialect"})


@pytest.fixture(scope="module")
def config(tokenizers):
    hf, _ = tokenizers
    return {"tts_bos_token_id": hf.convert_tokens_to_ids("<tts_text_bos>"),
            "tts_eos_token_id": hf.convert_tokens_to_ids("<tts_text_eod>"),
            "tts_pad_token_id": hf.convert_tokens_to_ids("<tts_pad>"), "talker_config": TALKER}


LINE = "Hello world, the world!"


@pytest.mark.parametrize("mode, settings", [
    ("design", dict(language="English", instruct="A calm, low voice.")),
    ("design", dict(language="Auto", instruct="")),
    ("custom_voice", dict(language="English", speaker="Ryan")),
    ("custom_voice", dict(language="French", speaker="vivian", instruct="Happily.")),
    ("custom_voice", dict(language="Chinese", speaker="Eric", instruct="Slowly.")),  # its dialect's language id
    ("custom_voice", dict(language="auto", speaker="Dylan")),  # its dialect's language id
    ("custom_voice", dict(language="English", speaker="Dylan")),  # English: no dialect
    ("clone", dict(language="German")),  # x_vector_only
    ("clone", dict(language="Auto", streaming=False)),  # x_vector_only, non-streaming (the Turkish fine-tune's way)
    ("clone", dict(language="English", reference_text="Hello", reference_frames=40)),  # more frames than text
    ("clone", dict(language="Auto", reference_text="Hello the world, Hello the world, user assistant",
                   reference_frames=3)),  # more text than frames: the rest trails
])
def test_the_prompt_is_qwen_tts_talker_input(tokenizers, config, mode, settings):
    hf, ours = tokenizers
    model = types.SimpleNamespace(talker=StubTalker(), config=types.SimpleNamespace(
        **{k: v for k, v in config.items() if k != "talker_config"},
        talker_config=types.SimpleNamespace(**config["talker_config"])))
    embeds, trailing = upstream_prompt(hf, model, mode, LINE, **settings)
    text, codec, frames = read(embeds)
    trailing_text, trailing_codec, _ = read(trailing)
    assert set(trailing_codec) == {qwen3.text.NONE}
    prompt = getattr(qwen3.text, mode)(ours, config, LINE, **settings)
    assert (prompt.text, prompt.codec, prompt.trailing) == (text, codec, trailing_text)
    assert frames == list(range(settings.get("reference_frames", 0)))


def test_the_prompt_layout_on_a_hand_computed_case(tokenizers, config):
    """VoiceDesign, English, no instruct: the role, tts_pad x4 and tts_bos over think, think_bos, english,
    think_eos, codec_pad (the CustomVoice config's ids), the line's word then tts_eos over codec_pad, tts_pad over
    codec_bos."""
    _, ours = tokenizers
    role = ours.encode("<|im_start|>assistant\n").ids
    words = ours.encode("Hello").ids
    pad, bos, eos = config["tts_pad_token_id"], config["tts_bos_token_id"], config["tts_eos_token_id"]
    prompt = qwen3.text.design(ours, config, "Hello", "English")
    none = qwen3.text.NONE
    assert len(role) == 3 and len(words) == 1
    assert prompt.text == role + [pad, pad, pad, pad, bos] + words + [eos, pad]
    assert prompt.codec == [none] * 3 + [2154, 2156, 2050, 2157, 2148, 2148, 2148, 2149]
    assert prompt.trailing == [pad]


def test_an_unknown_language_or_speaker_or_a_transcriptless_context_raises(tokenizers, config):
    _, ours = tokenizers
    text = qwen3.text
    with pytest.raises(ValueError, match="speaks no 'Klingon'"):
        text.design(ours, config, LINE, "Klingon", "calm")
    with pytest.raises(ValueError, match="speaks no 'sichuan_dialect'"):
        text.design(ours, config, LINE, "sichuan_dialect", "calm")
    with pytest.raises(ValueError, match="no speaker 'Nobody'"):
        text.custom_voice(ours, config, LINE, "English", "Nobody")
    with pytest.raises(ValueError, match="give reference_text"):
        text.clone(ours, config, LINE, "English", reference_text="", reference_frames=4)
    with pytest.raises(ValueError, match="in context only in the streaming layout"):
        text.clone(ours, config, LINE, "Auto", reference_text="Hello", reference_frames=4, streaming=False)
