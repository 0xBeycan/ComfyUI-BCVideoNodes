"""models/voxcpm2's AR loop (lm.py) and engine (engine.py, normalize.py) on a tiny random-weight VoxCPM2 built here, on
the CPU, with no voxcpm package:

- parity: lm.speak and the engine's decode against voxcpm 2.0.3's VoxCPM2Model._inference and the retry loop and
  decode of _generate_with_prompt_cache (model/voxcpm2.py), written out below with its MiniCPM4 LMs and static KV
  cache (modules/minicpm4/model.py, cache.py), on the same weights and noise seed: bit-identical in float32 and
  bfloat16, in every prompt shape, stopping on its own, at min_len or retried to the last attempt, with the core's
  attention computed as voxcpm calls SDPA; with the core's own one-query attention (blocks.attend) a few float32 ulps
  apart. Both sides call the port's local modules and AudioVAE, which tests/unit/models/test_tts_voxcpm2_modules.py
  holds to voxcpm's.
- the engine end to end from the files it reads, written in tmp_path (bfloat16 as released, and an int8 ConvRot file
  of the LM block linears): the files each precision loads, the three modes, the reference resampled as librosa.load
  resamples it (soxr stands in, its calls recorded), the retry path, the cap and min_len, the KV
  caches' capacity, one generator per line, the float32 precision another node left set (PyTorch's defaults while a
  voice, a line and its captures, and a LoRA compute), the caches freed with an eviction and restored, the normaliser;
  the frame and the LMs' step as CUDA graphs (decode's CUDA functions standing in on the CPU) giving the eager speech,
  captured again when the settings change, a weight moves or the model is evicted, a failed capture running eager;
  INT8 casting only its quantized layers, its speech that of core's mixed-precision operations on every layer.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_voxcpm2.py
"""
import logging
import math
import sys
import types
from typing import cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tts_fakes
from tts_fakes import tts
from voxcpm2_fakes import CONFIG, tiny_model, tiny_vae, vox, write_files

PATCH, LATENT, HIDDEN = 2, 6, 32
SAMPLES_PER_PATCH = PATCH * 30  # the tiny AudioVAE's decoder: 5 * 3 * 2 samples a latent


def randn(seed, *shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def char_ids(text):
    return [200 + ord(c) % 50 for c in text]


# --- voxcpm 2.0.3: modules/minicpm4/cache.py and model.py ---------------------------------------------------------

class StaticKVCache:
    def __init__(self, num_layers, num_kv_heads, dim_kv_head, batch_size, device, dtype, max_length=8192):
        self.max_length = max_length
        self.num_layers = num_layers
        self.kv_cache = torch.zeros(2, num_layers, batch_size, num_kv_heads, max_length, dim_kv_head, device=device,
                                    dtype=dtype)
        self.current_length = 0

    def get_layer_cache(self, layer_idx):
        return self.kv_cache[0, layer_idx], self.kv_cache[1, layer_idx]

    def step(self):
        if self.current_length >= self.max_length:
            raise ValueError("KV cache is full")
        ret = self.current_length
        self.current_length += 1
        return ret

    def fill_caches(self, kv_caches):
        self.current_length = kv_caches[0][0].size(2)
        self.kv_cache.zero_()
        for i in range(self.num_layers):
            self.kv_cache[0, i, :, :, : self.current_length, :] = kv_caches[i][0]
            self.kv_cache[1, i, :, :, : self.current_length, :] = kv_caches[i][1]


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


class MiniCPMLongRoPE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dim = c["kv_channels"] if c["kv_channels"] else c["hidden_size"] // c["num_attention_heads"]
        self.base = c["rope_theta"]
        self.max_position_embeddings = c["max_position_embeddings"]
        self.short_factor = c["rope_scaling"]["short_factor"]
        self.long_factor = c["rope_scaling"]["long_factor"]
        self.original_max_position_embeddings = c["rope_scaling"]["original_max_position_embeddings"]
        scale = self.max_position_embeddings / self.original_max_position_embeddings
        self.scaling_factor = math.sqrt(1 + math.log(scale) / math.log(self.original_max_position_embeddings))
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # buffers: VoxCPM2Model.from_local's model.to(dtype) rounds them to the model's dtype
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        seq_len, dtype = self.max_position_embeddings, torch.float32
        t = torch.arange(seq_len, dtype=inv_freq.dtype)
        if seq_len > self.original_max_position_embeddings:
            ext_factors = torch.tensor(self.long_factor, dtype=torch.float32)
        else:
            ext_factors = torch.tensor(self.short_factor, dtype=torch.float32)
        freqs = torch.mul(torch.outer(t, 1.0 / ext_factors), inv_freq.to(dtype))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos().to(dtype) * self.scaling_factor
        self.sin_cached = emb.sin().to(dtype) * self.scaling_factor

    def forward(self, position_ids):
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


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
        if position_emb is not None:
            cos, sin = position_emb
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states, key_states = query_states.contiguous(), key_states.contiguous()
        value_states = value_states.contiguous()
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=is_causal,
                                                     enable_gqa=True)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output), (key_states, value_states)

    def forward_step(self, hidden_states, position_emb, position_id, kv_cache):
        bsz, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if position_emb is not None:
            cos, sin = position_emb
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_cache, value_cache = kv_cache
        key_cache[:, :, position_id, :] = key_states
        value_cache[:, :, position_id, :] = value_states
        attn_mask = (torch.arange(key_cache.size(2), device=key_cache.device) <= position_id).view(1, 1, 1, -1)
        query_states = query_states.contiguous()
        key_cache, value_cache = key_cache.contiguous(), value_cache.contiguous()
        attn_output = F.scaled_dot_product_attention(query_states, key_cache, value_cache, attn_mask=attn_mask,
                                                     enable_gqa=True)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, self.num_heads * self.head_dim)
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

    def residual(self, residual, hidden_states):
        if self.use_mup:
            return residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))
        return residual + hidden_states

    def forward(self, hidden_states, position_emb, is_causal):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(self.input_layernorm(hidden_states), position_emb, is_causal)
        hidden_states = self.residual(residual, hidden_states)
        residual = hidden_states
        hidden_states = self.residual(residual, self.mlp(self.post_attention_layernorm(hidden_states)))
        return hidden_states, present_key_value

    def forward_step(self, hidden_states, position_emb, position_id, kv_cache):
        residual = hidden_states
        hidden_states = self.self_attn.forward_step(self.input_layernorm(hidden_states), position_emb, position_id,
                                                    kv_cache)
        hidden_states = self.residual(residual, hidden_states)
        residual = hidden_states
        return self.residual(residual, self.mlp(self.post_attention_layernorm(hidden_states)))


class MiniCPMModel(nn.Module):
    rope_emb: MiniCPMLongRoPE | None
    kv_cache: StaticKVCache  # setup_cache's

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"]) if c["vocab_size"] > 0 else nn.Identity()
        self.layers = nn.ModuleList([MiniCPMDecoderLayer(c) for _ in range(c["num_hidden_layers"])])
        self.norm = MiniCPMRMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.rope_emb = None if c.get("no_rope", False) else MiniCPMLongRoPE(c)

    def forward(self, inputs_embeds, is_causal=True):
        if self.rope_emb is not None:
            position_ids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long, device=inputs_embeds.device)
            position_emb = self.rope_emb(position_ids)
        else:
            position_emb = None
        hidden_states = inputs_embeds
        next_decoder_cache = []
        for decoder_layer in self.layers:
            hidden_states, this_cache = decoder_layer(hidden_states, position_emb, is_causal)
            next_decoder_cache.append(this_cache)
        return self.norm(hidden_states), next_decoder_cache

    def forward_step(self, inputs_embeds, position_id):
        position_emb = self.rope_emb(position_id) if self.rope_emb is not None else None
        hidden_states = inputs_embeds
        for i, decoder_layer in enumerate(self.layers):
            hidden_states = cast(MiniCPMDecoderLayer, decoder_layer).forward_step(
                hidden_states, position_emb, position_id, self.kv_cache.get_layer_cache(i))
        return self.norm(hidden_states)

    def setup_cache(self, batch_size, max_length, device, dtype):
        c = self.config
        self.kv_cache = StaticKVCache(c["num_hidden_layers"], c["num_key_value_heads"],
                                      c["hidden_size"] // c["num_attention_heads"] if c["kv_channels"] is None
                                      else c["kv_channels"], batch_size, device, dtype, max_length)


# --- voxcpm 2.0.3: model/voxcpm2.py, _inference and the end of _generate_with_prompt_cache (streaming off) ---------

class UpstreamVoxCPM2:
    """VoxCPM2Model as _inference, then _generate_with_prompt_cache's retry loop and decode, run it: its LMs written out
    above, given the port's weights; its local modules and AudioVAE the port's, called as voxcpm calls them."""

    def __init__(self, port, vae, dtype):
        c = CONFIG
        self.lm_config = c["lm_config"]
        self.patch_size = c["patch_size"]
        # from_local: the model moved to its dtype, then the checkpoint loaded
        self.base_lm = MiniCPMModel(dict(self.lm_config, no_rope=False)).to(dtype)
        self.base_lm.load_state_dict({"embed_tokens.weight": port.embed_tokens.weight,
                                      **port.base_lm.state_dict()})
        self.residual_lm = MiniCPMModel(dict(self.lm_config, num_hidden_layers=c["residual_lm_num_layers"],
                                             vocab_size=0, no_rope=c["residual_lm_no_rope"])).to(dtype)
        self.residual_lm.load_state_dict(port.residual_lm.state_dict())
        for lm in (self.base_lm, self.residual_lm):
            lm.setup_cache(1, c["max_length"], "cpu", dtype)
        self.dtype = dtype
        self.port = port
        self.feat_encoder, self.enc_to_lm_proj, self.fsq_layer = port.feat_encoder, port.enc_to_lm_proj, port.fsq_layer
        self.fusion_concat_proj, self.lm_to_dit_proj = port.fusion_concat_proj, port.lm_to_dit_proj
        self.res_to_dit_proj, self.stop_proj, self.stop_head = port.res_to_dit_proj, port.stop_proj, port.stop_head
        self.stop_actn = nn.SiLU()
        self.audio_vae = vae
        self._decode_chunk_size = vae.out_hop

    def feat_decoder(self, mu, patch_size, cond, n_timesteps, cfg_value):
        """UnifiedCFM.forward: the port's solve, its noise drawn from torch's global generator as voxcpm's."""
        return self.port.diffuse(mu, cond.transpose(1, 2), n_timesteps, cfg_value).transpose(1, 2)

    def _inference(self, text, text_mask, feat, feat_mask, min_len=2, max_len=2000, inference_timesteps=10,
                   cfg_value=2.0, streaming_prefix_len=4):
        B, T, P, D = feat.shape
        feat_embed = self.enc_to_lm_proj(self.feat_encoder(feat))
        scale_emb = self.lm_config["scale_emb"] if self.lm_config["use_mup"] else 1.0
        text_embed = self.base_lm.embed_tokens(text) * scale_emb
        combined_embed = text_mask.unsqueeze(-1) * text_embed + feat_mask.unsqueeze(-1) * feat_embed
        prefix_feat_cond = feat[:, -1, ...]
        has_continuation_audio = feat_mask[0, -1].item() == 1
        context_len = 0
        if has_continuation_audio:
            audio_indices = feat_mask.squeeze(0).nonzero(as_tuple=True)[0]
            context_len = min(streaming_prefix_len - 1, len(audio_indices))
            last_audio_indices = audio_indices[-context_len:]
            pred_feat_seq = list(feat[:, last_audio_indices, :, :].split(1, dim=1))
        else:
            pred_feat_seq = []
        enc_outputs, kv_cache_tuple = self.base_lm(inputs_embeds=combined_embed, is_causal=True)
        self.base_lm.kv_cache.fill_caches(kv_cache_tuple)
        enc_outputs = self.fsq_layer(enc_outputs) * feat_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
        lm_hidden = enc_outputs[:, -1, :]
        residual_enc_inputs = self.fusion_concat_proj(
            torch.cat((enc_outputs, feat_mask.unsqueeze(-1) * feat_embed), dim=-1))
        residual_enc_outputs, residual_kv_cache_tuple = self.residual_lm(inputs_embeds=residual_enc_inputs,
                                                                         is_causal=True)
        self.residual_lm.kv_cache.fill_caches(residual_kv_cache_tuple)
        residual_hidden = residual_enc_outputs[:, -1, :]
        for i in range(max_len):
            dit_hidden = torch.cat((self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)), dim=-1)
            pred_feat = self.feat_decoder(mu=dit_hidden, patch_size=self.patch_size,
                                          cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                                          n_timesteps=inference_timesteps, cfg_value=cfg_value).transpose(1, 2)
            curr_embed = self.enc_to_lm_proj(self.feat_encoder(pred_feat.unsqueeze(1)))
            pred_feat_seq.append(pred_feat.unsqueeze(1))
            prefix_feat_cond = pred_feat
            stop_flag = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden))).argmax(dim=-1)[0].cpu().item()
            if i > min_len and stop_flag == 1:
                break
            lm_hidden = self.base_lm.forward_step(
                curr_embed[:, 0, :], torch.tensor([self.base_lm.kv_cache.step()], device=curr_embed.device)).clone()
            lm_hidden = self.fsq_layer(lm_hidden)
            curr_residual_input = self.fusion_concat_proj(torch.cat((lm_hidden, curr_embed[:, 0, :]), dim=-1))
            residual_hidden = self.residual_lm.forward_step(
                curr_residual_input, torch.tensor([self.residual_lm.kv_cache.step()], device=curr_embed.device)).clone()
        pred_feat_seq = torch.cat(pred_feat_seq, dim=1)
        # rearrange(pred_feat_seq, "b t p d -> b d (t p)")
        feat_pred = pred_feat_seq.permute(0, 3, 1, 2).reshape(B, D, -1)
        generated_feat = pred_feat_seq[:, context_len:, :, :].squeeze(0).cpu()
        return feat_pred, generated_feat, context_len

    def generate(self, text_token, text_mask, audio_feat, audio_mask, target_text_length, min_len, max_len,
                 inference_timesteps, cfg_value, retry_badcase, retry_badcase_max_times, retry_badcase_ratio_threshold):
        retry_badcase_times = 0
        while retry_badcase_times < retry_badcase_max_times:
            latent_pred, pred_audio_feat, context_len = self._inference(
                text_token, text_mask, audio_feat, audio_mask, min_len=min_len,
                max_len=min(int(target_text_length * retry_badcase_ratio_threshold + 10), max_len),
                inference_timesteps=inference_timesteps, cfg_value=cfg_value)
            if retry_badcase:
                if pred_audio_feat.shape[0] >= target_text_length * retry_badcase_ratio_threshold:
                    retry_badcase_times += 1
                    continue
                else:
                    break
            else:
                break
        decode_audio = self.audio_vae.decode(latent_pred.to(torch.float32))
        decode_patch_len = self.patch_size * self._decode_chunk_size
        if context_len > 0:
            decode_audio = decode_audio[..., decode_patch_len * context_len:].squeeze(1).cpu()
        else:
            decode_audio = decode_audio.squeeze(1).cpu()
        return decode_audio, pred_audio_feat


PROMPTS = {  # text.prompt's keywords of each mode; few prompt patches: the context takes reference patches too
    "design": {},
    "controlled_clone": {"reference": randn(1, 3, PATCH, LATENT)},
    "ultimate_clone": {"reference": randn(1, 3, PATCH, LATENT), "prompt_text": "said ",
                       "prompt_audio": randn(2, 5, PATCH, LATENT)},
    "ultimate_clone_short": {"reference": randn(1, 3, PATCH, LATENT), "prompt_text": "s ",
                             "prompt_audio": randn(2, 1, PATCH, LATENT)},
    "continuation_only": {"prompt_text": "said ", "prompt_audio": randn(2, 4, PATCH, LATENT)},
}


def both(mode, stop, retry, dtype):
    """(lm.speak's patches, the engine's decode of them; voxcpm's) for the line "abcd" in `mode` (PROMPTS), the stop
    head `stop`, retry_badcase `retry`, the model in `dtype`, the same noise seed."""
    model, vae = tiny_model(stop).to(dtype), tiny_vae()
    upstream = UpstreamVoxCPM2(model, vae, dtype)
    line = vox.text_prompt(char_ids, "abcd", PATCH, LATENT, **PROMPTS[mode])
    settings = dict(min_len=2, max_len=40, inference_timesteps=4, cfg_value=2.0, retry_badcase=retry,
                    retry_badcase_max_times=3, retry_badcase_ratio_threshold=2.5)
    with torch.inference_mode(), torch.random.fork_rng():
        torch.manual_seed(11)
        expected_wave, expected_patches = upstream.generate(
            line.tokens[None], line.text_mask[None], line.feats[None].to(dtype), line.audio_mask[None],
            line.target_tokens, **settings)
        speaker = vox.Speaker(model, torch.device("cpu"), dtype)
        patches = vox.speak(speaker, line, settings["inference_timesteps"], settings["cfg_value"], settings["min_len"],
                            settings["max_len"], retry, settings["retry_badcase_max_times"],
                            settings["retry_badcase_ratio_threshold"], torch.Generator().manual_seed(11))
        wave = vox.audio(vae, line.context, patches)
    return (patches, wave), (expected_patches, expected_wave[0])


@pytest.fixture
def voxcpm_attention(monkeypatch):
    """The core's attention as voxcpm calls SDPA: its own GQA (enable_gqa), also for a step's one query."""
    monkeypatch.setattr(vox, "attend", lambda q, k, v, mask, is_causal: F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=True))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", PROMPTS)
@pytest.mark.parametrize("stop, retry", [("hidden", True), ("never", True), ("never", False), ("always", True)])
def test_the_loop_and_decode_are_voxcpm2s(voxcpm_attention, mode, stop, retry, dtype):
    """Bit-identical in float32 and bfloat16, whether the line stops on its own, retries to its last attempt (a head
    that never stops: every attempt runs to the cap of int(target * ratio + 10) patches) or stops at min_len."""
    (patches, wave), (expected_patches, expected_wave) = both(mode, stop, retry, dtype)
    assert patches.dtype == dtype and torch.equal(patches, expected_patches)
    assert torch.equal(wave, expected_wave)
    if stop == "never":
        assert len(patches) == int(4 * 2.5 + 10)
    if stop == "always":
        assert len(patches) == 2 + 2  # the first stop taken is at frame min_len + 1, its patch kept


def test_the_hidden_stop_head_ends_lines_on_their_own():
    """The parity's "hidden" head stops lines before their cap (so the stop path is compared, not only the cap)."""
    (patches, _), _ = both("design", "hidden", False, torch.float32)
    assert 4 < len(patches) < int(4 * 2.5 + 10)


@pytest.mark.parametrize("mode", ["design", "ultimate_clone"])
def test_the_cores_one_query_attention_rounds_within_float32_ulps_of_voxcpms(mode):
    """With the core's own attention: a step's one query per key/value head goes into SDPA as a group of queries of
    that head (blocks.attend, no copy of the cache), voxcpm's through SDPA's GQA, which sums in another order; the
    same patches to a few float32 ulps, the same audio."""
    (patches, wave), (expected_patches, expected_wave) = both(mode, "hidden", True, torch.float32)
    assert patches.shape == expected_patches.shape
    torch.testing.assert_close(patches, expected_patches, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(wave, expected_wave, rtol=1e-6, atol=1e-6)


# --- the engine, from its files ----------------------------------------------------------------------------------

def fake_soxr(monkeypatch):
    """soxr.resample standing in: its calls, a linear resampling one sample longer than
    the exact ratio (the engine fixes the length as librosa does)."""
    calls = []

    def resample(x, in_rate, out_rate, quality="HQ"):
        calls.append({"samples": len(x), "in_rate": in_rate, "out_rate": out_rate, "quality": quality,
                      "dtype": x.dtype})
        n = round(len(x) * out_rate / in_rate) + 1
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(x.dtype)

    monkeypatch.setitem(sys.modules, "soxr", types.SimpleNamespace(resample=resample))
    return calls


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The engine's files in tmp_path, fetched from there; ComfyUI's load recorded (tests/tts_fakes.py)."""
    fake = tts_fakes.install(monkeypatch, tmp_path)
    fake.fetches = []
    fake.folders = {None: write_files(tmp_path / "VoxCPM2")}
    fake.folder = None

    def fetch(engine, repo, files):
        fake.fetches.append((engine, repo, tuple(files)))
        return str(fake.folders[fake.folder])

    monkeypatch.setattr(vox, "fetch", fetch)
    fake.soxr = fake_soxr(monkeypatch)
    return fake


SETTINGS = {"precision": "BF16", "control": "", "reference_text": "", "ultimate_reference": True, "cfg_value": 2.0,
            "inference_timesteps": 4, "min_len": 2, "max_len": 40, "normalize": False, "retry_badcase": True,
            "retry_badcase_max_times": 3, "retry_badcase_ratio_threshold": 6.0, "seed": 3}


def voice(mode="design", reference=None, **changes):
    settings = {**SETTINGS, "mode": mode, **({"control": "calm"} if mode == "design" else {}), **changes}
    return vox.VoxCPM2Engine().make_voice(settings, reference)


def speak(voice, text="Hello there.", style="", seed=3):
    return vox.VoxCPM2Engine().speak(voice, text, "en", style, seed)


def kept(precision="BF16"):
    """The EngineModel the engine keeps for `precision`."""
    return tts._loaded[("voxcpm2", "VoxCPM2", precision)]


@pytest.mark.parametrize("precision", ["INT8 ConvRot", "BF16"])
def test_each_precision_loads_its_file_and_speaks(fake, precision):
    from comfy.quant_ops import QuantizedTensor

    v = voice(precision=precision)
    assert fake.fetches == [("voxcpm2", "openbmb/VoxCPM2", ("config.json", "tokenizer.json",
                                                            "audiovae_fp32.safetensors", vox.MODEL_FILES[precision]))]
    assert vox.PRECISIONS == ("INT8 ConvRot", "BF16") and vox.MODEL_FILES["BF16"] == "model_bf16.safetensors"
    assert v["load"] == {"precision": precision} and v["lang"] == ""
    assert v["prompt"] == {"reference": None, "prompt_text": "", "prompt_audio": None}
    loaded = kept(precision)
    assert list(loaded.weights) == ["model", "vae"] and fake.loads == [f"VoxCPM2 ({precision})"]
    model, speaker = loaded.weights["model"], loaded.runtime.speaker
    linears = [model.base_lm.layers[0].mlp.gate_proj, model.residual_lm.layers[0].self_attn.o_proj]
    assert all(isinstance(layer.weight, QuantizedTensor) == (precision == "INT8 ConvRot") for layer in linears)
    plain = (model.stop_proj.weight, model.embed_tokens.weight)  # outside the LM blocks: as released
    assert not any(isinstance(w, QuantizedTensor) for w in plain) and all(w.dtype == torch.bfloat16 for w in plain)
    assert all(p.dtype == torch.float32 for p in loaded.weights["vae"].parameters())
    assert speaker.dtype == torch.bfloat16 and speaker.base.buffer.dtype == torch.bfloat16
    assert speaker.base.buffer.shape == (2, 2, 1, 2, 128, 8) and speaker.residual.buffer.shape == (2, 1, 1, 2, 128, 8)
    samples, rate = speak(v)
    assert rate == 48000 and samples.dtype == torch.float32 and samples.dim() == 1
    assert len(samples) % SAMPLES_PER_PATCH == 0 and torch.isfinite(samples).all()


def recorded(monkeypatch, seam):
    """The calls of vox.<seam> (still run): their positional and keyword arguments, and results."""
    calls = []
    real = getattr(vox, seam)

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(vox, seam, spy)
    return calls


def test_design_speaks_the_description_before_each_line_one_generator_per_line(fake, monkeypatch):
    prompts, spoken = recorded(monkeypatch, "prompt"), recorded(monkeypatch, "speak")
    v = voice(control="a young woman, gentle voice")
    rng = torch.random.get_rng_state()
    first, _ = speak(v, "Hello,\n  welcome   here.", style="cheerful", seed=5)
    assert torch.equal(torch.random.get_rng_state(), rng)  # nothing drawn from torch's global generator
    assert prompts[0][0][1] == "(a young woman, gentle voice, cheerful)Hello, welcome here."
    again, _ = speak(v, "Hello,\n  welcome   here.", style="cheerful", seed=5)
    speak(v, "Hello,\n  welcome   here.", style="cheerful", seed=6)
    assert torch.equal(first, again) and torch.equal(spoken[0][2], spoken[1][2])
    assert spoken[0][2].shape != spoken[2][2].shape or not torch.equal(spoken[0][2], spoken[2][2])


def test_controlled_clone_encodes_the_reference_once_resampled_to_16_khz(fake, monkeypatch):
    prompts = recorded(monkeypatch, "prompt")
    reference = tts_fakes.reference(seconds=0.05, rate=44100)
    v = voice("controlled_clone", reference, control="slightly faster")
    assert fake.soxr == [{"samples": 2205, "in_rate": 44100, "out_rate": 16000, "quality": "HQ", "dtype": np.float32}]
    samples = math.ceil(2205 * (16000 / 44100))  # librosa's length
    assert v["prompt"]["reference"].shape == (math.ceil(samples / (PATCH * 10)), PATCH, LATENT)
    assert v["prompt"]["prompt_audio"] is None and v["prompt"]["prompt_text"] == ""
    speak(v, "One.")
    speak(v, "Two.", style="whispering")
    assert len(fake.soxr) == 1
    assert [call[0][1] for call in prompts] == ["(slightly faster)One.", "(slightly faster, whispering)Two."]
    assert all(call[1]["reference"] is v["prompt"]["reference"] for call in prompts)


@pytest.mark.parametrize("ultimate_reference", [True, False])
def test_ultimate_clone_continues_the_reference_and_cuts_its_context(fake, monkeypatch, caplog, ultimate_reference):
    spoken = recorded(monkeypatch, "speak")
    reference = tts_fakes.reference(seconds=0.02, rate=16000)
    v = voice("ultimate_clone", reference, reference_text="The words.", ultimate_reference=ultimate_reference)
    assert fake.soxr == []  # at 16 kHz the clip is as it is
    clip = torch.from_numpy(tts.mono_samples(reference)[0])
    vae = kept().weights["vae"]
    with torch.inference_mode():
        assert torch.equal(v["prompt"]["prompt_audio"], vae.patches(clip, PATCH, left=True))
        if ultimate_reference:
            assert torch.equal(v["prompt"]["reference"], vae.patches(clip, PATCH))
        else:
            assert v["prompt"]["reference"] is None
    assert v["prompt"]["prompt_text"] == "The words."
    with caplog.at_level("WARNING"):
        samples, _ = speak(v, "Next.", style="angry")
    assert "style 'angry' is not used" in caplog.text
    (args, _, patches), = spoken
    assert args[1].context.shape[0] == 3  # three prompt patches decoded first, their audio cut
    assert len(samples) == len(patches) * SAMPLES_PER_PATCH


def test_a_line_too_long_for_its_text_is_spoken_again_to_the_last_attempt(fake, monkeypatch, caplog):
    fake.folders["never"] = write_files(fake.folders[None].parent / "never", stop="never")
    fake.folder = "never"
    attempts = recorded(monkeypatch, "generate")
    v = voice(retry_badcase_ratio_threshold=0.5)
    with caplog.at_level("WARNING"):
        speak(v, "ab")  # "(calm)ab": "▁" and 8 bytes, 9 tokens, capped at int(9 * 0.5 + 10) = 14 patches
    assert [len(result.frames) for _, _, result in attempts] == [14, 14, 14]
    assert all(args[2].max_frames == 14 and args[2].min_frames == 3 for args, _, _ in attempts)
    assert caplog.text.count("speaking the line again") == 2 and "keeping the last attempt" in caplog.text
    attempts.clear()
    speak(voice(retry_badcase=False, retry_badcase_ratio_threshold=0.5), "ab")
    assert len(attempts) == 1
    attempts.clear()
    speak(voice(max_len=7, retry_badcase_ratio_threshold=0.5), "ab")  # the cap, still past 9 * 0.5 patches
    assert [len(result.frames) for _, _, result in attempts] == [7, 7, 7]
    attempts.clear()
    speak(voice(max_len=4, retry_badcase_ratio_threshold=0.5), "ab")  # the cap, short of 9 * 0.5: kept as it is
    assert [len(result.frames) for _, _, result in attempts] == [4]


def test_min_len_holds_the_first_stops(fake, monkeypatch):
    fake.folders["always"] = write_files(fake.folders[None].parent / "always", stop="always")
    fake.folder = "always"
    attempts = recorded(monkeypatch, "generate")
    samples, _ = speak(voice(min_len=5))
    (_, _, result), = attempts
    assert len(result.frames) == 7 and not result.capped and len(samples) == 7 * SAMPLES_PER_PATCH


def test_a_line_past_the_caches_capacity_raises(fake):
    fake.folders["short"] = write_files(fake.folders[None].parent / "short", stop="never", max_length=20)
    fake.folder = "short"
    v = voice()
    with pytest.raises(ValueError, match="VoxCPM2 holds 20 positions and this line runs past them"):
        speak(v, "ab")  # a prompt of 10 positions, then patches until the caches are full
    with pytest.raises(ValueError, match=r"holds 20 positions .*\(its prompt takes 31\)"):
        speak(v, "a longer line than fits")


def test_the_kv_caches_leave_with_the_weights_and_come_back(fake):
    v = voice()
    before, _ = speak(v)
    loaded = kept()
    speaker = loaded.runtime.speaker
    reset = []
    speaker.graphed.reset = lambda: reset.append("step")
    speaker.graphed_frame.reset = lambda: reset.append("frame")
    loaded.patcher.detach(unpatch_all=True)  # ComfyUI evicts it for another model
    assert speaker.nbytes() == 0 and reset == ["step", "frame"]
    after, _ = speak(v)  # loaded back: the caches with it
    assert speaker.nbytes() == 2 * (2 + 1) * 2 * 128 * 8 * 2 and torch.equal(before, after)
    loaded.patcher.detach(unpatch_all=False)  # only let go of: the weights stay, so do the caches
    assert speaker.nbytes() > 0


def stand_in_graphs(monkeypatch, fail_frame=False):
    """decode's CUDA functions standing in on the CPU (as tests/unit/models/test_tts_qwen3.py's): the warm-up runs the
    call, the capture runs nothing and gives buffers shaped (and strided) as the warm-up's result, a replay runs the
    call into them, as a CUDA graph replays into its own. Returns the captures made, in order ("frame": the frame's
    tuple; "step": the LMs' step); `fail_frame`: the frame's capture fails."""
    captured, warmed = [], {}

    def warm_up(run):
        warmed["result"] = result = run()
        return result

    def capture(run):
        result = warmed["result"]
        frame = isinstance(result, tuple)
        if frame and fail_frame:
            raise RuntimeError("operation not permitted when stream is capturing")
        captured.append("frame" if frame else "step")
        buffers = tuple(torch.empty_like(t) for t in result) if frame else (torch.empty_like(result),)

        def replay():
            fresh = run()
            for buffer, value in zip(buffers, fresh if frame else (fresh,), strict=True):
                buffer.copy_(value)

        return replay, buffers if frame else buffers[0]

    monkeypatch.setattr(vox.decode, "_eager_reason", lambda device: None)
    monkeypatch.setattr(vox.decode, "_warm_up", warm_up)
    monkeypatch.setattr(vox.decode, "_capture", capture)
    return captured


def test_the_graphed_frame_and_step_give_the_eager_speech_and_are_captured_again_when_needed(fake, monkeypatch):
    """The frame (LocDiT's solve, LocEnc, the stop head) and the LMs' step as CUDA graphs give the eager speech: captured
    at a line's first frame and step and replayed after that, across lines; the frame captured again for other
    inference_timesteps or cfg_value, both when ComfyUI has moved a weight or evicted the model."""
    eager = {(seed, cfg): speak(voice(cfg_value=cfg), seed=seed)[0] for seed, cfg in ((1, 2.0), (2, 2.0), (1, 2.5))}
    tts._loaded.clear()
    captured = stand_in_graphs(monkeypatch)
    v, other = voice(), voice(cfg_value=2.5)
    assert torch.equal(speak(v, seed=1)[0], eager[1, 2.0]) and torch.equal(speak(v, seed=2)[0], eager[2, 2.0])
    assert captured == ["frame", "step"]  # at the first line's first frame and step; replayed after that
    assert torch.equal(speak(other, seed=1)[0], eager[1, 2.5]) and captured[2:] == ["frame"]
    assert torch.equal(speak(v, seed=1)[0], eager[1, 2.0]) and captured[3:] == ["frame"]
    loaded = kept()
    with torch.no_grad():  # ComfyUI moved LocDiT's weights out and back (new storage)
        for p in loaded.weights["model"].feat_decoder.parameters():
            p.data = p.data.clone()
    assert torch.equal(speak(v, seed=2)[0], eager[2, 2.0]) and captured[4:] == ["frame", "step"]
    loaded.patcher.detach(unpatch_all=True)  # evicted: the graphs are dropped with the caches
    assert torch.equal(speak(v, seed=1)[0], eager[1, 2.0]) and captured[6:] == ["frame", "step"]


def test_what_another_node_left_set_changes_no_voice_line_lora_or_capture(fake, float32_precision, monkeypatch):
    """Another node's job left float32 math lowered (float32_precision.lower): a controlled clone's voice (the
    AudioVAE's encode), its line (the LMs, LocDiT, the AudioVAE's decode; the frame and the step captured as CUDA graphs
    inside it) and a LoRA load compute at PyTorch's defaults and give what a fresh process gives; the node's setting
    is back after them."""
    reference = tts_fakes.reference(seconds=0.05, rate=44100)
    fresh = voice("controlled_clone", reference)
    first, _ = speak(fresh, seed=1)
    tts._loaded.clear()
    captured = stand_in_graphs(monkeypatch)
    seen = float32_precision.watch(monkeypatch, (tts.EngineModel, "load"), (vox.AudioVAE, "patches"), (vox, "speak"),
                                   (vox.decode, "_capture"))
    theirs = float32_precision.lower()
    later = voice("controlled_clone", reference)
    again, _ = speak(later, seed=1)
    vox.VoxCPM2Engine().lora({**later, "loras": ()})
    assert torch.equal(fresh["prompt"]["reference"], later["prompt"]["reference"]) and torch.equal(first, again)
    assert captured == ["frame", "step"]
    assert {name for name, _ in seen} == {"load", "patches", "speak", "_capture"}
    assert all(float32_precision.at_defaults(state) for _, state in seen)
    assert float32_precision.read() == theirs


def test_a_frame_that_cannot_be_captured_runs_eager_with_the_same_speech(fake, monkeypatch, caplog):
    want, _ = speak(voice(), seed=1)
    tts._loaded.clear()
    captured = stand_in_graphs(monkeypatch, fail_frame=True)
    v = voice()
    with caplog.at_level(logging.INFO, logger="BCVideoNodes"):
        for _ in range(2):
            assert torch.equal(speak(v, seed=1)[0], want)
    assert captured == ["step"]
    lines = [r.getMessage() for r in caplog.records if "could not be captured" in r.getMessage()]
    assert len(lines) == 1 and "Speaker.frame: the CUDA graph" in lines[0] and "runs eager" in lines[0]


def cores_mixed_operations(state, dtype, device):
    """Core's mixed-precision operations for every layer of an int8 ConvRot file, as comfy.ops.pick_operations gives
    them: each Linear and Embedding call through cast_bias_weight, quantized or not."""
    import comfy.ops
    import comfy.utils

    quant = comfy.utils.detect_layer_quantization(state, "")
    return comfy.ops.pick_operations(comfy.utils.weight_dtype(state), dtype, load_device=device, disable_fast_fp8=True,
                                     model_config=types.SimpleNamespace(quant_config=quant))


def test_int8_casts_only_its_quantized_layers_and_speaks_as_cores_mixed_precision_operations(fake, monkeypatch):
    """INT8 ConvRot: only the quantized LM block linears go through core's cast_bias_weight; every other layer runs as
    the plain operations run it, and the speech is the one core's mixed-precision operations on every layer give."""
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    casts, cast_bias_weight = [], comfy.ops.cast_bias_weight
    monkeypatch.setattr(comfy.ops, "cast_bias_weight", lambda s, *a, **k: casts.append(s) or cast_bias_weight(s, *a, **k))
    v = voice(precision="INT8 ConvRot")
    got, _ = speak(v, seed=1)
    model = kept("INT8 ConvRot").weights["model"]
    layers = {id(m) for m in casts} & {id(m) for m in model.modules()}
    quantized = {id(m) for m in model.modules() if isinstance(getattr(m, "weight", None), QuantizedTensor)}
    assert layers == quantized and len(quantized) == 2 * 7 + 1 * 7  # base LM's 2 blocks, residual LM's 1, 7 each
    tts._loaded.clear()
    monkeypatch.setattr(vox, "speech_operations", cores_mixed_operations)
    assert torch.equal(speak(voice(precision="INT8 ConvRot"), seed=1)[0], got)


def fake_normaliser_libraries(monkeypatch):
    """wetext and inflect standing in (not in the test environment): their calls."""
    calls = []

    class Wetext:
        def __init__(self, lang, operator, remove_erhua=False):
            calls.append(("Normalizer", lang, operator, remove_erhua))
            self.lang = lang

        def normalize(self, text):
            calls.append((f"normalize {self.lang}", text))
            return text.upper() if self.lang == "en" else text

    class Engine:
        def number_to_words(self, number):
            calls.append(("number_to_words", number))
            return f"<{number}>"

    monkeypatch.setitem(sys.modules, "wetext", types.SimpleNamespace(Normalizer=Wetext))
    monkeypatch.setitem(sys.modules, "inflect", types.SimpleNamespace(engine=Engine))
    return calls


def test_normalize_runs_the_normaliser_on_the_whole_line(fake, monkeypatch):
    calls = fake_normaliser_libraries(monkeypatch)
    prompts = recorded(monkeypatch, "prompt")
    v = voice(normalize=True)
    speak(v, "Room 2.")
    speak(v, "Room 3.")
    assert calls[:2] == [("Normalizer", "zh", "tn", True), ("Normalizer", "en", "tn", False)]  # built once
    assert [c for c in calls if c[0] == "normalize en"] == [("normalize en", "(calm)Room 2."),
                                                             ("normalize en", "(calm)Room 3.")]
    assert [call[0][1] for call in prompts] == ["(CALM)ROOM <2>.", "(CALM)ROOM <3>."]


def test_the_normalisers_chinese_and_english_paths(monkeypatch):
    calls = fake_normaliser_libraries(monkeypatch)
    normaliser = vox.Normalizer()
    assert normaliser.normalize("**x** `code` [link](u) 2² 😀\nnext") == "**X**  LINK <2²>  NEXT"
    assert normaliser.normalize("你好 世界 x-2=3（注）√") == "你好世界x - 2等于3 注 根号"
    assert ("normalize zh", "你好 世界 x - 2等于3（注）√") in calls


def test_a_missing_normaliser_names_its_install(fake, monkeypatch):
    tts_fakes.remove(monkeypatch, "wetext")
    with pytest.raises(ImportError, match="pip install wetext==0.1.8 inflect==7.5.0"):
        speak(voice(normalize=True))


@pytest.mark.parametrize("mode, changes, reference, match", [
    ("design", {"control": ""}, False, "describe one"),
    ("design", {"control": "x"}, True, "takes no reference_audio"),
    ("controlled_clone", {}, False, "connect reference_audio"),
    ("ultimate_clone", {}, True, "reference_text"),
    ("ultimate_clone", {"reference_text": "x", "control": "y"}, True, "takes no control"),
    ("clone", {}, True, "unknown VoxCPM2 mode"),
])
def test_what_a_voice_refuses(fake, mode, changes, reference, match):
    with pytest.raises(ValueError, match=match):
        voice(mode, tts_fakes.reference() if reference else None, **changes)
    assert not fake.fetches


def test_an_empty_line_is_refused_and_the_language_passes_through(fake):
    v = voice()
    with pytest.raises(ValueError, match="empty line"):
        speak(v, "  ")
    assert vox.VoxCPM2Engine().language(v, "tr") == "tr"
