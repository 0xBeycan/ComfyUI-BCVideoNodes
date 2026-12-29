# Derived from Zyphra/fusealign-multilingual (3f11097, Apache-2.0): fusealign_hub/model.py (FuseAlign, JointBlock,
# JointAttention, SwiGLU, RefinementHead, RotaryEmbedding, FuseAlignArgs, cast_autocast_weights) and
# fusealign_hub/text_encoder.py (DiaTextEncoder), and huggingface/transformers (5.27.1, Apache-2.0):
# src/transformers/models/dia/modeling_dia.py (DiaEncoder, DiaEncoderLayer, DiaSelfAttention, DiaMLP,
# DiaRotaryEmbedding).
# Modified: ported onto this pack's layers.
"""FuseAlign v2's network and its frozen text encoder (Dia's), on ComfyUI's layer operations.

FuseAlign (arXiv 2609.33650) is not a CTC model: one transformer reads 32 ms patches of the waveform (16 ms hop) and
the encoded UTF-8 bytes of the transcript together, each word pools the bytes it spans, and per word it gives start
and end logits on a 1 ms grid (refinement heads upsample the audio frames 16 times) and a presence logit. The bytes
are encoded by the 12-layer text encoder of nari-labs/Dia-1.6B-0626 (frozen), whose input is Dia's prompt: the
speaker id 1 and a space, then the bytes; its first two outputs are dropped.

Precision as Zyphra runs it (fusealign_hub/aligner.py): the network's weights fp32 and the text encoder's bf16; on
CUDA under bf16 autocast (the waveform's standardisation, the positions and the word heads in fp32), the layers
autocast casts stored in bf16 (cast_autocast_weights), elsewhere in fp32 with the text features cast to fp32. A padded
batch scores each clip as it would alone: every mask is per sample, the refinement heads' convolutions included."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..common.tts.blocks import RMSNorm, rotate


@dataclass(frozen=True)
class Args:
    """The checkpoint's model_args (fusealign_hub/model.py FuseAlignArgs; presence_bias_init and dia_repo are read
    only by training)."""
    dim: int = 1024
    n_layers: int = 12
    n_heads: int = 16
    ffn_dim: int = 4096
    feat_dim: int = 256
    patch_window: int = 512
    patch_hop: int = 256
    n_upsample: int = 4
    text_dim: int = 1024
    rope_theta: float = 1e4
    presence_bias_init: float = 2.0
    dia_repo: str = "nari-labs/Dia-1.6B-0626"


class JointAttention(torch.nn.Module):
    def __init__(self, dim, heads, ops, dtype=None, device=None):
        super().__init__()
        self.heads = heads
        self.qkv = ops.Linear(dim, 3 * dim, bias=False, dtype=dtype, device=device)
        self.out = ops.Linear(dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x, key_mask, cos, sin):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        # True: an allowed key; a padded query still sees the valid keys (no all-masked softmax), its block output is
        # zeroed after
        out = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=key_mask)
        return self.out(out.transpose(1, 2).reshape(batch, length, dim))


class SwiGLU(torch.nn.Module):
    def __init__(self, dim, ffn_dim, ops, dtype=None, device=None):
        super().__init__()
        self.w1 = ops.Linear(dim, ffn_dim, bias=False, dtype=dtype, device=device)
        self.w3 = ops.Linear(dim, ffn_dim, bias=False, dtype=dtype, device=device)
        self.w2 = ops.Linear(ffn_dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class JointBlock(torch.nn.Module):
    def __init__(self, args: Args, ops, dtype=None, device=None):
        super().__init__()
        self.attn_norm = RMSNorm(args.dim, 1e-6, dtype=dtype, device=device)
        self.attn = JointAttention(args.dim, args.n_heads, ops, dtype=dtype, device=device)
        self.ffn_norm = RMSNorm(args.dim, 1e-6, dtype=dtype, device=device)
        self.ffn = SwiGLU(args.dim, args.ffn_dim, ops, dtype=dtype, device=device)

    def forward(self, x, key_mask, padding_mask, cos, sin):
        x = x + self.attn(self.attn_norm(x), key_mask, cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x.masked_fill(padding_mask, 0)


class RefinementHead(torch.nn.ModuleList):
    """A 1x1 projection, n_upsample transposed convolutions (x2 each) with GELU, a kernel-5 convolution, GELU, a 1x1
    one, run in order (Zyphra's nn.Sequential: the same names); every sample's frames past its length zeroed after each
    convolution, so a clip's last frames never read its batch companions' padding (Zyphra's inference deviation from
    its training code)."""

    def __init__(self, args: Args, ops, dtype=None, device=None):
        feat = args.feat_dim
        layers = [ops.Conv1d(args.dim, feat, kernel_size=1, dtype=dtype, device=device)]
        for _ in range(args.n_upsample):
            layers += [ops.ConvTranspose1d(feat, feat, kernel_size=4, stride=2, padding=1, dtype=dtype, device=device),
                       torch.nn.GELU()]
        layers += [ops.Conv1d(feat, feat, kernel_size=5, padding=2, dtype=dtype, device=device), torch.nn.GELU(),
                   ops.Conv1d(feat, feat, kernel_size=1, dtype=dtype, device=device)]
        super().__init__(layers)

    def forward(self, x, lengths):
        for layer in self:
            x = layer(x)
            if isinstance(layer, torch.nn.ConvTranspose1d):
                lengths = lengths * 2
            if not isinstance(layer, torch.nn.GELU):
                frames = torch.arange(x.shape[-1], device=x.device)
                x = x.masked_fill(frames[None, None, :] >= lengths[:, None, None], 0)
        return x


def _word_mlp(dim, out, ops, dtype, device):
    return torch.nn.Sequential(ops.Linear(dim, dim, dtype=dtype, device=device), torch.nn.GELU(),
                               ops.Linear(dim, out, dtype=dtype, device=device))


class FuseAlign(torch.nn.Module):
    def __init__(self, args: Args, ops, dtype=None, device=None):
        super().__init__()
        self.args = args
        self.audio_patch = ops.Conv1d(1, args.dim, kernel_size=args.patch_window, stride=args.patch_hop, dtype=dtype,
                                      device=device)
        self.text_proj = ops.Linear(args.text_dim, args.dim, dtype=dtype, device=device)
        self.mod_emb = torch.nn.Parameter(torch.empty(2, args.dim, dtype=dtype, device=device))
        head_dim = args.dim // args.n_heads
        # on the CPU by name (also inside a meta-device build), as Zyphra's buffer is computed before the move
        self.inv_freq = args.rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu")
                                            / head_dim)
        self.blocks = torch.nn.ModuleList(JointBlock(args, ops, dtype=dtype, device=device)
                                          for _ in range(args.n_layers))
        self.final_norm = RMSNorm(args.dim, 1e-6, dtype=dtype, device=device)
        self.start_refinement = RefinementHead(args, ops, dtype=dtype, device=device)
        self.end_refinement = RefinementHead(args, ops, dtype=dtype, device=device)
        self.start_mlp = _word_mlp(args.dim, args.feat_dim, ops, dtype, device)
        self.end_mlp = _word_mlp(args.dim, args.feat_dim, ops, dtype, device)
        self.presence_mlp = _word_mlp(args.dim, 1, ops, dtype, device)

    def _rope(self, positions):
        """(cos, sin) [B, 1, L, head_dim] float32 of the real-valued `positions` [B, L] (fractional for the text)."""
        with torch.autocast(device_type=positions.device.type, enabled=False):
            angles = positions.float().unsqueeze(-1) * self.inv_freq.to(positions.device)
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
            return angles.cos(), angles.sin()

    @staticmethod
    def _standardize(wav, lengths):
        """Each clip of the padded `wav` [B, S] at zero mean and unit deviation over its own samples, padding zero."""
        sample_mask = torch.arange(wav.shape[1], device=wav.device)[None, :] < lengths[:, None]
        with torch.autocast(device_type=wav.device.type, enabled=False):
            samples = wav.float().masked_fill(~sample_mask, 0)
            counts = lengths[:, None].float()
            mean = samples.sum(dim=1, keepdim=True) / counts
            centered = (samples - mean).masked_fill(~sample_mask, 0)
            std = (centered.square().sum(dim=1, keepdim=True) / counts).sqrt()
            return centered / (std + 1e-5)

    def forward(self, wav, wav_lengths, text_feats, text_mask, word_spans, word_mask):
        """{start_logits, end_logits [B, W, F] (F 1 ms frames), presence_logits [B, W], frame_lengths [B]} of the 16 kHz
        clips `wav` [B, S] (`wav_lengths` samples each), the encoded bytes `text_feats` [B, N - 2, text_dim]
        (`text_mask` [B, N] over Dia's prompt, its two prefix positions included) and the words, `word_spans` [B, W, 2]
        byte ranges [start, end) of the transcript (`word_mask` [B, W])."""
        audio = self.audio_patch(self._standardize(wav, wav_lengths).unsqueeze(1)).transpose(1, 2)
        audio_lengths = (wav_lengths - self.args.patch_window) // self.args.patch_hop + 1
        audio_positions = torch.arange(audio.shape[1], device=wav.device)
        audio_mask = audio_positions[None, :] < audio_lengths[:, None]

        text = self.text_proj(text_feats)
        byte_mask = text_mask[:, 2:].bool()
        byte_positions = torch.arange(text.shape[1], device=wav.device)
        text_lengths = byte_mask.sum(dim=1)
        # the bytes spread over the audio's positions: byte i at i * audio frames / (bytes - 1)
        text_scale = audio_lengths.float() / (text_lengths - 1).clamp_min(1).float()
        text_positions = (byte_positions[None, :].float() * text_scale[:, None]).masked_fill(~byte_mask, 0)
        audio_rope = audio_positions[None, :].expand(wav.shape[0], -1).float().masked_fill(~audio_mask, 0)
        cos, sin = self._rope(torch.cat((audio_rope, text_positions), dim=1))
        cos, sin = cos.to(audio.dtype), sin.to(audio.dtype)

        joint = torch.cat((audio + self.mod_emb[0], text + self.mod_emb[1]), dim=1)
        valid_mask = torch.cat((audio_mask, byte_mask), dim=1)
        padding_mask = ~valid_mask.unsqueeze(-1)
        joint = joint.masked_fill(padding_mask, 0)
        key_mask = valid_mask[:, None, None, :]
        for block in self.blocks:
            joint = block(joint, key_mask, padding_mask, cos, sin)
        joint = self.final_norm(joint).masked_fill(padding_mask, 0)
        audio_out = joint[:, :audio.shape[1]].transpose(1, 2)
        text_out = joint[:, audio.shape[1]:]

        membership = ((byte_positions[None, None, :] >= word_spans[:, :, 0, None])
                      & (byte_positions[None, None, :] < word_spans[:, :, 1, None])
                      & byte_mask[:, None, :] & word_mask[:, :, None])
        pooling = membership.to(text_out.dtype)
        pooling = pooling / pooling.sum(dim=-1, keepdim=True).clamp_min(1)
        word_vectors = torch.bmm(pooling, text_out)
        start_features = self.start_refinement(audio_out, audio_lengths)
        end_features = self.end_refinement(audio_out, audio_lengths)
        with torch.autocast(device_type=wav.device.type, enabled=False):
            word_vectors = word_vectors.float()
            start_logits = torch.einsum("bwf,bft->bwt", self.start_mlp(word_vectors), start_features.float())
            end_logits = torch.einsum("bwf,bft->bwt", self.end_mlp(word_vectors), end_features.float())
            presence_logits = self.presence_mlp(word_vectors).squeeze(-1)
        return {"start_logits": start_logits, "end_logits": end_logits, "presence_logits": presence_logits,
                "frame_lengths": audio_lengths * (2 ** self.args.n_upsample)}


def cast_autocast_weights(net: FuseAlign):
    """The weights CUDA's bf16 autocast casts on every forward stored in bf16 (the same values: autocast rounds them
    alike), half their memory and no cast per forward; the word heads, which run with autocast off, stay fp32, as do the
    norms and mod_emb."""
    fp32 = {id(layer) for mlp in (net.start_mlp, net.end_mlp, net.presence_mlp) for layer in mlp}
    for module in net.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.ConvTranspose1d)) and id(module) not in fp32:
            module.to(torch.bfloat16)


@dataclass(frozen=True)
class DiaConfig:
    """The keys of Dia's encoder_config (the checkpoint's text_encoder_config) the encoder reads."""
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_hidden_layers: int
    norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int

    @classmethod
    def of(cls, config: dict):
        """The DiaConfig of an encoder_config; raises for one this encoder does not compute (another activation, RoPE
        scaling)."""
        if config.get("hidden_act", "silu") != "silu" or config.get("rope_scaling") is not None:
            raise ValueError(f"the text encoder's config ({config}) is not Dia's: use the file the node downloads.")
        return cls(**{name: config[name] for name in cls.__dataclass_fields__})


class DiaAttention(torch.nn.Module):
    def __init__(self, config: DiaConfig, ops, dtype=None, device=None):
        super().__init__()
        hidden, head_dim = config.hidden_size, config.head_dim
        self.head_dim = head_dim
        self.q_proj = ops.Linear(hidden, config.num_attention_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.k_proj = ops.Linear(hidden, config.num_key_value_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.v_proj = ops.Linear(hidden, config.num_key_value_heads * head_dim, bias=False, dtype=dtype, device=device)
        self.o_proj = ops.Linear(config.num_attention_heads * head_dim, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x, cos, sin, mask):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, -1, self.head_dim).transpose(1, 2)
        # Dia scales its attention by 1 (no 1 / sqrt(head_dim))
        out = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=mask, scale=1.0,
                                             enable_gqa=k.shape[1] != q.shape[1])
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1))


class DiaMLP(torch.nn.Module):
    def __init__(self, config: DiaConfig, ops, dtype=None, device=None):
        super().__init__()
        self.gate_up_proj = ops.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False, dtype=dtype,
                                       device=device)
        self.down_proj = ops.Linear(config.intermediate_size, config.hidden_size, bias=False, dtype=dtype,
                                    device=device)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(up * F.silu(gate))


class DiaLayer(torch.nn.Module):
    def __init__(self, config: DiaConfig, ops, dtype=None, device=None):
        super().__init__()
        self.pre_sa_norm = RMSNorm(config.hidden_size, config.norm_eps, dtype=dtype, device=device)
        self.self_attention = DiaAttention(config, ops, dtype=dtype, device=device)
        self.post_sa_norm = RMSNorm(config.hidden_size, config.norm_eps, dtype=dtype, device=device)
        self.mlp = DiaMLP(config, ops, dtype=dtype, device=device)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attention(self.pre_sa_norm(x), cos, sin, mask)
        return x + self.mlp(self.post_sa_norm(x))


class TextEncoder(torch.nn.Module):
    """Dia's text encoder (its released tensors' names, `model.encoder.` stripped), frozen; computes in its weights'
    dtype (bf16 as released)."""

    def __init__(self, config: DiaConfig, ops, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.embedding = ops.Embedding(config.vocab_size, config.hidden_size, dtype=dtype, device=device)
        self.layers = torch.nn.ModuleList(DiaLayer(config, ops, dtype=dtype, device=device)
                                          for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.norm_eps, dtype=dtype, device=device)
        head_dim = config.head_dim
        self.inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu")
                                                     / head_dim))

    def forward(self, ids, mask):
        """The features [B, N - 2, hidden] of Dia's prompts `ids` [B, N] (right-padded; `mask` [B, N] True on the
        tokens), without the two prefix positions."""
        if ids.shape[-1] > self.config.max_position_embeddings:
            raise ValueError(f"Dia's text encoder reads at most {self.config.max_position_embeddings} tokens with its "
                             f"prefix; got {ids.shape[-1]}.")
        h = self.embedding(ids)
        # right padding: positions from 0 on every row; a padded key is masked, none when nothing is padded
        positions = torch.arange(ids.shape[-1], device=ids.device)[None, :]
        # the frequencies rounded to the weights' dtype: Zyphra's DiaTextEncoder casts the whole encoder to bf16, its
        # RoPE buffer included, and FuseAlign learnt from those features
        freqs = positions[..., None].float() * self.inv_freq.to(h.dtype).to(device=ids.device, dtype=torch.float32)
        angles = torch.cat((freqs, freqs), dim=-1)
        cos, sin = angles.cos().to(h.dtype), angles.sin().to(h.dtype)
        attn_mask = None if bool(mask.all()) else mask.bool()[:, None, None, :]
        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask)
        return self.norm(h)[:, 2:]
