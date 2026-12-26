# Derived from OpenImagingLab/FlashVSR_Plus (commit b515ffc): models/dit.py (FlashVSRDiT.forward_stream),
# models/blocks.py (DiTBlock.forward_stream, OutputHead), models/embeddings.py (sinusoidal_embedding_1d),
# models/conditioning.py (CausalConv3d, ChannelRMSNorm, PixelUnshuffle3D, LQProjection.stream_forward),
# inference/runners/stream.py (_project_lq_chunk), Apache-2.0 (models/flashvsr_plus/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The FlashVSR+ DiT as the stream runs it: one chunk of four latent frames per call, each layer's KV cache carried
from the chunk before. Its Linear, Conv3d and LayerNorm layers come from the `operations` core picks for the file
(int8 ConvRot block linears on core's int8 kernels; the rest computing in the model dtype), the parameter names are
the official checkpoint's. The LQ projection (the upscaled frames -> the condition added before block 0) is
`LQ_proj_in`, loaded from its own file.

A layer's cache lives on the GPU, or, for the layers `KVStore` offloads, in pinned host buffers it allocates once per
layer and reuses for every chunk (copied in on a side stream, waited for before the layer runs)."""
import math
import typing

import torch
import torch.nn.functional as F

from . import config
from .attention import CrossAttention, SelfAttention, rope_tables


def sinusoidal_embedding(dim, position):
    """[N, dim]: cos | sin of position x 10000^(-i / (dim/2)), computed in float64 and cast to position's dtype."""
    frequencies = torch.outer(position.to(torch.float64).flatten(),
                              torch.pow(10000.0, -torch.arange(dim // 2, device=position.device, dtype=torch.float64)
                                        / (dim // 2)))
    return torch.cat((frequencies.cos(), frequencies.sin()), dim=-1).to(position.dtype)


class Block(torch.nn.Module):
    def __init__(self, shape, sliding, operations, dtype=None, device=None):
        super().__init__()
        dim = shape.dim
        self.norm1 = operations.LayerNorm(dim, eps=shape.eps, elementwise_affine=False, dtype=dtype, device=device)
        self.norm2 = operations.LayerNorm(dim, eps=shape.eps, elementwise_affine=False, dtype=dtype, device=device)
        self.norm3 = operations.LayerNorm(dim, eps=shape.eps, dtype=dtype, device=device)
        self.self_attn = SelfAttention(dim, shape.num_heads, shape.eps, sliding, operations, dtype=dtype, device=device)
        self.cross_attn = CrossAttention(dim, shape.num_heads, shape.eps, operations, dtype=dtype, device=device)
        self.ffn = torch.nn.Sequential(operations.Linear(dim, shape.ffn_dim, dtype=dtype, device=device),
                                       torch.nn.GELU(approximate="tanh"),
                                       operations.Linear(shape.ffn_dim, dim, dtype=dtype, device=device))
        self.modulation = torch.nn.Parameter(torch.empty(1, 6, dim, dtype=dtype, device=device))

    def forward(self, x, context_kv, time_modulation, shape, rope, cache, write_cache, ffn_tokens):
        """`ffn_tokens`: the FFN runs on slabs of at most this many tokens (its [tokens, 8960] activation is the
        largest transient); None: all at once. The same result either way."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=time_modulation.dtype, device=time_modulation.device) + time_modulation).chunk(6, dim=1)
        attention, next_cache = self.self_attn(self.norm1(x) * (1 + scale_msa) + shift_msa, shape, rope, cache,
                                               write_cache)
        x = x + gate_msa * attention
        del attention
        x = x + self.cross_attn(self.norm3(x), context_kv)
        if ffn_tokens is None or x.shape[1] <= ffn_tokens:
            return x + gate_mlp * self.ffn(self.norm2(x) * (1 + scale_mlp) + shift_mlp), next_cache
        out = torch.empty_like(x)
        for start in range(0, x.shape[1], ffn_tokens):
            part = x[:, start:start + ffn_tokens]
            out[:, start:start + ffn_tokens] = part + gate_mlp * self.ffn(self.norm2(part) * (1 + scale_mlp) + shift_mlp)
        return out, next_cache


class Head(torch.nn.Module):
    def __init__(self, shape, operations, dtype=None, device=None):
        super().__init__()
        self.norm = operations.LayerNorm(shape.dim, eps=shape.eps, elementwise_affine=False, dtype=dtype, device=device)
        self.proj = operations.Linear(shape.dim, shape.out_channels * math.prod(config.PATCH), dtype=dtype,
                                      device=device)
        self.modulation = torch.nn.Parameter(torch.empty(1, 2, shape.dim, dtype=dtype, device=device))

    def forward(self, x, time_embedding):
        shift, scale = (self.modulation.to(dtype=time_embedding.dtype, device=time_embedding.device)
                        + time_embedding[:, None]).chunk(2, dim=1)
        return self.proj(self.norm(x) * (1 + scale) + shift)


class CausalConv3d(torch.nn.Module):
    """A Conv3d padded causally in time (2 x the temporal padding in front, replicated) and spatially (replicated);
    `cache`: the last input frames of the call before, used instead of that much front padding."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        pt, ph, pw = conv.padding
        conv.padding = (0, 0, 0)
        self.front, self.spatial = 2 * pt, (pw, pw, ph, ph)

    def forward(self, x, cache):
        front = self.front
        if cache is not None:
            x = torch.cat((cache.to(device=x.device, dtype=x.dtype), x), dim=2)
            front = max(0, front - cache.shape[2])
        return self.conv(F.pad(x, (*self.spatial, front, 0), mode="replicate"))


class ChannelRMSNorm(torch.nn.Module):
    """x / its channel norm x sqrt(channels) x weight [C, 1, 1, 1] (the official checkpoint's shape)."""

    def __init__(self, channels, dtype=None, device=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(channels, 1, 1, 1, dtype=dtype, device=device))

    def forward(self, x):
        return F.normalize(x, dim=1) * math.sqrt(x.shape[1]) * self.weight.to(dtype=x.dtype, device=x.device)


class LQProjection(torch.nn.Module):
    """The upscaled frames -> the condition tokens of block 0, four frames per latent frame, with the two causal
    convs' caches carried between calls (`reset` before a clip). The first call takes the first frame alone (as
    its four, the official warm-up) and returns None; each later call takes four frames and returns one latent
    frame's tokens."""

    def __init__(self, shape, operations, dtype=None, device=None):
        super().__init__()
        factor = shape.lq_spatial_factor
        self.factor = factor
        conv = dict(kernel_size=(4, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1), dtype=dtype, device=device)
        self.conv1 = operations.Conv3d(3 * factor * factor, shape.lq_hidden, **conv)
        self.conv2 = operations.Conv3d(shape.lq_hidden, shape.lq_hidden_2, **conv)
        self.norm1 = ChannelRMSNorm(shape.lq_hidden, dtype=dtype, device=device)
        self.norm2 = ChannelRMSNorm(shape.lq_hidden_2, dtype=dtype, device=device)
        self.linear_layers = torch.nn.ModuleList(operations.Linear(shape.lq_hidden_2, shape.dim, dtype=dtype,
                                                                   device=device)
                                                 for _ in range(shape.lq_injection_layers))
        self._convs = (CausalConv3d(self.conv1), CausalConv3d(self.conv2))
        self.reset()

    def reset(self):
        self._cache1 = self._cache2 = None
        self._calls = 0

    def _unshuffle(self, x):
        batch, channels, frames, height, width = x.shape
        f = self.factor
        x = x.view(batch, channels, frames, height // f, f, width // f, f)
        return x.permute(0, 1, 4, 6, 2, 3, 5).reshape(batch, channels * f * f, frames, height // f, width // f)

    def forward(self, clip):
        """clip [B, 3, F, H, W] in -1..1 (1 frame on the first call, else 4): None, or [tokens, dim] of block 0."""
        if self._calls == 0:
            clip = torch.cat((clip[:, :, :1].expand(-1, -1, 3, -1, -1), clip), dim=2)
        x = self._unshuffle(clip)
        next_cache1 = x[:, :, -2:].clone()
        x = F.silu(self.norm1(self._convs[0](x, self._cache1)))
        self._cache1 = next_cache1
        next_cache2 = x[:, :, -2:].clone()
        if self._calls == 0:
            self._cache2, self._calls = next_cache2, 1
            return None
        x = F.silu(self.norm2(self._convs[1](x, self._cache2)))
        self._cache2 = next_cache2
        self._calls += 1
        tokens = x.permute(0, 2, 3, 4, 1).flatten(1, 3)
        return self.linear_layers[0](tokens)


class KVStore:
    """The layers' KV caches between chunks. A layer in `offload` keeps its cache in pinned host buffers allocated
    for it once (again only if the cache's shape changes, which happens once, after the first chunk), filled on a
    copy stream after the layer runs and read back when it runs next; the others keep theirs on the GPU."""

    def __init__(self, layers, offload, device):
        self.caches = [None] * layers
        self.offload = frozenset(offload)
        self._host = {}
        self._ready = {}
        self._stream = torch.cuda.Stream(device=device) if self.offload and device.type == "cuda" else None

    def get(self, index):
        event = self._ready.pop(index, None)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)
        return self.caches[index]

    def put(self, index, cache):
        if cache is None or index not in self.offload:
            self.caches[index] = cache
            return
        buffers = self._host.get(index)
        if buffers is None or buffers[0].shape != cache[0].shape:
            buffers = tuple(torch.empty(value.shape, dtype=value.dtype, pin_memory=self._stream is not None)
                            for value in cache)
            self._host[index] = buffers
        if self._stream is None:
            for buffer, value in zip(buffers, cache):
                buffer.copy_(value)
        else:
            # the copy waits for the layer's work; the buffers are free to overwrite, as the layer has read them
            # (its H2D copy was enqueued on the compute stream before this)
            self._stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._stream):
                for buffer, value in zip(buffers, cache):
                    value.record_stream(self._stream)
                    buffer.copy_(value, non_blocking=True)
                self._ready[index] = self._stream.record_event()
        self.caches[index] = buffers

    def host_bytes(self):
        return sum(buffer.numel() * buffer.element_size() for buffers in self._host.values() for buffer in buffers)


class FlashVSRDiT(torch.nn.Module):
    def __init__(self, mode, operations, shape=config.DIT, dtype=None, device=None):
        super().__init__()
        self.shape = shape
        dim = shape.dim
        self.patch_embedding = operations.Conv3d(shape.in_channels, dim, kernel_size=config.PATCH,
                                                 stride=config.PATCH, dtype=dtype, device=device)
        self.text_embedding = torch.nn.Sequential(operations.Linear(shape.text_dim, dim, dtype=dtype, device=device),
                                                  torch.nn.GELU(approximate="tanh"),
                                                  operations.Linear(dim, dim, dtype=dtype, device=device))
        self.time_embedding = torch.nn.Sequential(operations.Linear(shape.freq_dim, dim, dtype=dtype, device=device),
                                                  torch.nn.SiLU(),
                                                  operations.Linear(dim, dim, dtype=dtype, device=device))
        self.time_projection = torch.nn.Sequential(torch.nn.SiLU(),
                                                   operations.Linear(dim, dim * 6, dtype=dtype, device=device))
        sliding = config.sliding_layers(mode)
        self.sliding = sliding
        self.blocks = torch.nn.ModuleList(Block(shape, index in sliding, operations, dtype=dtype, device=device)
                                          for index in range(shape.num_layers))
        self.head = Head(shape, operations, dtype=dtype, device=device)
        self.LQ_proj_in = LQProjection(shape, operations, dtype=dtype, device=device)

    def prepare(self, context, dtype):
        """What every chunk of a run shares: (the timestep's embedding, its six modulations, each block's context
        K / V), from the fixed prompt embedding `context` [B, tokens, 4096]."""
        device = context.device
        timestep = torch.full((context.shape[0],), config.TIMESTEP, dtype=dtype, device=device)
        time_embedding = self.time_embedding(sinusoidal_embedding(self.shape.freq_dim, timestep).to(dtype))
        time_modulation = self.time_projection(time_embedding).unflatten(1, (6, self.shape.dim))
        embedded = self.text_embedding(context.to(dtype))
        return time_embedding, time_modulation, [typing.cast(Block, block).cross_attn.context_kv(embedded)
                                                 for block in self.blocks]

    def forward_chunk(self, x, condition, shared, store, chunk_index, write_cache, ffn_tokens=None):
        """The flow prediction [B, 16, 4, h, w] of one chunk's noise `x`, with block 0's LQ `condition` [B, tokens,
        dim]; `store` (KVStore) holds the layers' caches, read and replaced here."""
        time_embedding, time_modulation, context_kv = shared
        x = self.patch_embedding(x)
        shape = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        rope = rope_tables(shape, self.shape.dim // self.shape.num_heads, x.device,
                           config.CHUNK_LATENTS * chunk_index)
        for index, block in enumerate(self.blocks):
            if index == 0:
                x = x + condition.to(device=x.device, dtype=x.dtype)
            x, cache = block(x, context_kv[index], time_modulation, shape, rope, store.get(index), write_cache,
                             ffn_tokens)
            store.put(index, cache)
        return self._unpatchify(self.head(x, time_embedding), shape)

    def _unpatchify(self, x, shape):
        frames, height, width = shape
        pt, ph, pw = config.PATCH
        channels = self.shape.out_channels
        x = x.view(x.shape[0], frames, height, width, pt, ph, pw, channels)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(x.shape[0], channels, frames * pt, height * ph, width * pw)
