"""The key/value cache of a TTS engine's language model: every attention layer's keys and values in one buffer
allocated once, at fixed addresses, so a step captured as a CUDA graph keeps reading and writing the same memory.

A model whose layers are not all attention layers (ZONOS3-Mini: 2 of 11) gives the cache only as many layers as it
has attention layers and passes each one's slot as `layer`. `free()` drops the buffer when ComfyUI evicts the model
(ComfyUI neither counts nor moves it) and `restore()` allocates it again, at new addresses: a captured graph is
captured again after it."""
import torch


class KVCache:
    """Keys and values [batch, kv_heads, capacity, head_dim] per layer slot, zeroed when allocated, so a masked-out
    position never holds a NaN that would leak through a zero attention weight."""

    def __init__(self, layers: int, batch: int, kv_heads: int, head_dim: int, capacity: int,
                 device: torch.device | str | None, dtype: torch.dtype):
        self.shape = (2, layers, batch, kv_heads, capacity, head_dim)
        self.capacity = capacity
        self.device = device
        self.dtype = dtype
        self.buffer: torch.Tensor | None = None
        self.length = 0
        self.restore()

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor,
               pos: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes k, v [batch, kv_heads, n, head_dim] into slot `layer` at positions pos..pos+n-1, in place, and
        returns the slot's keys and values to attend to: with an int `pos` the valid prefix (positions
        0..pos+n-1, a view) and `length` set to pos+n; with a tensor `pos` (a 0-d long tensor, as a captured step
        holds it) the whole capacity, which the caller masks, and `length` is the caller's to set (a replayed graph
        runs no Python), as reorder() reads it."""
        if self.buffer is None:
            raise RuntimeError("the KV cache was freed (ComfyUI evicted its model): restore() it before a step")
        keys, values = self.buffer[0, layer], self.buffer[1, layer]
        n = k.shape[2]
        if isinstance(pos, torch.Tensor):
            index = pos + torch.arange(n, device=pos.device)
            keys.index_copy_(2, index, k)
            values.index_copy_(2, index, v)
            return keys, values
        end = pos + n
        if end > self.capacity:
            raise ValueError(f"the KV cache holds {self.capacity} positions and positions {pos}..{end - 1} were "
                             f"written: build it with a larger capacity")
        keys[:, :, pos:end].copy_(k)
        values[:, :, pos:end].copy_(v)
        self.length = end
        return keys[:, :, :end], values[:, :, :end]

    def reset(self):
        """Empties the cache for a new line; the buffer stays where it is (old values are overwritten before they
        are read, or masked)."""
        self.length = 0

    def free(self):
        """Drops the buffer (ComfyUI evicted the model)."""
        self.buffer = None
        self.length = 0

    def restore(self):
        """Allocates the buffer again, zeroed and empty, when it was freed; a cache that holds it keeps it."""
        if self.buffer is None:
            self.buffer = torch.zeros(self.shape, device=self.device, dtype=self.dtype)
            self.length = 0

    def nbytes(self) -> int:
        """The bytes the buffer takes on its device: 0 once freed."""
        return 0 if self.buffer is None else self.buffer.nbytes

    def reorder(self, index: torch.Tensor):
        """Reorders the batch rows of the valid positions in place (beam search: row i takes row index[i])."""
        if self.buffer is None:
            raise RuntimeError("the KV cache was freed (ComfyUI evicted its model): restore() it before a step")
        valid = self.buffer[:, :, :, :, :self.length]
        valid.copy_(valid.index_select(2, index))
