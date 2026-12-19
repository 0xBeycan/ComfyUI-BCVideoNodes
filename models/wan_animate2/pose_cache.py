"""Wan Animate 2's pose-branch cache with its host buffers kept from chunk to chunk (the sampler swaps it
in for core's whenever the model carries WanAnimate2Cache with device cpu).

Core's WanAnimate2Cache node puts a PoseBranchCache (comfy/ldm/wan/model_animate2.py) in the model's
transformer_options as "animate2_cache": the first step of a sampling run stores the pose branch's
40 block inputs (~29.5 GB at 720p in bf16), the later steps read them back. Core copies each block to
the CPU synchronously, into memory allocated for it, then pins that memory; its node frees the whole
cache when the sampling run ends (ON_CLEANUP). The long-video loop samples every chunk as a run of its
own, so every chunk allocates, first-touches and pins the whole cache again while the GPU waits.

The cache made here is core's class with the writes changed, nothing it reads:

- each stored tensor (a block input; under int8 / int4 the quantized data and its params' tensors)
  goes into a host buffer of its shape and dtype, allocated and pinned (core's pin_memory) once and
  reused by every later chunk of the run: recycle(), at the end of each chunk's sampling, hands the
  slots' buffers to the pool; a buffer of a shape the pool lacks is allocated, and the idle ones of
  other shapes (a chunk of another length) are freed first; free(), at the end of the run, unpins and
  drops them all.
- the copy runs non-blocking on the device's data stream (the one core's prefetch reads on), after
  the compute queued before it, with one write in flight: the next write, select (a forward's start),
  take and prefetch first wait for it, so a source stays alive until its copy has landed and nothing
  reads a buffer before it has. Before a buffer is reused or unpinned (recycle, free, core's eviction)
  the data stream is drained too: core's reads run on it. One write in flight as core's HostWriter and
  SeedVR VAE: record_stream would grow cudaMallocAsync's pool instead.

The bytes stored are core's, so every read gives core's value bit for bit. Under context windows the
idle pool counts as used memory to core's slot eviction, so on a short host RAM a window's slot can be
evicted (and its pose branch run again) where core would keep it.

comfy.* is imported inside the functions that use it.
"""

import dataclasses
from typing import Any, cast

import torch


def reusing_pose_cache(store_device, dtype):
    """Core's PoseBranchCache on `store_device` (the CPU) in `dtype` ("default", "int8" or "int4"),
    its host buffers reused from chunk to chunk (the module docstring)."""
    return _cache_class()(store_device=store_device, dtype=dtype)


_CLASS = []  # the class, made on first use: it subclasses core's, which is imported only then


def _cache_class():
    if not _CLASS:
        _CLASS.append(_make_class())
    return _CLASS[0]


def _tensor_fields(params):
    """The names of a quantized entry's params fields that hold tensors (its scales)."""
    return [f.name for f in dataclasses.fields(params) if isinstance(getattr(params, f.name), torch.Tensor)]


def _make_class():
    import comfy.ldm.wan.model_animate2 as core
    import comfy.model_management as mm

    class ReusingPoseBranchCache(core.PoseBranchCache):
        def __init__(self, store_device=None, dtype="default"):
            super().__init__(store_device=store_device, dtype=dtype)
            self.pool = {}  # (shape, dtype) -> the idle (buffer, pinned) of that shape
            self.landing = None  # (event, sources) of the write in flight
            self.stream = None  # the data stream the writes ran on, which core's reads run on too
            self.owned = {}  # id(slot) -> the (buffer, pinned) the slot's entries are stored in

        def land(self):
            """Wait for the write in flight, then let its sources go."""
            if self.landing is not None:
                self.landing[0].synchronize()
                self.landing = None

        def select(self, k, create=True):
            self.land()
            return super().select(k, create)

        def prefetch(self, i, device, dtype):
            self.land()
            super().prefetch(i, device, dtype)

        def take(self, i, device, dtype, batch_size):
            self.land()
            return super().take(i, device, dtype, batch_size)

        def put(self, i, t):
            if self.slot is None:
                raise RuntimeError("PoseBranchCache.put before select: core's forward selects the pose's slot first.")
            slot = cast(dict[str, Any], self.slot)
            if self.dtype in ("int8", "int4"):
                slot["shape"] = t.shape
            t, params = core.quantize_cache(t, self.dtype)
            self.land()
            stream = self.stream = mm.get_data_stream(t.device)  # None without streams (the CPU)
            if stream is not None:
                compute = mm.current_stream(t.device)
                if compute is not None:
                    stream.wait_stream(compute)  # the copy reads what the compute queued so far wrote
            sources = [t]
            owned = self.owned.setdefault(id(slot), [])
            slot["blocks"][i] = self._write(t, stream, owned)
            if params is not None:
                fields = _tensor_fields(params)
                sources += [getattr(params, name) for name in fields]
                params = dataclasses.replace(params, **{name: self._write(getattr(params, name), stream, owned) for name in fields})
            slot["params"][i] = params
            if stream is not None:
                self.landing = (stream.record_event(), sources)

        def _write(self, src, stream, owned):
            """`src` copied into a host buffer of its shape and dtype, on `stream` (None: here and now); the buffer
            added to `owned`, its slot's."""
            buffer, pinned = self._buffer(tuple(src.shape), src.dtype)
            owned.append((buffer, pinned))
            if stream is None:
                buffer.copy_(src)
            else:
                context = stream.as_context(stream) if hasattr(stream, "as_context") else stream
                with context:
                    # into pageable memory a copy is blocking: non_blocking only where it is pinned
                    buffer.copy_(src, non_blocking=pinned)
            return buffer

        def _buffer(self, shape, dtype):
            idle = self.pool.get((shape, dtype))
            if idle:
                return idle.pop()
            self._release_pool()  # the idle buffers are of other shapes: no later write of this run takes them
            buffer = torch.empty(shape, dtype=dtype, device=self.store_device)
            return buffer, mm.pin_memory(buffer, evict_active=False)

        def _release_pool(self):
            for idle in self.pool.values():
                for buffer, pinned in idle:
                    if pinned:
                        mm.unpin_memory(buffer)
            self.pool = {}

        def _quiet(self):
            """Every copy in flight landed: the write, and core's reads, also those take already handed on (the
            data stream), before a buffer is reused or unpinned."""
            self.land()
            if self.stream is not None:
                self.stream.synchronize()
            for _, stream in self._pending.values():
                if stream is not None:
                    stream.synchronize()
            self._pending = {}

        def recycle(self):
            """The end of a chunk's sampling: every slot's buffers back to the pool, once every copy in flight has
            landed; the device staging buffers go, as core's free drops them."""
            self._quiet()
            for s in self.slots:
                for buffer, pinned in self.owned.pop(id(s), ()):
                    self.pool.setdefault((tuple(buffer.shape), buffer.dtype), []).append((buffer, pinned))
            self.slots = []
            self.slot = None
            self._staging = {}

        def _free_slot(self, s):
            """A slot dropped (core's eviction when the host runs low, or free): its buffers unpinned, not pooled."""
            self._quiet()
            super()._free_slot(s)
            for buffer, pinned in self.owned.pop(id(s), ()):
                if pinned:
                    mm.unpin_memory(buffer)

        def free(self):
            """The end of the run: every buffer unpinned and dropped, the pool's too."""
            self._quiet()
            super().free()
            self._release_pool()

    return ReusingPoseBranchCache
