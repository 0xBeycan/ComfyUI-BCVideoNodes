"""The sampler's reusing pose-branch cache (models/wan_animate2/pose_cache.py) against core's PoseBranchCache
(comfy/ldm/wan/model_animate2.py), driven as core's WanAnimate2Model.forward_orig drives it (select at a forward's
start, put per block on the first step, take / prefetch on the later ones) and as the sampler's chunks end (core's
node frees its cache, the sampler recycles this one), on the CPU:

- every stored value and every read equal core's bit for bit, at the default dtype, int8 and int4, over chunks of
  one length and of another;
- the buffers are allocated and pinned once and written again by every later chunk; a chunk of another length frees
  the idle ones first; core's memory-pressure eviction unpins an evicted slot's; free unpins every buffer once;
- with a data stream, the write in flight is waited for before the next write, a read, a forward's select, recycle
  and free, its source held until then, and the copy is queued after the compute stream; recycle and free also
  drain the data stream (core's reads) before a buffer is reused or unpinned.

Pinning is core's pin_memory, which pins nothing on the CPU: the tests replace it (and unpin_memory) with a record
that says pinned. The streams are stand-ins with a log, set through get_data_stream and current_stream.
"""

import comfy.ldm.wan.model_animate2 as core
import comfy.model_management as mm
import pytest
import torch

from sampler_fakes import pose_cache

CPU = torch.device("cpu")
BLOCKS, DIM = 3, 64
DTYPES = ("default", "int8", "int4")


def block_inputs(chunk, tokens=12):
    """A chunk's pose-branch block inputs (x_pose[:1] per block) and its pose key, as forward_orig hands them."""
    g = torch.Generator().manual_seed(chunk)
    key = torch.randn(1, 16, 2, 2, 2, generator=g)
    return key, [torch.randn(1, tokens, DIM, generator=g) * (1 + 40 * (i == 1)) for i in range(BLOCKS)]


def fill(cache, key, inputs):
    """A first step: select, then put per block."""
    cache.select(key)
    for i, t in enumerate(inputs):
        cache.put(i, t)


def reads(cache):
    """A later step: the cache's reads, as forward_orig takes them (take, then the next block's prefetch)."""
    out = []
    for i in range(BLOCKS):
        out.append(cache.take(i, CPU, torch.float32, 1))
        cache.prefetch(i + 1, CPU, torch.float32)
    return out


def stored(cache):
    """The slot's stored blocks and their params' scales."""
    slot = cache.slot
    return [(slot["blocks"][i], None if slot["params"][i] is None else slot["params"][i].scale) for i in range(BLOCKS)]


class Pins:
    """core's pin_memory and unpin_memory replaced: every buffer pinned, each call recorded by data pointer."""

    def __init__(self, monkeypatch, log=None):
        self.pinned, self.unpinned, self.log = [], [], log
        monkeypatch.setattr(mm, "pin_memory", self.pin)
        monkeypatch.setattr(mm, "unpin_memory", self.unpin)

    def pin(self, tensor, evict_active=True):
        self.pinned.append(tensor.data_ptr())
        return True

    def unpin(self, tensor):
        self.unpinned.append(tensor.data_ptr())
        if self.log is not None:
            self.log.append("unpin")
        return True


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_value_stored_and_read_is_cores(dtype):
    ours, theirs = pose_cache.reusing_pose_cache(CPU, dtype), core.PoseBranchCache(store_device=CPU, dtype=dtype)
    for chunk, tokens in ((0, 12), (1, 12), (2, 8)):  # the last chunk shorter, as last_chunk fit makes it
        key, inputs = block_inputs(chunk, tokens)
        for cache in (ours, theirs):
            fill(cache, key, inputs)
            assert cache.filled(BLOCKS)
            cache.select(key)  # the next step: a hit
            assert cache.filled(BLOCKS)
        for (a, sa), (b, sb) in zip(stored(ours), stored(theirs)):
            assert a.dtype == b.dtype and torch.equal(a, b)
            assert (sa is None) == (sb is None) and (sa is None or torch.equal(sa, sb))
        for a, b in zip(reads(ours), reads(theirs)):
            assert torch.equal(a, b)
        theirs.free()  # core's node, at the end of each sampling run
        ours.recycle()  # the sampler, at the same point
    ours.free()


def test_every_chunk_writes_into_the_buffers_the_first_pinned(monkeypatch):
    pins = Pins(monkeypatch)
    cache = pose_cache.reusing_pose_cache(CPU, "int8")
    ptrs = []
    for chunk in range(3):
        key, inputs = block_inputs(chunk)
        fill(cache, key, inputs)
        ptrs.append(sorted(t.data_ptr() for pair in stored(cache) for t in pair))
        cache.recycle()
    assert len(ptrs[0]) == 2 * BLOCKS  # int8: the data and the scale of each block
    assert ptrs[0] == ptrs[1] == ptrs[2]
    assert sorted(pins.pinned) == ptrs[0] and pins.unpinned == []  # pinned once, held between chunks
    assert cache.slots == [] and cache.slot is None
    cache.free()
    assert sorted(pins.unpinned) == ptrs[0]  # every buffer unpinned once, at the end of the run
    assert cache.pool == {}


def test_a_chunk_of_another_length_frees_the_idle_buffers_first(monkeypatch):
    pins = Pins(monkeypatch)
    cache = pose_cache.reusing_pose_cache(CPU, "default")
    fill(cache, *block_inputs(0, tokens=12))
    first = sorted(t.data_ptr() for t, _ in stored(cache))
    cache.recycle()
    key, inputs = block_inputs(1, tokens=8)
    cache.select(key)
    cache.put(0, inputs[0])
    assert sorted(pins.unpinned) == first  # the 12-token buffers went before the first 8-token one was made
    assert cache.pool == {}
    for i in range(1, BLOCKS):
        cache.put(i, inputs[i])
    assert all(torch.equal(t, x) for (t, _), x in zip(stored(cache), inputs))
    cache.free()
    assert sorted(pins.unpinned) == sorted(pins.pinned)  # each once
    assert len(set(pins.pinned)) == len(pins.pinned) == 2 * BLOCKS


def test_a_slot_evicted_under_memory_pressure_is_unpinned_not_pooled(monkeypatch):
    """Context windows: one slot per window within a chunk; core's select evicts the oldest when the host runs low."""
    pins = Pins(monkeypatch)
    monkeypatch.setattr(mm, "get_free_memory", lambda dev=None, torch_free_too=False: 0)
    cache = pose_cache.reusing_pose_cache(CPU, "default")
    fill(cache, *block_inputs(0))
    window_a = sorted(t.data_ptr() for t, _ in stored(cache))
    fill(cache, *block_inputs(1))  # the next window: core evicts window a's slot first
    assert sorted(pins.unpinned) == window_a
    assert len(cache.slots) == 1 and cache.pool == {}
    cache.free()
    assert sorted(pins.unpinned) == sorted(pins.pinned)


class Event:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def synchronize(self):
        self.log.append("land " + self.name)


class Stream:
    """A data stream: its context is where a copy runs; each event it records is named by the write's order."""

    def __init__(self, log):
        self.log, self.events = log, 0

    def wait_stream(self, other):
        self.log.append("after " + other)

    def __enter__(self):
        self.log.append("copy")

    def __exit__(self, *exc):
        return False

    def record_event(self):
        self.events += 1
        self.log.append("record w{}".format(self.events))
        return Event(self.log, "w{}".format(self.events))

    def synchronize(self):  # every copy queued on it, core's reads too
        self.log.append("drain")


@pytest.fixture
def streamed(monkeypatch):
    """A cache whose writes go through a logged data stream, queued after a logged compute stream."""
    log = []
    stream = Stream(log)
    monkeypatch.setattr(mm, "get_data_stream", lambda device: stream)
    monkeypatch.setattr(mm, "current_stream", lambda device: "compute")
    Pins(monkeypatch, log)
    return pose_cache.reusing_pose_cache(CPU, "int8"), log


def test_a_write_runs_on_the_data_stream_after_the_compute_and_holds_its_source(streamed):
    cache, log = streamed
    key, inputs = block_inputs(0)
    cache.select(key)
    cache.put(0, inputs[0])
    # the copy of the quantized data and of its scale, after the compute queued so far, as one write
    assert log == ["after compute", "copy", "copy", "record w1"]
    held = cache.landing[1]
    assert len(held) == 2 and held[0].dtype == torch.int8  # its sources: the quantized data and its scale
    log.clear()
    cache.put(1, inputs[1])
    assert log == ["land w1", "after compute", "copy", "copy", "record w2"]  # one write in flight


@pytest.mark.parametrize("step", ["select", "take", "prefetch", "recycle", "free"])
def test_nothing_reads_reuses_or_unpins_a_buffer_before_its_write_has_landed(streamed, step):
    cache, log = streamed
    key, inputs = block_inputs(0)
    fill(cache, key, inputs)
    log.clear()
    {"select": lambda: cache.select(key), "take": lambda: cache.take(0, CPU, torch.float32, 1),
     "prefetch": lambda: cache.prefetch(1, CPU, torch.float32), "recycle": cache.recycle, "free": cache.free}[step]()
    assert log[:1] == ["land w{}".format(BLOCKS)]
    assert cache.landing is None
    if step in ("recycle", "free"):  # the data stream drained before a buffer is reused or unpinned
        assert log[1] == "drain"
    if step == "free":
        assert log[-2 * BLOCKS:] == ["unpin"] * 2 * BLOCKS and log.count("unpin") == 2 * BLOCKS
