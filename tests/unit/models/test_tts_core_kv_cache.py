"""The TTS core's KV cache (models/common/tts/kv_cache.py): attention over keys and values written step by step equals
causal attention over the whole sequence, with an int position (the valid prefix) and with a tensor position (the
whole capacity, masked, as a CUDA-graph step runs it); the buffer keeps its address across updates, resets and
restores; free and restore; beam reorder; the slots of a model whose attention layers are a few of its layers.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_kv_cache.py
"""
import pytest
import torch
import torch.nn.functional as F

from names import Names, refs

tts_core = Names("tts_core", {**refs("models.common.tts.kv_cache", "KVCache")})

BATCH, HEADS, KV_HEADS, DIM, CAPACITY = 2, 4, 2, 8, 16


def sequence(seed, length, heads=KV_HEADS):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH, heads, length, DIM, generator=generator)


def cache(layers=1):
    return tts_core.KVCache(layers, BATCH, KV_HEADS, DIM, CAPACITY, "cpu", torch.float32)


def full_attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)


@pytest.mark.parametrize("graphed", [False, True])
def test_step_by_step_attention_equals_attention_over_the_whole_sequence(graphed):
    length, prompt = 11, 5
    q, k, v = sequence(0, length, HEADS), sequence(1, length), sequence(2, length)
    expected = full_attention(q, k, v)
    kv = cache()
    keys, values = kv.update(0, k[:, :, :prompt], v[:, :, :prompt], 0)
    steps = [full_attention(q[:, :, :prompt], keys, values)]
    for t in range(prompt, length):
        pos = torch.tensor(t) if graphed else t
        keys, values = kv.update(0, k[:, :, t:t + 1], v[:, :, t:t + 1], pos)
        visible = (torch.arange(CAPACITY) <= t).view(1, -1) if graphed else None  # SDPA wants a 2-D mask or more
        steps.append(F.scaled_dot_product_attention(q[:, :, t:t + 1], keys, values, attn_mask=visible,
                                                    enable_gqa=True))
    torch.testing.assert_close(torch.cat(steps, dim=2), expected, rtol=1e-6, atol=1e-6)


def test_an_int_position_returns_the_valid_prefix_and_a_tensor_position_the_whole_capacity():
    kv = cache()
    k, v = sequence(0, 3), sequence(1, 3)
    keys, values = kv.update(0, k, v, 0)
    assert keys.shape[2] == values.shape[2] == 3 and kv.length == 3
    assert keys.data_ptr() == kv.buffer[0, 0].data_ptr()  # a view of the buffer, no copy
    torch.testing.assert_close(keys, k, rtol=0, atol=0)
    keys, values = kv.update(0, k[:, :, :1], v[:, :, :1], torch.tensor(3))
    assert keys.shape[2] == values.shape[2] == CAPACITY and kv.length == 3  # length is the caller's in graph mode
    torch.testing.assert_close(keys[:, :, 3], k[:, :, 0], rtol=0, atol=0)
    assert not keys[:, :, 4:].any()  # still the zeros of the allocation


def test_the_buffer_keeps_its_address_across_updates_resets_and_restores():
    kv = cache()
    address = kv.buffer.data_ptr()
    for t in range(CAPACITY):
        kv.update(0, sequence(t, 1), sequence(t + 100, 1), torch.tensor(t) if t % 2 else t)
    kv.reset()
    assert kv.length == 0
    kv.restore()  # it holds the buffer: nothing is reallocated
    kv.update(0, sequence(0, 2), sequence(1, 2), 0)
    assert kv.buffer.data_ptr() == address


def test_free_drops_the_buffer_and_restore_allocates_the_same_shape_zeroed():
    kv = cache(layers=3)
    assert kv.nbytes() == 2 * 3 * BATCH * KV_HEADS * CAPACITY * DIM * 4
    kv.update(1, sequence(0, 4), sequence(1, 4), 0)
    kv.free()
    assert kv.nbytes() == 0 and kv.length == 0
    with pytest.raises(RuntimeError, match=r"restore\(\) it"):
        kv.update(0, sequence(0, 1), sequence(1, 1), 0)
    kv.restore()
    assert kv.buffer.shape == (2, 3, BATCH, KV_HEADS, CAPACITY, DIM) and kv.length == 0
    assert kv.nbytes() == 2 * 3 * BATCH * KV_HEADS * CAPACITY * DIM * 4 and not kv.buffer.any()


def test_writing_past_the_capacity_raises_naming_it():
    kv = cache()
    kv.update(0, sequence(0, CAPACITY - 1), sequence(1, CAPACITY - 1), 0)
    with pytest.raises(ValueError, match=f"holds {CAPACITY} positions and positions {CAPACITY - 1}..{CAPACITY}"):
        kv.update(0, sequence(0, 2), sequence(1, 2), CAPACITY - 1)


def test_reorder_moves_the_batch_rows_of_the_valid_positions_in_place():
    kv = tts_core.KVCache(2, 3, KV_HEADS, DIM, CAPACITY, "cpu", torch.float32)
    generator = torch.Generator().manual_seed(0)
    k, v = torch.randn(3, KV_HEADS, 5, DIM, generator=generator), torch.randn(3, KV_HEADS, 5, DIM, generator=generator)
    for layer in range(2):
        kv.update(layer, k, v, 0)
    address = kv.buffer.data_ptr()
    index = torch.tensor([2, 2, 0])  # beam 0 and 1 continue beam 2, beam 2 continues beam 0
    kv.reorder(index)
    for layer in range(2):
        keys, values = kv.update(layer, k[:, :, :0], v[:, :, :0], 5)  # an empty write reads the prefix
        torch.testing.assert_close(keys, k[index], rtol=0, atol=0)
        torch.testing.assert_close(values, v[index], rtol=0, atol=0)
    assert kv.buffer.data_ptr() == address


def test_slots_hold_their_layers_apart():
    """A model whose attention layers are a few of its layers (ZONOS3-Mini: 2 of 11) maps each to its own slot."""
    kv = cache(layers=2)
    k0, k1 = sequence(0, 2), sequence(1, 2)
    kv.update(0, k0, k0, 0)
    keys, _ = kv.update(1, k1, k1, 0)
    torch.testing.assert_close(keys, k1, rtol=0, atol=0)
    torch.testing.assert_close(kv.buffer[0, 0, :, :, :2], k0, rtol=0, atol=0)
