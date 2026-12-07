"""Prompt Relay against the reference code written out (GordonChen19/Wan2.2, Apache-2.0:
wan/text2video.py _prepare_prompts, the segments, windows and midpoints; wan/modules/model.py
build_temporal_cost, the penalty), the token-range bookkeeping, segments that reach past the window,
and the patch on core's Wan trunks at toy size (T2V, S2V, HuMo): the cond rows of the text
cross-attention masked over the sampled latent's frames, the uncond rows and every other attention
call untouched."""
import math
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.ldm.wan.model")

from stand_in_fakes import DIM, HEADS, LAYERS, TEXT, TEXT_DIM, forward, relay, relayed, run, tiny_wan
from while_sampling_fakes import while_sampling

FORK_SIGMA = float(torch.tensor(0.1448, dtype=torch.float16))  # the fork stores its sigma as float16


# --- the reference code, written out ---------------------------------------------------------------

def fork_segments(latent_frames, count, segment_lengths=()):
    """_prepare_prompts's frame intervals: the given latent lengths in order (cut at the window's end),
    or ceil(latent_frames / count) each."""
    if segment_lengths:
        intervals, counter = [], 0
        for length in segment_lengths:
            intervals.append((counter, min(counter + length, latent_frames)))
            counter += length
        return intervals
    step = math.ceil(latent_frames / count)
    return [(step * i, min(step * (i + 1), latent_frames)) for i in range(count)]


def fork_cost(intervals, spans, sigma, tokens_per_frame, queries, keys):
    """build_temporal_cost with build_q_token_idx's payloads: window (end - start) // 2 - 2, midpoint
    (start + end) // 2, the cost on each local prompt's token columns."""
    offset = torch.zeros(queries, keys)
    query_frames = torch.arange(queries) // tokens_per_frame
    for (start, end), (first, last) in zip(intervals, spans):
        window, midpoint = (end - start) // 2 - 2, (start + end) // 2
        d = (query_frames.float()[:, None] - midpoint).abs()
        offset[:, list(range(first, last))] = torch.relu(d - window) ** 2 / (2 * torch.tensor(sigma) ** 2)
    return offset


def test_sigma_is_one_over_log_one_over_epsilon():
    assert relay.sigma(1e-3) == pytest.approx(1 / math.log(1000))
    assert relay.sigma(1e-3) == pytest.approx(FORK_SIGMA, abs=2e-5)  # the paper's 0.1448
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="between 0 and 1"):
            relay.sigma(bad)


def window(bounds, sigma=FORK_SIGMA):
    """A PromptRelay of SPANS-like spans (one per bound) with its window's segments `bounds`."""
    state = relay.PromptRelay([(3 + 3 * i, 6 + 3 * i) for i in range(len(bounds))], sigma)
    state.bounds = bounds
    return state


@pytest.mark.parametrize("lengths", [[8, 7, 6], None])
@pytest.mark.parametrize("extra", [0, 5])
def test_the_penalty_is_the_reference_cost(lengths, extra):
    frames, h, w, keys = 21, 2, 3, 16
    spans = [(3, 6), (6, 9), (9, 12)]
    bounds = fork_segments(frames, 3, lengths or ())
    mask = window(bounds).mask(frames * h * w + extra, keys, (frames, h, w), torch.float32, torch.device("cpu"))
    expected = fork_cost(bounds, spans, FORK_SIGMA, h * w, frames * h * w, keys)
    assert torch.allclose(-mask[:frames * h * w], expected, rtol=1e-6, atol=1e-6)
    assert not mask[frames * h * w:].any()  # tokens after the video's: no penalty
    assert not mask[:, :3].any() and not mask[:, 12:].any()  # the global prompt and the padding: free


def test_a_short_segment_gets_window_0_where_the_reference_goes_negative():
    frames, spans = 21, [(0, 2), (2, 4)]
    cost = relay.frame_costs([(0, 2), (2, 21)], spans, FORK_SIGMA, frames, 4)
    # segment 0 is 2 latent frames: the reference's window is 2 // 2 - 2 = -1, which costs its own
    # midpoint 1 / (2 sigma^2); window 0 leaves the midpoint free and costs the frames beside it
    assert cost[1, 0] == 0 and cost[0, 0] == pytest.approx(1 / (2 * FORK_SIGMA ** 2))
    reference = fork_cost([(0, 2), (2, 21)], spans, FORK_SIGMA, 1, frames, 4)
    assert reference[1, 0] == pytest.approx(1 / (2 * FORK_SIGMA ** 2))
    assert torch.allclose(cost[:, 2:], reference[:, 2:])  # the long segment is the reference's


def test_segments_past_the_window_cost_their_distance():
    """A segment that starts before the window or ends after it keeps its own midpoint and window (the
    formula over the window's frames, read from the segment's own place); one wholly outside costs every
    frame of the window."""
    frames, spans = 10, [(0, 1), (1, 2), (2, 3)]
    bounds = [(-30, 4), (4, 30), (40, 60)]
    cost = relay.frame_costs(bounds, spans, FORK_SIGMA, frames, 3)
    frame = torch.arange(frames, dtype=torch.float32)
    for column, (start, end) in enumerate(bounds):
        expected = torch.relu((frame - (start + end) // 2).abs() - ((end - start) // 2 - 2)) ** 2 / (2 * FORK_SIGMA ** 2)
        assert torch.allclose(cost[:, column], expected)
    assert (cost[:, 2] > 1000).all()  # 40-60 is 18+ latents past the window's frames
    assert cost[0, 0] == 0 and cost[9, 1] == 0  # each long segment free at its end of the window


def test_the_window_s_segments_must_be_set():
    with pytest.raises(RuntimeError, match="segments were not set"):
        relay.PromptRelay([(1, 3)], FORK_SIGMA).mask(6, 8, (1, 2, 3), torch.float32, torch.device("cpu"))


# --- the token ranges ------------------------------------------------------------------------------

def word_tokens(start=0, merge=(), silent=()):
    """A tokenizer stand-in: one token per space-separated word at positions from `start` (a start
    token before them); the word pairs of `merge` become one token, the words of `silent` none."""
    def tokens(text):
        words = [word for word in text.split(" ") if word and word not in silent]
        out = []
        while words:
            pair = tuple(words[:2])
            if pair in merge:
                out.append("".join(pair))
                words = words[2:]
            else:
                out.append(words.pop(0))
        return [(start + i, token) for i, token in enumerate(out)]
    return tokens


def test_token_spans_follow_the_prompts():
    prompts = ["drives to the left", "stops"]
    assert relay.full_prompt("a red car", prompts) == "a red car drives to the left stops"
    assert relay.token_spans("a red car", prompts, word_tokens()) == [(3, 7), (7, 8)]
    assert relay.token_spans("a red car", prompts, word_tokens(start=1)) == [(4, 8), (8, 9)]
    assert relay.token_spans("", prompts, word_tokens()) == [(0, 4), (4, 5)]
    # a local prompt that repeats words of the global prompt still gets its own tokens
    assert relay.token_spans("a car stops", ["stops"], word_tokens()) == [(3, 4)]


def test_a_prompt_that_changes_the_tokens_before_it_is_refused():
    with pytest.raises(ValueError, match="up to the global prompt tokenizes differently"):
        relay.token_spans("a red car", ["drives"], word_tokens(merge={("car", "drives")}))
    with pytest.raises(ValueError, match="up to the local prompt 'drives'"):
        relay.token_spans("a car", ["drives", "on"], word_tokens(merge={("drives", "on")}))
    with pytest.raises(ValueError, match="the local prompt '~' gives no tokens"):
        relay.token_spans("a car", ["drives", "~"], word_tokens(silent={"~"}))


# --- the patch on the toy trunk ----------------------------------------------------------------------

GRID = (9, 2, 3)  # 9 latent frames: segments of 5 and 4, both with the reference's window 0
VIDEO = GRID[0] * GRID[1] * GRID[2]
SPANS = [(1, 3), (3, 5)]


def cross_inputs(batch, seed=5):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, VIDEO, DIM, generator=generator)
    context = torch.randn(batch, TEXT, DIM, generator=generator)
    return x, context


def masked_cross_attention(attn, x, context, cost):
    """The text cross-attention with the cost subtracted from its logits (the reference's
    chunked_softmax_attention)."""
    batch = x.shape[0]
    heads = lambda t: t.view(batch, t.shape[1], HEADS, -1).transpose(1, 2)
    q, k, v = heads(attn.norm_q(attn.q(x))), heads(attn.norm_k(attn.k(context))), heads(attn.v(context))
    logits = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]) - cost
    out = torch.softmax(logits, dim=-1) @ v
    return attn.o(out.transpose(1, 2).reshape(batch, -1, DIM))


def cross(model, x, context, flags, **options):
    """Block 0's cross-attention called as its block calls it, the latent grid in transformer_options as
    the wrapper puts it there."""
    block = model.blocks[0]
    return block.cross_attn(x, context, context_img_len=None,
                            transformer_options={"cond_or_uncond": flags, relay.GRID: GRID, **options})


def test_the_cond_rows_are_masked_and_the_uncond_rows_untouched():
    patcher = tiny_wan()
    patched = relayed(patcher, SPANS, fork_segments(GRID[0], 2, [5, 4]), FORK_SIGMA)
    model = patcher.get_model_object("diffusion_model")
    x, context = cross_inputs(2)
    cost = fork_cost(fork_segments(GRID[0], 2, [5, 4]), SPANS, FORK_SIGMA, GRID[1] * GRID[2], VIDEO, TEXT)
    with torch.inference_mode():
        plain = cross(model, x, context, [0, 1])
        both, cond, uncond = run(patched, lambda: (cross(model, x, context, [0, 1]), cross(model, x[:1], context[:1], [0]),
                                                   cross(model, x[1:], context[1:], [1])))
        expected = masked_cross_attention(model.blocks[0].cross_attn, x[:1], context[:1], cost)
    assert torch.allclose(cond, expected, atol=1e-5)
    assert torch.allclose(uncond, plain[1:], atol=1e-6)
    assert torch.allclose(both, torch.cat([cond, uncond]), atol=1e-6)
    assert not torch.allclose(cond, plain[:1], atol=1e-3)


def test_an_override_installed_before_keeps_the_calls_relay_does_not_take():
    patched = relayed(tiny_wan(), SPANS, fork_segments(GRID[0], 2), FORK_SIGMA)
    x, context = cross_inputs(2)
    seen = []

    def before(func, q, k, v, **kwargs):
        seen.append(q.shape[0])
        return func(q, k, v, **kwargs)

    model = patched.get_model_object("diffusion_model")
    with torch.inference_mode():
        run(patched, lambda: (cross(model, x, context, [0, 1], optimized_attention_override=before),
                              cross(model, x, context, [1, 1], optimized_attention_override=before)))
    assert seen == [1, 2]  # the uncond row of the mixed batch, then the whole uncond batch


def penalized_keys(override, key_counts):
    """The key counts among `key_counts` whose cond call `override` penalizes (the others are handed on
    to core's attention, which records them)."""
    handed_on = []

    def func(q, k, v, **kwargs):
        handed_on.append(k.shape[1])
        return q

    options = {"transformer_options": {"cond_or_uncond": [0], relay.GRID: GRID}}
    q = torch.randn(1, VIDEO, DIM)
    for count in key_counts:
        keys = torch.randn(1, count, DIM)
        assert override(func, None, q, keys, keys, heads=HEADS, **options).shape == q.shape
    return [count for count in key_counts if count not in handed_on]


def test_only_the_text_attention_is_penalized():
    """An I2V cross-attention (image keys) attends to the context's first context_img_len tokens, the
    CLIP image tokens, in a call of its own, handed on untouched; a text-only one attends to the whole
    context, whatever context_img_len its block passes (S2V's blocks pass none: core's default, 257)."""
    state = relay.PromptRelay(SPANS, FORK_SIGMA)
    state.bounds = fork_segments(GRID[0], 2)
    image_and_text = state.attention(True)(None, torch.zeros(1, 4 + TEXT, DIM), context_img_len=4)
    assert penalized_keys(image_and_text, [4, TEXT]) == [TEXT]
    text_only = state.attention(False)(None, torch.zeros(1, TEXT, DIM), context_img_len=257)
    assert penalized_keys(text_only, [TEXT]) == [TEXT]


def test_the_latent_grid_is_core_s_patchified_grid():
    """core's WanModel._forward pads the latent to whole patches, the time_dim_concat frames after it."""
    assert relay.latent_grid(torch.zeros(1, 16, 9, 4, 6), None, (1, 2, 2)) == (9, 2, 3)
    assert relay.latent_grid(torch.zeros(1, 16, 9, 5, 7), torch.zeros(1, 16, 2, 5, 7), (1, 2, 2)) == (11, 3, 4)


TRUNKS: dict[str, dict[str, Any]] = {  # tiny_wan's keyword arguments per trunk
    # core's T2V trunk, which publishes its grid_sizes; S2V and HuMo, which keep theirs, and whose
    # blocks call the cross-attention with no context_img_len (S2V) or None (HuMo)
    "t2v": {},
    "s2v": {"model_class": "WanModel_S2V", "audio_dim": 8, "audio_inject_layers": [0], "cond_dim": 0},
    "humo": {"model_class": "HumoWanModel"},
}


@pytest.mark.parametrize("trunk", sorted(TRUNKS))
def test_every_wan_trunk_s_cond_pass_gets_the_penalty_of_its_video_frames(trunk, monkeypatch):
    import comfy.ldm.wan.model

    options = dict(TRUNKS[trunk])
    if "model_class" in options:
        options["model_class"] = getattr(comfy.ldm.wan.model, options["model_class"])
    patcher = tiny_wan(**options)
    patched = relayed(patcher, SPANS, fork_segments(3, 2), FORK_SIGMA)
    seen = []
    mask = relay.PromptRelay.mask

    def recorded(self, queries, keys, grid, dtype, device):
        seen.append((keys, tuple(grid)))
        return mask(self, queries, keys, grid, dtype, device)

    monkeypatch.setattr(relay.PromptRelay, "mask", recorded)
    generator = torch.Generator().manual_seed(9)
    x = torch.randn(2, 16, 3, 4, 5, generator=generator)  # padded to 3 x 4 x 6: a 3 x 2 x 3 token grid
    timestep, context = torch.full((2,), 500.0), torch.randn(2, TEXT, TEXT_DIM, generator=generator)
    with torch.inference_mode():
        plain = forward(patcher, x, timestep, context, [0, 1])
        out = run(patched, lambda: forward(patched, x, timestep, context, [0, 1]))
    assert seen == [(TEXT, (3, 2, 3))] * LAYERS
    assert torch.allclose(out[1], plain[1], atol=1e-6)
    assert not torch.allclose(out[0], plain[0], atol=1e-4)


def test_the_cross_attention_needs_the_model_s_forward():
    patched = relayed(tiny_wan(), SPANS, fork_segments(GRID[0], 2), FORK_SIGMA)
    x, context = cross_inputs(1)
    model = patched.get_model_object("diffusion_model")
    with torch.inference_mode(), pytest.raises(RuntimeError, match="did not go through core's WanModel.forward"):
        run(patched, lambda: model.blocks[0].cross_attn(x, context, context_img_len=None,
                                                         transformer_options={"cond_or_uncond": [0]}))


def test_the_patched_model_runs_both_passes():
    patcher = tiny_wan()
    patched = relayed(patcher, SPANS, fork_segments(3, 2), FORK_SIGMA)
    generator = torch.Generator().manual_seed(9)
    x = torch.randn(2, 16, 3, 4, 6, generator=generator)
    timestep, context = torch.full((2,), 500.0), torch.randn(2, TEXT, TEXT_DIM, generator=generator)
    with torch.inference_mode():
        plain = patcher.get_model_object("diffusion_model")(x, timestep, context)
        out = run(patched, lambda: forward(patched, x, timestep, context, [0, 1]))
    assert torch.allclose(out[1], plain[1], atol=1e-6)
    assert not torch.allclose(out[0], plain[0], atol=1e-4)
    assert sorted(while_sampling.replacements(patched)) == [f"diffusion_model.blocks.{i}.cross_attn.forward" for i in range(2)]
    assert not patched.object_patches
    assert patched.get_wrappers("diffusion_model", relay.KEY)


def test_a_model_that_is_not_wan_is_refused():
    class NotWan:
        def get_model_object(self, name):
            return torch.nn.Linear(2, 2)

    with pytest.raises(ValueError, match="needs a Wan model"):
        relay.apply(NotWan(), relay.PromptRelay(SPANS, FORK_SIGMA))
