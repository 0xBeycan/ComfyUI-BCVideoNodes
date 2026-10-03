"""Prompt Relay against the reference code written out (GordonChen19/Wan2.2, Apache-2.0:
wan/text2video.py _prepare_prompts, the segments, windows and midpoints; wan/modules/model.py
build_temporal_cost, the penalty), the token-range bookkeeping, the segment lengths' conversion to
latent frames and their checks, and the patch on core's Wan trunks at toy size (T2V, S2V, HuMo): the
cond rows of the text cross-attention masked over the sampled latent's frames, the uncond rows and
every other attention call untouched."""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.ldm.wan.model")

from names import Names, refs  # noqa: E402
from stand_in_fakes import DIM, HEADS, LAYERS, TEXT, TEXT_DIM, forward, patched_in, relay, tiny_wan  # noqa: E402
from wan_fakes import core  # noqa: E402,F401

timing = Names("timing", refs("libs.av_timing", "latent_frames"))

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


@pytest.mark.parametrize("lengths", [[8, 7, 6], None])
@pytest.mark.parametrize("extra", [0, 5])
def test_the_penalty_is_the_reference_cost(lengths, extra):
    frames, h, w, keys = 21, 2, 3, 16
    spans = [(3, 6), (6, 9), (9, 12)]
    mask = relay.PromptRelay(spans, lengths, FORK_SIGMA).mask(frames * h * w + extra, keys, (frames, h, w),
                                                                torch.float32, torch.device("cpu"))
    expected = fork_cost(fork_segments(frames, 3, lengths or ()), spans, FORK_SIGMA, h * w, frames * h * w, keys)
    assert torch.allclose(-mask[:frames * h * w], expected, rtol=1e-6, atol=1e-6)
    assert not mask[frames * h * w:].any()  # tokens after the video's: no penalty
    assert not mask[:, :3].any() and not mask[:, 12:].any()  # the global prompt and the padding: free


def test_a_short_segment_gets_window_0_where_the_reference_goes_negative():
    frames, spans = 21, [(0, 2), (2, 4)]
    cost = relay.frame_costs(relay.segments(frames, [2, 19], 2), spans, FORK_SIGMA, frames, 4)
    # segment 0 is 2 latent frames: the reference's window is 2 // 2 - 2 = -1, which costs its own
    # midpoint 1 / (2 sigma^2); window 0 leaves the midpoint free and costs the frames beside it
    assert cost[1, 0] == 0 and cost[0, 0] == pytest.approx(1 / (2 * FORK_SIGMA ** 2))
    reference = fork_cost([(0, 2), (2, 21)], spans, FORK_SIGMA, 1, frames, 4)
    assert reference[1, 0] == pytest.approx(1 / (2 * FORK_SIGMA ** 2))
    assert torch.allclose(cost[:, 2:], reference[:, 2:])  # the long segment is the reference's


# --- the segment lengths ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, lengths", [
    ("41, 40", [11, 10]), ("81", [21]), ("1,80", [1, 20]), ("20,61", [5, 16]), ("33,24,24", [9, 6, 6]),
    ("13, 64", [4, 16]),
])
def test_pixel_lengths_become_latent_lengths(text, lengths):
    count = len(lengths)
    assert relay.latent_lengths(text, count) == lengths
    # a segment starts at the latent that holds its first frame
    frames = [int(part) for part in text.split(",")]
    starts = [sum(lengths[:i]) for i in range(count)]
    for i in range(1, count):
        assert sum(frames[:i]) in timing.latent_frames(starts[i])


def test_empty_lengths_split_each_window_evenly():
    assert relay.latent_lengths("  ", 3) is None
    assert relay.segments(21, None, 4) == fork_segments(21, 4)
    assert relay.segments(13, None, 3) == [(0, 5), (5, 10), (10, 13)]


@pytest.mark.parametrize("text, count, message", [
    ("41, 40, 4", 2, "3 lengths and there are 2 local prompts"),
    ("41, x", 2, "whole frame counts"),
    ("0, 81", 2, "at least 1 frame"),
    ("40, 40", 2, "sum to 80 frames.*77 or 81"),
    ("41, 2, 38", 3, "segment 2 gets no latent frame"),
])
def test_bad_lengths_are_refused(text, count, message):
    with pytest.raises(ValueError, match=message):
        relay.latent_lengths(text, count)


def test_a_window_the_lengths_do_not_cover_is_refused():
    with pytest.raises(ValueError, match=r"cover 21 latent frames \(81 frames\).*window has 20 \(77 frames\)"):
        relay.segments(20, [11, 10], 2)
    with pytest.raises(ValueError, match="4 local prompts do not fit a window of 2"):
        relay.segments(2, None, 4)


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
    with pytest.raises(ValueError, match="up to local prompt 1"):
        relay.token_spans("a car", ["drives", "on"], word_tokens(merge={("drives", "on")}))
    with pytest.raises(ValueError, match="local prompt 2 .* gives no tokens"):
        relay.token_spans("a car", ["drives", "~"], word_tokens(silent={"~"}))


def test_local_prompts_are_the_non_empty_lines():
    assert relay.local_prompts("  walks in\n\n sits down \n") == ["walks in", "sits down"]
    with pytest.raises(ValueError, match="one local prompt per line"):
        relay.local_prompts(" \n ")


class FakeClip:
    """CLIP.tokenize with word ids as ComfyUI's SDTokenizer returns them: words with ids from 1, then
    the end token and padding with word id 0; `encoders` keys, `batches` contexts."""

    def __init__(self, encoders=("umt5xxl",), batches=1, start=False):
        self.encoders, self.batches, self.start = encoders, batches, start

    def tokenize(self, text, return_word_ids=False):
        assert return_word_ids
        words = [(hash(word) % 1000 + 2, 1.0, i + 1) for i, word in enumerate(w for w in text.split(" ") if w)]
        batch = ([(49406, 1.0, 0)] if self.start else []) + words + [(1, 1.0, 0)] + [(0, 1.0, 0)] * 4
        return {name: [batch] * self.batches for name in self.encoders}


def test_text_tokens_are_the_words_tokens_in_the_context():
    tokens = relay.text_tokens(FakeClip(), "a red car")
    assert [position for position, _ in tokens] == [0, 1, 2]
    assert [position for position, _ in relay.text_tokens(FakeClip(start=True), "a red car")] == [1, 2, 3]
    with pytest.raises(ValueError, match="one text encoder"):
        relay.text_tokens(FakeClip(encoders=("g", "l")), "a car")
    with pytest.raises(ValueError, match="fills 2 contexts"):
        relay.text_tokens(FakeClip(batches=2), "a car")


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
    heads = lambda t: t.view(batch, t.shape[1], HEADS, -1).transpose(1, 2)  # noqa: E731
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
    patched = relay.apply(patcher, SPANS, [5, 4], FORK_SIGMA)
    model = patcher.get_model_object("diffusion_model")
    x, context = cross_inputs(2)
    cost = fork_cost(fork_segments(GRID[0], 2, [5, 4]), SPANS, FORK_SIGMA, GRID[1] * GRID[2], VIDEO, TEXT)
    with torch.inference_mode():
        plain = cross(model, x, context, [0, 1])
        with patched_in(patched) as patched_model:
            both = cross(patched_model, x, context, [0, 1])
            cond = cross(patched_model, x[:1], context[:1], [0])
            uncond = cross(patched_model, x[1:], context[1:], [1])
        expected = masked_cross_attention(model.blocks[0].cross_attn, x[:1], context[:1], cost)
    assert torch.allclose(cond, expected, atol=1e-5)
    assert torch.allclose(uncond, plain[1:], atol=1e-6)
    assert torch.allclose(both, torch.cat([cond, uncond]), atol=1e-6)
    assert not torch.allclose(cond, plain[:1], atol=1e-3)


def test_an_override_installed_before_keeps_the_calls_relay_does_not_take():
    patched = relay.apply(tiny_wan(), SPANS, None, FORK_SIGMA)
    x, context = cross_inputs(2)
    seen = []

    def before(func, q, k, v, **kwargs):
        seen.append(q.shape[0])
        return func(q, k, v, **kwargs)

    with torch.inference_mode(), patched_in(patched) as model:
        cross(model, x, context, [0, 1], optimized_attention_override=before)
        cross(model, x, context, [1, 1], optimized_attention_override=before)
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
    state = relay.PromptRelay(SPANS, None, FORK_SIGMA)
    image_and_text = state.attention(True)(None, torch.zeros(1, 4 + TEXT, DIM), context_img_len=4)
    assert penalized_keys(image_and_text, [4, TEXT]) == [TEXT]
    text_only = state.attention(False)(None, torch.zeros(1, TEXT, DIM), context_img_len=257)
    assert penalized_keys(text_only, [TEXT]) == [TEXT]


def test_the_latent_grid_is_core_s_patchified_grid():
    """core's WanModel._forward pads the latent to whole patches, the time_dim_concat frames after it."""
    assert relay.latent_grid(torch.zeros(1, 16, 9, 4, 6), None, (1, 2, 2)) == (9, 2, 3)
    assert relay.latent_grid(torch.zeros(1, 16, 9, 5, 7), torch.zeros(1, 16, 2, 5, 7), (1, 2, 2)) == (11, 3, 4)


TRUNKS = {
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
    patched = relay.apply(patcher, SPANS, None, FORK_SIGMA)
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
        with patched_in(patched):
            out = forward(patched, x, timestep, context, [0, 1])
    assert seen == [(TEXT, (3, 2, 3))] * LAYERS
    assert torch.allclose(out[1], plain[1], atol=1e-6)
    assert not torch.allclose(out[0], plain[0], atol=1e-4)


def test_the_cross_attention_needs_the_model_s_forward():
    patched = relay.apply(tiny_wan(), SPANS, None, FORK_SIGMA)
    x, context = cross_inputs(1)
    with torch.inference_mode(), patched_in(patched) as model:
        with pytest.raises(RuntimeError, match="did not go through core's WanModel.forward"):
            model.blocks[0].cross_attn(x, context, context_img_len=None, transformer_options={"cond_or_uncond": [0]})


def test_the_patched_model_runs_both_passes():
    patcher = tiny_wan()
    patched = relay.apply(patcher, SPANS, None, FORK_SIGMA)
    generator = torch.Generator().manual_seed(9)
    x = torch.randn(2, 16, 3, 4, 6, generator=generator)
    timestep, context = torch.full((2,), 500.0), torch.randn(2, TEXT, TEXT_DIM, generator=generator)
    with torch.inference_mode():
        plain = patcher.get_model_object("diffusion_model")(x, timestep, context)
        with patched_in(patched):
            out = forward(patched, x, timestep, context, [0, 1])
    assert torch.allclose(out[1], plain[1], atol=1e-6)
    assert not torch.allclose(out[0], plain[0], atol=1e-4)
    assert all(f"diffusion_model.blocks.{i}.cross_attn.forward" in patched.object_patches for i in range(2))
    assert patched.get_wrappers("diffusion_model", relay.KEY)


def test_a_model_that_is_not_wan_is_refused():
    class NotWan:
        def get_model_object(self, name):
            return torch.nn.Linear(2, 2)

    with pytest.raises(ValueError, match="needs a Wan model"):
        relay.apply(NotWan(), SPANS, None, FORK_SIGMA)


# --- the flow and the node ---------------------------------------------------------------------------

def test_the_flow_encodes_one_prompt_and_patches_the_model(core, caplog):
    caplog.set_level("INFO", logger="BCVideoNodes")
    core.mappings["CLIPTextEncode"] = core.node("CLIPTextEncode", lambda clip, text: ([["cond", {"text": text}]],))
    patched, positive = relay.prompt_relay(tiny_wan(), FakeClip(), "a red car", "drives left\nstops", "41, 40",
                                           0.001)
    assert core.of("CLIPTextEncode")[0]["text"] == "a red car drives left stops"
    assert positive == [["cond", {"text": "a red car drives left stops"}]]
    assert sorted(patched.object_patches) == [f"diffusion_model.blocks.{i}.cross_attn.forward" for i in range(2)]
    assert "tokens [(3, 5), (5, 6)]" in caplog.text and "latent frames [11, 10]" in caplog.text


def test_the_node_surface():
    node = relay.BCVPromptRelay
    spec = node.INPUT_TYPES()["required"]
    assert list(spec) == ["model", "clip", "global_prompt", "local_prompts", "segment_lengths", "epsilon"]
    assert spec["epsilon"][1]["default"] == 0.001 and spec["local_prompts"][1]["multiline"]
    assert node.CATEGORY == relay.WAN and node.RETURN_TYPES == ("MODEL", "CONDITIONING")
