"""models/common/tts/decode.py: the autoregressive loop against the two loop shapes the engines run upstream, written
out here on a toy step model (a recurrent state that advances once per step, so a step run twice shows, and the
position entering it):

- VoxCPM2's (OpenBMB/VoxCPM 2.0.3 VoxCPM2Model._inference): the frame from the hidden state is kept, then the stop
  head on the same hidden state ends the line when the frame index is past `min_len`; the line's adapter passes
  min_frames = min_len + 1.
- faster-qwen3-tts's (andimarafioti/faster-qwen3-tts main, generate.py fast_generate) and transformers' generate: the
  token of a frame is sampled from the hidden state,
  end-of-speech masked while fewer than `min_new_tokens` frames are made (by the adapter), and an end-of-speech token
  ends the line without a frame of its own.

Both stop silently at their cap; `generate` reports it (`capped`) for the adapter to raise with its engine's message.
GraphedStep's bookkeeping, and GraphedCall's for a call of several inputs and a tuple out, runs on the CPU with a fake
capture standing in for the CUDA graph (it replays the call on the static buffers, as a graph does); its CUDA functions
are measured on a pod.
"""
import logging

import comfy.model_management
import comfy.utils
import pytest
import torch

from bcvideonodes.models.common.tts import decode

HIDDEN = 4
PROMPT = 3  # prompt positions: the first step is at position 3
EOS = -1  # the toy's end-of-speech token in a token script
FALLBACK = 5  # the token the toy samples when end-of-speech is masked


class Toy:
    """A recurrent toy model: `state` (fixed address, updated in place, as a cache is) advances once per step from the
    input and the position. `script[i]`: frame i's token (EOS ends the line) or, for a stop-head model, whether its
    stop head fires."""

    def __init__(self, script, kind, min_new=0):
        generator = torch.Generator().manual_seed(0)
        self.weights = torch.nn.Linear(HIDDEN, HIDDEN)
        with torch.no_grad():
            self.weights.weight.copy_(torch.randn(HIDDEN, HIDDEN, generator=generator) * 0.5)
            self.weights.bias.copy_(torch.randn(HIDDEN, generator=generator) * 0.1)
        self.state = torch.zeros(1, HIDDEN)
        self.script, self.kind, self.min_new = script, kind, min_new
        self.positions = []

    def prefill(self, embeds):
        self.state.copy_(embeds.sum(1))
        return self.state * 1.0

    def step(self, embeds, pos):
        self.positions.append(pos.clone())
        with torch.no_grad():
            self.state.copy_(torch.tanh(self.weights(embeds[:, 0] + self.state) + 0.1 * pos))
        return self.state * 1.0

    # the pieces of one frame, as the upstream loops call them
    def patch(self, hidden):
        return hidden * 2.0

    def stop_head(self, hidden, i):
        return bool(self.script[i])

    def sample(self, hidden, i, suppress_eos):
        token = self.script[i]
        return FALLBACK if token == EOS and suppress_eos else token

    def codes(self, hidden, token):
        return torch.cat([torch.tensor([token]), (hidden[0] * 1000).round().long()])

    def embed(self, codes):
        return (codes.float() / 1000)[None, None, -HIDDEN:]

    # the adapter's StepModel.frame
    def frame(self, hidden, i):
        if self.kind == "head":
            patch = self.patch(hidden)
            return decode.Frame(patch, patch[:, None], self.stop_head(hidden, i))
        token = self.sample(hidden, i, suppress_eos=i < self.min_new)
        if token == EOS:
            return decode.Frame(None, None, True)
        codes = self.codes(hidden, token)
        return decode.Frame(codes, self.embed(codes), False)


def prompt():
    return torch.linspace(-1, 1, PROMPT * HIDDEN).reshape(1, PROMPT, HIDDEN)


def voxcpm2_loop(model, embeds, max_len, min_len):
    """VoxCPM2Model._inference's loop: (the frames, whether it ran to max_len without a stop)."""
    lm_hidden = model.prefill(embeds)
    frames = []
    for i in range(max_len):
        pred_feat = model.patch(lm_hidden)
        frames.append(pred_feat)
        if i > min_len and model.stop_head(lm_hidden, i):
            return frames, False
        lm_hidden = model.step(pred_feat[:, None], torch.tensor([embeds.shape[1] + i]))
    return frames, True


def qwen3_loop(model, embeds, max_new_tokens, min_new_tokens):
    """fast_generate's loop: (the frames, whether it ran to max_new_tokens without an end-of-speech token)."""
    hidden = model.prefill(embeds)
    token = model.sample(hidden, 0, suppress_eos=min_new_tokens > 0)
    frames = []
    for step_idx in range(max_new_tokens):
        if token == EOS:
            return frames, False
        codes = model.codes(hidden, token)
        frames.append(codes)
        hidden = model.step(model.embed(codes), torch.tensor([embeds.shape[1] + step_idx]))
        token = model.sample(hidden, len(frames), suppress_eos=len(frames) < min_new_tokens)
    return frames, True


def assert_same(result, frames, reached):
    assert result.capped is reached
    assert len(result.frames) == len(frames)
    if frames:
        assert torch.equal(result.frames, torch.stack(frames))


def head_script(stop_at, length=12):
    return [i in stop_at for i in range(length)]


def token_script(eos_at, length=12):
    return [EOS if i in eos_at else 10 + i for i in range(length)]


# (max frames, min, frames where the model stops): a stop before, at and after the minimum, on the last allowed frame,
# none (the cap), and on the first frame
CASES = [(10, 2, {1, 4}), (10, 2, {3}), (10, 0, {0}), (10, 2, {2}), (6, 1, {5}), (6, 1, set()), (6, 0, {7}),
         (1, 0, set()), (1, 0, {0})]


@pytest.mark.parametrize("max_frames, min_len, stops", CASES)
def test_a_stop_head_line_keeps_the_stop_frame_and_takes_stops_past_min_len(max_frames, min_len, stops):
    expected, reached = voxcpm2_loop(Toy(head_script(stops), "head"), prompt(), max_frames, min_len)
    model = Toy(head_script(stops), "head")
    result = decode.generate(model, prompt(), decode.Limits(max_frames, min_len + 1))
    assert_same(result, expected, reached)


@pytest.mark.parametrize("max_frames, min_new, eos", CASES)
def test_an_end_of_speech_token_ends_the_line_without_a_frame_and_is_masked_below_min_new(max_frames, min_new, eos):
    expected, reached = qwen3_loop(Toy(token_script(eos), "token"), prompt(), max_frames, min_new)
    model = Toy(token_script(eos), "token", min_new)
    result = decode.generate(model, prompt(), decode.Limits(max_frames, min_new))
    assert_same(result, expected, reached)


def test_the_steps_run_at_the_positions_after_the_prompt_and_not_after_the_last_frame():
    model = Toy(head_script(set()), "head")
    result = decode.generate(model, prompt(), decode.Limits(5, 0))
    assert result.capped and len(result.frames) == 5
    # 4 steps for 5 frames: no step for a frame past the cap
    assert [p.tolist() for p in model.positions] == [[3], [4], [5], [6]]
    assert all(p.dtype == torch.long for p in model.positions)


def test_generate_stops_at_comfyui_interrupt():
    comfy.model_management.interrupt_current_processing(True)
    try:
        with pytest.raises(comfy.model_management.InterruptProcessingException):
            decode.generate(Toy(head_script(set()), "head"), prompt(), decode.Limits(5, 0))
    finally:
        comfy.model_management.interrupt_current_processing(False)


def test_generate_advances_comfyui_progress_once_per_frame_out_of_max_frames_and_fills_it_at_the_stop(monkeypatch):
    calls = []
    update_absolute = comfy.utils.ProgressBar.update_absolute

    def recorded(bar, value, total=None, preview=None):
        calls.append((value, bar.total))
        update_absolute(bar, value, total, preview)

    monkeypatch.setattr(comfy.utils.ProgressBar, "update_absolute", recorded)
    decode.generate(Toy(head_script({3}), "head"), prompt(), decode.Limits(8, 0))
    assert calls == [(1, 8), (2, 8), (3, 8), (4, 8), (8, 8)]


class FakeGraphs:
    """A stand-in for the CUDA functions: warm_up runs the step (for real, as the warm-up on the side stream does);
    capture records nothing of the step's work (a captured graph has not run) and replay runs the step on the static
    buffers into a fixed output, as a graph replay does."""

    def __init__(self, fail=False):
        self.fail = fail
        self.captures = 0

    def warm_up(self, run):
        return run()

    def capture(self, run):
        if self.fail:
            raise RuntimeError("operation not permitted when stream is capturing")
        self.captures += 1
        output = torch.empty(1, HIDDEN)

        def replay():
            output.copy_(run())

        return replay, output


def graphed(model, graphs):
    return decode.GraphedStep(model.step, torch.zeros(1, 1, HIDDEN), model.weights, warm_up=graphs.warm_up,
                              capture=graphs.capture)


def eager_frames(script, limits):
    return decode.generate(Toy(script, "head"), prompt(), limits).frames


def test_a_graphed_step_gives_the_eager_frames_capturing_once_across_lines():
    script, limits = head_script({7}), decode.Limits(10, 2)
    model, graphs = Toy(script, "head"), FakeGraphs()
    step = graphed(model, graphs)
    assert not step.valid()
    for _ in range(2):
        assert torch.equal(decode.generate(model, prompt(), limits, step).frames, eager_frames(script, limits))
    assert step.valid() and graphs.captures == 1


def test_a_graphed_step_is_captured_again_once_comfyui_has_moved_a_weight():
    script, limits = head_script({7}), decode.Limits(10, 2)
    model, graphs = Toy(script, "head"), FakeGraphs()
    step = graphed(model, graphs)
    decode.generate(model, prompt(), limits, step)
    # a partial eviction moves a module out and back: the same values at another address
    model.weights.bias.data = model.weights.bias.data.clone()
    assert not step.valid()
    assert torch.equal(decode.generate(model, prompt(), limits, step).frames, eager_frames(script, limits))
    assert step.valid() and graphs.captures == 2


def test_reset_drops_the_graph_and_the_next_call_captures_again():
    script, limits = head_script({7}), decode.Limits(10, 2)
    model, graphs = Toy(script, "head"), FakeGraphs()
    step = graphed(model, graphs)
    decode.generate(model, prompt(), limits, step)
    step.reset()
    assert not step.valid()
    assert torch.equal(decode.generate(model, prompt(), limits, step).frames, eager_frames(script, limits))
    assert graphs.captures == 2


def test_a_step_that_cannot_be_captured_runs_eager_and_says_so_once(caplog):
    script, limits = head_script({7}), decode.Limits(10, 2)
    model = Toy(script, "head")
    step = graphed(model, FakeGraphs(fail=True))
    with caplog.at_level(logging.INFO, logger="BCVideoNodes"):
        for _ in range(2):
            assert torch.equal(decode.generate(model, prompt(), limits, step).frames, eager_frames(script, limits))
    lines = [r.getMessage() for r in caplog.records if "runs eager" in r.getMessage()]
    assert len(lines) == 1 and "operation not permitted when stream is capturing" in lines[0]
    assert not step.valid()


class FakeTupleGraphs:
    """FakeGraphs for a call with a tuple out: the capture's buffers shaped (and strided) as the warm-up's result."""

    def __init__(self, fail=False):
        self.fail, self.captures, self.warmed, self.error = fail, 0, None, None

    def warm_up(self, run):
        self.warmed = run()
        return self.warmed

    def capture(self, run):
        if self.fail:
            self.error = RuntimeError("operation not permitted when stream is capturing")
            raise self.error
        self.captures += 1
        assert self.warmed is not None  # warm_up runs before capture
        output = tuple(torch.empty_like(t) for t in self.warmed)

        def replay():
            for buffer, value in zip(output, run()):
                buffer.copy_(value)

        return replay, output


def frame_call(layer, x, cond, noise):
    """A frame-like call: several inputs of their own shapes, a tuple out (a view among them, as a transposed patch)."""
    h = layer(x + noise.sum(-1, keepdim=True).transpose(0, 1))
    return h.t(), h * cond, (h.sum(-1) > 0)


def test_a_graphed_call_copies_each_input_and_replays_a_tuple_into_its_buffers():
    layer, graphs = Toy(head_script(set()), "head").weights.requires_grad_(False), FakeTupleGraphs()
    examples = (torch.zeros(2, HIDDEN), torch.zeros(1), torch.zeros(HIDDEN, 3))
    call = decode.GraphedCall(lambda *inputs: frame_call(layer, *inputs), examples, layer, warm_up=graphs.warm_up,
                              capture=graphs.capture)
    generator = torch.Generator().manual_seed(1)
    for i in range(4):
        inputs = (torch.randn(2, HIDDEN, generator=generator), torch.tensor([0.5 + i]),
                  torch.randn(HIDDEN, 3, generator=generator))
        got = call(*inputs)
        want = frame_call(layer, *inputs)
        assert all(torch.equal(g, w) and g.stride() == w.stride() for g, w in zip(got, want, strict=True))
        assert (got is graphs.warmed) == (i == 0)  # the warm-up's result first, the graph's buffers after it
    assert call.valid() and graphs.captures == 1
    with pytest.raises(ValueError):
        call(torch.zeros(2, HIDDEN), torch.zeros(1))  # one input short


def test_a_graphed_call_that_cannot_be_captured_runs_eager(caplog):
    layer = Toy(head_script(set()), "head").weights.requires_grad_(False)
    examples = (torch.zeros(2, HIDDEN), torch.zeros(1), torch.zeros(HIDDEN, 3))
    graphs = FakeTupleGraphs(fail=True)
    call = decode.GraphedCall(lambda *inputs: frame_call(layer, *inputs), examples, layer, warm_up=graphs.warm_up,
                              capture=graphs.capture)
    inputs = (torch.ones(2, HIDDEN), torch.tensor([2.0]), torch.ones(HIDDEN, 3))
    with caplog.at_level(logging.INFO, logger="BCVideoNodes"):
        for _ in range(2):
            assert all(torch.equal(g, w) for g, w in zip(call(*inputs), frame_call(layer, *inputs), strict=True))
    lines = [r.getMessage() for r in caplog.records if "runs eager" in r.getMessage()]
    assert len(lines) == 1 and "could not be captured" in lines[0] and not call.valid()
    # the failed capture's error (and so its tensors) is kept for the process, and the weights are never tried again
    assert any(e is graphs.error for e in decode._FAILED_CAPTURES) and layer in decode._UNCAPTURABLE
    again = FakeTupleGraphs()
    with caplog.at_level(logging.INFO, logger="BCVideoNodes"):
        later = decode.GraphedCall(lambda *inputs: frame_call(layer, *inputs), examples, layer,
                                   warm_up=again.warm_up, capture=again.capture)
        assert all(torch.equal(g, w) for g, w in zip(later(*inputs), frame_call(layer, *inputs), strict=True))
    assert again.captures == 0 and not later.valid()
    assert len([r for r in caplog.records if "runs eager" in r.getMessage()]) == 1  # no second log line
    decode._UNCAPTURABLE.discard(layer)


@pytest.mark.parametrize("graphs, backend, eager", [(True, "cudaMallocAsync", False), (False, "cudaMallocAsync", True),
                                                    (False, "native", False)])
def test_on_cuda_the_async_allocator_switch_decides_whether_the_step_is_captured(monkeypatch, graphs, backend, eager):
    monkeypatch.setattr(decode, "ASYNC_ALLOCATOR_GRAPHS", graphs)
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: backend)
    assert (decode._eager_reason(torch.device("cuda")) is not None) is eager


def test_off_cuda_the_step_runs_eager_and_says_so_once(caplog):
    script, limits = head_script({7}), decode.Limits(10, 2)
    model = Toy(script, "head")
    with caplog.at_level(logging.INFO, logger="BCVideoNodes"):
        step = decode.GraphedStep(model.step, torch.zeros(1, 1, HIDDEN), model.weights)
        for _ in range(2):
            assert torch.equal(decode.generate(model, prompt(), limits, step).frames, eager_frames(script, limits))
    lines = [r.getMessage() for r in caplog.records if "runs eager" in r.getMessage()]
    assert len(lines) == 1 and "CUDA device" in lines[0]
