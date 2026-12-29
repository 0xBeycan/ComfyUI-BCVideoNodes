"""The autoregressive loop the TTS engines share, on embeddings: the engine's adapter is a StepModel (its prompt, one new
position, and what one hidden state makes: the frame's codes, the next input, the end of the line); `generate` runs it
between ComfyUI's interrupt and progress bar; `GraphedStep` replays the one-position step as a CUDA graph, and
`GraphedCall` any other fixed-shape call an adapter makes every frame (VoxCPM2's diffusion of a patch)."""
import itertools
import weakref
from typing import NamedTuple, Protocol

import torch

from ....libs import log

# Whether the step is captured while PyTorch runs on the cudaMallocAsync allocator, ComfyUI's default on CUDA. PyTorch's
# docs describe captures there (into the device's graph memory pool), and faster-qwen3-tts's hand-captured graphs are
# the Qwen3-TTS default today, but torch.compile's CUDA graphs fail there (VoxCPM2's `optimize` compiled without
# them): the pod test decides. Off, the step runs eager under that allocator.
ASYNC_ALLOCATOR_GRAPHS = True

# A failed capture's tensors (the frames of its error's traceback hold them) belong to the capture's memory pool: freed
# outside a capture, cudaMallocAsync aborts the process (CUDA "invalid argument" in its free, seen on a pod). So every
# failed capture's error is kept for the life of the process, and the weights it ran on are never captured again (a
# call per solve would leak once per solve): one call's intermediates per model, once.
_FAILED_CAPTURES = []
_UNCAPTURABLE = weakref.WeakSet()


class Frame(NamedTuple):
    """What the adapter makes of one hidden state."""
    codes: torch.Tensor | None  # the frame's codes (ids, a row of ids, a latent patch); None: the frame only ends the line
    next_embeds: torch.Tensor | None  # the next step's input [batch, 1, hidden]; not read when the line ends here
    stop: bool  # the line ends with this frame (its codes, if any, kept)


class Limits(NamedTuple):
    max_frames: int  # a line still going after this many frames is capped
    min_frames: int = 0  # a stop at frame i < min_frames is not taken


class Generated(NamedTuple):
    frames: torch.Tensor  # [frames, *codes], in order
    capped: bool  # it reached max_frames without a stop, so its end may be cut: the adapter raises with its own message


class StepModel(Protocol):
    def prefill(self, embeds: torch.Tensor) -> torch.Tensor:
        """Runs the prompt [batch, positions, hidden] into the caches (starting them afresh); the hidden state of frame
        0."""
        ...

    def step(self, embeds: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Runs `embeds` [batch, 1, hidden] at position `pos` (a long tensor [1] on the prompt's device, counted from
        the prompt's first position); the hidden state of the next frame, one tensor. Graph-safe when it is captured
        (GraphedStep)."""
        ...

    def frame(self, hidden: torch.Tensor, i: int) -> Frame:
        """Frame `i` of the line from `hidden` (sampling draws from the line's generator)."""
        ...


def generate(model, prompt, limits, graphed=None):
    """The frames of one line: `model.prefill(prompt)`, then a frame and a step until a frame stops the line (not
    before frame `limits.min_frames`) or `limits.max_frames` frames are made (`capped`; no step after the last).
    `graphed`: a GraphedStep of `model.step` to step with (None: `model.step`, eager), captured again first when
    ComfyUI has moved a weight it holds or switched its LoRA branches (GraphedStep.valid; both happen only between
    nodes and before a line, so once per line is enough).
    ComfyUI's interrupt is checked before every frame; its progress bar counts frames out of max_frames, full at the
    stop."""
    import comfy.model_management
    import comfy.utils

    step = model.step
    if graphed is not None:
        if not graphed.valid():
            graphed.reset()
        step = graphed
    bar = comfy.utils.ProgressBar(limits.max_frames)
    hidden = model.prefill(prompt)
    pos = torch.tensor([prompt.shape[1]], device=prompt.device)
    frames, count, capped = None, 0, True
    for i in range(limits.max_frames):
        comfy.model_management.throw_exception_if_processing_interrupted()
        frame = model.frame(hidden, i)
        if frame.codes is not None:
            if frames is None:
                frames = frame.codes.new_empty((limits.max_frames, *frame.codes.shape))
            frames[count] = frame.codes
            count += 1
        bar.update(1)
        if frame.stop and i >= limits.min_frames:
            bar.update_absolute(limits.max_frames)
            capped = False
            break
        if i + 1 < limits.max_frames:
            hidden = step(frame.next_embeds, pos)
            pos = pos + 1
    return Generated(frames[:count] if frames is not None else torch.empty(0), capped)


def _addresses(weights):
    """Where `weights` (an nn.Module) keep their parameters and buffers."""
    return tuple(t.data_ptr() for t in itertools.chain(weights.parameters(), weights.buffers()))


def _eager_reason(device):
    """Why a step on `device` runs eager, None when it can be captured."""
    if device.type != "cuda":
        return f"CUDA graphs need a CUDA device and this one is {device.type}"
    if not ASYNC_ALLOCATOR_GRAPHS and torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync":
        return "PyTorch runs on the cudaMallocAsync allocator, where the step is not captured (ASYNC_ALLOCATOR_GRAPHS)"
    return None


def _tensors(result):
    """The tensors of a call's result: the tensor itself, or a tuple's."""
    return result if isinstance(result, tuple) else (result,)


def _warm_up(run):
    """run() on a side stream, as PyTorch asks before a capture; its result, safe to read on the current stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = run()
    torch.cuda.current_stream().wait_stream(stream)
    for tensor in _tensors(result):
        tensor.record_stream(torch.cuda.current_stream())
    return result


def _capture(run):
    """run() captured as a CUDA graph: (its replay, its output)."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    return graph.replay, output


class GraphedCall:
    """`run(*inputs)` captured as one CUDA graph at its first call and replayed at the next ones: the inputs copied into
    the graph's buffers (`examples`: one input of each shape, dtype and device, in order), the output (a tensor or a
    tuple of tensors) in the graph's buffers (read it before the next call). The first call runs `run` for real once
    (the warm-up PyTorch asks for) and captures it without running it, so a call that advances a state does so once
    per call.

    The graph holds the addresses of what `run` reads: valid() is False once ComfyUI has moved one of `weights` (an
    nn.Module) since the capture (a partial eviction moves some modules out and back), or a LoRA set's branches were
    put on or taken off one of its Linears (their factors are its buffers then: models/common/tts/lora.Branches); the
    caller checks it before a line and captures again (reset). Whoever frees memory the graph reads (a cache, on
    ComfyUI's eviction) calls reset().

    `run` must be graph-safe: tensors out, no host read of a device value (`.item()`, a tensor as an int), the same
    kernels at every call. Off CUDA, or when the capture fails, it runs eager and the log says so once. `warm_up` and
    `capture` stand in for the CUDA functions in the tests."""

    def __init__(self, run, examples, weights, warm_up=None, capture=None):
        self.run = run
        self.weights = weights
        self._name = getattr(run, "__qualname__", repr(run))
        self._warm_up, self._capture = warm_up or _warm_up, capture or _capture
        self._inputs = tuple(torch.empty_like(example) for example in examples)
        self._replay = self._output = self._placed = None
        reason = None if capture else _eager_reason(examples[0].device)
        if reason is None and weights in _UNCAPTURABLE:
            reason = "an earlier capture on these weights failed"  # logged as a warning then
        self._eager = reason is not None
        if reason and weights not in _UNCAPTURABLE:
            log.info(f"{self._name}: {reason}; it runs eager")

    def valid(self):
        """Whether a graph is captured and every weight is where it was then."""
        return self._replay is not None and self._placed == _addresses(self.weights)

    def reset(self):
        """Drops the graph and its memory; the next call captures again."""
        self._replay = self._output = self._placed = None

    def __call__(self, *inputs):
        if self._eager:
            return self.run(*inputs)
        for buffer, value in zip(self._inputs, inputs, strict=True):
            buffer.copy_(value)
        if self._replay is not None:
            self._replay()
            return self._output
        run = lambda: self.run(*self._inputs)
        result = self._warm_up(run)
        try:
            self._replay, self._output = self._capture(run)
        except RuntimeError as error:
            _FAILED_CAPTURES.append(error)  # its tensors never freed (_FAILED_CAPTURES)
            _UNCAPTURABLE.add(self.weights)
            self._eager = True
            log.warning(f"{self._name}: the CUDA graph could not be captured ({error}); it runs eager")
            return result
        self._placed = _addresses(self.weights)
        return result


class GraphedStep(GraphedCall):
    """`step(embeds, pos)` as a GraphedCall: `example` is an input of the step's shape, dtype and device, `pos` a long
    tensor [1]; `generate` checks valid() before a line. The step must be graph-safe: one tensor out, `pos` never read
    on the host, the same kernels at every position."""

    def __init__(self, step, example, weights, warm_up=None, capture=None):
        super().__init__(step, (example, torch.zeros(1, dtype=torch.long, device=example.device)), weights,
                         warm_up=warm_up, capture=capture)
