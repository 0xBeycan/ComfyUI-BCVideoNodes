"""Prompt Relay's bookkeeping and penalty (Chen, Huang, Liu, arXiv 2604.10030; the reference code is the
Apache-2.0 GordonChen19/Wan2.2 fork, wan/text2video.py _prepare_prompts and wan/modules/model.py
build_temporal_cost).

One prompt is encoded: the global prompt, then each local prompt after a space. On the cond pass
the text cross-attention logits of every video query are lowered by a cost on each local prompt's
token columns, from the query's latent frame f and the prompt's segment [start, end):

    cost = relu(|f - midpoint| - w)^2 / (2 sigma^2),  midpoint = (start + end) // 2,  w = L // 2 - 2

with L = end - start latent frames and sigma = 1 / ln(1 / epsilon) (0.1448 at the paper's 1e-3).
The global prompt's columns and the padding cost nothing. A local prompt is thus attended freely
within w frames of its segment's middle and fades out past them.

w is floored at 0 here: the reference's L // 2 - 2 goes negative for segments under 4 latent frames,
and a negative w lowers the prompt even at its own midpoint."""
import math

import torch

from ...libs.av_timing import frame_count, latent_count, latent_of_frame


def sigma(epsilon):
    """The penalty's sigma for `epsilon`: 1 / ln(1 / epsilon)."""
    if not 0 < epsilon < 1:
        raise ValueError(f"epsilon must lie between 0 and 1, got {epsilon!r}")
    return 1.0 / math.log(1.0 / epsilon)


def local_prompts(text):
    """The local prompts of the node's text: one per non-empty line, stripped."""
    prompts = [line.strip() for line in text.splitlines() if line.strip()]
    if not prompts:
        raise ValueError("local_prompts is empty: write one local prompt per line, in the order they play")
    return prompts


def full_prompt(global_prompt, prompts):
    """The one prompt encoded: the global prompt, then each local prompt after a space (the reference's
    join)."""
    return global_prompt + "".join(" " + prompt for prompt in prompts)


def token_spans(global_prompt, prompts, tokens):
    """[(start, end)] context positions of each local prompt's tokens in the encoded full prompt.
    `tokens(text)` gives [(context position, token id)] of the text's own tokens (no start, end or
    padding tokens). The prompt is tokenized after the global prompt and after each local prompt
    in turn; each of these prefixes must tokenize to the start of the full prompt's tokens, so a
    local prompt never changes how the text before it is split."""
    full = tokens(full_prompt(global_prompt, prompts))
    ids = [token for _, token in full]
    spans = []
    start = None
    for index in range(len(prompts) + 1):
        prefix = tokens(full_prompt(global_prompt, prompts[:index]))
        end = len(prefix)
        if [token for _, token in prefix] != ids[:end]:
            what = "the global prompt" if index == 0 else f"local prompt {index} ({prompts[index - 1]!r})"
            raise ValueError(f"Prompt Relay: the text up to {what} tokenizes differently on its own than inside "
                             f"the full prompt, so its tokens cannot be told apart; reword where it meets the "
                             f"next prompt")
        if index > 0:
            if end <= start:
                raise ValueError(f"Prompt Relay: local prompt {index} ({prompts[index - 1]!r}) gives no tokens")
            spans.append((full[start][0], full[end - 1][0] + 1))
        start = end
    return spans


def latent_lengths(text, count):
    """The segment lengths widget (pixel frames, comma-separated, one per local prompt; their sum a
    Wan window's 4k + 1 frames) as latent frames per segment, or None when it is empty (each window
    split evenly). A segment starts at the latent that holds its first frame
    (libs/av_timing.latent_of_frame); the last ends at the window's last latent."""
    if not text.strip():
        return None
    try:
        frames = [int(part) for part in text.replace(" ", "").split(",") if part]
    except ValueError:
        raise ValueError(f"segment_lengths {text!r}: write whole frame counts separated by commas, e.g. 41, 40")
    if len(frames) != count:
        raise ValueError(f"segment_lengths has {len(frames)} lengths and there are {count} local prompts: give one "
                         f"length per local prompt")
    if any(length < 1 for length in frames):
        raise ValueError(f"segment_lengths {frames}: every length must be at least 1 frame")
    total = sum(frames)
    if (total - 1) % 4:
        raise ValueError(f"segment_lengths sum to {total} frames; a Wan window is 4k + 1 frames (77, 81, ...): "
                         f"make them sum to {frame_count(latent_count(total))} or {frame_count(latent_count(total) + 1)}")
    bounds = [0]
    for frame in [sum(frames[:i]) for i in range(1, count)]:
        bounds.append(latent_of_frame(frame))
    bounds.append(latent_count(total))
    lengths = [end - start for start, end in zip(bounds, bounds[1:])]
    short = [i + 1 for i, length in enumerate(lengths) if length < 1]
    if short:
        raise ValueError(f"segment_lengths {frames}: segment {short[0]} gets no latent frame of its own (a latent "
                         f"frame holds 4 frames, its first segment owns it); make it longer")
    return lengths


def segments(frames, lengths, count):
    """[(start, end)] latent frames of each of `count` local prompts in a window of `frames` latent
    frames: `lengths` in order (they must cover the window), or with None the reference's even
    split, ceil(frames / count) each and the last cut at the window's end."""
    if lengths is None:
        step = -(-frames // count)
        bounds = [(step * i, min(step * (i + 1), frames)) for i in range(count)]
        if any(end <= start for start, end in bounds):
            raise ValueError(f"Prompt Relay: {count} local prompts do not fit a window of {frames} latent frames "
                             f"({frame_count(frames)} frames)")
        return bounds
    if sum(lengths) != frames:
        raise ValueError(f"Prompt Relay's segment_lengths cover {sum(lengths)} latent frames "
                         f"({frame_count(sum(lengths))} frames) and this sampling window has {frames} "
                         f"({frame_count(frames)} frames): make them sum to {frame_count(frames)}, or leave "
                         f"segment_lengths empty to split each window evenly")
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    return [(start, start + length) for start, length in zip(starts, lengths)]


def frame_costs(bounds, spans, sigma_value, frames, keys):
    """[frames, keys] float32: the cost of each key column for a query of each latent frame (above),
    the local prompts' segments `bounds` and token `spans` in matching order."""
    cost = torch.zeros(frames, keys, dtype=torch.float32)
    frame = torch.arange(frames, dtype=torch.float32)
    for (start, end), (first, last) in zip(bounds, spans):
        window = max((end - start) // 2 - 2, 0)
        midpoint = (start + end) // 2
        cost[:, first:last] = (torch.relu((frame - midpoint).abs() - window) ** 2 / (2 * sigma_value ** 2))[:, None]
    return cost
