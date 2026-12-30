"""Prompt Relay's bookkeeping and penalty (Chen, Huang, Liu, arXiv 2604.10030; the reference code is the
Apache-2.0 GordonChen19/Wan2.2 fork, wan/text2video.py _prepare_prompts and wan/modules/model.py
build_temporal_cost).

One prompt is encoded: the global prompt, then each local prompt after a space. On the cond pass
the text cross-attention logits of every video query are lowered by a cost on each local prompt's
token columns, from the query's latent frame f and the prompt's segment [start, end):

    cost = relu(|f - midpoint| - w)^2 / (2 sigma^2),  midpoint = (start + end) // 2,  w = L // 2 - 2

with L = end - start latent frames and sigma = 1 / ln(1 / epsilon) (0.1448 at the paper's 1e-3).
The global prompt's columns and the padding cost nothing. A local prompt is thus attended freely
within w frames of its segment's middle and fades out past them. The reference splits one window
into the segments; here they come from the Prompt Timeline's blocks (pipelines/prompt_timeline.py)
in the window's latent frames, and may reach past either end of it.

w is floored at 0 here: the reference's L // 2 - 2 goes negative for segments under 4 latent frames,
and a negative w lowers the prompt even at its own midpoint."""
import math

import torch


def sigma(epsilon):
    """The penalty's sigma for `epsilon`: 1 / ln(1 / epsilon)."""
    if not 0 < epsilon < 1:
        raise ValueError(f"epsilon must lie between 0 and 1, got {epsilon!r}")
    return 1.0 / math.log(1.0 / epsilon)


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
    start = 0  # set by the first pass (the global prompt's end) before any pass reads it
    for index in range(len(prompts) + 1):
        prefix = tokens(full_prompt(global_prompt, prompts[:index]))
        end = len(prefix)
        if [token for _, token in prefix] != ids[:end]:
            what = "the global prompt" if index == 0 else f"the local prompt {prompts[index - 1]!r}"
            raise ValueError(f"Prompt Relay: the text up to {what} tokenizes differently on its own than inside "
                             f"the full prompt, so its tokens cannot be told apart; reword where it meets the "
                             f"next prompt")
        if index > 0:
            if end <= start:
                raise ValueError(f"Prompt Relay: the local prompt {prompts[index - 1]!r} gives no tokens")
            spans.append((full[start][0], full[end - 1][0] + 1))
        start = end
    return spans


def frame_costs(bounds, spans, sigma_value, frames, keys):
    """[frames, keys] float32: the cost of each key column for a query of each of the window's `frames`
    latent frames (above), the local prompts' segments `bounds` (in the window's latent frames, any
    of them partly or wholly outside it) and token `spans` in matching order."""
    cost = torch.zeros(frames, keys, dtype=torch.float32)
    frame = torch.arange(frames, dtype=torch.float32)
    for (start, end), (first, last) in zip(bounds, spans):
        window = max((end - start) // 2 - 2, 0)
        midpoint = (start + end) // 2
        cost[:, first:last] = (torch.relu((frame - midpoint).abs() - window) ** 2 / (2 * sigma_value ** 2))[:, None]
    return cost
