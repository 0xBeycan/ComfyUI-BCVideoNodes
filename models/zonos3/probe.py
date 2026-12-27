# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/probe.py (clip_window, locate_text_span,
# probe_weight, readout) and model/src/zonos3/reference/synth.py (ProbeState).
# Modified: ported onto this pack's layers.
"""The alignment probe: where in its text the model is reading, from a few attention heads.

A head of a global attention layer that attends monotonically to the text (an alignment head: LACI's head files, laci.py)
gives, for each generated row, a distribution over the text rows BOS..EOS of the prompt. The readout (Zyphra's) sums
the distributions of the probed heads, each over the text keys at its layer: its argmax is the reading position, its
centroid what LACI's ACI centre follows. Positions index the text span: 0 is BOS, text_len - 1 EOS.

A Probe is one line's (one LACI attempt's): the heads, the text span, the windows of the heads LACI masks (ACI's hard
mask: a masked head reads only its window of the text, in the readout and in the attention itself, lm.Attention), the
queries the attention layers keep for the readout, and `stop` (an observer's end of the line)."""
import torch

from .text import BOS, CODEBOOKS, EOS


class Probe:
    """`heads`: (layer, head) pairs; the text rows at prompt rows text_start..text_start + text_len - 1; `windows`:
    (layer, head) -> inclusive text window, or None (unmasked)."""

    def __init__(self, heads, text_start: int, text_len: int, windows=None):
        self.heads, self.text_start, self.text_len, self.windows = tuple(heads), text_start, text_len, windows
        self.queries = {}  # attention layer -> the line's last queries [heads, T, head_dim] (lm.Attention)
        self.stop = False


def clip_window(window: tuple[int, int], text_len: int) -> tuple[int, int]:
    lo = max(0, min(int(window[0]), text_len - 1))
    return lo, min(text_len - 1, max(int(window[1]), lo))


def locate_text_span(rows: torch.Tensor, bos: int = BOS, eos: int = EOS) -> tuple[int, int]:
    """(start, length) of the BOS..EOS text rows of prompt rows [R, 11], read from the text column."""
    text = rows[:, CODEBOOKS]
    starts = (text == bos).nonzero()
    if starts.numel() == 0:
        raise ValueError(f"no text BOS row (id {bos}) in the prompt")
    start = int(starts[0])
    ends = (text[start + 1:] == eos).nonzero()
    if ends.numel() == 0:
        raise ValueError(f"no text EOS row (id {eos}) after BOS in the prompt")
    end = start + 1 + int(ends[0])
    if bool((text[start + 1:end] < 4).any()):
        raise ValueError("a row strictly inside the text span has a special text id (< 4)")
    return start, end - start + 1


def probe_weight(heads, layers: tuple[int, ...], n_heads: int) -> torch.Tensor:
    """[len(layers), n_heads] float32 head weights: 1 on every probed head."""
    w = torch.zeros((len(layers), n_heads), dtype=torch.float32)
    for layer, head in heads:
        if layer not in layers or not 0 <= head < n_heads:
            raise ValueError(f"align probe head {(layer, head)} is not an attention head of this model")
        w[layers.index(layer), head] = 1.0
    return w


def readout(q: torch.Tensor, text_keys: torch.Tensor, layers: tuple[int, ...], weights: torch.Tensor, windows,
            scale: float) -> tuple[int, float]:
    """(argmax, centroid) of one row's weighted sum of the per-head text distributions. q [L, H, D]: the row's
    queries at the attention layers `layers` (in order); text_keys [L, T, KV, D]: the keys of the text rows there;
    weights [L, H] (probe_weight); windows: per-head inclusive text windows (a masked head reads its window,
    renormalised) or None."""
    n_layers, n_heads, head_dim = q.shape
    text_len, kv = text_keys.shape[1], text_keys.shape[2]
    w = weights.to(q.device)
    ar = torch.arange(text_len, device=q.device)
    lo = torch.zeros((n_layers, n_heads), dtype=torch.long, device=q.device)
    hi = torch.full((n_layers, n_heads), text_len - 1, dtype=torch.long, device=q.device)
    for (layer, head), window in (windows or {}).items():
        lo[layers.index(layer), head], hi[layers.index(layer), head] = clip_window(window, text_len)
    acc = torch.zeros(text_len, dtype=torch.float32, device=q.device)
    for s in range(n_layers):
        logits = torch.einsum("kgd,lkd->kgl", q[s].float().view(kv, n_heads // kv, head_dim),
                              text_keys[s].float()).reshape(n_heads, text_len) * float(scale)
        allowed = (ar[None, :] >= lo[s, :, None]) & (ar[None, :] <= hi[s, :, None])
        p = torch.softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)
        acc = acc + (p * w[s, :, None]).sum(0)
    m = (acc * ar).sum() / acc.sum().clamp_min(1e-30)
    return int(acc.argmax()), float(m)
