# Prompt Relay

Prompt Relay (arXiv 2604.10030) times actions inside one generation window
without training: a global prompt holds the scene for the whole window, and
each local prompt holds its own stretch of frames. The logic follows the
paper's Apache-2.0 reference code (the GordonChen19/Wan2.2 fork).

Status: written and tested against the reference formula on a toy model; not
yet run with a real model. The reference was tested on Wan 2.2 T2V; the patch
reaches every Wan trunk's text cross-attention (tested at toy size on core's
T2V, S2V and HuMo trunks: the penalty is built for the sampled latent's frames,
which a wrapper on the model reads from its input, and an S2V or HuMo trunk's
reference and motion tokens after the video get none), and whether I2V and the
audio trunks follow it is a pod test.

## Prompt Relay

- in: `model` (a Wan model), `clip` (Wan's text encoder)
- widgets: `global_prompt`, `local_prompts` (one per line, in playing order),
  `segment_lengths` (frames per local prompt, comma-separated, e.g. `41, 40`;
  empty: split evenly), `epsilon` 0.001
- out: `model` (patched), `positive` (CONDITIONING)

The global prompt and the local prompts are encoded as one prompt
(`global local1 local2 ...`), and each local prompt's tokens are found in it.
On the positive pass, every block's text cross-attention lowers each local
prompt's logits for the video frames away from its segment:

    cost = relu(|frame - midpoint| - w)^2 / (2 sigma^2)

in latent frames, with `midpoint` the segment's middle, `w = length // 2 - 2`
(floored at 0, where the reference code goes negative for segments under 4
latent frames) and `sigma = 1 / ln(1 / epsilon)` (0.1448 at the paper's
0.001). The global prompt's tokens are never penalized. The negative pass is
untouched: use a plain text encode for the negative. Masked calls run on
PyTorch's SDPA (sage and flash attention take no mask).

`segment_lengths` are pixel frames and must sum to the window's length, 4k + 1
(81, 77, ...). Each segment starts at the latent frame that holds its first
frame: `41, 40` is 11 and 10 latent frames of 21. Empty, each window is split
evenly as the reference does (ceil(latent frames / prompts) each, the last
shorter).

It applies per sampling window, from that window's own latent frames: in a
chunked run every chunk replays the same local prompts over its frames. With
`segment_lengths` set, a window of another length (a shorter last chunk) stops
with an error naming the lengths to use; empty lengths fit every window.
