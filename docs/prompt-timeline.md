# Prompt Timeline

Prompts placed on the video's timeline in seconds: a global prompt holds the scene for the whole
video, and each block of the timeline holds its own prompt over its stretch of seconds. The Wan
samplers apply it with Prompt Relay (arXiv 2604.10030), training-free; its logic follows the paper's
Apache-2.0 reference code (the GordonChen19/Wan2.2 fork). Category `BCVideoNodes/Wan`.

Status: written and tested against the reference formula on a toy model and with stand-in samplers;
not yet run with a real model. The reference was tested on Wan 2.2 T2V; the patch reaches every Wan
trunk's text cross-attention (tested at toy size on core's T2V, S2V and HuMo trunks: the penalty is
built for the sampled latent's frames, which a wrapper on the model reads from its input, and an S2V
trunk's reference and motion tokens after the video get none). Whether I2V, S2V and CoInteract follow
it as T2V does is a pod test.

## Prompt Timeline

- in: `clip` (Wan's text encoder), `clock` (AV Clock, the sampler's), `global_prompt`, `duration`
  5.0 s (min 0.25), `use_speech_length` off, `timeline` (the editor's value), `epsilon` 0.001;
  optional `speech`
- out: `positive` (CONDITIONING), `duration` (FLOAT seconds)

The `timeline` widget is edited in the node's timeline editor: blocks contiguous from 0 s, each with
its prompt (an empty one leaves only the global prompt there), their edges snapped to 4 generated
frames on the clock. The timeline is `duration` long, or with `use_speech_length` and a `speech`
connected, the speech's whole length (its trailing silence included); link the `duration` output into
the sampler's `duration`, so the video and the timeline are as long. The last block runs to the
duration; blocks that start at or past it are left out (logged). A connected `speech` is shown under
the blocks after a run (the node is an output node, so it runs on its own: TTS -> Prompt Timeline
shows the speech to lay the blocks out on).

The global prompt and the block texts are encoded as one prompt (`global text1 text2 ...`), and each
block's tokens are found in it. The positive carries the blocks (their seconds and token spans); use a
plain text encode for the negative. The token meter under the editor counts the prompt's tokens with
Wan's umt5-xxl tokenizer, red past 512 (Wan's text context); it reads the tokenizer from a Wan text
encoder file in `ComfyUI/models/text_encoders` (no weights are loaded).

## On the samplers

The Wan T2V Sampler, Wan I2V Long Video Sampler, Wan S2V Long Video Sampler and CoInteract Long Video
Sampler read the blocks off their `positive` and put Prompt Relay on every model they sample with
(both experts of a two-expert run), once per run; another sampler sees the plain prompt. On the
positive pass, every block's text cross-attention lowers each block prompt's logits for the video
frames away from its block:

    cost = relu(|frame - midpoint| - w)^2 / (2 sigma^2)

in latent frames, with `midpoint` the block's middle, `w = length // 2 - 2` (floored at 0, where the
reference code goes negative for blocks under 4 latent frames) and `sigma = 1 / ln(1 / epsilon)`
(0.1448 at the paper's 0.001). The global prompt's tokens are never penalized; the negative pass is
untouched. Masked calls run on PyTorch's SDPA (sage and flash attention take no mask).

Every chunk gets the blocks at its place in the video: a block's start and end become generated
frames on the sampler's clock (frame n sits at n / audio_map_fps seconds: 15 fps for 16 -> x2 -> 30),
snapped to the nearest latent boundary, and the chunk's window sees them from its first latent. A
block that spans a seam keeps its middle where it is in the video, so a seam makes no prompt boundary
of its own; a block a chunk does not reach is lowered over all of that chunk. Past the last block (a
last chunk run past the duration) only the global prompt holds. After sampling, the sampler sends the
editor the times its chunks' own frames start at, drawn as the chunk lane.
