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
  optional `speech`, `keyframe_1` to `keyframe_16` (IMAGE)
- out: `positive` (CONDITIONING), `duration` (FLOAT seconds), `keyframes` (BCV_KEYFRAMES)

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

### Keyframes

Images connected to `keyframe_1`, `keyframe_2`, ... are keyframes: each sits at a time on the
timeline (the editor's keyframe lane), and the `keyframes` output hands them to the Wan I2V Long
Video Sampler and, on an I2V trunk, the Wan S2V Long Video Sampler, which end a chunk on each (see
[Wan video](wan.md#keyframes) and [Wan audio](wan-audio.md#the-plan)). The node declares 16 sockets
(so an API prompt that links any of them validates); the editor shows the connected ones and one
empty one after the highest.

A keyframe's time is snapped to its generated frame on the clock: the nearest multiple of 4
(`round(time * fps / 4) * 4` at the clock's generated frames' rate), the last frame of a latent,
where a chunk can end; a stored time off the grid is snapped and logged. The output is
`{fps, keys: [(frame, image), ...]}`, sorted by frame, each image's first frame; with no keyframe
connected `keys` is empty, which the samplers take as not connected. Errors: a connected keyframe
with no time ("place keyframe_N on the timeline"), one on frame 0 ("a keyframe at 0 s is the start
image: connect it to the sampler's start_image / ref_image"), two on one frame, and one past the
timeline's end (its end frame: the duration's frames snapped up to a latent's last frame; a
keyframe there ends the video on it, as `end_image`). A time stored for a socket nothing is
connected to is ignored (logged). The editor stores the times in the `timeline` value's
`keyframes` list, `{"input": "keyframe_N", "time": seconds}` each.

### The editor

The ruler reads seconds; each block shows its number, its generated frames (at the clock's
generated frames' rate, the payload's `frame_rate` after a run, 15 fps before one: the default AV
Clock's 30 fps / 2) and its prompt. Under the pointer the ruler shows the time and the frame on
screen there.

- A click on a block selects it: its prompt is in the text box under the lanes, and the click sets
  the split mark there. A double click splits the block at that point.
- A drag on the edge between two blocks moves it; the neighbour gives or takes the time. Edges snap
  to 4 generated frames, and no block gets shorter than that.
- Add splits the last block in two (a new timeline is one block over the duration). Split splits
  the selected block at the mark (its middle without one). Delete gives the block's time to the
  block before it (the first block's to the next). Equalize gives every block the same length.
- Text shows the whole timeline as `start-end: text` lines in seconds, to edit or paste (the
  blocks follow as you type). A block lasts until the next line's start (gaps and overlaps resolve
  to that), the last one to the end; a line without a time range continues the line before it (a
  prompt over several lines); a first line after 0 s gets an empty block before it. Text again
  returns to the blocks; it stays while a line does not read, with the reason shown.
- The wheel over the lanes zooms around the pointer; shift + wheel, a sideways swipe, a drag on the
  ruler or on the scroll bar scrolls; Fit shows everything. Ctrl + wheel, a pinch and the middle
  button move the graph as elsewhere.
- The end is the `duration` widget, or with `use_speech_length` the speech's length once a run has
  shown it (before that, where the blocks end); it is marked on the ruler. The last block always reaches it; what lies past it is
  dimmed and hatched: a block that starts there is left out at run time but kept in the timeline, so
  a longer duration brings it back.
- After a run with `speech` connected, the speech lane under the blocks shows its waveform and
  lines (speaker, language, text). Play / pause in the bar plays the speech, a click on a line plays
  that line, a click on the ruler or the waveform seeks; the playhead runs over the blocks and
  lights the block it is in.
- After a sampler run, the chunk lane shows where each chunk starts, and dashed lines mark the seams
  over the blocks; the next run replaces them.
- The token meter (above) counts the global prompt and every block that starts before the end; it
  shows "no count" when there is no Wan text encoder file to count with.
- The keyframe lane, over the blocks while a keyframe socket is connected, shows each keyframe's
  thumbnail at its time (its number under it; faint marks over the blocks): a core Load Image's
  preview as it is now, else the thumbnail of the last run. A drag moves it, snapped to 4 generated
  frames, from frame 4 up to the end frame; a click shows its socket, time and frame in the info line
  (and whether it is on the end or past it). A newly connected keyframe lands on the end frame when
  that is free, else in the middle of the widest gap; a disconnected one loses its time (a link
  replaced on its socket keeps it). The end frame is the last run's, or estimated from the duration
  and the frame rate before one.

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
