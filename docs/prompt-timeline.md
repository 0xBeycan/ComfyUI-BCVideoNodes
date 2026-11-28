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

## `BCVPromptTimeline` — Prompt Timeline

- in: `clip` (Wan's text encoder), `clock` (AV Clock, the sampler's), `global_prompt`, `duration`
  5.0 s (min 0.25), `use_speech_length` off, `timeline` (the editor's value), `epsilon` 0.001;
  optional `speech`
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

Keyframes are image files placed on the timeline in the editor's keyframe lane, with no cable: picked
from ComfyUI's output folder (what an earlier workflow saved, such as a T2I run on the same server) or
input folder, or uploaded from your computer (into `input/keyframes`). The enabled ones are every image
on the time axis of the Wan I2V Long Video Sampler and the Wan S2V Long Video Sampler, which both
require the `keyframes` output: the keyframe at 0 s is their start image (the I2V sampler's first
frame, the S2V sampler's reference image), and the I2V sampler, and the S2V sampler on an I2V trunk,
end a chunk on each other one (see [Wan video](wan.md#keyframes) and
[Wan audio](wan-audio.md#the-plan)).

The editor stores them in the `timeline` value's `keyframes` list, `{"image": name, "time": seconds,
"enabled": true}` each. `image` is a name as core's Load Image takes it: `pic.png` or
`keyframes/pic.png` is a file of the input folder, `t2i/run_00003_.png [output]` a file of the output
folder, read where it is (never copied). A disabled keyframe stays on the lane, dimmed, and is skipped
at run time (logged).

Each enabled keyframe's time is snapped to its generated frame on the clock: the nearest multiple of 4
(`floor(time * fps / 4 + 0.5) * 4` at the clock's generated frames' rate: a time halfway between two
grid frames takes the later, where the editor draws it), the last frame of a latent, where a
chunk can end; a stored time off the grid is snapped and logged. The timeline's end line is its
duration: a keyframe stored there lands on the frame the video ends on, its end frame E (the
duration's frames snapped up to a latent's last frame), whose own time lies up to 4 frames past the
duration (or half a frame before it): the video ends on that keyframe. Its file is read as core's Load
Image reads an image (EXIF orientation applied, RGB, alpha dropped). The output is `{fps, keys: [(frame,
image), ...]}`, sorted by frame; the keyframe at 0 s is `keys[0]`, on frame 0. The enabled keyframes are
8 generated frames apart, counting the start at frame 0: one at 0 s (the start image), the others on
frame 8 or later and 8 apart. 8 frames are the shortest chunk both keyframe samplers end on a keyframe
after another (the I2V sampler's two latents of new frames, the S2V sampler's two latents). Errors: a
keyframe on frame 4 (closer than 8 frames to the start), two closer than 8 frames to each other (the
error names both and their frames), one past the end frame, and a file that is missing or not an image
("re-pick it in the timeline"). The editor never places a keyframe that breaks these rules, so
they matter only for a `timeline` value written by hand or through the API. The node runs
again when a keyframe's file changes under the same name (its files are hashed, as core's Load Image
does).

### The editor

The ruler reads seconds; each block shows its number, its generated frames and its prompt. Under the
pointer the ruler shows the time and the frame on screen there. The generated frames' rate is the
clock's `audio_map_fps`, read before any run off the AV Clock node linked to `clock` (also through
reroutes and subgraphs): `out_fps / multiplier` with `retime` interpolate, `gen_fps` with resample, so
it follows an edit of that node at once. Without a linked AV Clock (or with one of its widgets linked)
it is the last run's, else 15 fps (the default AV Clock's 30 fps / 2); the bar's tooltip says which.
The 4-frame snap, the keyframe spacing and the end frame all use it.

- A click on a block selects it: its prompt is in the text box under the lanes, and the click sets
  the split mark there. A double click splits the block at that point.
- A drag on a block's body moves the block, its prompt and its length together, to another place among
  the blocks: a line marks where it lands, and the blocks stay contiguous from 0. A press that moves
  less than a few pixels stays a click.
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
- The end line is the `duration` widget, or with `use_speech_length` the speech's length once a run
  has shown it (before that, where the blocks end): the video's one end. It is marked on the ruler,
  the last block always reaches it (its frames run to the end frame E, as a keyframe on the end
  line's), Fit shows up to it, and a keyframe on it is drawn on it (its box pulled inward). What lies
  past it is dimmed and hatched: a block that starts there is left out at run time but kept in the
  timeline, so a longer duration brings it back.
- After a run with `speech` connected, the speech lane under the blocks shows its waveform and
  lines (speaker, language, text). Play / pause in the bar plays the speech, a click on a line plays
  that line, a click on the ruler or the waveform seeks; the playhead runs over the blocks and
  lights the block it is in.
- After a sampler run, the chunk lane shows where each chunk starts, and dashed lines mark the seams
  over the blocks; the next run replaces them.
- The token meter (above) counts the global prompt and every block that starts before the end; it
  shows "no count" when there is no Wan text encoder file to count with.
- The keyframe lane, over the blocks, shows each keyframe's thumbnail at its time, numbered in time
  order, as soon as it is placed (the server makes the thumbnail from the file), with faint marks over
  the blocks. Each thumbnail sits in a box centred on its time that never overlaps another: it narrows
  to the space up to the midpoint towards each neighbour (the image fitted inside, its aspect kept), and
  at the lane's ends it moves inward rather than out of the lane. The outline tells the state at any
  size: red a missing or unreadable file (replace it) or a keyframe that needs moving (below), white
  selected (inside the red outline when both), grey and dashed disabled (the image dimmed).
  - + Keyframe (the bar under the buttons): From outputs… opens the gallery of the output folder's
    images (the input folder's with Input), newest first, with a filter on the name; click the images
    to pick (their order is numbered), Add places them. Upload… uploads image files (PNG, JPEG, WebP)
    into `input/keyframes` and places them. Image files dropped on the lanes from your computer are
    uploaded and placed at the drop; an image dragged from ComfyUI's queue / media assets panel is placed
    at the drop where it is (an output image as `name [output]`), but a preview's (a file of ComfyUI's
    temp folder, which ComfyUI empties when it starts) is first copied into `input/keyframes` as an upload.
  - Every keyframe, enabled or not (so enabling one never breaks the rule), sits on a valid frame: a
    multiple of 4, 8 generated frames from every other keyframe counting the start at frame 0 (frame 0
    itself, or frame 8 and later), at most the end frame. The end frame is the linked AV Clock's (the
    duration's frames on it, snapped up to a latent's last frame), else the last run's, else estimated
    from the duration and the frame rate. A keyframe is drawn at the frame it lands on, one on the end
    frame on the end line.
  - The keyframe at 0 s is the start image (the Wan I2V sampler's first frame, the S2V sampler's
    reference image): its box is labelled "start" with a green corner flag, the others numbered after
    it, and the info line and the tooltip over it say so.
  - A keyframe placed before the clock or the duration changed can end up off a valid frame (on frame
    4, closer than 8 frames to another, or past the end). It is drawn red, with "N keyframes need
    moving" in the bar, until you drag it onto a valid frame; nothing moves it on its own, and the run
    refuses an enabled one with an error naming it.
  - A new keyframe lands on frame 0 when it is free, else on the end frame when it is valid, else in
    the middle of the widest gap that takes one (at least 16 frames between its neighbours, frame 0
    one of them); several take as many such frames, the first picked on the earliest. A drop lands on
    the valid frame nearest it (the end frame at the end line). Images that find no valid frame are
    not added, and the info line says how many and why.
  - A click selects a keyframe (its image, time and frame in the info line, and whether it is the
    start, on the end or past it); shift or ctrl + click adds one to the selection or takes it out; a
    click on the empty lane clears it. Disable / Enable, Replace (one keyframe: the gallery or an upload, its time
    kept) and Delete act on the selection.
  - A drag works as a block's: a press that moves less than a few pixels stays a click; then the
    keyframe is outlined and a line marks where it lands, the valid frame nearest the pointer (snapped
    to 4 generated frames, the end frame at the end line, the info line naming it), and it moves there
    on release (a keyframe dropped on the end line is stored at the duration). Dragged onto another
    keyframe's box, the two change places (their times swap). When no frame is valid the outline turns
    red, the info line says why, and the keyframe stays where it was.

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
