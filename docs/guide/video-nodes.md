# Video nodes

Load a video at the generation size of the model it is for, fit the reference
image to it, save the result, compare two videos, set the timing of an
audio-video generation (AV Clock), retime the generated frames on it (Frame
Interpolate, Frame Resample), match their colours chunk by chunk (Segment
Color Match) and match a video's colour to a reference (Color Match). Decoding and encoding use
PyAV, which comes with ComfyUI. Load Video, Save Video, the Video Comparer and
Preview Video play in the node: the pack's player, drawn on the node, with a
play button, a seek bar and, when the clip has sound, a mute button. Nothing plays until
asked, the clip loops, and the node keeps the size you give it. A press on
the seek bar pauses the clip and seeks, a drag that starts on it scrubs
(the picture stays on screen while each seek lands), and the clip plays on
from there on release when it was playing; the seek bar stops
short of the node's bottom corners, which resize it. Labels are cut to the
node's width. The player works in both of ComfyUI's node renderers, the
canvas and Vue nodes.

The node shows a large clip scaled down; two buttons at the right of the
player's top row show its real pixels. The magnifier turns the loupe on and
off: while it is on and the pointer is over the picture, a square beside the
pointer shows the pixels around it at 1:1, one video pixel per physical
screen pixel, never smoothed. The ⛶ button opens the clip over the whole
browser window, playing the node's own video (no second decode). It opens at
fit; the wheel zooms around the pointer from fit or 1:1, whichever is
smaller, up to 8x of 1:1 or fit, whichever is larger (a clip smaller than the
window: from 1:1), and stops at 1:1 on the way; a drag pans, a double-click
switches between fit and 1:1. Keys: `1` 1:1, `0` fit, `M` the loupe, Space
play / pause, Left / Right one frame back / forward (at the clip's frame
rate), Esc close (as does the button at the bottom right). At 1:1 and above
the picture is drawn without smoothing, so at 1:1 every video pixel is one
screen pixel exactly; below 1:1 it is smoothed. The bar at the bottom holds
the play button, the time, the seek bar (it scrubs as the node's does), the
mute button when the clip has sound, the frame number while paused, the zoom
(in % of 1:1, marked "(1:1)" at exactly 1:1) and the loupe. The Video
Comparer splits at the pointer there at every zoom, and its loupe shows A
left of the pointer's pixel and B from it on; Load Video keeps its crop
dimmed and outlined. No key, copy, cut or paste reaches the graph while the
viewer is open (undo and redo included), and the app's shortcuts (save, open,
select all, ...) and Tab do nothing there; the browser keeps its zoom, reload
and developer tools; closing it leaves the node as it was, playing or paused
as you left it.
Neither the loupe nor the viewer is saved into the workflow.

Load Video and Save Video have the display names of ComfyUI core's own Load
Video and Save Video, which the node search lists first: type `BCV` in the
search to list this pack's nodes (their node ids start with `BCV`).

## `BCVLoadVideo` — Load Video

Loads a video one frame at a time, cropped and resized to the model's
generation size (or, at `resolution` `source`, cut at the video's own size)
straight into the output, which is allocated once at its final frame count:
the full-resolution clip never sits in memory.

- in: `video` (a video file of ComfyUI's input folder; the node's `choose
  video to upload` button, or a video file dropped on the node, uploads one
  there and selects it; a video dragged from the queue or the media assets
  panel is selected where it is, as `name [output]` or `name [temp]`)
- widgets: `model` `None` (or `Wan`, `SCAIL`), `resolution` `source`
  (a fresh node loads the file as it is), `orientation` `auto`,
  `force_fps` (empty), `start_frame` 1, `frame_count` (empty), `precision`
  `fp16` (or `fp32`), `seconds` (a slider: `frame_count` as a duration; the
  loader ignores it), `fps_mode` `max` (or `exact`)
- out: `images` (IMAGE), `audio` (AUDIO of the loaded range; none when the
  file has no audio), `video_info` (BCV_VIDEO_INFO, for Get Video Info and
  Load Reference Image)

The sizes are the models' generation sizes, portrait (width x height); `None`
is no model, with Conform Video's sizes:

| `model` | `resolution` | Size | Frames |
|---------|--------------|------|--------|
| `Wan`   | `480p`, `720p`, `source` | 480 x 832, 720 x 1280, the video's own cut to /16 | 4n+1 |
| `SCAIL` | `512p`, `704p`, `source` | 512 x 896, 704 x 1280, the video's own cut to /32 | 4n+1 |
| `None`  | `480p`, `720p`, `1080p`, `source` | 480 x 854, 720 x 1280, 1080 x 1920, the video's own | every frame |

`resolution` offers the chosen model's labels. When `model` changes, the
label stays if the new model has it (`720p`, `source`), else it moves to the
label at the same place among the new model's sizes (`480p` <-> `512p`,
`720p` <-> `704p`, `1080p` -> the largest); a loaded workflow keeps its
value. A label of another model that reaches the loader is an error.
`orientation` `auto` is portrait when the video is taller than wide,
otherwise landscape (a square video is landscape); `landscape` and `portrait`
force one. Landscape swaps width and height. The frame is cut centred to the
size's aspect ratio, then resized with lanczos.

`source` keeps the video's own pixels, never resized. With an `orientation`
opposite to the video's, the frame is cut centred to that orientation's
aspect, keeping the short side (1920 x 1080 as portrait: 608 x 1080);
orientation never rotates the picture. With `Wan` or `SCAIL` each side is
then cut, centred, down to the model's grid (Wan 16, SCAIL 32, the steps
their core nodes take: 720 x 405 is 720 x 400 for Wan, 704 x 384 for SCAIL);
a video smaller than the grid is an error. `None` has no grid, so its
`source` is the video's own size, and no frame rule: every frame of the range
is loaded.

Which frames are loaded:

- `force_fps`: empty keeps the video's own frame rate as it is (a 29.97 fps
  video loads at 29.97), whatever `fps_mode`. A number above 0 sets the
  loaded frame rate as `fps_mode` says:
  - `max` (the default): `force_fps` is an upper limit. A video faster than
    it is brought down to it; a video at or below it loads at its own rate,
    every frame, none repeated (with `30`: 60 fps loads at 30, 24 fps at 24,
    16 fps at 16, 29.97 fps at 29.97).
  - `exact`: the loaded rate is `force_fps` exactly as typed (`30` loads at
    30, also from a 29.97 or a 16 fps video).

  The frames are the video's real frames on the loaded rate's time grid:
  output frame m is the first frame at or after m / that rate seconds. Below
  the video's rate frames are dropped (30 to 24 drops one frame in five);
  above it, with `exact` only, frames are repeated (16 to 32: the first frame
  once, then every frame twice; 29.97 to 30: one frame in a thousand shows
  twice); a frame is never blended or interpolated. A rate a hair below the
  video's drops a frame early, in both modes: 29.97 on a 30000/1001 clip
  skips the second frame, then keeps every frame for about a million (some
  nine hours at that rate). Leave `force_fps` empty to keep every frame at
  the video's own rate. A workflow saved before `fps_mode` existed gets
  `max`: a `force_fps` above its video's rate now loads the video's own rate;
  pick `exact` for the repeated frames it loaded before.
- A video with a variable frame rate (frames not evenly spaced in time, as
  from a phone or a screen recorder) is loaded by its frames' own times:
  output frame m is the first frame whose timestamp is at or after m / the
  loaded rate seconds, so motion keeps its speed in the constant-rate output.
  Its own rate, what an empty `force_fps` loads and `fps_mode` `max` compares
  with, is its average: its frame intervals over the time from its first frame
  to its last (`source_fps`; `source_duration` is that time and one average
  frame). Its audio starts at the first loaded frame's own time and lasts as
  long as the loaded frames. Intervals within one tick of the container's
  clock count as a constant rate (30 fps in Matroska's milliseconds is 33, 33
  and 34 ms apart), which loads as above.
- `start_frame` (counted from 1) and `frame_count` (empty: every frame from
  `start_frame` on) count the frames `force_fps` kept. A `start_frame` past
  the last frame, or a `frame_count` that runs past it, is an error that says
  how many frames there are, on which grid (`force_fps`, or a variable-rate
  video's average rate), and what to set.
- The count is then cut down to the model's 4n+1 (a 100-frame range loads 97;
  with `None`, 100): the range's last frames are dropped, the audio ends with
  the loaded frames, and the console names the cut ("100 frames -> 97 for
  Wan's 4n+1: the last 3 dropped, audio cut to match").
- A `force_fps` or a `frame_count` that is not a number is an error, and so
  is an `fps_mode` other than `max` or `exact` (an API prompt).

`frame_count` and `seconds` follow each other in the node, at the loaded
frame rate (`force_fps` as `fps_mode` makes it, or the video's own):

- A `frame_count` typed in the node is set, once you leave the field or press
  Enter, to the nearest count of the model's frame rule (Wan, SCAIL: 4n+1; a
  tie goes to the smaller: 220 -> 221, 219 -> 217, 218 -> 217; `None`: as
  typed), and to at most the maximum: what an empty `frame_count` loads for
  the file, `model`, `force_fps`, `fps_mode` and `start_frame` (a 233-frame clip from
  frame 1: 999 -> 233). Empty stays empty, the whole clip; a value that is not
  a whole number of at least 1 stays as typed and shows the loader's error.
- Moving `seconds` sets `frame_count` to the nearest valid count for that
  duration, clamped the same way. The slider spans one frame to the maximum's
  duration, in steps of 0.1 s; at its right end `frame_count` is empty (the
  whole clip), which is also where it sits for an empty `frame_count`, its
  default.
- A change of the file, `model`, `force_fps`, `fps_mode` or `start_frame` moves the
  slider's span, and sets a `frame_count` into it (to the new maximum when it
  is above it, to the nearest count of a new model's rule). Loading a workflow
  never changes its `frame_count`: an older workflow gets the slider at its
  default and keeps its count.
- `seconds` is only a display: the loader reads `frame_count`, never the
  slider's value, so a saved `seconds` that disagrees with `frame_count`
  changes nothing. A count that reaches the loader off the rule (an API
  prompt) is cut down to the 4n+1 below it, as above.
- What the node sets from the server's answer (the slider, a `frame_count`
  set into a new range) is no edit of yours: it adds no undo step, keeps the
  redo history and leaves a workflow just opened unmodified.

`precision`: `fp16`, the default, stores the frames as float16, half the RAM
of an `fp32` load (901 frames at 720 x 1280: 4.98 GB instead of 9.96 GB).
`fp32` stores them as float32, as every IMAGE. float16 keeps every 8-bit
level of the video exactly (its step near 1.0 is an eighth of a level).
Core resizes and scales a clip in the dtype it gets, and OpenCV refuses
float16, so the pack's nodes read an `fp16` clip back as the float32 values
an `fp32` load holds, a frame at a time (the samplers a chunk's window at a
time, before core sees it), never the whole clip at once, and compute what
they compute on `fp32`. What they make from an `fp16` clip is float16 too:
the pose images, the SAM 3.1 Multiplex mask, the final mask, `bg_images` and
SCAIL-2's colored driving mask (8-bit levels or 0 / 1, exact in float16), and
the samplers' output (core's decoded frames rounded to float16; every chunk
is still seeded with them as decoded, so the generation is `fp32`'s). Face
Crop's crops stay float32: resized, they are not 8-bit levels. Save Video
writes the frames as they come: from Load Video's `fp16` clip 8-bit output is
the same and 10-bit output can be one 10-bit step off; from the samplers'
float16 output about 2% of the values sit close enough to a rounding edge to
come out one 8-bit level off. Nodes of other packs, core's included, get the
float16 clips as they are: pick `fp32` when such a node needs float32 frames.

Colour: YUV is converted to RGB with the stream's own colour matrix and range,
as the file is tagged; an untagged stream is read as BT.601 limited range,
FFmpeg's default. A video stored rotated is turned upright.

Audio: the first audio stream, from `start_frame`'s time for the loaded
frames' duration, both on the loaded rate's time grid: (`start_frame` - 1) /
`loaded_fps` seconds on, for `loaded_frame_count` / `loaded_fps` seconds. The
audio is the video's own, never stretched, so it stays in sync whether
`force_fps` drops or repeats frames and after the 4n+1 cut.

`video_info` holds `audio`, the `audio` output itself (not a copy), then the
`model` (`None` for no model), the `resolution` and the resolved
`orientation`, then the source's `source_fps`, `source_frame_count`,
`source_duration`, `source_width` and `source_height` (as displayed), then
the loaded batch's `loaded_fps` (the loaded rate `force_fps` and `fps_mode` give, or the source's rate),
`loaded_frame_count`, `loaded_duration`, `loaded_width` and `loaded_height`.

The preview plays the source file in the browser as the loader will take it:
sampled at the loaded rate when it is not the video's own, looping over `start_frame` / `frame_count`, the part
the crop cuts away dimmed. The browser's frame at a tick can be one off the
loader's. What the loader will load comes from the server, which answers from
the loader's own code (a probe of the file, no full decode): the label shows
the exact frame count, rate and size, and a value the loader would reject
shows the loader's own error over the picture. A file the browser cannot play
(HEVC in Chromium, with or without sound) shows "the browser cannot play this
file" with the label of what the loader will load. An empty `force_fps` shows
the source's frame rate greyed in the widget, an empty `frame_count` the
frames from `start_frame` on at the kept rate (before the 4n+1 cut); the
widget's value stays empty.

## `BCVGetVideoInfo` — Get Video Info

- in: `video_info`
- out: its 14 fields in the order above: `audio` (AUDIO), `model`,
  `resolution`, `orientation` (STRING), `source_fps` (FLOAT),
  `source_frame_count` (INT), `source_duration` (FLOAT), `source_width`,
  `source_height` (INT), `loaded_fps` (FLOAT), `loaded_frame_count` (INT),
  `loaded_duration` (FLOAT), `loaded_width`, `loaded_height` (INT).
  `loaded_fps` is the rate to give Save Video.

Wire Save Video's and the Video Comparer's `audio` from here, not from Load
Video: it is Load Video's audio itself, and ComfyUI keeps every output of a
node, the frames included, until all the nodes linked to it have run. Save
Video and the Video Comparer run last, so a link from Load Video keeps its
frames in memory to the end of the run; Get Video Info runs right after Load
Video, and Load Video's frames go as soon as their last reader is done (when
ComfyUI's cache lets them go: under RAM pressure, or with `--cache-none`).

On the classic canvas, the `source_` and `loaded_` outputs are drawn in a
colour per group (source amber, loaded sky blue). A thin line across the
node, halfway between the group's first slot and the slot above it, opens
each group, and the group's name sits at the left of its first slot, below
the line. The Vue nodes renderer of frontend 1.59.15 draws neither: it offers
no API for it, colouring a slot by its type only and never calling the node's
`onDrawForeground`.

## `BCVLoadReferenceImage` — Load Reference Image

Loads an image as core's Load Image does (EXIF orientation applied, the alpha
channel as the mask, 1 - alpha; without alpha core's empty 64 x 64 mask) and
fits it to `video_info`'s `loaded_width` x `loaded_height` by a centre crop
to that aspect and a lanczos resize, the fit Load Video gives its frames at a
sized `resolution`, so the reference matches the video's model, resolution
and orientation. At `resolution` `source` Load Video cuts its frames without
a resize; the reference is still cropped and resized to their size. The mask
is fitted the same way.
The node shows the fitted image. With the sampler at the same size, core's
placement of the reference (a centre crop to the generation's aspect ratio,
then a resize) changes nothing. The same image is also output at its own
resolution, not resized (EXIF orientation applied, alpha as the mask the
same way), for a crop that keeps the full detail: SCAIL-2 Preprocess's
`face_crop` cuts its face close-up from it.

- in: `image` (an image of the input folder, with core's upload), `video_info`
- out: `resized_image` (IMAGE), `resized_mask` (MASK), fitted to the video;
  `source_image` (IMAGE), `source_mask` (MASK), at the image's own
  resolution (link `source_image` to SCAIL-2 Preprocess's `reference_source`)

## `BCVConformVideo` — Conform Video

Fits a video to the nearest standard size: 480p (480 x 854), 720p (720 x
1280) or 1080p (1080 x 1920), portrait, landscape swapped. A pixel resize, not
diffusion.

- in: `images`
- widgets: `fit` `crop` (default: resized to cover the size, the overflow cut
  off centred) or `pad` (resized to fit inside it, centred between black
  bars); `method` `lanczos` (default), `bicubic`, `bilinear`, `area`,
  `nearest-exact`, `bislerp` (comfy.utils.common_upscale's)
- out: `images`

The target is automatic. The orientation is the frames' (portrait when taller
than wide, otherwise landscape, as Load Video's `auto`); the size is the one
whose scale on the short edge is closest to 1, measured as |log(target /
short edge)|: a short edge of 512 goes to 480p, 600 and 704 to 720p, anything
above 1080 to 1080p. The boundaries (about 588 and 882) are not whole numbers,
so no short edge ties. The frames are resized one at a time into one output;
a video already at its target size is returned untouched, with no work done.

## `BCVSaveVideo` — Save Video

Writes the frames as a video file, one frame at a time.

- in: `images`; optional `audio` (muxed in and cut to the video's length;
  from Get Video Info, see there)
- widgets: `fps` 24 (wire Get Video Info's `loaded_fps` to keep the source's
  timing), `filename_prefix` `video/ComfyUI` (subfolders and ComfyUI's name
  tokens work; a counter is appended: `video/ComfyUI_00001_.mp4`), `codec`
  `h264-mp4`, `crf`, `preset`, `pix_fmt` (defaults: the codec's, below),
  `save_output` (on: the output folder; off: the
  temp folder, which ComfyUI empties when it starts), `save_metadata` (on: the
  workflow and the prompt are written into the file, so dropping it on
  ComfyUI loads the workflow, and the run's performance with ComfyUI-BCNodes'
  Process Monitor, [below](#performance-metadata); ComfyUI's
  `--disable-metadata` turns it off)
- out: `save_config` (`BCV_SAVE_CONFIG`): the `codec`, `crf`, `preset` and
  `pix_fmt` it writes with, for the Video Comparer; the node plays the saved
  file

`codec` picks the encoder and the container. `crf`, `preset` and `pix_fmt`
offer that codec's values; changing the codec resets them to its defaults (a
loaded workflow keeps its values):

| `codec`    | Encoder | `crf` (default) | `preset` (default) | `pix_fmt` (default first) | Audio |
|------------|---------|-----------------|--------------------|---------------------------|-------|
| `h264-mp4` | libx264 | 0-51 (19) | `ultrafast` ... `placebo` (`slow`) | `yuv420p`, `yuv420p10le`, `yuv444p` | AAC |
| `h265-mp4` | libx265, tagged `hvc1` | 0-51 (22) | `ultrafast` ... `placebo` (`medium`) | `yuv420p10le`, `yuv420p` | AAC |
| `av1-webm` | SVT-AV1 | 1-63 (23) | `0` (slowest) ... `13` (`8`) | `yuv420p10le`, `yuv420p` | Opus |
| `vp9-webm` | libvpx-vp9 | 0-63 (20) | cpu-used `0` (slowest) ... `5` (`1`) | `yuv420p` | Opus |

- `crf`: constant quality; lower is better quality and a larger file.
- `preset`: encode speed against file size at the same `crf`; a slower
  preset gives a smaller file. h264-mp4 defaults to `slow`: on a 720x1280
  30 fps 15 s clip at crf 19, it kept the most fine detail of the
  normal-size presets against a lossless encode, for about 1.4 s more than
  `medium` per 15 s.
- `pix_fmt`: `yuv420p` plays everywhere; `yuv420p10le` is 10 bits, less
  banding, not every player; `yuv444p` keeps the full colour resolution, for
  editing.

h264-mp4 plays everywhere; h265-mp4 is smaller at the same quality; av1-webm
smaller still and slower to encode; vp9-webm plays in every browser.

Colour: the frames are written as BT.709 YUV in limited (tv) range and tagged
BT.709 (matrix, primaries and transfer), so players show the pixels as they
are. 8-bit formats go through FFmpeg's scaler (bicubic) from the frames
rounded to 8 bits; 10-bit ones are computed with the BT.709 formula from the
float frames (FFmpeg's scaler writes 10-bit white 0.3% too bright). Odd frame
sides are padded to even, as 4:2:0 needs, by repeating the last row or column.

Audio: the first item of the `audio` batch, AAC in mp4 (96 kbit/s per
channel), Opus in webm (64 kbit/s per channel), always cut to the video's
length. An mp4 keeps its index at the front, so the browser plays it while it
loads.

A `crf`, `preset` or `pix_fmt` the codec does not take is an error naming the
widget, before anything is written. A codec whose encoder the PyAV in
ComfyUI's Python lacks is an error naming the missing encoder and listing the
ones it has.

Chromium (checked on version 157) plays `yuv444p` and 10-bit H.264
(`h264-mp4` with `yuv420p10le`) with the right colours. A browser that cannot
play a file (with or without sound) says so in the preview, "the browser
cannot play this file (it is saved)", and the file is saved as chosen.

### Performance metadata

With `save_metadata` on and ComfyUI-BCNodes installed, the file also carries
the running prompt's performance up to the save, read from ComfyUI-BCNodes'
Process Monitor, as a JSON string under the container tag `bc_performance`
(next to `prompt` and `workflow`), and the same JSON beside the video as
`<file>.performance.json` (`ComfyUI_00001_.performance.json` next to
`ComfyUI_00001_.mp4`, in the same folder and checked the same way):

```json
{"elapsed_s": 412.7, "ram_peak_bytes": 30064771072, "ram_limit_bytes": null,
 "vram_device_peak_bytes": 25769803776, "vram_allocated_peak_bytes": null,
 "source": "BCNodes Process Monitor",
 "nodes": [{"id": "12", "node": "12", "class_type": "BCVWanAnimateLongVideoSampler",
            "title": "Wan Animate Long Video Sampler", "state": "executed", "seconds": 398.2}]}
```

`nodes` (ComfyUI-BCNodes 2.6.0 or newer) holds the time of every node that
ended before the save, in that order, as the canvas shows them; its fields are
on ComfyUI-BCNodes' Process Monitor page.

The two packs share it through an attribute of ComfyUI's server,
`PromptServer.instance.bc_performance_metadata`: a callable without
arguments that returns that dict, or None. Without ComfyUI-BCNodes, with a
version that does not publish it, or when it returns None, nothing more is
written, neither tag nor file; with `save_metadata` off (or ComfyUI's
`--disable-metadata`) neither either. When it fails (raises, or returns no
JSON-serialisable dict) the save goes on without them and the console says
why, the first time only.

## `BCVVideoComparer` — Video Comparer

Two videos in one node with a divider: B (the first input, labelled
`video_b`) fills the node; while the pointer is over the picture, A (the
second input, labelled `video_a`) is drawn from the left edge up to the
pointer, with the A tag on the left and B on the right. Both are
written side by side into one temporary file (a keyframe every second), so
they play in step from one decoder. Both inputs are optional:
with one connected, that clip plays alone, its tag (A or B) at the top right;
with neither there is nothing to play, and the node shows "run the workflow
to compare".

- in: `fps` 24; optional `video_b`, `video_a` (IMAGE; their keys stay
  `video_a` first and `video_b` second, so saved workflows keep their links),
  `audio` (played with them, cut to their length; from Get Video Info, see
  there), `save_config` (Save Video's)
- out: none

The file is written with Save Video's settings: link Save Video's
`save_config` and the comparison is encoded with its `codec`, `crf`, `preset`
and `pix_fmt`, so the clips look as the saved file does (the same quality,
not the same file: the two clips are encoded side by side). Not linked, it
takes Save Video's defaults: `h264-mp4` at crf 19, preset `slow`,
`yuv420p`. A codec the browser cannot play does not play here either; the
node says "the browser cannot play this file", as it does when the temporary
file is gone (after a restart: run the workflow again). A workflow saved with
the former `quality` widget loads: its value is dropped.

Clips of different length are cut to the shorter one, and the node says so;
a smaller frame is scaled to fit the larger and letterboxed on black. An odd
width or height is cut to even: the last column or row is dropped. Nothing
is saved into the workflow: like Preview Image, the comparison lives with the
run.

## `BCVPreviewVideo` — Preview Video

Plays an intermediate layer in the node, such as a mask or a pose video,
written as fast as it can be. Quality is not its job: look at the final video
with Save Video or the Video Comparer.

- in: `images`; optional `audio` (muxed in and cut to the video's length;
  from Get Video Info, see there)
- widgets: `fps` 24 (as Save Video's: wire Get Video Info's `loaded_fps`)
- out: none

The settings are fixed: `h264-mp4` at crf 28, preset `ultrafast`, `yuv420p`,
a keyframe every second, into ComfyUI's temp folder (emptied when ComfyUI
starts), with no workflow in the file. The frames keep their size, so a thin
limb in a mask stays visible. When the temporary file is gone (after a
restart), the node says "the file is gone: run the workflow again".

## `BCVAVClock` — AV Clock

The one timing of an audio-video generation, read by the nodes that map audio
to frames, plan chunks, interpolate, resample, add sound and save.

- widgets: `gen_fps` 16 (the model's generation rate: 16 for Wan 2.2, 25 for
  CoInteract), `multiplier` 2 (how many times the frames are
  interpolated), `out_fps` 30 (the saved file's rate), `retime` `interpolate`
  (or `resample`)
- out: `clock` (BCV_CLOCK), `out_fps` (FLOAT, for Save Video's `fps`)

`retime` says how the generated frames reach `out_fps`, and so the rate the
audio is mapped to them at, their play rate:

| `retime` | The frames | Audio mapped at | Example |
|----------|------------|-----------------|---------|
| `interpolate` | interpolated `multiplier` times and played at `out_fps` | `out_fps / multiplier` | 16 -> x2 -> 30: 15 fps, generated frame n plays at n / 15 s |
| `resample` | resampled from `gen_fps` to `out_fps` at their own times | `gen_fps` | 25 -> 30: 25 fps; `multiplier` is not used |

The audio is never retimed; the frames follow it. Interpolated, N generated
frames become (N - 1) x `multiplier` + 1: interpolate the whole clip once, as
per chunk every seam loses a frame. Resampled 25 -> 30, 81 frames become 97.

## `BCVFrameInterpolate` — Frame Interpolate

Core's Run Frame Interpolation Model on the clock's `multiplier` (`retime` `interpolate`).

- in: `interp_model` (core's Load Frame Interpolation Model: RIFE 4.25, or FILM at multipliers 2, 4,
  8, 16), `images`, `clock`
- out: `images`

N frames become (N - 1) x `multiplier` + 1, generated frame n lands on output frame n x
`multiplier`, and played at `out_fps` the frames keep the times the audio is mapped at. Feed it
the whole sequence: interpolated chunk by chunk, every seam loses its in-between frame. A clock
with `retime` `resample` is refused (Frame Resample retimes it).

RIFE runs as core runs it. FILM runs in its official regime (google-research/frame-interpolation:
the model is trained for the frame halfway between two others, and its own inference recurses on
midpoints and pads to a multiple of 64): every frame zero-padded to a multiple of 64, centred, and
cropped back; x2 is the midpoint, x4 the midpoint and then the midpoint of each half (each made
frame an input of the next level), and so on, each frame's features computed once. So FILM takes
multipliers 2, 4, 8 and 16 (1 passes the frames as they are); any other is refused, naming RIFE
(rife_v4.25), which takes any timestep. Core gives FILM the fraction directly, unpadded: the pod
experiment `film_direct_t` (see [Pod A/B experiment switches](wan-audio.md#pod-ab-switches)),
not a widget.

## `BCVFrameResample` — Frame Resample

Any-ratio retiming from the clock's `gen_fps` to its `out_fps` at the frames' own times (`retime`
`resample`, 25 -> 30), with core's frame interpolation model.

- in: `interp_model`, `images`, `clock`
- out: `images`

Output frame j lies at input position j x `gen_fps` / `out_fps`: a whole position copies that
input frame, a fractional one is the model's frame between its two neighbours at that fraction
(RIFE takes the timestep directly). 25 -> 30 turns 81 frames into 97: frames 0, 5, 10, ... copied,
the five between each at 5/6, 2/3, 1/2, 1/3 and 1/6. The model runs as core's node runs it (its
memory reserved, each frame's features computed once, the frames of a pair batched). FILM runs its
official recursive midpoints, as in Frame Interpolate, so it reaches only the fractions k / 2^n
(15 -> 30, 15 -> 60); 25 -> 30 is refused, naming RIFE. A clock with `retime` `interpolate` is
refused (Frame Interpolate retimes it).

## `BCVColorMatch` — Color Match

Matches the colour of a video to a reference with the SeedVR2 colour-correction methods (ComfyUI
core's, `comfy/ldm/seedvr/color_fix.py`) or FlashVSR+'s wavelet colour correction (the
FlashVSR+ node's), on the GPU: an upscaler's or a video model's output brought back
to the colours of its source.

- in: `images` (the video), `reference`: one frame per video frame (frame i is matched to
  reference frame i), or a single image (every frame is matched to it). Any other frame count
  stops with an error. A reference of another size is resized to the video's (bicubic,
  antialiased, on the GPU, as core's Post-Process SeedVR2 Output resizes it).
- widgets:
  - `method` `lab` (default), `wavelet`, `adain` or `flashvsr_wavelet`:
    - `lab`: the reference's low frequencies under the frame's detail (as `wavelet`), then the
      frame's colour (CIELAB a and b) histogram-matched to the reference's, and its lightness
      80% its own, 20% matched; the most faithful.
    - `wavelet`: the frame's high frequencies (its detail) over the reference's low frequencies
      (a blurred copy of it).
    - `adain`: each RGB channel's mean and standard deviation set to the reference's; a global
      tint and contrast, the fastest.
    - `flashvsr_wavelet`: FlashVSR+'s colour correction: the frame minus its low frequencies plus
      the reference's, clamped to 0..1, the low frequencies `flashvsr_levels` 3x3 gaussian blurs
      (dilated 2^level, edges replicated) in float32. Bit-identical to the FlashVSR+ node's colour
      correction on the same frames and reference.
  - `strength` 1.0 (0 to 1): how much of the match is applied, frame + strength x (matched -
    frame); 1 is the method's result as it is, 0 the frame unchanged.
  - `flashvsr_levels` 5 (1 to 8): used only by `flashvsr_wavelet`, its wavelet levels, as the
    FlashVSR+ node's `color_correction_levels`: what is larger than about 2^levels pixels counts as
    colour and comes from the reference.
- out: `images`, the frame count and size of `images`; float16 for a float16 input (Load Video's
  `fp16`; bfloat16 for bfloat16), otherwise float32. An alpha channel of `images` passes through
  unchanged.

`lab`, `wavelet` and `flashvsr_wavelet` copy the reference's low frequencies into the frame, so they need a reference
that shows the same picture in the same place: the source of an upscale, frame for frame, or a
still shot. Against a reference whose content moves or differs (a single image under a moving
video, a video model's output against its input image), they leave a blurred ghost of the
reference. `adain` does not ghost, but a channel's mean and spread follow the content as much as
the grade, so against such a reference it shifts the whole video's colour wrongly (seen on a
video model's output against its input image). Every method is for a reference of the same
picture: an upscale's source frame for frame, or an image of the same composition.

Each frame is matched on its own, so the result of a frame never depends on the others. The
frames go to the GPU in chunks sized from its free memory (core's per-method estimate; for
`flashvsr_wavelet` its own float32 copies and its largest padded level), the
colour maths in float32; a float16 clip is read a chunk at a time, each value rounded to its
8-bit level, never widened whole. The output is allocated once.

## `BCVSegmentColorMatch` — Segment Color Match

Matches a clip's colours to a reference, one transfer per segment, so the drift of each chunk of a
generation is corrected and the frames of a chunk move alike.

- in: `images`, `reference` (IMAGE: the anchor or start image, or frames of the first chunk,
  their statistics together), `method` `mkl` (or `reinhard`), `strength` 1, `first_segment_frames`
  81, `segment_frames` 76; optional `av_plan`
- out: `images`

`mkl` is the Monge-Kantorovich linear transfer: the segment's RGB mean and covariance mapped onto
the reference's by the symmetric linear map that moves the colours least (Pitie and Kokaram
2007), which also corrects casts that mix channels. `reinhard` matches the Lab mean and std per
channel, as the samplers' colour anchor. The transfer's scales are kept between 0.5 and 2, so a
flat segment cannot blow up. The segments are the chunks of an AV plan when one is connected
(Wan S2V Long Video Sampler's `av_plan`; match before Frame Interpolate or Frame Resample, on the
frames the plan counts), else a first segment of `first_segment_frames` and segments of
`segment_frames` after it: for the Wan I2V Long Video Sampler on svi_pro from a start image,
`frames_per_chunk` and `frames_per_chunk` - 1 - 4 x `continue_motion` (the defaults, 81 and 76).
