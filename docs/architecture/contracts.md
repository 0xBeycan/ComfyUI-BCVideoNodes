# Contracts

What crosses the pack's boundary: the data types between nodes, what the frontend reads, the
routes, and what code outside the repo reads. A locked item here is on the list of
[`AGENTS.md`](../../AGENTS.md) §3.

## Contracts at the boundary

- The data contracts are TypedDict annotations over plain dicts: `libs/pose_data.py`, the guard
  rows and reference records in `pipelines/guard/common.py`, the SAM counts in
  `pipelines/sam3_1_multiplex/{prompt,pose,prompt_pose,refine}.py`, `libs/video_info.py`.
- POSEDATA is a plain dict at runtime everywhere. Its TypedDicts (`PoseData`, `PoseMeta`,
  `Detection`) are annotations only, and `tests/pipelines/test_pose_data.py` ties them to the keys
  the pose pipeline writes. The guard rows and the SAM counts work the same way
  (`test_guard_rows.py`, `test_sam3_1_multiplex_counts.py`).
- BCV_VIDEO_INFO is a plain dict at runtime too: `libs/video_info.VideoInfo` is its annotation
  and fixes its key order, which is Get Video Info's output order. Its first key, `audio`, is Load
  Video's audio output itself (core's AUDIO dict or None, never a copy): Save Video and the Video
  Comparer run last, and a link to Load Video would keep all its outputs, the frames included,
  until they have run (ComfyUI keeps a node's outputs while any consumer is pending).
- What the frontend reads from the node definitions: Load Video's `resolution` input carries
  `bcv_sizes` (model -> label -> [width, height], portrait; null for `source`, the video's own
  size), from `libs/video_sizes.MODELS`, so
  the table has no second copy in JS;
  Load Video's `seconds` (the last widget, after `precision`) is frame_count as a duration: the
  frontend keeps the two in sync from the plan answer's `frame_range` (a count snapped to the
  nearest of the frame rule, a tie to the smaller, clamped to `maximum`, set on commit; a loaded
  workflow's frame_count is never changed); the loader ignores its value (`SECONDS`), so it is
  not one of `PLAN_PARAMS`;
  Save Video's `codec` input carries `bcv_codecs` (codec -> the values of its crf, preset and
  pix_fmt, `libs/video_encode.widget_values`).
- Load Video's plan route, `GET /bcvideonodes/load_video/plan` (`nodes/video_input.py`): the eight
  widget values the loader reads in (`PLAN_PARAMS`), `pipelines/video_input.LoadPreview` out ({source {fps, frames, width,
  height, start, audio}, info (VideoInfo, what the loader would output, without `audio`: no
  sample goes into the JSON), available, frame_range {fps, step, maximum} (the loaded rate, the
  model's frame step, what an empty frame_count loads), error (the
  loader's own message or null)}). It answers from the loader's own functions, so the preview
  and the loader cannot drift; the file is resolved only inside ComfyUI's input folder, or the
  output or temp folder its annotation names.
- The codec names (`h264-mp4`, `h265-mp4`, `av1-webm`, `vp9-webm`) are stored in saved
  workflows: add codecs, never rename or remove one.
- The ui payload the players read, `bcv_video` (`UI_KEY` in `nodes/video_output.py`): a list of
  one entry {filename, subfolder, type, fps, frames, audio, then `format` for Save Video or
  `sides` for the Video Comparer, whose `frames` is per side}.
- Locked, because code outside the repo reads them: the guard metrics JSON (the SCAIL-2 guard
  writes a record of its own, `"guard": "scail2"`, beside the pose and mask records; with a
  `reference_image` connected, the mask record and the combined record also carry `"reference"`,
  before `"frames"` (area, cropped, iou_first_frame, scale_first_frame, flags), and
  `min_reference_iou` in their thresholds: the Mask Guard's default 0.4 on the raw mask, the
  WanAnimate Preprocess Guard's 0.5 on the final mask; the SCAIL-2 record's `"reference"` is the
  primary reference, and with extra references (a reference mask of more than one frame) it also
  carries `"extra_references"` after it (index, area, fragments, flags); added keys, nothing renamed); the log
  format external A/B test scripts parse (the `BCVideoNodes` logger, its `[BCVideoNodes]`
  prefix and the " done in " / " failed after " step lines in `libs/log.py`); the model file format
  (`models/common/checkpoint.py`); and `LOGITS_SINK` in `pipelines/sam3_1_multiplex/track.py`,
  where the A/B dump node installs its sink. The A/B test scripts and the A/B dump node are both
  outside the repo.
- Locked for the unused heavy outputs: the stamp key `bcv_linked_heavy` (part of every heavy node's
  cache key).

## Shared with ComfyUI-BCNodes

Two contracts take effect when ComfyUI-BCNodes is installed beside this pack. Both packs write
them in their own docs; each repository is public, so the other side's code can be read too. A
change here that touches either contract names, in its report to the maintainer, the change
ComfyUI-BCNodes needs.

- `bc_link_stamp`: the marker on the stamping handler (see Unused heavy outputs below), which
  ComfyUI-BCNodes' handler reads to leave ours out of "another pack" and `stamps_last` reads to
  move it last (and ours reads on its). Locked.
- `bc_full_clear_hooks`, for ComfyUI-BCNodes' full clear (its Process Monitor brings ComfyUI back
  to its startup state): a list attribute on `PromptServer.instance`. Whichever pack registers
  first creates it (`getattr(server, "bc_full_clear_hooks", None)`, a new list when None). Each
  entry is a zero-argument callable that drops that pack's cached models and returns {model name:
  bytes it held} (counted from the tensors it dropped, `libs/tensor_bytes.module_bytes`; {} when
  nothing was loaded), idempotent; the next node call loads the model again. Locked. Ours is
  `drop_cached_models` (`nodes/full_clear.py`, registered by the root `__init__` when a
  PromptServer exists): the `unload()` of `models/common/loader.py` (every detector and pose model
  `_loaded` holds), of `models/sam3_1_multiplex/loader.py` and of `models/kandinsky6_vsr/loader.py`
  (its SR DiT, KVAE and latent upscaler slots). A loader that keeps a model between runs gets an
  `unload()` and is called from it. ComfyUI-BCNodes' full clear calls every entry.

## Unused heavy outputs

A whole-clip IMAGE or MASK output that no node consumes is not kept in ComfyUI's output cache.
ComfyUI's cache key holds a node's own inputs and its ancestors only, so an on_prompt handler
(`LinkStamp` in `nodes/unused_outputs.py`, registered by the root `__init__`) writes the linked
heavy outputs of each heavy node into its inputs as `bcv_linked_heavy` before validation; every
input key is part of the cache key, and an undeclared one never reaches the function. No stamp (no
server, a direct executor call, a node a wrapper calls): every output full. A link the stamp
missed: full, with a warning. The stamping handlers (marked `bc_link_stamp`: ours and
ComfyUI-BCNodes') run last: once every custom node has loaded, a startup hook on the aiohttp app
(`app.on_startup`, `stamps_last` in `nodes/unused_outputs.py`) moves them to the end of
`on_prompt_handlers`, each group in its order; idempotent, BCNodes does the same. A handler another
pack adds after that still turns the saving off for that prompt, with a console line.

- A whole-clip IMAGE or MASK output the node makes, among two or more outputs (or on an output
  node), is a heavy output: list it in `HEAVY_OUTPUTS` (names from `RETURN_NAMES`), add
  `"hidden": dict(LINK_INPUTS)` to `INPUT_TYPES` (`prompt_graph`, `unique_id`; not `prompt`, which
  the preprocess wrappers' SAM widget is called), read `wanted = heavy_wanted(type(self),
  prompt_graph, unique_id)` and return through `drop_unwanted(type(self), outputs, wanted)`.
- When the output is a step of its own that no other output reads, pass `wants(wanted, name)` down
  so the step does not run (the pose images, the face crops, the driving colored mask, the driving
  video on black, the WanAnimate SAM track and final mask, the WanAnimate `bg_images` painting);
  when another output needs the step (SCAIL-2 Preprocess `mask`, WanAnimate Preprocess `mask`
  under a linked `final_mask` or `bg_images` and `final_mask` under a linked `bg_images`, Load
  Video `images`, the samplers' `images`), it is dropped once nothing reads it any more: at return,
  or as soon as its readers are done (WanAnimate Preprocess `mask`, emptied (`emptied`) right after
  the final mask is made, before the face crops and `bg_images`).
- A pass-through (the input tensor itself, the guards' masks), a one- or two-frame output (the
  references and reference masks, Load Reference Image's source image, a timeline) and the output of a single-output node that is not an output node (it runs
  only when that output is linked) are not heavy.
- A wrapper passes its own `wanted` to the nodes it calls, as the keyword-only `wanted=` of their
  methods (its outputs carry their names); ComfyUI never passes it. A wrapper also asks for none of
  an inner output it discards (SCAIL-2 Preprocess: `wanted=set()` to Pose Detection, so no pose
  images are drawn).
- Tests: `tests/nodes/test_unused_outputs.py` (its `HEAVY` table, the dropped output empty with the
  full one's dtype and trailing shape, the linked ones equal, the skipped step not run).

