# WanAnimate preprocess nodes

## `BCVWanAnimatePreprocess` — WanAnimate Preprocess

Pose Detection (with its `pose_model`) -> SAM 3.1 Multiplex Video Track ->
Face Crop in one node, then the final mask and `bg_images`. It calls the three
nodes, so it produces exactly what they produce when chained by hand with the
same settings. What it has no input for it fixes at those nodes' defaults:

- Pose Detection without `bboxes`, `width` or `height`: the detector always
  runs, and the pose images are drawn at the frame size;
- SAM 3.1 Multiplex Video Track with `max_objects` 1 and `object_index` -1,
  no `bboxes`, `positive_coords` or `negative_coords`, and `pose_data`
  connected in `box_keypoint` and `prompt_pose` mode only;
- Face Crop without `face_bboxes`, with `face_box_smoothing` `size`.

Widgets: Pose Detection's `body_stick_width`, `hand_stick_width`, `draw_head`
and `draw_threshold`, Face Crop's `face_padding`, SAM 3.1 Multiplex Video
Track's `mode` and `prompt`, then `pose_model` (`ViTPose-H` default, or
`Sapiens2 <model>`), `grow` (10, 0 to 999), `block_size` (32, 8 to 512),
`face_crop` (`off` default, or `on`) and `face_crop_upscale` (2, 1 to 5);
optional `pose_config`, `sam3_config`, `reference_source`. In `box_keypoint` mode the mask is
prompted from the pose; in `prompt_pose` mode the pose's drawn keypoints add
points on the frames where the track lost a limb, and a region the mask drops
for a few frames adds points inside it.

Outputs: `pose_images`, `face_images`, `mask`, `pose_data`, `bboxes`,
`key_frame_body_points`, `face_bboxes`, `final_mask` (the mask grown by
`grow` steps of the 3 x 3 cross, then cut into blocks of about `block_size`
px: ComfyUI-BCNodes' MaskGrow with blur 0, then Blockify Mask) and
`bg_images` (the frames with `final_mask` painted black: Draw Mask On Image
with `0, 0, 0`), the character mask and the background video of a
replacement run. The Wan Animate sampler paints the background itself, a
chunk's window at a time, so its `background_video` can take Load Video's
frames instead of `bg_images`, which then stays unconnected and is not
computed (same result). `mask` stays the raw mask. `face_reference`: see
below.

### Face close-up (experimental)

`face_crop` `on` makes `face_reference`, a face close-up of the character for
the Wan Animate sampler's `extra_reference_images` (an extra reference latent
before the main one; not official Wan Animate). It is cut from
`reference_source` (Load Reference Image's `source_image`, the reference at its
own resolution) as SCAIL-2 Preprocess cuts its close-up
(`pipelines/face.py`, `face_reference`): Pose Detection with `pose_model` (its
default widgets, no `pose_config`) finds the face box; the window is the
generation size (the frames' size) divided by `face_crop_upscale`, at the
source's resolution, the face box centred, the head in the upper part, resized
to the generation size by lanczos; a factor that would cut the face box is
lowered to the largest that keeps it. Unlike SCAIL-2's close-up, the
character is not put on black: the reference's own pixels around it stay.
`on` without `reference_source`, with more than one image on it, or with no
person found on it is an error. `off` does no extra work, and
`face_reference` holds 0 images at the frames' size: linked to
`extra_reference_images`, the sampler runs as with nothing linked.

### Pose and track reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its
last pose estimate (the detector and the pose model on every frame) and its
last track (SAM 3.1 Multiplex on the whole clip) and reuses each while the
inputs that decide it are unchanged, with a log line
(`WanAnimate Preprocess: pose reused (453 frames, inputs unchanged)`, and
`... segmentation reused ...` for the track). The pose images, the face crops,
the final mask and `bg_images` are made on every run. The outputs are a fresh
run's.

| Step | Run again when one of these changes |
|---|---|
| pose estimate | `images`, `pose_config`, `pose_model` |
| track (when `mask`, `final_mask` or `bg_images` is linked) | `images`, `mode`, `prompt`, `sam3_config`; in `box_keypoint` and `prompt_pose` also `pose_config` and `pose_model`; in `prompt_pose` also `draw_threshold` (it picks the keypoints that become points) |
| face box on `reference_source` (`face_crop` on) | `reference_source`, `pose_model` |
| face close-up (`face_crop` on) | `reference_source`, `pose_model`, `face_crop_upscale`, the frames' size |

`body_stick_width`, `hand_stick_width`, `draw_head`, `face_padding`, `grow`
and `block_size` reuse all four; `face_crop` and `face_crop_upscale` reuse the
pose and the track; `draw_threshold` reuses the pose, and the track
outside `prompt_pose` (`box_keypoint` reads Pose Config's
`min_keypoint_conf`). An image counts as unchanged when it is the same
upstream output (ComfyUI passes an unchanged output as the same tensor), not
by its frames: a new output with the same frames runs both again. Like
ComfyUI's own output cache, the reuse relies on no node writing into a tensor
it was given. Only the last of each is kept, held in RAM until the next run
of its step replaces it: the track is one float per pixel per frame (about
1.6 GB for 453 frames at 704 x 1280), held even when `mask` is not linked.

## `BCVWanAnimatePreprocessGuard` — WanAnimate Preprocess Guard

Checks the pose and the final mask of WanAnimate Preprocess frame by frame,
with one report: the [Pose Guard](guards.md#bcvposeguard--pose-guard)'s checks on
`pose_data` and the [Mask Guard](guards.md#bcvmaskguard--mask-guard)'s checks on the final
mask, the mask the sampler gets. It is not the two guard nodes chained: the
Mask Guard takes the raw mask and grows and blockifies it itself to model the
final; this node takes the final and judges it as it is, allowing for its
blocks.

- in: `mask` (the preprocess's `final_mask`), `pose_data` (required),
  `mask_guard` (on), the Pose Guard's and the Mask Guard's threshold widgets
  ([Thresholds](guards.md#thresholds)); optional `min_reference_iou` (0.5),
  `reference_image`, then `grow` (10) and `block_size` (32, 8 to 512: the
  final is blockified, so no 0), which must equal the preprocess's
- out: `mask`, `pose_data` (both unchanged), `report`, `metrics`, `timeline`

How it judges the final, against the Mask Guard on the raw mask:

- The final's grid is laid from each frame's own box, so it moves from frame
  to frame and the final's outline is known only to within a block.
- `mask_loss` reads the final on its own block grid, grown no further, and a
  region counts only when it holds a drawn keypoint on every frame of its run
  (a block holding a keypoint inside the raw mask is always on). The Mask
  Guard grows the raw mask into the final first, and its body test is the
  drawn skeleton crossing the region (or a limb that crosses it next to the
  run lost by the pose too).
- `mask_attached_leak` grows the neighbouring frames' masks by a block
  (`block_size` px), where the Mask Guard grows them by 2% of the person's
  size.
- The detached pieces (`mask_fragmented`) are measured with the final's
  padding (`grow` + `block_size` / 2 px) taken off their outline.
- `mask_empty`, `mask_leak`, `mask_head_out` and `mask_limb_out` read the
  final as it is.
- The reference check grows and blockifies the placed character like the
  final before the IoU, at `min_reference_iou` 0.5 (the Mask Guard's: 0.4 on
  the raw mask); see [Reference check](guards.md#reference-check).
- The report is titled "Preprocess guard"; the metrics have no `guard` key,
  and each frame's row holds the pose and the mask measurements
  ([Metrics](guards.md#metrics)). A failed mask check with `mask_guard` on
  blocks `mask` and `pose_data` with the report, so the sampler does not run
  and shows the report as its error, while `report`, `metrics` and `timeline`
  still come out ([A failed check](guards.md#a-failed-check)); the pose checks
  are warnings.

The Mask Guard on the raw mask judges the mask at its own precision, and its
`mask_loss` by what the final leaves out.
