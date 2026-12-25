# SCAIL-2 preprocess nodes

The inputs of the SCAIL-2 Long Video Sampler, for one object (a person, an
animal, a character) or for up to 6, each in a colour of its own
([Several objects](#several-objects)).

## `BCVSCAIL2ColoredMask` — SCAIL-2 Colored Mask

`driving_mask` (MASK), `replacement_mode` (default off: animation mode),
optional `reference_mask` (MASK) -> `pose_video_mask`, `reference_image_mask`
(IMAGE). The person is rendered in blue, the first colour of the palette
SCAIL-2 was trained on, on the background of the mode: animation mode =
driving mask on black, reference mask on white; replacement mode = driving
mask on white, reference mask on black. Masks are cut at 0.5; the colours are
pure, as core's `SCAIL2ColoredMask` renders them, so `WanSCAILToVideo`'s
28-channel extraction reads them exactly. Without a reference mask (or with an
empty one) the reference mask is the background alone, as in core: in
animation mode that is logged, since the mode can then collapse into
replacement behaviour (SCAIL-2 README); in replacement mode it is an error,
since the reference would be cut out to black. One
MASK is one object, as core treats a plain MASK; several are SCAIL-2
Preprocess's `max_objects`.

Set the sampler's `replacement_mode` the same way. Replacement mode lets the
driving person's face leak into the character: the model reads the raw
driving video, so the identity drifts toward the driving person chunk by
chunk (zai-org/SCAIL-2 issues #21, #27). Animation mode kept the identity
better on every clip measured: use it when the identity matters, above all
when the face covers few pixels in the reference image.

## `BCVSCAIL2Preprocess` — SCAIL-2 Preprocess

SAM 3.1 Multiplex Video Track (one object, or up to `max_objects`) in
the chosen `mode` on the whole
driving video once, and in prompt mode on the reference image unless
`reference_mask` is connected, then SCAIL-2 Colored Mask. Tracking the whole
clip once keeps the mask's shape and colour the same across the sampler's
chunks (the official template re-tracks every segment). `mode` is the Video
Track's widget (`prompt` default, `box_keypoint`, `prompt_pose`), so the mask
comes from the chosen mode and switching needs no rewiring: in `box_keypoint`
and `prompt_pose` the node first runs Pose Detection (with its `pose_model`)
on the driving frames, at its default widgets (SCAIL-2 draws no pose; the pose
only shapes the mask) with `pose_config` when connected, and passes its
`pose_data` to the track; `prompt` runs no pose. The reference image is
tracked in prompt mode whatever the mode: the pose modes are video modes, and
the reference is one image. `prompt` is read for the driving video in
`prompt` and `prompt_pose` mode, for the reference image unless
`reference_mask` is connected, and for the face close-up with `face_crop` on;
in `box_keypoint` mode with `reference_mask` connected and `face_crop` off it
is not read.

- in: `images` (the driving video at the generation size, the sampler's
  `width` x `height`, both divisible by 32: the SCAIL-2 sampler raises on
  another `width` x `height`; this node does not check it), `reference_image`
  (Load Reference Image's `resized_image`), optional `reference_source` (Load
  Reference Image's `source_image`, for `face_crop`), `reference_mask`,
  `pose_config`, `sam3_config`
- widgets: `replacement_mode` (SCAIL-2 Colored Mask's, above), `mode`,
  `prompt`, `driving_crop` (`off` default, `mask`, `bbox`, `steady_bbox`),
  `crop_margin` (default 0.05, 0 to 1, read by `bbox` and `steady_bbox`),
  `face_crop` (`auto` default, `on`, `off`),
  `face_crop_upscale` (default 2, 1 to 5, read with `face_crop` on),
  `pose_model` (`ViTPose-H` default, or `Sapiens2 <model>`; read in the
  pose modes, and with `face_crop` on in every mode),
  `max_objects` (last; default 1, 1 to 6, read in prompt mode;
  [Several objects](#several-objects))
- out: `pose_video` (the driving video, which SCAIL-2's end-to-end mode reads
  as its pose input in animation and replacement mode alike),
  `pose_video_mask`, `reference_image_mask`, `reference_images`, `mask`,
  `reference_mask`, `replacement_mode` (the widget's value, to link to the
  SCAIL-2 Long Video Sampler's `replacement_mode`, so the two always match)

Link the sampler's `reference_image` from `reference_images` and its
`reference_image_mask` from `reference_image_mask`: with `face_crop` off
`reference_images` is `reference_image` itself, with it on the two batches
hold both references.

`face_crop` (`auto` default, `on`, `off`): a face close-up as a second
reference, SCAIL-2's multi-reference (zai-org/SCAIL-2 README, Experimental
Functions: Multi-Reference). `auto` adds it in replacement mode and not in
animation mode, and leaves it out with a log line (no error) when
`reference_source` is not connected, Pose Detection finds no person on it or
the prompt no character on the close-up; `on` adds it in both modes and raises
in those cases; `off` never adds it. Measured on SCAIL-2 (4 steps, lightx2v,
ArcFace cosine to the reference): in replacement mode the driving person's
face takes over the character on a long, far-shot clip (0.31 over 15 s) and
the close-up holds it (0.51), sharpness and colour unchanged; in animation
mode the identity stayed high without it (0.59 to 0.70 with it, not visible by
eye) while the close-up moved the framing closer, softened the image 10 to 25 %
and faded the colour. It needs `reference_source`, the reference at its own
resolution (with `on`, an error says what to connect when it is missing). Pose Detection
(its default widgets and `pose_model`, in every mode) finds the face on that
one image; the face box is the one Face Crop cuts (the face keypoints grown to
1.3 times their area, Wan Animate's face and hair framing). No person on the
image is an error; a head seen from behind still has its box. The close-up is
a window of `reference_source` the size of the generation (`reference_image`'s
width x height) divided by `face_crop_upscale` (default 2, 1 to 5), at the
source's resolution, so it keeps the generation's aspect, resized by that
factor to `reference_image`'s size with lanczos (Load Reference Image's
resize): the face in the close-up is the face box's width times the factor.
The face box is centred in the window; of the window's free height half goes
above the box, but never more than 0.4 box heights, so the hair stays in and
the rest goes below (neck, shoulders). A factor at which the window would be
narrower than the box, or shorter than it, would cut the face: it is lowered
to the largest factor that keeps the whole box (the box filling the window's
width, or its height for a generation too wide for the box), with a log line
naming both factors. The window is shifted inside the source; where the
source is still smaller than the window, the part past its edges is black in
the close-up and black (no character) in its colored mask. SAM 3.1 Multiplex
finds the character on it with `prompt` (prompt mode), and its colored mask
is the character in blue on black in both modes, as the official
multi-reference example renders extra references. The close-up itself keeps
only the character's pixels, on black (where its colored mask has no
character), as that example's extra character references are drawn
(`examples/animation_003_multi_ref`): the primary reference carries the
scene, and a close-up with its background is a second, closer framing of it.
Core's WanSCAILToVideo does the same to every reference in replacement mode;
in animation mode it keeps the pixels, so this node does it for the close-up
(never for the primary). Then `reference_images` =
[primary, face] and `reference_image_mask` = [the primary's mask on the
mode's background, the face's on black]. Example: a 1280 x 1920 source with a
180 x 200 face box at (550, 300) and a 704 x 1280 generation: factor 1, a
704 x 1280 window at (288, 220), not resized, the face 180 px wide; 2,
352 x 640 at (464, 220), the face 360 px; 3, 235 x 427 at (522, 220), the face
540 px; 4 and 5 would cut the box and are lowered to 704 / 180 = 3.91: a
180 x 327 window at (550, 236), the box filling the width, resized to
704 x 1280. With `reference_mask` connected it must be `reference_image`'s
size, since each batch holds one size.

`driving_crop` (animation mode only): the optional crops of the driving video
that SCAIL-Pose's end-to-end mode offers (zai-org/SCAIL-Pose,
`NLFPoseExtract/process_animation_aio.py`, `--crop_e2e_mask`,
`--crop_e2e_bbox`, `--crop_e2e_steady_bbox` and `--crop_margin`;
`NLFPoseExtract/v2_helper.py`, `write_kept_driving_video`), each keeping part
of every frame at its own size and blacking out the rest:

- `off`: `pose_video` is the driving video unchanged, the full end-to-end
  input.
- `mask`: the pixels inside the person's mask (`--crop_e2e_mask`).
- `bbox`: per frame, the person's mask box, grown on each side by
  `crop_margin` times its width (left and right) and height (top and bottom),
  each rounded to whole pixels as SCAIL-Pose rounds it, clipped to the frame;
  overlapping boxes of several persons are merged into their bounding box
  (`--crop_e2e_bbox`). A frame without the person is black.
- `steady_bbox`: one box over the person's mask in every frame, grown by
  `crop_margin` the same way, the same rectangle in each frame
  (`--crop_e2e_steady_bbox`).

The crop is optional: the official help texts recommend the full end-to-end
input by default. For 512p end-to-end runs or portrait videos, the resolution
most of the training ran under, a crop is typically not needed; for 704p
horizontal videos, above all with several people (multi-person is
zero-shot), the authors find that a crop can reduce artifacts; otherwise the
full end-to-end input is usually better, above all for human-object
interactions. `mask` behaves between pose-driven and `bbox`; `steady_bbox` is
usually not needed unless a behaviour between `off` and `bbox` is wanted.
Those notes were made at 50 steps and cfg 4.0; with a distillation LoRA such
as lightx2v the results may differ. In replacement mode the result keeps the
driving video's background, so with `replacement_mode` on the crop is not
used: `pose_video` is the driving video unchanged, and a crop left on is
logged as not used, so switching the mode needs no second switch. `crop_margin`
off its default with
`off` or `mask` is logged as not used.

### Several objects

SCAIL-2 pairs an object of the driving video with a character on the reference
image by colour: the same palette colour on `pose_video_mask` and on
`reference_image_mask`. `max_objects` above 1 tracks that many objects on both
and gives each its own colour; the palette SCAIL-2 was trained on has 6. At 1
(the default) the node is what it was before the widget: one object, in blue.

**The prompt has to fit.** Write a plain noun every object matches ("person",
"man", "dog") as the first part, then any held objects after commas ("person,
glass"). The default prompt, "main person in the foreground", favours one
person whatever `max_objects` says; the node logs one line when it is still
the first part, and changes nothing.

- The driving video and the reference image are each tracked once, in prompt
  mode, for up to `max_objects` objects. The log says when fewer are found
  than asked for (the number found, the number asked for and the prompt), and
  when the two numbers differ, with both: SCAIL-2 invents a character for a
  driving object whose colour the reference lacks.
- The colours go from left to right on each, in the order core's
  `SCAIL2ColoredMask` gives them by default: an object that enters the shot on
  a later frame comes after those already in it, and of those that appear on
  the same frame the one further left comes first. So the leftmost object of
  the driving video's first frame moves the leftmost character of the
  reference image: place the characters in that order.
- A held object takes the colour of the object that holds it: the one its mask
  touches on the most frames, of several the one it touches with the most
  pixels. It keeps that colour on the whole clip, also where it passes in
  front of another object. One that touches none is left out, with a log line.
- `driving_crop` reads every object: `mask` keeps the pixels of all, `bbox` a
  box around each (overlapping ones merged), `steady_bbox` one box over all.
- `mask` and `reference_mask` are every object together.
- `reference_mask` connected is an error: one MASK does not say which object
  is which. Leave it unconnected and the reference image is tracked with the
  prompt.
- `face_crop` `on` is an error, since the close-up is one character's face;
  `auto` leaves it out, logged when `reference_source` is connected.
- `box_keypoint` and `prompt_pose` read the pose of one object, so there
  `max_objects` is not used, with a log line.

On the reference image every object has to score the config's
`birth_threshold` (0.70): the lower `new_object_threshold` (0.50) applies once
a track runs from an earlier frame, and the reference has one frame. If the
log says fewer were found there than on the driving video, try a plainer noun,
then a lower `birth_threshold` in `sam3_config`.

### Segmentation reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its
last driving segmentation and its last reference segmentation and reuses each
while the inputs that decide it are unchanged, with a log line
(`SCAIL-2 Preprocess: driving segmentation reused (453 frames, inputs
unchanged)`, and one for the reference). The outputs are a fresh run's.

| Segmentation | Run again when one of these changes |
|---|---|
| driving (Pose Detection where the mode reads the pose, then the track) | `images`, `mode`, `prompt`, `sam3_config`, `max_objects`; in `box_keypoint` and `prompt_pose` also `pose_config` and `pose_model` |
| reference (not run with `reference_mask` connected) | `reference_image`, `prompt`, `sam3_config`, `max_objects` |
| face box on `reference_source` (`face_crop` on or auto) | `reference_source`, `pose_model` |
| face close-up segmentation (`face_crop` on or auto) | `reference_source`, `pose_model`, `face_crop_upscale`, `reference_image`'s size, `prompt`, `sam3_config` |

`replacement_mode`, `driving_crop`, `crop_margin`, `face_crop`,
`face_crop_upscale` and `reference_source` reuse the driving and the
reference segmentation; `replacement_mode`, `driving_crop` and `crop_margin`
also the face box and the close-up's segmentation (log line `SCAIL-2
Preprocess: face close-up segmentation reused (inputs unchanged)`), and
`face_crop_upscale` the face box. A face box Pose Detection does not find is
looked for again on every run. An image counts as unchanged when it
is the same upstream output (ComfyUI passes an unchanged output as the same
tensor), not by its frames: a new output with the same frames segments again.
Like ComfyUI's own output cache, the reuse relies on no node writing into a
tensor it was given (ComfyUI runs nodes in inference mode, whose tensors keep
no version counter to tell).
Only the last of each is kept, held in RAM until the next segmentation
replaces it (the driving one is one float per pixel per frame, with several
objects one byte, however many they are; the face close-up's one float per
pixel of the generation size).

## `BCVSCAIL2PreprocessGuard` — SCAIL-2 Preprocess Guard

Checks the two colored masks before the SCAIL-2 sampler, on the person as
the sampler reads it (blue above 225/255). End-to-end SCAIL-2 draws no pose,
so `pose_data` is optional: connected (Pose Detection on the driving frames
at the generation size), the driving mask also gets the Mask Guard's
pose-based checks with their levels, and a detached piece holding the
person's keypoints is the person (without it, only a piece that runs off a side of
the frame the person runs off is). The mode is read from the border of the primary
reference mask (the first frame), as the sampler reads it; the driving mask
is taken to be at the generation size. Every further frame of
`reference_image_mask` is an extra reference (`face_crop`'s close-up), on
black in both modes, so it never enters the mode read: each is checked on
its own for `reference_empty` (a fail) and `reference_fragmented` (a
warning), and the report names each reference by its index (0 the
primary); `reference_misaligned` judges the primary alone. With `scail2_guard` on these fail, which blocks the two colored
masks with the report while `report`, `metrics` and `timeline` still come out
([A failed check](guards.md#a-failed-check)): no driving
frame has the person (`no_driving_person`), a detached region at least 5% of
the largest one on a driving frame (`driving_fragmented`), the reference
mask has no character (`reference_empty`), and with `pose_data` the Mask
Guard's fails (`mask_empty`, `mask_head_out`, `mask_limb_out`, `mask_loss`).
Warnings, which never stop: without `pose_data` a driving frame without the
person (`driving_empty`: normal where the person leaves the shot, and only a
pose tells), a detached region on the reference (`reference_fragmented`), in
replacement mode a reference whose character overlaps the first driving
frame's person by an IoU below `min_reference_iou` (0.4) after the center
crop the core node cuts the reference to (`reference_misaligned`; a first
value, not calibrated yet), and with `pose_data` `mask_leak` and
`mask_attached_leak`.

The driving mask is judged the way SCAIL-2 reads it. The core node
area-resizes it to half size and cuts each colour at 225/255, then
area-pools that to the latent grid, one cell per 16 x 16 px of the
generation; it grows nothing and uses no noise mask. A cell reads as the
person when the person fills at least half of it. So a region of the person the model
loses (`mask_loss`) is one the mask and that reading both drop, holding a
whole cell of the grid, and a drawn keypoint the reading holds is inside the
mask (`mask_head_out`, `mask_limb_out`). `mask_loss` needs `pose_data`: on
that grid a limb in motion empties whole cells of a correct mask, which only
the pose tells from a dropped part of the person. Measured as data: the mask area,
the share of the mask the sampler's half-size latent cut keeps
(`latent_kept`: a thin limb can vanish there), the share of the reference
character that crop cuts off (`cropped`: the core node crops the reference
to the generation's aspect ratio either way), and the reference's IoU and
scale against the first driving frame.

- in: `pose_video_mask`, `reference_image_mask` (IMAGE), optional
  `pose_data`; widgets `scail2_guard` (on), `min_reference_iou` (0.4, 0 to 1;
  `SCAIL2GuardConfig`) and the Mask Guard's thresholds (`MaskGuardConfig`,
  in `pipelines/guard/config.py`; see [Thresholds](guards.md#thresholds))
- out: `pose_video_mask`, `reference_image_mask` (unchanged), `report`,
  `metrics` (JSON: `"guard": "scail2"`, the driving frames, the primary
  reference's record, and with extra references `"extra_references"`, one
  record each: `index`, `area`, `fragments`, `flags`), `timeline` (IMAGE)

With several objects ([Several objects](#several-objects)) every colour on the
driving mask or on the primary reference mask is an object, checked on its own
as above and named by its colour in the report (`- driving_fragmented (fail):
red object: ...`). So being several fails nothing, and these do: an object
torn on a driving frame, one the reference has no character for
(`reference_empty`), a character no driving object moves
(`no_driving_person`). A piece that another object joins to the rest of the
object is not a tear: an arm in front of someone cuts their mask in two. So a
tear right where two objects touch can pass. A colour that never covers 1% of
the largest one's area is no object but the stray pixels of a mask that went
through a lossy image. An extra reference may show any of the objects.
`pose_data` is the pose of one, so with several it is not used, and the report
says so. In `metrics` `"objects"` has one record each (`color`, `flags`,
`reference`, `frames`); `flags` is then every object's together, `reference`
and `frames` the first object's. `timeline` has one image per object, in the
palette's order (blue, red, green, magenta, cyan, yellow).
