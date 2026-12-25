# Guards

Frame-by-frame checks of the drawn pose and of the mask against that pose,
built to warn or fail only for what really causes problems in diffusion.
Pose errors the model tolerates - a knee the pose does not draw, a keypoint
slightly off the arm - raise nothing. The guards count the model's keypoints
at `draw_threshold`; a part a draw rule, `draw_head` off or a 0 stick width
leaves out of the pose images still counts. The detector is not judged: its
box count and missed frames are in the metrics as data. Every measurement is
always reported and plotted; with the Mask Guard's switch (`mask_guard`) on,
a failed check blocks the guard's pass-through outputs (see below).

### A failed check

With its switch on, a guard whose check fails (the Mask Guard, the
WanAnimate Preprocess Guard, the SCAIL-2 Preprocess Guard) does not stop the
prompt. Each pass-through output (`mask`, `pose_data`; SCAIL-2's
`pose_video_mask`, `reference_image_mask`) comes out blocked with the report
(ComfyUI's `ExecutionBlocker`): a node that reads one, the sampler, does not
run, and ComfyUI shows `Execution Blocked: <the report>` as that node's
error; so does everything downstream of it. `report`, `metrics` and
`timeline` still come out, so a Preview Any or Preview Image on them shows
the report and the plot. A pass, and a fail with the switch off, pass
everything through as before.

Every guard node (these two, the WanAnimate Preprocess Guard and the SCAIL-2
Preprocess Guard) logs its whole report to the console at INFO on every run.
Each warning, and each check that failed with the switch off (measured and
reported, not stopping), is also logged at WARNING on a line of its own, in
the report's words: `<guard title>: <check> (warning|off): <message>`, for
example `SCAIL-2 guard: reference_misaligned (warning): reference 0: IoU
0.296 with the person on the first driving frame; ...`. The report's
headline counts those lines (`SCAIL-2 guard: passed with 1 warning - ...`,
`passed with 2 warnings`). A run that flags nothing logs no WARNING, and its
headline says `passed`.

The [WanAnimate Preprocess Guard](wan-animate-preprocess.md#bcvwananimatepreprocessguard--wananimate-preprocess-guard)
runs both nodes' checks on the final mask, and the
[SCAIL-2 Preprocess Guard](scail2-preprocess.md#bcvscail2preprocessguard--scail-2-preprocess-guard)
runs the Mask Guard's checks on SCAIL-2's colored mask, of several objects on
each one's colour.

## `BCVPoseGuard` — Pose Guard

- in: `pose_data`; widgets `max_torso_jump`, `max_limb_spike`
  ([Thresholds](#thresholds))
- out: `pose_data` (unchanged), `report`, `metrics` ([Metrics](#metrics)),
  `timeline` (IMAGE)

Its checks are warnings, which never stop; it has no fail and so no switch:

- `pose_jump`: the drawn torso keypoints (nose, neck, shoulders, hips) move
  more than `max_torso_jump` of the box diagonal in one frame while the box
  stays (box IoU with the previous frame above 0.5): a pose glitch, not
  motion.
- `pose_spike`: a drawn limb keypoint (elbows, wrists, knees, ankles, feet)
  jumps more than `max_limb_spike` of the frame height from the previous
  frame and comes back within 3 frames to within half of that; flagged on
  the frames it is away, and the report names the keypoints.
- `subject_switch`: box IoU with the previous frame below 0.3, both frames
  detected (the detector picked someone or something else).

## `BCVMaskGuard` — Mask Guard

- in: `mask`, `mask_guard` (on), the thresholds `min_mask_to_box`,
  `max_mask_outside_box`, `max_attached_leak`, `head_out_eyes_ears`
  ([Thresholds](#thresholds)); optional `pose_data`, `min_reference_iou`
  (0.4), `reference_image` ([Reference check](#reference-check)), then `grow`
  (10) and `block_size` (32; 0 to 512): the final the guard models for
  `mask_loss`, equal to the preprocess's. `block_size` 0 models a final
  without blocks, the mask grown by `grow` read a pixel at a time, so a lost
  region needs no whole block; with `grow` 0 too the raw mask is judged as it
  is.
- out: `mask` (unchanged), `report`, `metrics` ([Metrics](#metrics)),
  `timeline` (IMAGE)

The fails, damage the models cannot restore:

- `mask_empty`: no mask, or a mask under `min_mask_to_box` of the box, on a
  frame whose box the detector and the pose model agree on (detected, at
  least 8 drawn body keypoints, their mean confidence 0.5 or more; a frame
  with no person, a black fade, is no fail).
- `mask_fragmented`: a detached region at least 5% of the largest one (a
  ghost, a second person, a limb torn off the mask). A piece holding the
  person's own drawn keypoints is the person; so is a speck-sized piece most of which
  the person's part holds on two of the frames around. Smaller pieces are data only.
- `mask_head_out`: the drawn nose, or `head_out_eyes_ears` or more of the
  drawn eyes and ears, inside the frame and outside the (slightly grown)
  mask: a head the model redraws from nothing.
- `mask_limb_out`: a whole forearm-and-hand or lower leg outside the mask,
  judged by prompt_pose's own rule on each frame alone: 3 or more of the
  limb's drawn keypoints outside the mask, each at least 0.07 of the frame's
  shorter side from it, and the limb's distal part at least 90% outside - a
  whole limb lost, not a fingertip past the edge.
- `mask_loss`: a region of the person the model loses. The mask holds it on the
  frame before a run and drops it on every frame of the run: a run of up to 8
  frames that the frame after holds again, or, with `pose_data`, a run from
  the clip's start or to its end. It counts only as the model reads it: the
  Wan Animate workflow grows the raw mask into the final mask (WanAnimate
  Preprocess's `final_mask`: grown by `grow`, blockified by `block_size`,
  which the guard's widgets of the same names must equal) before any model
  reads it, so the region has to be missing from the final of every frame of
  the run and hold a whole block of it (with `block_size` 0, any hand-sized
  part, no whole block); it is the person's (the pose has the person's body in it next to the
  run, or the mask holds it beyond the run), not a limb that moved away and
  came back (the mask shows that nearby meanwhile); with `pose_data` the
  drawn skeleton crosses it on every frame of the run (or a limb that crosses
  it next to the run is lost by the pose too, so the pose cannot say where it
  went); and it is hand-sized: at least 1.5% of the person's mask (`LOSS_HAND` in
  `pipelines/guard/common.py`, set on the test clips: the smallest real loss
  2.1% of the person, the largest piece under it that passed every other test 1.15%).

The warnings, which never stop:

- `mask_leak`: on a frame whose box the detector and the pose model agree
  on, more than `max_mask_outside_box` of the mask outside the detected boxes
  of the frame and the 4 frames either side, each grown by 10% (background or
  a neighbour pulled in).
- `mask_attached_leak`: the person's part of the mask covers more than
  `max_attached_leak` (a share of the neighbouring frames' median mask area)
  where neither the masks of the 2 frames either side (grown by 2% of the
  person's size) nor the drawn skeleton (0.25 body scales around it) are:
  background taken in against the body. Needs `pose_data`.
- `reference_misaligned`, with `reference_image` connected: a reference not
  placed like the first frame ([Reference check](#reference-check)).

`head_out_eyes_ears` (INT, default 2, 1 to 4): 1 fails a single eye or ear
too, also where the mask's outline at the hair leaves one out; 4 fails only
all four, or the nose. A face the pose model draws on the back of a head lies
on the head, which the mask covers. The default is set on the test clips: a
correct (prompt) mask left no head keypoint out on any frame, and on every
frame where the keypoint mask lost the head, the nose or two or more of the
eyes and ears were out.

`pose_data` gives the best result: without it the guard runs only
`mask_fragmented` and `mask_loss` (runs between two frames that hold the
region), and the report names the checks it did not run. Without it a
detached piece is the person only when it runs off a side of the frame the person's
largest region also runs off (the frame edge cut it from the person); with it, a
piece holding the person's own drawn keypoints is the person.

## Thresholds

The threshold widgets, generated from `PoseGuardConfig`, `MaskGuardConfig`,
`ReferenceGuardConfig` and `FinalReferenceGuardConfig` in
`pipelines/guard/config.py`. The WanAnimate Preprocess Guard has the Pose
Guard's and the Mask Guard's; the SCAIL-2 Preprocess Guard has the Mask
Guard's four and a `min_reference_iou` of its own
([SCAIL-2 Preprocess Guard](scail2-preprocess.md#bcvscail2preprocessguard--scail-2-preprocess-guard)).

| widget | check | default | range |
|---|---|---|---|
| `max_torso_jump` | `pose_jump` (warning): torso keypoints moving more than this share of the box diagonal in one frame | 0.25 | 0 to 2, step 0.05 |
| `max_limb_spike` | `pose_spike` (warning): a limb keypoint jumping more than this share of the frame height and back | 0.08 | 0 to 1, step 0.01 |
| `min_mask_to_box` | `mask_empty` (fail): the mask area under this share of the box area | 0.15 | 0 to 1, step 0.05 |
| `max_mask_outside_box` | `mask_leak` (warning): more than this share of the mask outside the boxes grown by 10% | 0.10 | 0 to 1, step 0.05 |
| `max_attached_leak` | `mask_attached_leak` (warning): the person's mask grown by more than this share of its size | 0.03 | 0 to 1, step 0.01 |
| `head_out_eyes_ears` | `mask_head_out` (fail): this many drawn eyes and ears outside the mask (the nose alone always fails) | 2 | 1 to 4, step 1 |
| `min_reference_iou` | `reference_misaligned` (warning): the placed reference's IoU with mask frame 0 under this | 0.4 (Mask Guard), 0.5 (WanAnimate Preprocess Guard) | 0 to 1, step 0.05 |

Fixed in the code (`pipelines/guard/common.py`, `pipelines/guard/pose.py`;
`mask_limb_out`'s are prompt_pose's rule, `LIMB_POINTS` and `OUTSIDE_TENTHS` in
`pipelines/sam3_1_multiplex/prompt_pose.py`, `POSE_POINT_DISTANCE` in
`pipelines/sam3_1_multiplex/config.py`), not widgets:

| value | check |
|---|---|
| box IoU with the previous frame below 0.3 | `subject_switch` |
| box IoU with the previous frame above 0.5 (the box stays) | `pose_jump` fires only then |
| back within 3 frames (`SPIKE_RETURN`) | `pose_spike` |
| at least 8 drawn body keypoints, mean confidence 0.5 (`RELIABLE_KEYPOINTS`, `RELIABLE_CONF`) | the frames `mask_empty` and `mask_leak` judge |
| the boxes of 4 frames either side (`BOX_WINDOW`), grown by 10% (`BOX_MARGIN`) | `mask_leak` |
| the masks of 2 frames either side (`LEAK_WINDOW`), 0.25 body scales around the skeleton (`LEAK_REACH`) | `mask_attached_leak` |
| a detached region of 5% of the largest (`FRAGMENT_FRACTION`); pieces from 1% are reported (`SPECK_FRACTION`) | `mask_fragmented` |
| 3 drawn keypoints, 0.07 of the shorter side out, 90% of the distal part outside | `mask_limb_out` |
| runs of up to 8 frames (`LOSS_WINDOW`), 1.5% of the person's mask (`LOSS_HAND`) | `mask_loss` |

## Metrics

`metrics` is one JSON object:

- `guard`: `"pose"` (Pose Guard) or `"mask"` (Mask Guard); the WanAnimate
  Preprocess Guard's combined record has no `guard` key, the SCAIL-2 guard's
  is `"scail2"`.
- `thresholds`: `draw_threshold` (from `pose_data`, null without it) and the
  node's threshold widgets (not `grow` or `block_size`); `min_reference_iou`
  only with a reference image.
- `enabled`: the checks switched on for this run (the mask checks with
  `mask_guard` on, the warnings `mask_leak` and `mask_attached_leak` among
  them; empty on the Pose Guard and with the switch off); those of them that
  are not warnings can fail.
- `flags`: check name -> the frames it fired on, in the order the checks first
  fired.
- `reference`: with `reference_image` connected only
  ([Reference check](#reference-check)).
- `frames`: one row per frame.

The Pose Guard's rows (`PoseRow` in `pipelines/guard/common.py`): `frame`,
`detected` (the detector found the person), `persons` (boxes scoring 0.3 or
more, data), `pose_conf` (the mean confidence of the 20 body keypoints),
`drawn_keypoints`, `drawn_limbs` (at `draw_threshold`), `box_iou_prev` (null
on frame 0 or when either frame is undetected), `torso_jump` (the largest
torso keypoint move from the previous frame over the box diagonal),
`limb_spikes` (the keypoints in a spike).

The Mask Guard's rows (`MaskRow`): `frame`, `mask_area` (the mask's share of
the frame), `mask_to_box`, `box_reliable` (the detector and the pose model
agree on the frame), `mask_outside_box`, `attached_leak` (the measures
`mask_empty`, `mask_leak` and `mask_attached_leak` judge), `fragments` (the
detached regions of 1% of the largest or more, as shares of it, largest
first), `head_out` (the head keypoints outside the mask), `limbs_out` (the
limbs wholly outside it), `box_iou_prev`, `mask_loss` (the largest share of
the person's mask the model loses on the frame). Without `pose_data` the pose-based
values are null (`box_reliable` false) and the lists empty.

The WanAnimate Preprocess Guard's rows hold both, in `PreprocessRow`'s order.

## Reference check

The Mask Guard and the WanAnimate Preprocess Guard check the reference of a
replacement run when `reference_image` is connected: the reference image the
Wan Animate node gets (Load Reference Image's). The guard finds the character
on it with SAM 3.1 Multiplex Video Track in prompt mode with the default
prompt (`main person in the foreground`) and the default SAM 3.1 Multiplex
Config (the guards have no `sam3_config` input), whatever prompt and config
the preprocess ran with. SCAIL-2 Preprocess makes the same call for its
reference with its own `prompt` and `sam3_config`; at the defaults the two
calls are the same. The guard places the character as core's Wan Animate node
places the reference (a center crop to the mask's aspect ratio, resized
nearest-exact to the mask's size) and measures it against mask frame 0. The
Mask Guard compares raw with raw; the WanAnimate Preprocess Guard checks the
final mask, so it grows and blockifies the placed character the same way
first (its `grow` and `block_size`).

An IoU below `min_reference_iou` is `reference_misaligned`, a warning, which
never stops: replacement expects the reference posed and placed like the
first frame. The defaults are first values, set on a small set of clips: 0.4
on the raw mask (Mask Guard), 0.5 on the final (WanAnimate Preprocess Guard),
since the grow and the blockify raise every IoU. Wan Animate uses the mask in
replacement mode only, so the check has no mode switch.

A reference on which SAM finds no person (a back view, say) leaves the check
silent: the report says SAM 3.1 Multiplex found no person on it, and nothing
is flagged. Not connected, no SAM runs and the report and the metrics are
exactly as without the check. Connected, the report gains a line with the
measurements, and the metrics a `"reference"` record, before `"frames"`:
`area` (the character's share of the reference), `cropped` (the share of it
the crop cuts off), `iou_first_frame`, `scale_first_frame` (the placed
character's height over the person's on mask frame 0) and `flags`;
`min_reference_iou` joins the thresholds.

### Reference reuse

ComfyUI re-runs the whole guard when any widget changes, so the two guards
keep the last reference segmentation (one entry they share) and reuse it
while `reference_image` is unchanged, with a log line (`Mask Guard: reference
segmentation reused (inputs unchanged)`, or `WanAnimate Preprocess Guard:
...`). The checks run on every run; the outputs are a fresh run's.

| Step | Run again when one of these changes |
|---|---|
| reference segmentation | `reference_image` |

Every threshold, `mask_guard`, `grow`, `block_size`, `mask` and `pose_data`
reuse it. An image counts as unchanged when it is the same upstream output
(ComfyUI passes an unchanged output as the same tensor), not by its pixels.
Only the last segmentation is kept, held in RAM until the next one replaces
it: one float per pixel of the reference image (about 3.6 MB at 704 x 1280).
