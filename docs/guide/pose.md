# Pose and Face Crop

## `BCVPoseDetection` — Pose Detection

YOLOv10x finds the person, the pose model gives the 133 COCO-WholeBody
keypoints on every frame from the person box, and the pose images are drawn.
By default the box is the detector's raw box, as the official Wan and Kijai
preprocess crop it; Pose Config's experimental `box_window` and `edge_snap`
widen it to the boxes of the frames around it and extend it to a frame edge it
nearly touches.

- in: `images`; optional `bboxes` (BBOX, one `(x1, y1, x2, y2)` per frame or
  one for all: the detector is then skipped), `pose_config` (POSE_CONFIG),
  `width`, `height` (INT sockets, 1 to 16384, both or neither)
- out: `pose_images` (IMAGE), `pose_data` (POSEDATA), `bboxes` (BBOX, the
  person box per frame as everything downstream sees it: the pose crop, the
  `box_keypoint` mask prompt and the guards), `key_frame_body_points` (STRING:
  frame 0's nose, neck, shoulders, hips and ankles that reach `draw_threshold`
  and lie in the frame, in the KJNodes PointsEditor / easy-sam3
  `positive_coords` JSON format)

| widget | default | range | what it does |
|---|---|---|---|
| `body_stick_width` | -1 | -1 to 20 | the body sticks' width; 0 leaves the body out, -1 picks max(int(min(H, W) / 200) - 1, 1) from the size the pose images are drawn at, the official Wan width (2 at 720p) |
| `hand_stick_width` | -1 | -1 to 20 | the hand sticks' width; 0 leaves the hands out, -1 picks half the body's -1 width, at least 1 (1 at 720p) |
| `draw_head` | on | | draws the head keypoints |
| `draw_threshold` | 0.5 | 0 to 1, step 0.05 | a limb is drawn when both its ends reach this confidence; carried in `pose_data`: the guards count the keypoints that reach it, and SAM 3.1 Multiplex's `prompt_pose` picks its points from the keypoints drawn at it |
| `pose_model` | `ViTPose-H` | `ViTPose-H` or a Sapiens2 model | the pose model (below); the last widget |

With `width` and `height` connected the pose images are drawn at that size
directly (a ControlNet hint at exactly the latent's pixel size, say): the
keypoints are scaled to it, a frame of another aspect is cut centred first as
core's ControlNet cuts a hint (`center`), and a -1 stick width is picked from
that size. `pose_data`, `bboxes` and `key_frame_body_points` stay at the frame
size. Not connected, the pose images are drawn at the frame size.

The person box. The detector sees every frame resized to 640 x 640. Of the
boxes scoring above Pose Config's `detection_threshold`, those whose long side
is at least 0.4 of the longest compete and the largest area wins (Wan's rule):
a bigger box beats a more confident one, a mirror image, a poster or a second
person at a low score included, and each frame chooses alone, so the chosen
person can change from frame to frame. A frame with no usable box (none above
the threshold, or one under 10 px on a side) gets the whole frame as its box,
score -1 and 0 persons in `pose_data`, and its pose is cut from the whole
frame, far coarser than from a person crop. The persons count is the boxes
scoring 0.3 or more, kept as data: the guards report it and do not judge it.
Connected `bboxes` count as detections with score 1 and one person each, with
no 10 px check.

`pose_model`: `ViTPose-H` (default) gives every keypoint.
`Sapiens2 <model>` runs Meta's Sapiens2 for the body, the feet and the hands
on the same person box (YOLOv10x, or the connected `bboxes`), with the same
`pose_config`, drawing, `width` / `height` and outputs: Sapiens2 gives the
body, feet and hand keypoints on its own 1024x768 crop, mapped to
COCO-WholeBody by name, and the 68 face keypoints come from ViTPose-H on the
same box, so Face Crop, the guards and `back_view_face` read the same face as
with ViTPose-H. The models: `5b int8 convrot`, `5b bf16`, `1b int8 convrot`,
`1b bf16`, `0.8b int8 convrot`, `0.8b bf16`, `0.4b int8 convrot`, `0.4b bf16`;
`int8 convrot` is the int8 ConvRot quantized file, computing in bf16. The
model is downloaded on first use (see [Models](models.md)).

WanAnimate Preprocess and SCAIL-2 Preprocess have the same `pose_model` widget
(SCAIL-2 Preprocess's last; on WanAnimate Preprocess `grow` and `block_size`
follow it) and hand it to Pose Detection. SCAIL-2 Preprocess reads it in
`box_keypoint` and `prompt_pose` mode, which run the pose on the driving
frames, and with `face_crop` on in every mode, where Pose Detection finds the
face on `reference_source`.

A connected input beats the setting it replaces: connected `bboxes` skip the
detector and its `detection_threshold`, and an unused setting is named in one
console line ([Input precedence](sam3-1-multiplex.md#input-precedence)).

### Pose reuse

ComfyUI re-runs the whole node when any widget changes, so the node keeps its
last pose estimate (the detector and the pose model on every frame) and
reuses it while the inputs that decide it are unchanged, with a log line
(`Pose Detection: pose reused (453 frames, inputs unchanged)`). The pose
images and the other outputs are made on every run. The outputs are a fresh
run's.

| Step | Run again when one of these changes |
|---|---|
| pose estimate | `images`, `bboxes` (the boxes as they are read: the same boxes written otherwise count as unchanged), `pose_config`, `pose_model` |

`body_stick_width`, `hand_stick_width`, `draw_head`, `draw_threshold`,
`width` and `height` reuse it. An image counts as unchanged when it is the
same upstream output (ComfyUI passes an unchanged output as the same tensor),
not by its frames: a new output with the same frames runs the pose again.
Like ComfyUI's own output cache, the reuse relies on no node writing into a
tensor it was given. Only the last estimate is kept, held in RAM until the
next estimate replaces it: the keypoints and boxes, about 5 KB per frame
(about 2 MB for 453 frames). WanAnimate Preprocess and SCAIL-2 Preprocess
keep their own results and do not go through this one.

## `BCVPoseConfig` — Pose Config

Optional; without it Pose Detection runs with the measured defaults, which are
the values the node shows. Its widgets are generated from `PoseConfig` in
`pipelines/pose.py`:

| widget | default | range | what it does |
|---|---|---|---|
| `min_keypoint_conf` | 0.3 | 0 to 1, step 0.05 | the keypoint threshold of SAM 3.1 Multiplex Video Track's `box_keypoint` mode, which reads it from `pose_data` |
| `detection_threshold` | 0.05 | 0 to 1, step 0.01 | the person detector's score below which a box is dropped; not read with `bboxes` connected |
| `box_window` (experimental) | 0 (off) | 0 to 30 | widens each frame's box to its neighbours' (below) |
| `forearm_limit` (experimental) | 0.0 (off) | 0 to 10, step 0.1 | a draw rule (below) |
| `limb_dedup` (experimental) | off | | a draw rule (below) |
| `back_view_face` (experimental) | off | | a draw rule (below) |
| `edge_snap` (experimental) | off | | extends a box to a frame edge it nearly touches (below) |

The drawing and the guards do not read `min_keypoint_conf`: the guards count
the keypoints that reach Pose Detection's `draw_threshold` (also carried in
`pose_data`).

`box_window` and `edge_snap` are the box switches, both off by default and
**experimental**: the node shows them as `box_window (experimental)` and
`edge_snap (experimental)`. A five-arm pose A/B (`box_window` on and off x
`edge_snap` on and off, plus Kijai's original preprocess) found no net gain for
either on the pose: the errors moved between frames rather than going away. The
official Wan and Kijai preprocess crop the raw detector box, and with both
switches off the pose path matches theirs except for the detector model and the
ViTPose precision. SAM 3.1 Multiplex's box prompt (`box_keypoint` mode) reads
the same boxes.

`box_window` (experimental; 0, off): each frame's box is widened to the union
of the detected boxes within this many frames either side, against a detector
box that shrinks to the upper body when the person comes close and around the
blur when they move fast. Supplied `bboxes` are widened too.

`edge_snap` (experimental; off): a box edge that stops within 15% of the box's
own size from a frame edge is extended to that edge. It was made for SAM 3.1
Multiplex's box prompt in `box_keypoint` mode, so clothing at the frame edge is
not cut off the mask. The same box also cuts the pose crop and goes to the
guards, and on typical clips it moves an edge on nearly every frame. Off, the
boxes are used as detected or supplied, widened by `box_window`; supplied
`bboxes` are snapped too when it is on.

`forearm_limit`, `limb_dedup` and `back_view_face` are draw rules
(`libs/draw_rules.py`), all off by default and **experimental**: the node shows
them as `forearm_limit (experimental)`, `limb_dedup (experimental)` and
`back_view_face (experimental)`. In a diffusion comparison they gave no clear
gain, and each can remove a correct part. A part any rule names is left out
of the pose images, with one console warning per side and part a rule fired on
naming the frames; `pose_data` keeps every keypoint.

`forearm_limit` (experimental; 0, off): ViTPose puts a wrist it cannot see on something
else, the leg or the frame edge, and the forearm ending there is drawn far too
long. Above 0, a drawn forearm longer than `forearm_limit` times its median
drawn length over the clip (2.0: over twice it) has its wrist and hand left out.

`limb_dedup` (experimental; off): ViTPose draws a hand it cannot see on the other hand, and
an arm it cannot see along the other arm. On, both are left out:

- a hand: two drawn hands whose matching keypoints nearly coincide are one
  hand drawn twice. When exactly one arm is intact (its elbow and wrist
  drawn), the broken arm's hand is the copy and is left out, if that arm is
  broken on the frame before or after as well (a one-frame dip of an
  otherwise intact arm is no hidden arm).
- an arm: both elbows and both wrists within 0.2 body scales of each other
  (the widest of the shoulders, the hips and 1.5 x neck-to-nose), with one
  arm's forearm drawn and something of the other arm drawn, are one arm drawn
  twice: the arm whose elbow and wrist are less confident is the copy, and its
  elbow, wrist and hand are left out.

`back_view_face` (experimental; off): ViTPose invents a nose and eyes on the back of the
head, up to 0.99 confident, and the profile drawn from them flips side from
frame to frame. On, a frame whose body is seen from behind (the model's left
shoulder on the image left of its right shoulder) and whose face is not seen
(the mean confidence of the 17 jaw-line face keypoints under 0.835) has its
nose and both eyes left out; everything else is drawn as before. The ears keep
the head's place. The jaw line tells a back of the head from a face turned
over the shoulder: the skull hides it from behind, and the model invents it
less than the nose and eyes. Each frame is read alone.

## `BCVFaceCrop` — Face Crop

- in: `images`, `pose_data`; optional `face_bboxes` (BBOX, one
  `(x1, y1, x2, y2)` per frame or one for all, cut as they are: the face
  keypoints, `face_padding` and `face_box_smoothing` are then not used; see
  [Input precedence](sam3-1-multiplex.md#input-precedence))
- widget: `face_padding` 0 (0 to 512: pixels added on every side of the face
  box)
- optional widget: `face_box_smoothing` `size` (default: the box centre
  kept, its width and height averaged over a centred Gaussian of sigma 2
  frames: stops the crop's size pulsing without letting a fast face leave
  its box), `off` (each frame's own box) or `median` (per-coordinate median
  over 5 frames)
- out: `face_images` (512 x 512, Wan Animate's `face_video`), `face_bboxes`
  (the boxes cut, one per frame)

The face box of a frame is the box around its 68 face keypoints in
`pose_data` (a frame without face keypoints: a box at the frame centre). A
side shorter than 5% of the frame's shorter side (at least 8 px) is widened to
that around its centre. The box is grown to 1.3 times its area at the same
aspect (`FACE_CROP_SCALE`, Wan Animate's face and hair framing): the added
width is split evenly between the sides, 3/4 of the added height goes above
the face and 1/4 below, and the box is kept inside the frame. Then
`face_box_smoothing`, then `face_padding` on every side, again kept inside
the frame. The box is cut and resized to 512 x 512 (stretched to the square,
no letterbox). A box that cuts nothing falls back, with a console warning, to
a square of 0.3 times the frame's shorter side, centred across and 10% of the
height from the top.
