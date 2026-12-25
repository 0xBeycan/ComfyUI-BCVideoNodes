"""SCAIL-2 Colored Mask, SCAIL-2 Preprocess and SCAIL-2 Preprocess Guard, the preprocess of the
SCAIL-2 Long Video Sampler. The preprocess wrapper calls the individual nodes, so it computes
exactly what the chained nodes compute."""

from ..libs import log
from ..libs.config_widgets import config_inputs
from .common import LastResult, _config
from .guard import _guard_inputs, blocked_on_fail
from .face import reference_face_box
from .pose import VITPOSE, BCVPoseDetection, default_pose_data
from .sam3_1_multiplex import BCVSAM3VideoTrack, track_reference
from .unused_outputs import LINK_INPUTS, drop_unwanted, heavy_wanted, wants

SCAIL = "BCVideoNodes/SCAIL"


class BCVSCAIL2ColoredMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "driving_mask": ("MASK", {"tooltip": "The person in the driving video, one mask per frame (SAM 3.1 Multiplex Video Track). On above 0.5."}),
                "replacement_mode": ("BOOLEAN", {"default": False, "tooltip": "False: animation mode (driving mask on black, reference mask on white). True: replacement mode (driving mask on white, reference mask on black). Set the sampler's replacement_mode the same way. Replacement mode lets the driving person's face leak into the character: the model reads the raw driving video, so the identity drifts toward the driving person chunk by chunk (zai-org/SCAIL-2 issues #21, #27). Animation mode kept the identity better on every clip measured: use it when the identity matters, above all when the face covers few pixels in the reference image."}),
            },
            "optional": {
                "reference_mask": ("MASK", {"tooltip": "The character on the reference image. Without it the reference mask is the background alone: animation mode can then collapse into replacement behaviour, and replacement mode raises."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("pose_video_mask", "reference_image_mask")
    # not rendered when nothing links it (nodes/unused_outputs.py); reference_image_mask is one frame
    HEAVY_OUTPUTS = ("pose_video_mask",)
    FUNCTION = "render"
    CATEGORY = SCAIL
    DESCRIPTION = "Renders the person masks as the colored masks SCAIL-2 reads: the person in blue (the first colour of the palette SCAIL-2 was trained on) on the background of the mode. One person; the colours are pure, so core's 28-channel extraction reads them exactly."

    def render(self, driving_mask, replacement_mode, reference_mask=None, prompt_graph=None, unique_id=None, *, wanted=None):
        """`wanted`: the heavy outputs a wrapper needs, in place of the link stamp's."""
        from ..pipelines import scail2

        wanted = heavy_wanted(type(self), prompt_graph, unique_id, wanted)
        return drop_unwanted(type(self), scail2.colored_masks(driving_mask, replacement_mode, reference_mask,
                                                              render_driving=wants(wanted, "pose_video_mask")), wanted)


PROMPT_TOOLTIP = "What to segment: the person in the driving video (prompt and prompt_pose modes) and the character on the reference image (every mode, unless reference_mask is connected). Parts are separated by commas (person, glass): each further part, an object the person holds, is tracked on its own and added to the person's mask; one that is not found adds nothing. With max_objects above 1 write a plain noun every object matches (person, man, dog) as the first part: the default favours one. The defaults were validated with this prompt."
REFERENCE_SOURCE_TOOLTIP = "face_crop only: the reference image at its own resolution, not resized (Load Reference Image's source_image), which the face close-up is cut from. Needed when face_crop is on; with auto, read in replacement mode (without it auto leaves the close-up out, logged); not used when face_crop is off."
FACE_CROP_TOOLTIP = "auto (default): on in replacement mode, off in animation mode, and not used (logged, no error) when reference_source is not connected or no person or character is found on it. Replacement mode lets the driving person's face take over the character; the close-up holds the identity there. In animation mode it brought no visible gain and moved the framing closer, softer and paler. off: the primary reference alone. on: the close-up in both modes; an error without reference_source or without a person on it. The close-up is a face close-up as a second reference (SCAIL-2 multi-reference). It needs reference_source (Load Reference Image's source_image). Pose Detection with pose_model finds the face on it, in every mode; the close-up is a window of reference_source in the generation's aspect, its size set by face_crop_upscale, the face box centred, the head in the upper part, resized to reference_image's size; SAM 3.1 Multiplex finds the character on it with the prompt, and its colored mask is the character in blue on black, in both modes; the close-up keeps the character's pixels on black, its background not drawn (the official multi-reference example's extra references), so it brings the face and not a second framing of the scene. reference_images and reference_image_mask then have two frames, the primary first: link the sampler's reference_image from reference_images."
FACE_CROP_UPSCALE = 2
FACE_CROP_UPSCALE_TOOLTIP = "face_crop only: how much the face close-up enlarges the face. The window cut from reference_source is the generation's size (reference_image's width x height) divided by this factor, at reference_source's resolution, then resized by lanczos by the factor to the generation's size, so the face is the face box's width times the factor. Example, a 1280x1920 source with a ~180 px face box, a 704x1280 generation: 1 -> a 704x1280 window, no resize, the face ~180 px; 2 -> 352x640, the face ~360 px; 3 -> 235x427, the face ~540 px; 4 and 5 -> capped at ~3.9, the face box filling the width (a factor that would cut the face box is lowered to the largest that keeps it, with a log line). A window larger than reference_source is padded with black, in the image and its mask. Ignored with face_crop off."
DRIVING_CROP_TOOLTIP = "Animation mode only: how much of the driving video pose_video keeps, SCAIL-Pose's end-to-end crops (NLFPoseExtract/process_animation_aio.py). off: the driving video unchanged, the full end-to-end input. mask: the pixels inside the person's mask, the rest black (--crop_e2e_mask); its behaviour is between pose-driven and bbox. bbox: per frame, the person's mask box padded by crop_margin, the rest black (--crop_e2e_bbox). steady_bbox: one box over the person's mask in every frame, padded by crop_margin, the same in each frame, the rest black (--crop_e2e_steady_bbox); usually not needed unless you want a behaviour between off and bbox. The official notes: for 512p or portrait videos a crop is typically not needed; for 704p horizontal videos, above all with several people, it can reduce artifacts; otherwise off is usually better, above all for human-object interaction. In replacement mode the crop is not used (logged): replacement mode keeps the driving video's background, so pose_video is the driving video unchanged."
CROP_MARGIN_TOOLTIP = "bbox and steady_bbox only: the padding added on each side of the box, as a fraction of its width (left and right) and height (top and bottom), rounded to whole pixels and clipped to the frame (SCAIL-Pose's --crop_margin, default 0.05). Ignored with driving_crop off or mask."
MAX_OBJECTS_TOOLTIP = "[prompt] How many objects (people, animals, characters) to animate, each in a colour of its own: SCAIL-2 pairs a driving object with a character on reference_image by colour, 6 colours at most. 1 (default): one object, in blue. Above 1 the prompt has to fit: write a plain noun every object matches (person, man, dog), not the default, which favours one, then any held objects after commas (person, glass). The driving video and the reference image are each tracked in prompt mode for that many objects, and the colours go from left to right on both, an object that enters the shot later after those already in it: place the characters on the reference in that order. The log says when fewer are found than asked for, or a different number on the two (SCAIL-2 invents a character for one the reference lacks). A held object takes the colour of the object that touches it. Not with several objects: reference_mask (an error), face_crop on (an error; auto leaves the close-up out). Ignored in box_keypoint and prompt_pose modes, which track one."
POSE_CONFIG_TOOLTIP = "[box_keypoint, prompt_pose] Overrides from Pose Config for the Pose Detection the node runs on the driving frames in these modes; the measured defaults without it. Ignored in prompt mode, which runs no pose."


class BCVSCAIL2Preprocess:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines import scail2

        sam3_types = BCVSAM3VideoTrack.INPUT_TYPES()
        colored = BCVSCAIL2ColoredMask.INPUT_TYPES()
        prompt_kind, prompt_options = sam3_types["required"]["prompt"]
        pose = BCVPoseDetection.INPUT_TYPES()["optional"]
        pose_config_kind, pose_config_options = pose["pose_config"]
        pose_model_kind, pose_model_options = pose["pose_model"]
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The driving video, at the generation size (divisible by 32)."}),
                "reference_image": ("IMAGE", {"tooltip": "The character (Load Reference Image's resized_image). In replacement mode SCAIL-2 expects it posed like the first driving frame. With face_crop on, the face close-up gets its size and aspect."}),
                "replacement_mode": colored["required"]["replacement_mode"],
                "mode": sam3_types["required"]["mode"],
                "prompt": (prompt_kind, {**prompt_options, "tooltip": PROMPT_TOOLTIP}),
                "driving_crop": (list(scail2.DRIVING_CROPS), {"default": "off", "tooltip": DRIVING_CROP_TOOLTIP}),
                "crop_margin": ("FLOAT", {"default": scail2.CROP_MARGIN, "min": 0.0, "max": 1.0, "step": 0.01,
                                          "tooltip": CROP_MARGIN_TOOLTIP}),
                "face_crop": (list(scail2.FACE_CROPS), {"default": "auto", "tooltip": FACE_CROP_TOOLTIP}),
                "face_crop_upscale": ("INT", {"default": FACE_CROP_UPSCALE, "min": 1, "max": 5, "step": 1,
                                              "tooltip": FACE_CROP_UPSCALE_TOOLTIP}),
            },
            "optional": {
                # the first optional input: its socket sits right below reference_image's
                "reference_source": ("IMAGE", {"tooltip": REFERENCE_SOURCE_TOOLTIP}),
                "reference_mask": ("MASK", {"tooltip": "The character on the reference image. Without it the reference image is segmented with the prompt, in prompt mode whatever the mode widget says: the pose modes are video modes, and the reference is one image."}),
                "pose_config": (pose_config_kind, {**pose_config_options, "tooltip": POSE_CONFIG_TOOLTIP}),
                "sam3_config": sam3_types["optional"]["sam3_config"],
                "pose_model": (pose_model_kind, {**pose_model_options, "tooltip": "[box_keypoint, prompt_pose, face_crop] " + pose_model_options["tooltip"] + " With face_crop on it also finds the face on reference_source, in every mode; otherwise ignored in prompt mode, which runs no pose."}),
                # after pose_model, the last widget before it: saved workflows hold the widgets by position
                "max_objects": ("INT", {"default": 1, "min": 1, "max": len(scail2.PALETTE), "step": 1, "tooltip": MAX_OBJECTS_TOOLTIP}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "MASK", "BOOLEAN")
    RETURN_NAMES = ("pose_video", "pose_video_mask", "reference_image_mask", "reference_images", "mask", "reference_mask",
                    "replacement_mode")
    # nodes/unused_outputs.py: pose_video (a new clip with a driving_crop, else the input) and
    # pose_video_mask are not computed when nothing links them; mask, which both are cut by, is
    # dropped at return. The references and their masks are one or two frames.
    HEAVY_OUTPUTS = ("pose_video", "pose_video_mask", "mask")
    FUNCTION = "process"
    CATEGORY = SCAIL
    DESCRIPTION = "The SCAIL-2 preprocess in one node, for one object or, with max_objects, up to 6, each in its own colour: SAM 3.1 Multiplex Video Track in the chosen mode on the whole driving video once, so the mask keeps its shape and colour across the sampler's chunks; box_keypoint and prompt_pose read the pose, so in those modes the node first runs Pose Detection on the driving frames (its default widgets, pose_config when connected, and pose_model) and hands its pose_data to the track, while prompt mode runs no pose. The reference image is tracked in prompt mode in every mode, unless reference_mask is connected: the pose modes are video modes, and the reference is one image. Then SCAIL-2 Colored Mask. SCAIL-2 draws no pose; the pose only shapes the mask. pose_video is the driving video, SCAIL-2's end-to-end pose input in animation and replacement mode alike: unchanged, or in animation mode cropped by driving_crop (SCAIL-Pose's optional end-to-end crops: the person's mask, its box per frame, or one steady box, the rest black). face_crop adds a face close-up as a second reference (SCAIL-2 multi-reference), cut from reference_source around the face Pose Detection finds there, its colored mask the character in blue on black; reference_images is the reference_image the sampler takes (the primary alone with face_crop off, the primary and the close-up with it on), paired frame by frame with reference_image_mask."

    def process(self, images, reference_image, replacement_mode, mode, prompt, driving_crop="off", crop_margin=None,
                reference_source=None, reference_mask=None, pose_config=None, sam3_config=None, pose_model=VITPOSE,
                face_crop="auto", face_crop_upscale=FACE_CROP_UPSCALE, max_objects=1, prompt_graph=None,
                unique_id=None):
        from ..pipelines import scail2
        from ..pipelines.sam3_1_multiplex import track as sam3

        if max_objects > 1:
            max_objects = scail2.check_max_objects(max_objects, mode, prompt, reference_mask)
        crop_margin = scail2.CROP_MARGIN if crop_margin is None else crop_margin
        driving_crop = scail2.check_driving_crop(driving_crop, crop_margin, replacement_mode)
        face_crop_on = scail2.resolve_face_crop(face_crop, replacement_mode, reference_source, max_objects)
        scail2.check_face_crop(face_crop_on, reference_source, reference_image, reference_mask,
                               face_crop_upscale != FACE_CROP_UPSCALE)
        wanted = heavy_wanted(type(self), prompt_graph, unique_id)
        if mode == sam3.MODE_PROMPT:
            unused = [name for name, changed in (("pose_config", pose_config is not None),
                                                 ("pose_model", pose_model != VITPOSE and not face_crop_on)) if changed]
            if unused:
                log.info(f"prompt mode runs no pose; {' and '.join(unused)} not used")
        # the driving track reads the pose only in the pose modes, so only there do the pose inputs decide it
        pose_inputs = () if mode == sam3.MODE_PROMPT else (pose_config, pose_model)
        driving_key = (mode, prompt, sam3_config, max_objects, *pose_inputs)
        mask = _LAST_DRIVING.reused(images, driving_key)
        if mask is None:
            pose_data = None if mode == sam3.MODE_PROMPT else default_pose_data(images, pose_config, pose_model)
            # several objects: apart, as a label map (pipelines/scail2.py), in place of a MASK
            (mask,) = BCVSAM3VideoTrack().track(images, mode, prompt, max_objects, -1 if max_objects == 1 else None,
                                                pose_data=pose_data, sam3_config=sam3_config)
            _LAST_DRIVING.keep(images, driving_key, mask)
        else:
            log.info(f"SCAIL-2 Preprocess: driving segmentation reused ({mask.shape[0]} frames, inputs unchanged)")
        if reference_mask is None:
            reference_key = (prompt, sam3_config, max_objects)
            reference_mask = _LAST_REFERENCE.reused(reference_image, reference_key)
            if reference_mask is None:
                reference_mask = track_reference(reference_image, prompt, sam3_config, max_objects)
                _LAST_REFERENCE.keep(reference_image, reference_key, reference_mask)
            else:
                log.info("SCAIL-2 Preprocess: reference segmentation reused (inputs unchanged)")
        if max_objects == 1:
            pose_video_mask, reference_image_mask = BCVSCAIL2ColoredMask().render(mask, replacement_mode, reference_mask=reference_mask,
                                                                                  wanted=wanted)
        else:
            scail2.check_object_counts(mask, reference_mask, max_objects, prompt)
            pose_video_mask, reference_image_mask = scail2.colored_masks(mask, replacement_mode, reference_mask,
                                                                         wants(wanted, "pose_video_mask"), images.dtype)
        reference_images = reference_image
        if face_crop_on:
            with_face = _with_face_reference(reference_image, reference_image_mask, reference_source, face_crop_upscale, prompt,
                                             sam3_config, pose_model, optional=face_crop == "auto")
            if with_face is not None:
                reference_images, reference_image_mask = with_face
        pose_video = scail2.crop_driving(images, mask, driving_crop, crop_margin) if wants(wanted, "pose_video") else images
        if max_objects > 1:
            mask = scail2.union(mask if wants(wanted, "mask") else mask[:0], images.dtype)
            reference_mask = scail2.union(reference_mask, reference_image.dtype)
        return drop_unwanted(type(self), (pose_video, pose_video_mask, reference_image_mask, reference_images, mask, reference_mask,
                                          bool(replacement_mode)), wanted)


# The last driving and reference segmentation: a widget that does not decide them (replacement_mode, driving_crop,
# crop_margin, face_crop, face_crop_upscale) re-runs the node, and they are reused. With several objects each is a
# label map. The face close-up's face box (reference_source, pose_model) and its segmentation (and face_crop_upscale,
# the size, prompt and sam3_config) likewise: replacement_mode, driving_crop and crop_margin re-run neither.
_LAST_DRIVING = LastResult()
_LAST_REFERENCE = LastResult()
_LAST_FACE_BOX = LastResult()
_LAST_FACE_TRACK = LastResult()


def _with_face_reference(reference_image, reference_image_mask, reference_source, face_crop_upscale, prompt, sam3_config,
                         pose_model, optional=False):
    """(reference_images, reference_image_mask) with the face close-up appended as the second
    reference: Pose Detection (its defaults and pose_model) finds the face on reference_source, the
    close-up is the generation's size (reference_image's) over face_crop_upscale cut from it and
    resized to that size, SAM 3.1 Multiplex finds the character on it with the prompt, and its
    colored mask is the character on black, black on any padding past reference_source's edges; the
    close-up keeps the character's pixels on black, its background not drawn. `optional` (face_crop
    auto): None, logged, where face_crop on raises or warns, when Pose Detection finds no person on
    reference_source or the prompt no character on the close-up."""
    from ..models.scail2.adapter import character_on_black
    from ..pipelines import face as faces
    from ..pipelines import scail2

    height, width = reference_image.shape[1:3]
    box = _LAST_FACE_BOX.reused(reference_source, pose_model)
    if box is None:
        try:
            box = reference_face_box(reference_source, pose_model)
        except ValueError:
            if not optional:
                raise
            log.info("face_crop auto: Pose Detection found no person on reference_source; face_crop not used")
            return None
        _LAST_FACE_BOX.keep(reference_source, pose_model, box)
    face, covered = faces.face_reference(reference_source, box, width, height, face_crop_upscale)
    # the close-up is decided by reference_source, the box's pose_model, face_crop_upscale and the size
    face_key = (pose_model, face_crop_upscale, width, height, prompt, sam3_config)
    tracked = _LAST_FACE_TRACK.reused(reference_source, face_key)
    if tracked is None:
        tracked = track_reference(face, prompt, sam3_config)
        _LAST_FACE_TRACK.keep(reference_source, face_key, tracked)
    else:
        log.info("SCAIL-2 Preprocess: face close-up segmentation reused (inputs unchanged)")
    if optional and not bool(((tracked > scail2.MASK_THRESHOLD) & covered.to(tracked.device)).any()):
        log.info("face_crop auto: the prompt found no character on the face close-up; face_crop not used")
        return None
    face_mask = scail2.extra_reference_mask(tracked, covered)
    # the close-up's pixels on black outside the character, as the official multi-reference example's
    # extra references are drawn: core does it to every reference in replacement mode only
    face = character_on_black(face, face_mask)
    return scail2.with_extra_reference(reference_image, reference_image_mask, face, face_mask)


SCAIL2_GUARD_TOOLTIP = "On a failed SCAIL-2 check, block both colored mask outputs with the report (the sampler does not run and shows the report as its error; report, metrics and timeline still come out). A fail is: no driving frame has the person, a driving frame's mask is torn (a detached piece of 5% of the person or more), a reference mask (the primary or an extra one) has no character; with pose_data also the driving mask empty on a frame with a person, the head or a whole limb outside it, or a hand-sized region of the person the latent grid loses. Warnings never stop. Off still measures and reports every check."
POSE_DATA_TOOLTIP = "Pose Detection on the driving frames, at the generation size (the frames SCAIL-2 Preprocess got). Optional, but it gives the best result: with it the driving mask also gets the Mask Guard's pose-based checks; without it the guard cannot catch a region of the person the mask drops (on SCAIL-2's latent grid a limb in motion empties cells of a correct mask, which only the pose tells apart), the head or a limb outside the mask, background attached to the body, an empty or leaking mask (box-based), or tell whether a detached piece is the person. It is one object's pose: with several objects (SCAIL-2 Preprocess's max_objects) it is not used, and the report says so."


class BCVSCAIL2PreprocessGuard:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines import guard

        return {
            "required": {
                "pose_video_mask": ("IMAGE", {"tooltip": "The colored driving mask (SCAIL-2 Preprocess or SCAIL-2 Colored Mask), at the generation size."}),
                "reference_image_mask": ("IMAGE", {"tooltip": "The colored reference masks, one per reference (with face_crop the primary and the face close-up). The mode is read from the primary's (the first frame's) border, as the sampler reads it; each extra reference is on black in both modes and is checked for the character on its own."}),
                **_guard_inputs(guard.SCAIL2GuardConfig, "scail2_guard", SCAIL2_GUARD_TOOLTIP),
                **config_inputs(guard.MaskGuardConfig),
            },
            "optional": {"pose_data": ("POSEDATA", {"tooltip": POSE_DATA_TOOLTIP})},
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("pose_video_mask", "reference_image_mask", "report", "metrics", "timeline")
    FUNCTION = "check"
    CATEGORY = SCAIL
    DESCRIPTION = "Checks the colored masks of SCAIL-2 Preprocess before the sampler, on the person as the sampler reads it (blue above 225/255), or, of several objects (SCAIL-2 Preprocess's max_objects), on each in its own colour, named by it in the report; end-to-end SCAIL-2 draws no pose, so pose_data is optional. With scail2_guard on, a fail blocks both colored mask outputs with the report (the sampler does not run and shows the report as its error; report, metrics and timeline still come out); it fails when no driving frame has the person, a driving frame's mask is torn (a detached piece of 5% of the person or more) or a reference mask has no character (the primary, or an extra reference such as the face close-up, each named by its index); with pose_data also when the driving mask is empty on a frame with a person, leaves the head or a whole forearm-and-hand or lower leg out, or drops a hand-sized region of the person for a run of frames (from the clip's start or to its end too). The driving mask is judged the way the sampler reads it, on its latent grid of 16 x 16 px cells with nothing grown: a dropped region counts only where it empties whole cells, and a drawn keypoint in a cell the grid reads as the person is inside the mask. Warnings, which never stop: without pose_data a blank driving frame (normal when the person leaves the shot), a split-up reference mask (any reference), in replacement mode a primary reference not placed like the first driving frame, and with pose_data a leaking mask or background attached to the body. 'metrics' has every measurement and 'timeline' plots the driving frames (of several objects one image each). Both masks pass through."

    def check(self, pose_video_mask, reference_image_mask, scail2_guard, pose_data=None, **thresholds):
        from ..pipelines import guard
        from ..pipelines.guard import scail2

        return blocked_on_fail(type(self), lambda: scail2.check_scail2(
            pose_video_mask, reference_image_mask, _config(guard.SCAIL2GuardConfig, thresholds), enabled=scail2_guard,
            pose_data=pose_data, mask_config=_config(guard.MaskGuardConfig, thresholds)))
