"""The `scail2` Names the SCAIL-2 preprocess, guard and adapter test bodies read pack names
through (tests/names.py)."""
from names import Names, refs

scail2 = Names("scail2", {
    **refs("pipelines.scail2", "PALETTE", "WHITE", "BLACK", "backgrounds", "colored_masks", "DRIVING_CROPS",
           "CROP_MARGIN", "check_driving_crop", "crop_driving", "padded_box", "merge_overlapping_boxes", "steady_box",
           "FACE_CROPS", "resolve_face_crop", "check_face_crop", "extra_reference_mask", "with_extra_reference",
           "check_max_objects", "check_object_counts"),
    **refs("pipelines.face", "FACE_CROP_SCALE", "get_face_bboxes", "FACE_HEADROOM", "face_box", "face_crop_box",
           "face_reference"),
    **refs("libs.mask", "render_identity"),
    **refs("models.scail2.adapter", "ANIMATION", "REPLACEMENT", "character_on_black", "mask_convention"),
    **refs("models.scail2.rope", "official_pose_rope"),
    **refs("models.common.core_nodes", "clip_vision_encode_official"),
    **refs("nodes.sampler", "BCVSCAIL2LongVideoSampler"),
    **refs("pipelines.guard.scail2", "check_scail2", "driving_person", "latent_reading"),
    **refs("libs.resize", "center_crop", "fit"),
    **refs("pipelines.guard.mask", "dropouts"),
    **refs("pipelines.guard", "SCAIL2GuardConfig", "MaskGuardConfig", "SCAIL2_CHECKS", "WARNINGS", "GuardFailed",
           "combine_guards", "check_mask"),
    # the metrics JSON's key orders, stated by the tests
    **refs("guard_fakes", "SCAIL2_ROW", "SCAIL2_REFERENCE", "SCAIL2_EXTRA_REFERENCE", "SCAIL2_OBJECT"),
})
