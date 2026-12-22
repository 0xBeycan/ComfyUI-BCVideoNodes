"""The long-video sampler nodes' surface: the widgets all three share, and each Wan Animate node's own
inputs and defaults (SCAIL-2's are in test_nodes_scail2.py), in the order saved workflows store them.
"""

import comfy.samplers
import pytest

from sampler_fakes import ANIMATE1, ANIMATE2, SCAIL2


# widget order the released 0.1.0 node had: saved workflows store widget
# values positionally, so this must never change (clip_vision is a link: it stores no value)
ANIMATE2_REQUIRED_ORDER = [
    "model", "positive", "negative", "vae", "clip_vision", "reference_image", "pose_video",
    "width", "height", "frames_per_chunk", "total_frames",
    "shift", "sampler_name", "scheduler", "steps", "denoise", "cfg", "seed", "seed_mode",
    "reference_image_strength", "pose_strength", "pose_start_percent", "pose_end_percent",
]


# --- shared behaviour, all three nodes ---

@pytest.mark.parametrize("node", [ANIMATE1, ANIMATE2, SCAIL2])
def test_input_types_shared_widgets(node_module, node):
    spec = getattr(node_module, node).INPUT_TYPES()
    required = list(spec["required"])
    assert required[:len(ANIMATE2_REQUIRED_ORDER) - 4] == ANIMATE2_REQUIRED_ORDER[:-4]
    assert spec["required"]["seed"][1]["control_after_generate"] is True
    # the widgets the AV samplers share with these, one spec each (nodes/common.py)
    assert spec["required"]["seed"] is node_module.CHUNK_SEED and spec["required"]["denoise"] is node_module.DENOISE
    assert spec["optional"]["sigmas_override"] is node_module.SIGMAS_OVERRIDE
    shared = list(spec["optional"])[:list(spec["optional"]).index("color_anchor_strength") + 1]
    assert shared[-2:] == ["sigmas_override", "color_anchor_strength"]
    # the last shared widget, off by default: saved workflows store widget values by position, so a
    # node's own widgets come after it
    assert spec["optional"]["color_anchor_strength"] == ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                                                   "tooltip": spec["optional"]["color_anchor_strength"][1]["tooltip"]})
    # ComfyUI's samplers, then wan_dpmpp, as ComfyUI's schedulers are followed by bc_beta and wan_animate_1
    assert spec["required"]["sampler_name"][0] == [*comfy.samplers.SAMPLER_NAMES, "wan_dpmpp"]
    assert spec["required"]["scheduler"][0] == [*comfy.samplers.SCHEDULER_NAMES, "bc_beta", "wan_animate_1"]
    # every widget says what it does
    for section in ("required", "optional"):
        for name, (kind, *options) in spec[section].items():
            if isinstance(kind, list) or kind in ("INT", "FLOAT", "BOOLEAN"):
                assert options and options[0].get("tooltip"), name
    assert spec["required"]["frames_per_chunk"][1]["default"] == 81
    assert spec["required"]["total_frames"][1]["default"] == 81
    assert spec["required"]["total_frames"][1]["min"] == 0  # 0 still means "pose video length"
    assert node_module._combo_default(["a", "b"], "lcm") == "a"


# --- Wan Animate 2 node ---

def test_animate2_input_types(node_module):
    spec = node_module.BCVWanAnimate2LongVideoSampler.INPUT_TYPES()
    assert list(spec["required"]) == ANIMATE2_REQUIRED_ORDER + ["attn_log_scale", "last_chunk", "tail_padding"]
    assert list(spec["optional"]) == ["positive_pose", "sigmas_override", "color_anchor_strength", "fused_self_attention"]
    assert spec["optional"]["fused_self_attention"][:1] == ("BOOLEAN",)
    assert spec["optional"]["fused_self_attention"][1]["default"] is False  # core's per-frame loop unless asked
    assert spec["required"]["frames_per_chunk"][1]["default"] == 81
    assert spec["required"]["shift"][1]["default"] == 5.0
    assert spec["required"]["sampler_name"][1]["default"] == "euler"
    # 10 steps as the official distilled config; bc_beta, the pack's own beta schedule, moved by the shift
    assert spec["required"]["scheduler"][1]["default"] == "bc_beta"
    assert spec["required"]["scheduler"][0][-2:] == ["bc_beta", "wan_animate_1"]
    assert spec["required"]["steps"][1]["default"] == 10
    assert spec["required"]["attn_log_scale"][1]["default"] == -1.3
    assert spec["required"]["last_chunk"][0] == ["fit", "full", "min29", "trim"]
    assert spec["required"]["last_chunk"][1]["default"] == "full"
    assert spec["required"]["tail_padding"][0] == ["last_frame", "ping_pong"]
    assert spec["required"]["tail_padding"][1]["default"] == "last_frame"


# --- Wan Animate (1) node ---

def test_animate1_input_types(node_module):
    spec = node_module.BCVWanAnimateLongVideoSampler.INPUT_TYPES()
    assert list(spec["required"]) == ANIMATE2_REQUIRED_ORDER[:-4] + ["continue_motion_max_frames", "last_chunk", "tail_padding"]
    # the Wan Animate inputs after the shared widgets: saved workflows keep their widget values
    assert list(spec["optional"]) == ["face_video", "background_video", "character_mask", "sigmas_override",
                                      "color_anchor_strength", "extra_reference_images", "extra_reference_start",
                                      "extra_reference_strength"]
    assert spec["optional"]["extra_reference_images"][0] == "IMAGE"
    assert "Experimental" in spec["optional"]["extra_reference_images"][1]["tooltip"]
    assert spec["optional"]["extra_reference_start"][0] == ["second_chunk", "first_chunk"]
    assert spec["optional"]["extra_reference_start"][1]["default"] == "second_chunk"
    start_tooltip = spec["optional"]["extra_reference_start"][1]["tooltip"]
    assert start_tooltip.startswith("Experimental") and all(name + ":" in start_tooltip for name in ("first_chunk", "second_chunk (default)"))
    strength = spec["optional"]["extra_reference_strength"]
    assert strength[0] == "FLOAT" and {k: strength[1][k] for k in ("default", "min", "max", "step")} == {
        "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}
    assert strength[1]["tooltip"].startswith("Experimental")
    # core node + official template defaults
    assert spec["required"]["frames_per_chunk"][1]["default"] == 81
    assert spec["required"]["continue_motion_max_frames"][1] == {"default": 5, "min": 1, "max": 16384, "step": 4, "tooltip": spec["required"]["continue_motion_max_frames"][1]["tooltip"]}
    # Wan Animate 1's tested schedule: 4 steps of wan_animate_1 at shift 5
    assert spec["required"]["shift"][1]["default"] == 5.0
    assert spec["required"]["sampler_name"][1]["default"] == "euler"
    assert spec["required"]["scheduler"][1]["default"] == "wan_animate_1"
    assert spec["required"]["steps"][1]["default"] == 4
    assert spec["optional"]["character_mask"][0] == "MASK"
    assert spec["required"]["last_chunk"][0] == ["fit", "full", "min29", "trim"]
    assert spec["required"]["last_chunk"][1]["default"] == "full"
    assert spec["required"]["tail_padding"][0] == ["last_frame", "ping_pong"]
    assert spec["required"]["tail_padding"][1]["default"] == "last_frame"


def test_dynamic_sigmas_node(node_module):
    node = node_module.BCVDynamicSigmas
    widgets = node.INPUT_TYPES()["required"]
    # no model input; the defaults are the neutral point, ComfyUI's simple at shift 1
    assert {name: (kind, options["default"], options["min"], options["max"]) for name, (kind, options) in widgets.items()} == {
        "steps": ("INT", 4, 1, 100), "shift": ("FLOAT", 1.0, 0.01, 100.0), "spacing": ("FLOAT", 1.0, 0.1, 3.0)}
    assert node.RETURN_TYPES == ("SIGMAS",)
    (sigmas,) = getattr(node(), node.FUNCTION)(**{name: options["default"] for name, (_, options) in widgets.items()})
    assert sigmas.tolist() == [1.0, 0.75, 0.5, 0.25, 0.0]
