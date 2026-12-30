"""CoInteract (luoxyhappy/CoInteract, Apache-2.0) on core ComfyUI's Wan 2.2 S2V model: its checkpoint, each
variant's file downloaded on first use and read into core's LoRA patches and the Human-Aware MoE's weights
(checkpoint.py), and the per-model patches that add the MoE to every block's FFN (patch.py). Registers
nothing: the CoInteract pipeline imports it directly, as the S2V nodes and pipelines import models/wan_s2v."""
