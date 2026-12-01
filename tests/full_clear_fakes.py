"""The `full_clear` Names the full-clear tests read pack names through (tests/names.py): the hook
ComfyUI-BCNodes' Process Monitor calls (nodes/full_clear.py), the loaders' unloads it calls (pose,
SAM 3.1 Multiplex, Kandinsky 6.0 VSR, the optional engines' cache: TTS, ASR, Silero VAD) and the weight
count they report (libs/tensor_bytes.py)."""
from names import Names, Ref, refs, seams

full_clear = Names("full_clear", {
    **refs("nodes.full_clear", "FULL_CLEAR_HOOKS", "drop_cached_models", "register_full_clear_hook"),
    **seams("nodes.full_clear", "prompt_server"),
    **refs("libs.tensor_bytes", "module_bytes"),
    "pose_unload": Ref("models.common.loader", "unload"),
    **seams("models.common.loader", "_loaded"),
    "sam3_unload": Ref("models.sam3_1_multiplex.loader", "unload"),
    "sam3_loaded": Ref("models.sam3_1_multiplex.loader", "_loaded"),
    "kandinsky_unload": Ref("models.kandinsky6_vsr.loader", "unload"),
    "kandinsky_loaded": Ref("models.kandinsky6_vsr.loader", "_loaded"),
    "engine_unload": Ref("models.common.engine", "unload"),
    "engine_loaded": Ref("models.common.engine", "_loaded"),
})
