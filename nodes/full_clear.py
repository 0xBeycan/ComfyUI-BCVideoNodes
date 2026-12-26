"""The pack's full-clear hook: ComfyUI-BCNodes' Process Monitor drops the models this pack keeps
between runs through it, so its full clear brings ComfyUI back to its startup state.

The contract (locked, shared with ComfyUI-BCNodes): `bc_full_clear_hooks`, a list attribute on
PromptServer.instance, created by whichever pack registers first. Each entry is a zero-argument
callable that drops that pack's cached models and returns {model name: bytes it held} (counted from
the tensors it dropped; {} when nothing was loaded); idempotent, and the next node call loads the
model again as it does without a clear.
"""
from ..libs.server import prompt_server

FULL_CLEAR_HOOKS = "bc_full_clear_hooks"


def drop_cached_models():
    """This pack's hook: drops the person detector and the pose models (models/common/loader.py),
    SAM 3.1 Multiplex (models/sam3_1_multiplex/loader.py), the Kandinsky 6.0 VSR models
    (models/kandinsky6_vsr/loader.py), the FlashVSR+ models
    (models/flashvsr_plus/loader.py), what the optional engines built (the TTS and ASR engines'
    models, Silero VAD: models/common/engine.py), the RVC voices, ContentVec and RMVPE
    (models/rvc/loader.py), the speech separators (models/mel_roformer/loader.py,
    models/demucs/loader.py), HunyuanVideo-Foley (models/hunyuan_foley/loader.py), the Step-Audio-EditX
    worker (models/step_audio_editx/engine.py, its process stopped) and CoInteract's audio encoder
    (models/cointeract/audio_encoder.py); {model name: bytes of its weights}."""
    from ..models.cointeract import audio_encoder as cointeract_audio_encoder
    from ..models.common import engine, loader
    from ..models.demucs import loader as demucs
    from ..models.flashvsr_plus import loader as flashvsr_plus
    from ..models.hunyuan_foley import loader as hunyuan_foley
    from ..models.kandinsky6_vsr import loader as kandinsky6_vsr
    from ..models.mel_roformer import loader as mel_roformer
    from ..models.rvc import loader as rvc
    from ..models.sam3_1_multiplex import loader as sam3_1_multiplex
    from ..models.step_audio_editx import engine as step_audio_editx

    return {**loader.unload(), **sam3_1_multiplex.unload(), **kandinsky6_vsr.unload(), **flashvsr_plus.unload(),
            **engine.unload(), **rvc.unload(), **mel_roformer.unload(), **demucs.unload(), **hunyuan_foley.unload(),
            **step_audio_editx.unload(), **cointeract_audio_encoder.unload()}


def register_full_clear_hook():
    """Adds drop_cached_models to the server's bc_full_clear_hooks, creating the list when this pack
    registers first; returns the hook, None outside ComfyUI."""
    server = prompt_server()
    if server is None:
        return None
    hooks = getattr(server, FULL_CLEAR_HOOKS, None)
    if hooks is None:
        hooks = []
        setattr(server, FULL_CLEAR_HOOKS, hooks)
    if drop_cached_models not in hooks:
        hooks.append(drop_cached_models)
    return drop_cached_models
