"""The TTS LoRA node's work: a LoRA from an engine's loras/ folder (ComfyUI/models/tts/<engine>/loras/) added to a
voice (BCV_TTS_VOICE), which its engine runs patched with it (models/common/tts/lora.py; ZONOS3-Mini's own adapters
beside its layers). The list holds every engine's LoRA files and its LoRA fine-tunes (models/common/fine_tunes.py),
the latter before their first download."""
from .tts import tts_engine


def choices():
    """The TTS LoRA list: "<engine>/<path below its loras/ folder>" of every LoRA file of every TTS engine, and of
    each LoRA fine-tune of an engine, downloaded when it runs first; by engine, then path."""
    from ..models.common import engine, fine_tunes, registry

    listed = []
    for name in registry.names("tts_engine"):
        files = set(engine.lora_files(name)) | set(fine_tunes.loras(tts_engine(name).FINE_TUNES))
        listed.extend(f"{name}/{path}" for path in sorted(files))
    return listed


def with_lora(voice, choice, strength):
    """`voice` with the LoRA `choice` (an entry of choices()) at `strength` added after its own LoRAs, its model loaded
    patched with them (the engine raises here for a LoRA that does not fit it); `voice` itself when strength is 0."""
    from ..models.common import engine
    from ..models.common.tts.lora import Lora

    if strength == 0:
        return voice
    name, _, path = choice.partition("/")
    if voice["engine"] != name or not path:
        raise ValueError(f"The LoRA {choice!r} is a LoRA of the {name!r} engine (ComfyUI/models/{engine.TTS_FOLDER}/"
                         f"{name}/{engine.LORAS}/) and this voice is a {voice['engine']!r} voice: pick one of "
                         f"{voice['engine']}/... in the list.")
    tts = tts_engine(name)
    lora = Lora(path, engine.lora_path(name, path, tts.FINE_TUNES), float(strength))
    added = {**voice, "loras": (*voice.get("loras", ()), lora)}
    tts.lora(added)
    return added
