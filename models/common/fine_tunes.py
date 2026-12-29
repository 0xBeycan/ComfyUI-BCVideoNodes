"""The TTS engines' fine-tunes: models another team trained from one of an engine's models, each run only the way its
card trained and tested it. An engine lists its own in its class's FINE_TUNES ({name: FineTune}); the model menus,
the Speech Router and the TTS LoRA node read them through the tts_engine registry.

- A fine-tune with its own weights is a choice of the engine's `model` setting (its name), its files a copy of its
  repository in beycanai/tts-models, laid out as its base model's (safetensors, and int8 ConvRot where the base has
  int8).
- A LoRA fine-tune (`lora_files`) is a LoRA on its base model: a TTS LoRA node attaches it to a voice of that model,
  its files downloaded on first use into ComfyUI/models/tts/<engine>/loras/<owner>--<name>/; its name is that path
  below loras/ (the LoRA list's entry after the engine).
- `modes` are the engine's modes a voice keeps its speaker in when the fine-tune speaks for it: the Speech Router gives
  a per-line voice's lines in a language its model does not speak to a fine-tune of its mode that speaks it (pick).

Standard library only."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FineTune:
    """A fine-tune of a TTS engine's model by another team, run only the way its card trained and tested it."""
    base: str  # the engine's model it was trained from
    repo: str  # its Hugging Face repository; beycanai/tts-models keeps the copy the engine downloads
    languages: tuple[str, ...]  # the only languages it speaks, by primary language code
    modes: tuple[str, ...]  # the engine's modes in which it speaks for a voice made in that mode (pick)
    licence: str  # its licence, as its card names it
    attribution: str = ""  # what its card asks to keep with it
    lora_files: tuple[str, ...] = ()  # a LoRA fine-tune's files in its copy's folder, the weights first; () own weights

    @property
    def folder(self):
        """Its copy's folder name: <owner>--<name>."""
        return self.repo.replace("/", "--")


def lora_name(tune):
    """The name of the LoRA fine-tune `tune`: its weights' path below the engine's loras/ folder."""
    return f"{tune.folder}/{tune.lora_files[0]}"


def loras(tunes):
    """{name: FineTune} of the LoRA fine-tunes in `tunes` (an engine's FINE_TUNES)."""
    return {name: tune for name, tune in tunes.items() if tune.lora_files}


def pick(tunes, model, mode, lang):
    """The name of the fine-tune in `tunes` (an engine's FINE_TUNES, in its order) with weights of its own that speaks
    the primary language of `lang` for a voice of `model` in `mode`, or None (the voice's own model is never picked)."""
    primary = lang.split("-")[0].lower()
    return next((name for name, tune in tunes.items()
                 if not tune.lora_files and name != model and mode in tune.modes and primary in tune.languages), None)
