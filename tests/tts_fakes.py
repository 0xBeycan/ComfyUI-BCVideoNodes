"""The `tts` Names the speech test bodies read pack names through (tests/names.py), and the stand-ins around the TTS
engines: ComfyUI's models folder and the downloads, the VRAM and the GPU load.

`install(monkeypatch, tmp_path)` moves ComfyUI's models folder under tmp_path and records the pack's own download
(models/common/download.py: `fake.fetched` as (url, path), the file written), the VRAM make_room (`fake.rooms`) and
the GPU load (`fake.loads`, the labels) instead of running them. The engines themselves run for real, on tiny
random-weight models written where they read them (tests/qwen3_tts_fakes.py, tests/voxcpm2_fakes.py, the engine
tests' own writers).

Standard library only at module level; torch is imported inside install().
"""
import sys
import types

from names import Names, Ref, Seam, refs, seams

tts = Names("tts", {
    **refs("libs.script", "VOICE_TYPE", "TtsVoice", "Route", "ANY", "parse_script", "parse_routes", "route",
           "join_style", "primary_language", "NAMES", "language_labels"),
    **refs("libs.av_types", "Script", "ScriptLine", "Speech", "SpeechLine", "SCRIPT_TYPE", "SPEECH_TYPE"),
    **refs("libs.audio", "audio_dict", "resample", "silence", "soxr_resample"),
    **refs("models.common.engine", "TTS_FOLDER", "EngineModel", "fetch", "files_bytes", "loaded", "drop", "unload",
           "mono_samples", "output_samples", "default_precision"),
    "missing_engine": Ref("libs.optional", "missing_package"),
    **seams("models.common.engine", "make_room", "compute_device", "_loaded"),
    **seams("models.common.download", "download"),
    "load_models": Seam(Ref("models.common.wrapper", "load_models")),
    "registry": Ref("models.common.registry"),
    "qwen3": Ref("models.qwen3_tts.engine"),
    "voxcpm2": Ref("models.voxcpm2.engine"),
    "zonos3": Ref("models.zonos3.engine"),
    "indextts2": Ref("models.indextts2.engine"),
    **refs("pipelines.tts", "VOICES", "DESIGNS", "node_configs", "node_options", "Qwen3Settings", "Qwen3Options",
           "Qwen3VoiceDesignConfig", "Qwen3CloneConfig", "Qwen3CustomVoiceConfig", "VoxCPM2Settings",
           "VoxCPM2Options", "VoxCPM2VoiceDesignConfig", "VoxCPM2CloneConfig", "Zonos3Settings", "Zonos3Options",
           "Zonos3CloneConfig", "Zonos3VoiceConfig", "Zonos3DesignConfig", "IndexTTS2CloneConfig", "IndexTTS2Options",
           "zonos3_design", "zonos3_settings", "ZONOS3_ACCENTS", "NONE", "make_voice", "design_sample",
           "one_passage", "tts_engine", "SCRIPT_LANGUAGES", "SCRIPT_DEFAULT_LANGUAGE"),
    **refs("pipelines.speech_router", "SLOTS", "plan", "speak", "speak_line", "spoken_language"),
    **refs("nodes.tts", "BCVScriptParse", "BCVQwen3TTSVoiceDesign", "BCVQwen3TTSClone", "BCVQwen3TTSCustomVoice",
           "BCVVoxCPM2VoiceDesign", "BCVVoxCPM2Clone", "BCVZonos3Clone", "BCVZonos3Voice", "BCVIndexTTSClone",
           "BCVSpeechRouter", "BCVQwen3TTSOptions", "BCVVoxCPM2Options", "BCVZonos3Options", "BCVIndexTTSOptions",
           "BCVZonos3VoiceDesign", "QWEN3_OPTIONS", "VOXCPM2_OPTIONS", "ZONOS3_OPTIONS", "INDEXTTS2_OPTIONS",
           "ZONOS3_DESIGN"),
    "steering": Ref("models.zonos3.steering"),
    "drop_cached_models": Ref("nodes.full_clear", "drop_cached_models"),
    "AUDIO_CATEGORY": Ref("nodes.common", "AUDIO"),
})


def weights_dir(engine, repo):
    """ComfyUI/models/tts/<engine>/<owner>--<name>/: where the engine `engine` keeps the Hugging Face repository
    `repo` (models/common/engine.fetch), under the models folder install() set."""
    import os

    import folder_paths

    return os.path.join(folder_paths.models_dir, "tts", engine, repo.replace("/", "--"))


def install(monkeypatch, tmp_path):
    """Installs the stand-ins; returns the namespace a test reads them through."""
    import torch

    # ComfyUI's model management, and the transformers it imports, see the real libraries
    import comfy.model_management
    import comfy.model_patcher  # noqa: F401  (both imported only to load them before the stand-ins; ruff reports the last `comfy` binding)
    import folder_paths

    fake = types.SimpleNamespace(fetched=[], rooms=[], loads=[], device=torch.device("cpu"),
                                 compute=torch.device("cuda"))
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})

    def download(url, path):
        """The pack's downloader: (url, path) recorded, the file written."""
        fake.fetched.append((url, path))
        with open(path, "w", encoding="utf-8") as f:
            f.write("{}")

    monkeypatch.setattr(tts, "download", download)

    def make_room(nbytes):
        fake.rooms.append(nbytes)
        return fake.device

    monkeypatch.setattr(tts, "make_room", make_room)
    # the device the engines pick their layers for (ComfyUI's on a GPU machine); `device` is where they build
    monkeypatch.setattr(tts, "compute_device", lambda: fake.compute)
    monkeypatch.setattr(tts, "load_models", lambda *models: fake.loads.extend(m.label for m in models))
    monkeypatch.setattr(tts, "_loaded", {})
    return fake


def record_speech(monkeypatch, *engines):
    """The lines the TTS engine classes `engines` speak, each still spoken: a list the calls fill, each a namespace of
    the voice's engine, the line's text, lang, style and seed, and what the engine returned (samples, rate)."""
    calls = []
    for engine in engines:
        def speak(self, voice, text, lang, style, seed, real=engine.speak):
            samples, rate = real(self, voice, text, lang, style, seed)
            calls.append(types.SimpleNamespace(engine=voice["engine"], text=text, lang=lang, style=style, seed=seed,
                                               samples=samples, rate=rate))
            return samples, rate

        monkeypatch.setattr(engine, "speak", speak)
    return calls


def remove(monkeypatch, *names):
    """Makes the modules `names` unimportable (a missing optional library)."""
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


def reference(seconds=3.0, rate=44100, channels=2):
    """AUDIO: a sine per channel, as a reference clip."""
    import math

    import torch

    t = torch.arange(round(seconds * rate), dtype=torch.float32) / rate
    wave = torch.stack([0.3 * torch.sin(2 * math.pi * (200 + 50 * c) * t) for c in range(channels)])
    return {"waveform": wave[None], "sample_rate": rate}


def configs(kind, **changes):
    """The config dataclasses of the speech node `kind` (pipelines/tts.VOICES or DESIGNS), then its engine's Options,
    each with the `changes` that are its fields on its defaults."""
    import dataclasses

    built, used = [], set()
    for cls in (*tts.node_configs(kind), tts.node_options(kind)):
        names = {f.name for f in dataclasses.fields(cls)} & set(changes)
        built.append(cls(**{name: changes[name] for name in names}))
        used |= names
    if set(changes) - used:
        raise TypeError(f"{kind} has no setting {sorted(set(changes) - used)}")
    return built


def voice(kind, reference=None, **changes):
    """The engine's voice of the speech node `kind` with `changes`: a voice node's through make_voice; a design
    node's as design_sample makes it before speaking its sample (the engine tests speak lines with it too)."""
    import dataclasses

    *own, options = configs(kind, **changes)
    if kind in tts.VOICES:
        return tts.make_voice(kind, own, reference, options)
    engine, _, _, design = tts.DESIGNS[kind]
    settings = {k: v for c in (*own, options) for k, v in dataclasses.asdict(c).items()}
    del settings["sample_text"]
    return tts.tts_engine(engine).make_voice({**settings, **design}, reference)


def speaker(name):
    """The Qwen3-TTS Custom Voice speaker widget's label of the speaker `name`."""
    return next(label for label, speaker in tts.qwen3.SPEAKER_LABELS.items() if speaker == name)


def int8_convrot(state, quantized, group=16):
    """`state` with each 2-D weight `quantized(key)` picks in int8 ConvRot (row scales, ConvRot of `group`), as
    convert_to_quant --int8 --scaling_mode row --convrot --comfy_quant writes it (orig_dtype the label it is told:
    bfloat16, float16 for a float16 layer); every other tensor as it is."""
    import json

    import torch
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    out = dict(state)
    for key, tensor in state.items():
        if not (key.endswith(".weight") and tensor.dim() == 2 and quantized(key)):
            continue
        told = "torch.float16" if tensor.dtype == torch.float16 else "torch.bfloat16"
        conf = {"format": "int8_tensorwise", "orig_dtype": told, "convrot": True, "convrot_groupsize": group,
                "per_row": True}
        qdata, params = TensorWiseINT8Layout.quantize(tensor.float(), per_channel=True, convrot=True,
                                                      convrot_groupsize=group)
        layer = key.removesuffix(".weight")
        out |= {key: qdata, f"{layer}.weight_scale": params.scale,
                f"{layer}.comfy_quant": torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)}
    return out
