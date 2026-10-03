"""The `audio` Names the mix, VAD and ASR QA test bodies read pack names through (tests/names.py), and
the fakes of the optional engines they run on: Silero VAD, pyloudnorm, faster-whisper and the
transformers objects of Qwen3-ASR and Breeze-ASR-25. Standard library only at module level."""
import sys
import types

from names import Names, Ref, Seam, refs, seams

audio = Names("audio", {
    **refs("libs.error_rate", "UNSPACED", "normalize", "characters", "words", "edit_distance", "uses_word_spaces",
           "counts", "rate"),
    **refs("libs.audio", "check_clip", "mono", "resample"),
    **refs("libs.av_timing", "resampled_length"),
    **refs("pipelines.mix", "STEMS", "CEILINGS", "TRUE_PEAK", "SAMPLE_PEAK", "DETECTOR_HOP_S",
           "TRUE_PEAK_OVERSAMPLING", "PYLOUDNORM_INSTALL", "StemConfig", "MixConfig", "duck_depth", "stem_gain",
           "sample_peak", "true_peak", "integrated_loudness", "master_gain", "mix"),
    **seams("pipelines.mix", "TRUE_PEAK_BLOCK"),
    **refs("pipelines.speech_qa", "AUTO", "AUTO_ENGINES", "DEFAULT_ENGINE", "ENGINE_CHOICES", "SegmentsConfig",
           "speech_segments", "engine_for", "speech_qa"),
    "vad": Ref("models.silero_vad.vad"),
    "VAD_INSTALL": Ref("models.silero_vad.vad", "INSTALL"),
    "VAD_MODEL_NAME": Ref("models.silero_vad.vad", "MODEL_NAME"),
    "vad_loaded": Ref("models.silero_vad.vad", "_loaded"),
    "asr_loader": Ref("models.asr.loader"),
    **refs("models.asr.loader", "ENGINES"),
    **seams("models.asr.loader", "load_engine"),
    "asr_loaded": Ref("models.asr.loader", "_loaded"),
    **refs("models.asr.engine", "SAMPLE_RATE", "FOLDER", "Held", "Managed", "weights_dir", "primary", "compute_dtype"),
    # the names the engine modules import from engine.py and models/common/wrapper.py, patched where they are read
    "engine_weights_dir": Seam(Ref("models.asr.qwen3_asr", "weights_dir"), Ref("models.asr.faster_whisper", "weights_dir"),
                               Ref("models.asr.breeze_asr", "weights_dir")),
    "engine_load_models": Seam(Ref("models.asr.qwen3_asr", "load_models"), Ref("models.asr.breeze_asr", "load_models")),
    "engine_managed": Seam(Ref("models.asr.qwen3_asr", "Managed"), Ref("models.asr.breeze_asr", "Managed")),
    **refs("models.asr.qwen3_asr", "Qwen3Asr", "ALIGNED", "aligned", "MAX_NEW_TOKENS", "BATCH"),
    **refs("models.asr.faster_whisper", "FasterWhisper", "WORKSPACE_BYTES", "BEAM_SIZE"),
    "fw_install": Ref("models.asr.faster_whisper", "INSTALL"),
    **refs("models.asr.breeze_asr", "BreezeAsr"),
    **refs("nodes.audio", "BCVAudioMix", "BCVSpeechSegments", "BCVSpeechQA"),
    **refs("nodes.common", "AUDIO"),
    **refs("libs.av_types", "SPEECH_TYPE", "SCRIPT_TYPE"),
})


def fake_module(name, **attributes):
    """A module object called `name` holding `attributes`, for monkeypatch.setitem(sys.modules, ...)."""
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def missing(monkeypatch, *names):
    """Makes `import name` raise ImportError for each of `names`, as when the package is not installed."""
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
