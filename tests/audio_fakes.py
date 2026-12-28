"""The `audio` Names the mix, VAD and ASR QA test bodies read pack names through (tests/names.py), and
the fakes of the engines they run on: Silero VAD, pyloudnorm and the transformers objects of
Qwen3-ASR and Whisper (Whisper large-v3, Breeze-ASR-25). Standard library only at module level."""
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
           "speech_segments", "engine_for", "speech_qa", "DETECT", "SEGMENT_LANGUAGES",
           "QWEN3_ASR_LANGUAGES"),
    "vad": Ref("models.common.vad"),
    "VAD_MODEL_NAME": Ref("models.common.vad", "MODEL_NAME"),
    # the engines' cache: Silero VAD and the ASR engines are kept there
    "engines": Ref("models.common.engine"),
    "asr_loader": Ref("models.asr.loader"),
    **refs("models.asr.loader", "ENGINES"),
    **seams("models.asr.loader", "load_engine"),
    **refs("models.asr.engine", "SAMPLE_RATE", "FOLDER", "weights_dir", "primary", "compute_dtype"),
    **refs("models.common.engine", "managed"),
    # the names the engine modules import from engine.py, patched where they are read, and the GPU load
    # every EngineModel.load goes through
    "engine_weights_dir": Seam(Ref("models.asr.qwen3_asr", "weights_dir"), Ref("models.asr.whisper", "weights_dir")),
    "engine_load_models": Seam(Ref("models.common.wrapper", "load_models")),
    "engine_managed": Seam(Ref("models.asr.qwen3_asr", "managed"), Ref("models.asr.whisper", "managed")),
    **refs("models.asr.qwen3_asr", "Qwen3Asr", "ALIGNED", "aligned", "MAX_NEW_TOKENS", "BATCH"),
    **refs("models.asr.whisper", "WhisperAsr", "BreezeAsr"),
    "WHISPER_FILES": Ref("models.asr.whisper", "FILES"),
    "QWEN3_ASR_FILES": Ref("models.asr.qwen3_asr", "FILES"),
    "QWEN3_ALIGNER_FILES": Ref("models.asr.qwen3_asr", "ALIGNER_FILES"),
    "QWEN3_ASR_WEIGHTS": Ref("models.asr.qwen3_asr", "WEIGHTS"),
    # the transformers models' load from the pack's renamed weight file (the ASR engines call it as weights.pretrained)
    "weights_pretrained": Seam(Ref("models.common.tts.weights", "pretrained")),
    "pretrained": Ref("models.common.tts.weights", "pretrained"),
    # the pack's downloader, where the ASR folders' missing files are fetched through
    **seams("models.common.download", "download"),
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
