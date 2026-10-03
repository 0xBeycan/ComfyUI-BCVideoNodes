"""faster-whisper (SYSTRAN, MIT) with Whisper large-v3 converted to CTranslate2
(Systran/faster-whisper-large-v3, MIT): the Turkish engine, with word times
(transcribe(word_timestamps=True), Whisper's cross-attention alignment).

`faster-whisper` and `ctranslate2` are optional engines, imported on first use. CTranslate2 holds its
weights outside torch, so ComfyUI's model management cannot move them: before a run the model is
brought back to the compute device after ComfyUI has freed room for it (free_memory), and after the
run it goes to CPU RAM (ctranslate2 unload_model(to_cpu=True)), so it never sits in VRAM between runs.
Written from source reading (faster_whisper/transcribe.py WhisperModel, CTranslate2
python/cpp/whisper.cc unload_model / load_model), not run against the weights.
"""
import os

from .engine import AsrEngine, Transcript, Word, primary, weights_dir

PATTERNS = ("*.json", "model.bin")
REQUIRED = ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json")
# their other dependencies (tokenizers, huggingface_hub, av, tqdm) come with ComfyUI; onnxruntime only
# for faster-whisper's own VAD filter, which the QA does not use
INSTALL = "pip install --no-deps faster-whisper ctranslate2"
# the room a run needs on top of the weights: faster-whisper's benchmark (large-v2, fp16, batch 1)
# peaks at 4525 MB with about 3.1 GB of weights
WORKSPACE_BYTES = 1536 * 1024 * 1024
BEAM_SIZE = 5  # faster-whisper's default


class FasterWhisper(AsrEngine):
    name = "faster-whisper"
    REPO = "Systran/faster-whisper-large-v3"

    def __init__(self, model, weights_bytes, device):
        """`model` a faster_whisper.WhisperModel on `device` ("cuda" or "cpu"), its weights
        `weights_bytes` bytes (its model.bin)."""
        self.model = model
        self.weights_bytes = weights_bytes
        self.device = device

    @classmethod
    def load(cls):
        from comfy import model_management as mm

        path = weights_dir(cls.REPO, PATTERNS, REQUIRED)
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(f"Speech QA's faster-whisper engine needs faster-whisper. Install it into ComfyUI's "
                               f"Python: {INSTALL}") from error
        torch_device = mm.get_torch_device()
        # CTranslate2 runs on CUDA or the CPU (no MPS); "default" keeps the converted weights' type
        # (float16), float32 where the device has no float16
        device = "cuda" if torch_device.type == "cuda" else "cpu"
        weights_bytes = os.path.getsize(os.path.join(path, "model.bin"))
        if device == "cuda":
            mm.free_memory(weights_bytes + WORKSPACE_BYTES, torch_device)
        model = WhisperModel(path, device=device, device_index=torch_device.index or 0,
                             compute_type="default")
        return cls(model, weights_bytes, device)

    def held(self):
        return {self.REPO: self.weights_bytes}

    def transcribe(self, clips, languages, word_timestamps):
        ct2 = self.model.model
        if self.device == "cuda" and not ct2.model_is_loaded:
            from comfy import model_management as mm

            mm.free_memory(self.weights_bytes + WORKSPACE_BYTES, mm.get_torch_device())
            ct2.load_model(keep_cache=True)
        try:
            return [self._one(clip, lang, word_timestamps) for clip, lang in zip(clips, languages)]
        finally:
            if self.device == "cuda":
                ct2.unload_model(to_cpu=True)

    def _one(self, clip, lang, word_timestamps):
        segments, info = self.model.transcribe(clip, language=primary(lang) or None, beam_size=BEAM_SIZE,
                                               word_timestamps=word_timestamps, condition_on_previous_text=False,
                                               vad_filter=False)
        segments = list(segments)  # a generator: the decoding runs here
        words = None
        if word_timestamps:
            words = [Word(word=word.word.strip(), start_s=float(word.start), end_s=float(word.end))
                     for segment in segments for word in (segment.words or [])]
        return Transcript(text="".join(segment.text for segment in segments).strip(),
                          language=lang or info.language or "", words=words)
