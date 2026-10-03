"""Whisper through transformers (WhisperForConditionalGeneration, WhisperProcessor,
AutomaticSpeechRecognitionPipeline), two engines on one code path:

- whisper-large-v3: OpenAI's Whisper large-v3 (openai/whisper-large-v3, Apache-2.0 on its model card),
  the Turkish engine (the Qwen3 aligner has no Turkish);
- breeze-asr-25: Breeze-ASR-25 (MediaTek Research, Apache-2.0; Whisper large-v2 fine-tuned for
  Taiwanese Mandarin and Mandarin-English code-switching, Traditional characters out), the zh-TW engine.

Both run as Breeze-ASR-25's model card runs it, with return_timestamps=True (long-form decoding past
30 s needs it) or "word" for the word times (both generation_configs carry Whisper's alignment heads),
under ComfyUI's model management (engine.Managed). Only the files transformers reads are downloaded:
the repositories also hold Flax, PyTorch-bin and fp32 copies, an optimizer state and openai-whisper
files. Written from source reading, not run against the weights.
"""
from ..common.wrapper import load_models
from .engine import AsrEngine, Managed, Transcript, Word, compute_dtype, primary, weights_dir

PATTERNS = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer*.json",
            "special_tokens_map.json", "added_tokens.json", "normalizer.json", "vocab.json", "merges.txt",
            "model.safetensors")
REQUIRED = ("config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
            "tokenizer_config.json", "vocab.json", "merges.txt")


class WhisperAsr(AsrEngine):
    name = "whisper-large-v3"
    REPO = "openai/whisper-large-v3"

    def __init__(self, processor, model):
        """`model` a Managed WhisperForConditionalGeneration, `processor` its WhisperProcessor."""
        self.processor = processor
        self.whisper = model

    @classmethod
    def load(cls):
        path = weights_dir(cls.REPO, PATTERNS, REQUIRED)
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, dtype=compute_dtype()).eval()
        return cls(processor, Managed(cls.REPO, model))

    def held(self):
        return self.whisper.held()

    def transcribe(self, clips, languages, word_timestamps):
        from transformers import AutomaticSpeechRecognitionPipeline

        load_models(self.whisper)
        pipe = AutomaticSpeechRecognitionPipeline(model=self.whisper.model, tokenizer=self.processor.tokenizer,
                                                  feature_extractor=self.processor.feature_extractor,
                                                  device=self.whisper.device)
        out = []
        for clip, lang in zip(clips, languages):
            generate = {"task": "transcribe", **({"language": primary(lang)} if primary(lang) else {})}
            result = pipe(clip, return_timestamps="word" if word_timestamps else True, generate_kwargs=generate)
            words = None
            if word_timestamps:
                duration = len(clip) / self.processor.feature_extractor.sampling_rate
                words = [Word(word=chunk["text"].strip(), start_s=float(chunk["timestamp"][0]),
                              end_s=float(duration if chunk["timestamp"][1] is None else chunk["timestamp"][1]))
                         for chunk in result.get("chunks", []) if chunk["text"].strip()]
            out.append(Transcript(text=result["text"].strip(), language=lang, words=words))
        return out


class BreezeAsr(WhisperAsr):
    name = "breeze-asr-25"
    REPO = "MediaTek-Research/Breeze-ASR-25"
