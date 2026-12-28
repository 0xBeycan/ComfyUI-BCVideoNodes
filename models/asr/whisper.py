"""Whisper through transformers (WhisperForConditionalGeneration, WhisperProcessor,
AutomaticSpeechRecognitionPipeline), two engines on one code path:

- whisper-large-v3: OpenAI's Whisper large-v3 (openai/whisper-large-v3, Apache-2.0 on its model card),
  the Turkish engine (the Qwen3 aligner has no Turkish);
- breeze-asr-25: Breeze-ASR-25 (MediaTek Research, Apache-2.0; Whisper large-v2 fine-tuned for
  Taiwanese Mandarin and Mandarin-English code-switching, Traditional characters out), the zh-TW engine.

Both run as Breeze-ASR-25's model card runs it, with return_timestamps=True (long-form decoding past
30 s needs it) or "word" for the word times (both generation_configs carry Whisper's alignment heads),
under ComfyUI's model management (models/common/engine.managed). Only the files transformers reads are downloaded,
from the repositories' copies in beycanai/tts-models (models/asr/engine.weights_dir), each release's model.safetensors
named there by its precision (WEIGHTS), read by the pack and loaded by transformers (weights.pretrained). Written from
source reading, not run against the weights.
"""
from ..common.engine import default_precision, managed
from ..common.tts import weights
from .engine import AsrEngine, Transcript, Word, compute_dtype, primary, weights_dir

# the files transformers reads, but the weights (each engine's WEIGHTS)
FILES = ("added_tokens.json", "config.json", "generation_config.json", "merges.txt", "normalizer.json",
         "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")


class WhisperAsr(AsrEngine):
    name = "whisper-large-v3"
    REPO = "openai/whisper-large-v3"
    WEIGHTS = "model_fp16.safetensors"  # its model.safetensors, float16

    def __init__(self, processor, model):
        """`model` a managed WhisperForConditionalGeneration, `processor` its WhisperProcessor."""
        self.processor = processor
        self.whisper = model

    @classmethod
    def load(cls):
        path = weights_dir(cls.REPO, (*FILES, cls.WEIGHTS))
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(path)
        model = weights.pretrained(WhisperForConditionalGeneration, path, cls.WEIGHTS, compute_dtype())
        return cls(processor, managed(cls.REPO, model))

    def held(self):
        return self.whisper.held()

    @default_precision()
    def transcribe(self, clips, languages, word_timestamps):
        from transformers import AutomaticSpeechRecognitionPipeline

        pipe = AutomaticSpeechRecognitionPipeline(model=self.whisper.load(), tokenizer=self.processor.tokenizer,
                                                  feature_extractor=self.processor.feature_extractor,
                                                  device=self.whisper.device)
        out = []
        for clip, lang in zip(clips, languages):
            generate = {"task": "transcribe", **({"language": primary(lang)} if primary(lang) else {})}
            result: dict = pipe(clip, return_timestamps="word" if word_timestamps else True, generate_kwargs=generate)  # ty: ignore[invalid-assignment]  transformers annotates the pipeline's __call__ as list[dict] for every input; one clip gives one dict (its docstring's Return, Pipeline.__call__'s ChunkPipeline branch)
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
    WEIGHTS = "model_bf16.safetensors"  # its model.safetensors, bfloat16
