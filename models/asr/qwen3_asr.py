"""Qwen3-ASR-1.7B (Apache-2.0), with Qwen3-ForcedAligner-0.6B (Apache-2.0) for the word times, through transformers'
native Qwen3-ASR (Qwen3ASRForConditionalGeneration, Qwen3ASRForTokenClassification, Qwen3ASRProcessor; transformers 5.x,
already in ComfyUI's Python): no qwen-asr package, which pins transformers 4.57. The "-hf" checkpoints are the ones
transformers reads; their model.safetensors is model_bf16.safetensors here (bfloat16), read by the pack and loaded by
transformers (weights.pretrained).

The calls follow the model cards (Qwen/Qwen3-ASR-1.7B-hf, Qwen/Qwen3-ForcedAligner-0.6B-hf):
apply_transcription_request (the language forced with "language <Name><asr_text>" when the line has
one, detected when not) -> generate -> decode(return_format="parsed"); the aligner:
prepare_forced_aligner_inputs -> forward -> decode_forced_alignment. Written from source reading,
not run against the weights.
"""
from ...libs.script import language_names
from ..common.engine import default_precision, managed
from ..common.tts import weights
from .engine import AsrEngine, Transcript, Word, compute_dtype, primary, weights_dir

# the weights of both -hf repositories: their model.safetensors, bfloat16
WEIGHTS = "model_bf16.safetensors"
# the files of the -hf repositories transformers reads, the weights the pack's name for theirs: the ASR's, the
# aligner's (no generation config)
FILES = ("chat_template.jinja", "config.json", "generation_config.json", WEIGHTS, "processor_config.json",
         "tokenizer.json", "tokenizer_config.json")
ALIGNER_FILES = tuple(name for name in FILES if name != "generation_config.json")
# the ASR's languages (transformers' processing_qwen3_asr.LANGUAGE_CODE_TO_NAME, as the model card lists them)
LANGUAGES = language_names(("ar", "yue", "zh", "cs", "da", "nl", "en", "fil", "fi", "fr", "de", "el", "hi", "hu", "id",
                            "it", "ja", "ko", "mk", "ms", "fa", "pl", "pt", "ro", "ru", "es", "sv", "th", "tr", "vi"))
# the aligner's languages (its model card: 11), by code and by the name the ASR detects them as
ALIGNED = {"zh": "Chinese", "en": "English", "yue": "Cantonese", "fr": "French", "de": "German", "it": "Italian",
           "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "es": "Spanish"}
# qwen-asr's own default; a script line is far shorter
MAX_NEW_TOKENS = 512
# clips per generate / aligner call
BATCH = 8
TRANSFORMERS = ("Speech QA's qwen3-asr engine needs a transformers with native Qwen3-ASR (transformers 5.x; "
                "pip install -U transformers in ComfyUI's Python)")


def aligned(language):
    """Whether the forced aligner times `language`, a code (zh-TW, pt) or a name (Chinese)."""
    return primary(language) in ALIGNED or language in ALIGNED.values()


def _batches(indices):
    for start in range(0, len(indices), BATCH):
        yield indices[start:start + BATCH]


class Qwen3Asr(AsrEngine):
    name = "qwen3-asr"
    REPO = "Qwen/Qwen3-ASR-1.7B-hf"
    ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B-hf"

    def __init__(self, processor, model):
        """`model` a managed Qwen3ASRForConditionalGeneration, `processor` its Qwen3ASRProcessor."""
        self.processor = processor
        self.asr = model
        self.aligner = None
        self.aligner_processor = None

    @classmethod
    def load(cls):
        processor, model = cls._build(cls.REPO, FILES, "Qwen3ASRForConditionalGeneration")
        return cls(processor, model)

    @staticmethod
    def _build(repo, files, model_class):
        """(processor, managed model) of `repo` (its `files`), its model the transformers class `model_class`."""
        path = weights_dir(repo, files)
        try:
            import transformers
            from transformers import AutoProcessor

            cls = getattr(transformers, model_class)
        except (ImportError, AttributeError) as error:
            raise RuntimeError(TRANSFORMERS) from error
        processor = AutoProcessor.from_pretrained(path)
        return processor, managed(repo, weights.pretrained(cls, path, WEIGHTS, compute_dtype()))

    def load_aligner(self):
        """The forced aligner, built on the first call that asks for word times."""
        if self.aligner is None:
            self.aligner_processor, self.aligner = self._build(self.ALIGNER_REPO, ALIGNER_FILES,
                                                                "Qwen3ASRForTokenClassification")

    def held(self):
        return {**self.asr.held(), **(self.aligner.held() if self.aligner is not None else {})}

    @default_precision()
    def transcribe(self, clips, languages, word_timestamps):
        model = self.asr.load()
        forced = [primary(lang) or None for lang in languages]
        out = []
        for batch in _batches(list(range(len(clips)))):
            inputs = self.processor.apply_transcription_request(
                audio=[clips[i] for i in batch], language=[forced[i] for i in batch]).to(self.asr.device, model.dtype)
            ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
            parsed = self.processor.decode(ids[:, inputs["input_ids"].shape[1]:], return_format="parsed")
            for i, result in zip(batch, parsed):
                out.append(Transcript(text=result["transcription"].strip(), language=languages[i] or result["language"] or "",
                                      words=None))
        if word_timestamps:
            self._align(clips, out)
        return out

    def _align(self, clips, transcripts):
        """Fills the words of each transcript the aligner can time: [] for an empty one, None stays for
        a language it does not know (Turkish, among the pack's)."""
        import torch

        todo = []
        for i, transcript in enumerate(transcripts):
            if not transcript["text"]:
                transcript["words"] = []
            elif aligned(transcript["language"]):
                todo.append(i)
        if not todo:
            return
        self.load_aligner()
        assert self.aligner is not None and self.aligner_processor is not None  # load_aligner builds both
        model = self.aligner.load()
        for batch in _batches(todo):
            inputs, word_lists = self.aligner_processor.prepare_forced_aligner_inputs(
                audio=[clips[i] for i in batch], transcript=[transcripts[i]["text"] for i in batch],
                language=[ALIGNED.get(primary(transcripts[i]["language"]), transcripts[i]["language"]) for i in batch])
            inputs = inputs.to(self.aligner.device, model.dtype)
            with torch.inference_mode():
                logits = model(**inputs).logits
            stamps = self.aligner_processor.decode_forced_alignment(
                logits=logits, input_ids=inputs["input_ids"], word_lists=word_lists,
                timestamp_token_id=model.config.timestamp_token_id)
            for i, items in zip(batch, stamps):
                transcripts[i]["words"] = [Word(word=item["text"], start_s=float(item["start_time"]),
                                                end_s=float(item["end_time"])) for item in items]
