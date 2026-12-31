"""The voice conversion and separation nodes: RVC voice conversion (load a voice, convert a speech on its
own timeline), RVC training (the golden pack, the speech gate that cleans a training speech, dataset prep, train),
Seed-VC's zero-shot conversion (an audio to a reference's voice), and audio separation (the vocals and background
stems of an audio). The pipelines are pipelines/rvc.py, golden_pack.py, speech_gate.py, rvc_train.py, seedvc.py and
separation.py, imported inside the methods."""

from ..libs.av_types import SCRIPT_TYPE, SPEECH_TYPE
from ..libs.script import VOICE_TYPE
from ..libs.config_widgets import config_inputs
from ..libs.voice_types import RVC_DATASET_TYPE, RVC_MODEL_TYPE
from .common import AUDIO, SPEECH_SOURCES, _config

NONE = "none"


class BCVRVCLoader:
    @classmethod
    def INPUT_TYPES(cls):
        from ..models.rvc import loader

        return {
            "required": {
                "model": (loader.voice_files(), {"tooltip": "The RVC voice model (.safetensors, RVC Train's, or .pth, RVC WebUI's) in ComfyUI's models/rvc folder."}),
                "index": ([NONE] + loader.index_files(), {"default": NONE, "tooltip": "The voice's retrieval index (.index, the added_ one) in models/rvc, for RVC Convert's index_rate; none: no retrieval."}),
            }
        }

    RETURN_TYPES = (RVC_MODEL_TYPE,)
    RETURN_NAMES = ("rvc_model",)
    FUNCTION = "load"
    CATEGORY = AUDIO
    DESCRIPTION = "Loads an RVC voice model (.safetensors or .pth, read with torch.load(weights_only=True): v1 or v2 features, with or without pitch, 32/40/48 kHz) and its retrieval index from ComfyUI's models/rvc. The shared models (ContentVec, RMVPE) come from models/rvc_base: hubert_base/ and rmvpe_fp16.safetensors, downloaded there on first use. The weights run under ComfyUI's model management, so other models can evict them."

    def load(self, model, index):
        from ..models.rvc import loader

        path = loader.voice_path(model)
        index_path = None if index == NONE else loader.voice_path(index)
        voice = loader.load_voice(path, index_path)
        return ({"name": model, "path": path, "index": None if index == NONE else index, "index_path": index_path,
                 "version": voice.version, "f0": voice.f0, "sample_rate": voice.sample_rate,
                 "speakers": voice.speakers},)


class BCVRVCConvert:
    @classmethod
    def _config_class(cls):
        from ..pipelines.rvc import RVCConvertConfig

        return RVCConvertConfig

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "speech": (SPEECH_TYPE, {"tooltip": SPEECH_SOURCES.format(what="The speech to convert, line by line on its own samples")}),
                "rvc_model": (RVC_MODEL_TYPE, {"tooltip": "The voice, from RVC Loader or RVC Train."}),
                **config_inputs(cls._config_class()),
            }
        }

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "convert"
    CATEGORY = AUDIO
    DESCRIPTION = "Converts a speech to the voice of an RVC model, keeping its timeline: every line converts in one call and lands on the samples it came from, the gaps between lines stay silent, and the output has exactly the input's duration at out_sample_rate (-1: the input's rate). The output is mono: speech carries the input's line timings unchanged, audio is its AUDIO."

    def convert(self, speech, rvc_model, **values):
        from ..pipelines.rvc import convert_speech

        return convert_speech(rvc_model, _config(self._config_class(), values), speech)


class BCVRVCGoldenPack:
    @classmethod
    def INPUT_TYPES(cls):
        voice = (VOICE_TYPE, {"tooltip": "A voice from a voice node; the routing table refers to it by its number."})
        return {
            "required": {
                "script": (SCRIPT_TYPE, {"tooltip": "The corpus, from Script Parse: every language the voice must speak, in similar shares (30-50 min in all), varied in prosody."}),
                "voice_1": voice,
                "routes": ("STRING", {"default": "*|* = 1", "multiline": True, "tooltip": "Which voice speaks which line, as the Speech Router's table: speaker|lang = voice number, * for any; the most specific rule wins."}),
                "name": ("STRING", {"default": "my_voice", "tooltip": "The pack's folder: output/rvc_datasets/<name>/ (made afresh)."}),
                "held_out": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01, "tooltip": "The share of each language's lines kept out of training (at least one line of a language with two or more), in held_out/, for picking the checkpoint by speaker similarity and CER per language."}),
            },
            "optional": {f"voice_{slot}": voice for slot in (2, 3, 4)},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("dataset_path", "summary")
    FUNCTION = "build"
    CATEGORY = AUDIO
    OUTPUT_NODE = True
    DESCRIPTION = "Speaks a multi-language script with the voices the routing table gives each line, through the Speech Router's own path, and writes every line as a lossless WAV at its engine's own rate (nothing resampled, trimmed or normalised) into output/rvc_datasets/<name>/: train/ (dataset_path, for RVC Dataset Prep's folder), held_out/ (a share of every language) and manifest.json (each file's line, language tags, split, engine, rate and length). summary: each language's minutes and lines."

    def build(self, script, voice_1, routes, name, held_out, voice_2=None, voice_3=None, voice_4=None):
        from ..pipelines.golden_pack import build_pack

        voices = {slot: v for slot, v in enumerate((voice_1, voice_2, voice_3, voice_4), start=1) if v is not None}
        return build_pack(name, script, voices, routes, held_out)


class BCVSpeechGate:
    @classmethod
    def _config_class(cls):
        from ..pipelines.speech_gate import SpeechGateConfig

        return SpeechGateConfig

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "speech": (SPEECH_TYPE, {"tooltip": SPEECH_SOURCES.format(what="The speech to clean, line by line")}),
                **config_inputs(cls._config_class()),
            },
            "optional": {
                "reference_audio": ("AUDIO", {"tooltip": "The voice the lines must sound like: one clip of clean speech. Connected, each line's speaker similarity to it is measured (CAMPPlus) and min_similarity can gate on it."}),
                "metrics": ("STRING", {"forceInput": True, "tooltip": "Speech QA's metrics of this same speech. Connected, each line's CER and WER are read from it (by line_id) and max_cer can gate on the CER."}),
            },
        }

    RETURN_TYPES = (SPEECH_TYPE, "STRING", "STRING")
    RETURN_NAMES = ("speech", "report", "metrics")
    FUNCTION = "gate"
    CATEGORY = AUDIO
    DESCRIPTION = "Keeps the lines of a speech that pass every enabled gate, for RVC Dataset Prep's speech: duration, loudness (RMS dBFS of the line's own samples), speaker similarity to reference_audio (the cosine of CAMPPlus embeddings, IndexTTS-2.5's file in models/tts/indextts2/, downloaded there on first use) and Speech QA's CER. The output speech has the input's timeline: the dropped lines' samples silenced and their entries removed, the kept lines untouched. report is readable, metrics the JSON record (per line: its figures, kept or dropped and why); every figure is measured even with its gate off."

    def gate(self, speech, reference_audio=None, metrics=None, **values):
        from ..pipelines.speech_gate import speech_gate

        return speech_gate(speech, _config(self._config_class(), values), reference_audio, metrics)


class BCVRVCDatasetPrep:
    @classmethod
    def _config_class(cls):
        from ..pipelines.rvc_train import RVCDatasetConfig

        return RVCDatasetConfig

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "my_voice", "tooltip": "The experiment's name: its folder output/rvc/<name> and the voice's models/rvc/<name>/<name>.safetensors."}),
                "folder": ("STRING", {"default": "", "tooltip": "A folder of audio (or video) files to train on, lossless preferred: RVC Golden Pack's dataset_path, linked or typed. Empty: only the speech. Give a folder, a speech or both."}),
                **config_inputs(cls._config_class()),
            },
            "optional": {
                "speech": (SPEECH_TYPE, {"tooltip": SPEECH_SOURCES.format(what="A speech to train on, one clip per line")}),
            },
        }

    RETURN_TYPES = (RVC_DATASET_TYPE,)
    RETURN_NAMES = ("dataset",)
    FUNCTION = "prepare"
    CATEGORY = AUDIO
    DESCRIPTION = "Prepares an RVC training set as RVC does: every source at the model rate through a 48 Hz high-pass, cut at its silences into slice_seconds pieces, normalised (no denoise), its pitch and ContentVec features extracted, the file list and config written to output/rvc/<name>. Sources: the audio files of folder and the speech's lines; at least one of them. For a voice across languages, give every language a similar share: the index swaps in training frames, so a missing language's sounds come from the others."

    def prepare(self, name, folder, speech=None, **values):
        from ..pipelines.rvc_train import prepare_dataset

        return (prepare_dataset(name, _config(self._config_class(), values), folder=folder, speech=speech),)


class BCVRVCTrain:
    @classmethod
    def _config_class(cls):
        from ..pipelines.rvc_train import RVCTrainConfig

        return RVCTrainConfig

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dataset": (RVC_DATASET_TYPE, {"tooltip": "The training set, from RVC Dataset Prep."}),
                **config_inputs(cls._config_class()),
            }
        }

    RETURN_TYPES = (RVC_MODEL_TYPE,)
    RETURN_NAMES = ("rvc_model",)
    FUNCTION = "train"
    CATEGORY = AUDIO
    OUTPUT_NODE = True
    DESCRIPTION = "Trains an RVC v2 pitch-guided voice from the pretrained_v2 HiFi-GAN base at the dataset's rate (models/rvc_base/pretrained_v2/f0G<rate>_fp16.safetensors and f0D<rate>_fp16.safetensors, downloaded there on first use: it never trains from scratch), builds the retrieval index first, saves the voice as .safetensors every save_every epochs and at the end into models/rvc/<name>/ with the index, and resumes from the experiment's last checkpoint. Interrupting stops it; the saved checkpoints stay."

    def train(self, dataset, **values):
        from ..pipelines.rvc_train import train_voice

        return (train_voice(dataset, _config(self._config_class(), values)),)


class BCVSeedVCConvert:
    @classmethod
    def _config_class(cls):
        from ..pipelines.seedvc import SeedVCConvertConfig

        return SeedVCConvertConfig

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "speech": (SPEECH_TYPE, {"tooltip": SPEECH_SOURCES.format(what="The speech to convert, line by line on its own samples")}),
                "reference_audio": ("AUDIO", {"tooltip": "The voice to convert to: one clip of clean speech, any rate and channels, its first 25 s used (a few seconds to 25 s)."}),
                **config_inputs(cls._config_class()),
            }
        }

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "convert"
    CATEGORY = AUDIO
    DESCRIPTION = "Converts a speech to the voice of reference_audio with Seed-VC (zero-shot, no training; its v1 offline speech model: Whisper-small content features, DiT flow matching, BigVGAN at 22.05 kHz), keeping its timeline: every line converts on its own samples and lands where it came from, the gaps between lines stay silent, and the output has exactly the input's duration at out_sample_rate (-1: the input's rate). The output is mono: speech carries the input's line timings unchanged, audio is its AUDIO. The models (models/tts/seedvc/, and IndexTTS-2.5's CAMPPlus and BigVGAN in models/tts/indextts2/) are downloaded on first use. Code and weights GPL-3.0."

    def convert(self, speech, reference_audio, **values):
        from ..pipelines.seedvc import convert_speech

        return convert_speech(_config(self._config_class(), values), speech, reference_audio)


class BCVSeparateAudio:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.separation import ROFORMER, SEPARATORS

        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The audio to split (a driving video's soundtrack, for example)."}),
                "separator": (list(SEPARATORS), {"default": ROFORMER, "tooltip": "mel_band_roformer_kim: Kim's vocal Mel-Band-RoFormer (models/separation/MelBandRoformer_fp16_fp32.safetensors). htdemucs_ft: Demucs v4 fine-tuned, its vocals model alone (models/separation/htdemucs_ft/04573f0d_fp16.safetensors; no demucs package needed). Each is downloaded there on first use."}),
                "overlap": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1, "tooltip": "Mel-Band-RoFormer: how many 8 s chunks cover each sample (more: smoother seams, slower). htdemucs_ft uses demucs' own 25 % overlap."}),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "background")
    FUNCTION = "separate"
    CATEGORY = AUDIO
    DESCRIPTION = "Splits an audio into its vocals and everything else. Both stems are AUDIO with the input's rate, channels and exact length, and add up to the input sample for sample (background = input - vocals). For RVC Convert, the vocals go through Speech Segments into a speech; the converted speech mixed back with the background replaces only the voice."

    def separate(self, audio, separator, overlap):
        from ..pipelines.separation import separate_audio

        return separate_audio(audio, separator, overlap)
