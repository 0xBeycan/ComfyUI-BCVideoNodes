"""The voice nodes: RVC voice conversion (load a voice, convert a speech or an audio on its own
timeline), RVC training (dataset prep, train), and speech separation (speech and background stems
of an audio). The pipelines are pipelines/rvc.py, pipelines/rvc_train.py and
pipelines/separation.py, imported inside the methods."""

from ..libs.av_types import SPEECH_TYPE
from ..libs.config_widgets import config_inputs
from ..libs.voice_types import RVC_DATASET_TYPE, RVC_MODEL_TYPE
from .common import AUDIO, _config

NONE = "none"


class BCVRVCLoader:
    @classmethod
    def INPUT_TYPES(cls):
        from ..models.rvc import loader

        return {
            "required": {
                "model": (loader.voice_files(), {"tooltip": "The RVC voice model (.pth) in ComfyUI's models/rvc folder."}),
                "index": ([NONE] + loader.index_files(), {"default": NONE, "tooltip": "The voice's retrieval index (.index, the added_ one) in models/rvc, for RVC Convert's index_rate; none: no retrieval."}),
            }
        }

    RETURN_TYPES = (RVC_MODEL_TYPE,)
    RETURN_NAMES = ("rvc_model",)
    FUNCTION = "load"
    CATEGORY = AUDIO
    DESCRIPTION = "Loads an RVC voice model (.pth: v1 or v2 features, with or without pitch, 32/40/48 kHz) and its retrieval index from ComfyUI's models/rvc. The shared models (ContentVec, RMVPE) come from models/rvc_base: RVC's hubert_base/ and rmvpe.pt. The weights run under ComfyUI's model management, so other models can evict them."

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
                "rvc_model": (RVC_MODEL_TYPE, {"tooltip": "The voice, from RVC Loader or RVC Train."}),
                **config_inputs(cls._config_class()),
            },
            "optional": {
                "speech": (SPEECH_TYPE, {"tooltip": "The speech to convert, line by line on its own samples. Connect this or audio."}),
                "audio": ("AUDIO", {"tooltip": "An audio to convert whole (a separated speech stem, for example). Connect this or speech."}),
            },
        }

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "convert"
    CATEGORY = AUDIO
    DESCRIPTION = "Converts a speech or an audio to the voice of an RVC model, keeping its timeline: every line converts in one call and lands on the samples it came from, the gaps between lines stay silent, and the output has exactly the input's duration at out_sample_rate (0: the input's rate). The output is mono; speech carries the input's line timings unchanged."

    def convert(self, rvc_model, speech=None, audio=None, **values):
        from ..pipelines.rvc import convert_speech

        return convert_speech(rvc_model, _config(self._config_class(), values), speech=speech, audio=audio)


class BCVRVCDatasetPrep:
    @classmethod
    def _config_class(cls):
        from ..pipelines.rvc_train import RVCDatasetConfig

        return RVCDatasetConfig

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "my_voice", "tooltip": "The experiment's name: its folder output/rvc/<name> and the voice's models/rvc/<name>/<name>.pth."}),
                "folder": ("STRING", {"default": "", "tooltip": "A folder of audio (or video) files to train on, lossless preferred; empty: only the audio and speech inputs."}),
                **config_inputs(cls._config_class()),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Clips to train on, one per batch item."}),
                "speech": (SPEECH_TYPE, {"tooltip": "A speech to train on, one clip per line."}),
            },
        }

    RETURN_TYPES = (RVC_DATASET_TYPE,)
    RETURN_NAMES = ("dataset",)
    FUNCTION = "prepare"
    CATEGORY = AUDIO
    DESCRIPTION = "Prepares an RVC training set as RVC does: every source at the model rate through a 48 Hz high-pass, cut at its silences into slice_seconds pieces, normalised (no denoise), its pitch and ContentVec features extracted, the file list and config written to output/rvc/<name>. Sources: the audio files of folder, the audio's batch items and the speech's lines. For a voice across languages, give every language a similar share: the index swaps in training frames, so a missing language's sounds come from the others."

    def prepare(self, name, folder, audio=None, speech=None, **values):
        from ..pipelines.rvc_train import prepare_dataset

        return (prepare_dataset(name, _config(self._config_class(), values), folder=folder, audio=audio, speech=speech),)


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
    DESCRIPTION = "Trains an RVC v2 pitch-guided voice from the pretrained_v2 HiFi-GAN base at the dataset's rate (models/rvc_base/pretrained_v2/f0G<rate>.pth and f0D<rate>.pth must be there: it never trains from scratch), builds the retrieval index first, saves the voice every save_every epochs and at the end into models/rvc/<name>/ with the index, and resumes from the experiment's last checkpoint. Interrupting stops it; the saved checkpoints stay."

    def train(self, dataset, **values):
        from ..pipelines.rvc_train import train_voice

        return (train_voice(dataset, _config(self._config_class(), values)),)


class BCVSeparateSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.separation import ROFORMER, SEPARATORS

        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The audio to split (a driving video's soundtrack, for example)."}),
                "separator": (list(SEPARATORS), {"default": ROFORMER, "tooltip": "mel_band_roformer_kim: Kim's vocal Mel-Band-RoFormer (models/separation/MelBandRoformer.ckpt). htdemucs_ft: Demucs v4 fine-tuned (models/separation/htdemucs_ft/, needs the demucs package)."}),
                "overlap": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1, "tooltip": "Mel-Band-RoFormer: how many 8 s chunks cover each sample (more: smoother seams, slower). htdemucs_ft uses demucs' own 25 % overlap."}),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("speech", "background")
    FUNCTION = "separate"
    CATEGORY = AUDIO
    DESCRIPTION = "Splits an audio into its speech and everything else. Both stems keep the input's rate, channels and exact length, and add up to the input sample for sample (background = input - speech), so a converted speech mixed back with the background replaces only the voice."

    def separate(self, audio, separator, overlap):
        from ..pipelines.separation import separate_speech

        return separate_speech(audio, separator, overlap)
