"""The audio nodes after the speech: Audio Mix (the speech and the other stems into the final audio,
pipelines/mix.py), Speech Segments (the speech and pauses of a recording, Silero VAD) and Speech QA
(each line heard back by an ASR engine: CER and WER), both pipelines/speech_qa.py."""

from ..libs.av_types import SCRIPT_TYPE, SPEECH_TYPE
from ..libs.config_widgets import config_inputs
from .common import AUDIO, _config

STEM_TOOLTIP = "An other stem (music, ambience, V2A foley), mixed under the speech with its stem_{n}_* widgets: resampled to the master rate, cut at the mix's end or ended in silence, gained, faded, ducked under the speech."
SPEECH_TOOLTIP = "The speech: from Speech Router, ZONOS3-Mini Speech Edit, RVC Convert or Seed-VC Convert; a plain recording goes through Speech Segments first. Its timing and its level are never changed on their own: resampled to the master rate, into the mix as it is, then the one gain of the whole mix."


def _stem_prefix(index):
    return f"stem_{index}_"


class BCVAudioMix:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines import mix

        stems = {f"{_stem_prefix(index)}{name}": spec for index in range(1, mix.STEMS + 1)
                 for name, spec in config_inputs(mix.StemConfig).items()}
        return {"required": {"speech": (SPEECH_TYPE, {"tooltip": SPEECH_TOOLTIP}),
                             **config_inputs(mix.MixConfig), **stems},
                "optional": {f"stem_{index}": ("AUDIO", {"tooltip": STEM_TOOLTIP.format(n=index)})
                             for index in range(1, mix.STEMS + 1)}}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "mix"
    CATEGORY = AUDIO
    DESCRIPTION = "Mixes the speech with up to four other stems (music, ambience, V2A foley) into one AUDIO at the master rate: per stem gain, fades and sidechain ducking under the speech; then one gain for the whole mix, to the loudness target (ITU-R BS.1770, optional) and under the peak ceiling. The speech is never retimed, cut or levelled on its own: wherever no other stem sounds, the mix is the speech times that one gain. Not core's Audio Merge, which peak-normalises and cuts."

    def mix(self, speech, **inputs):
        from ..pipelines import mix

        stems = []
        for index in range(1, mix.STEMS + 1):
            prefix = _stem_prefix(index)
            widgets = {name[len(prefix):]: value for name, value in inputs.items() if name.startswith(prefix)}
            stems.append((inputs.get(f"stem_{index}"), _config(mix.StemConfig, widgets)))
        return (mix.mix(speech["audio"], stems, _config(mix.MixConfig, inputs))[0],)


class BCVSpeechSegments:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines import speech_qa

        return {"required": {"audio": ("AUDIO", {"tooltip": "A speech recording, one clip."}),
                             **config_inputs(speech_qa.SegmentsConfig)}}

    RETURN_TYPES = (SPEECH_TYPE,)
    RETURN_NAMES = ("speech",)
    FUNCTION = "segments"
    CATEGORY = AUDIO
    DESCRIPTION = "Finds the speech and the pauses of a recording with Silero VAD (pip install --no-deps silero-vad==6.2.3; it runs on the CPU) and outputs it as a BCV_SPEECH: the audio itself, one line per speech segment with its times, sample-exact at the audio's rate, and no text. The segment planner, Audio Mix, RVC Convert and Speech QA then take a real recording as they take generated speech."

    def segments(self, audio, **widgets):
        from ..pipelines import speech_qa

        return (speech_qa.speech_segments(audio, _config(speech_qa.SegmentsConfig, widgets)),)


class BCVSpeechQA:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines import speech_qa

        return {"required": {
                    "speech": (SPEECH_TYPE, {"tooltip": "The speech to check: its audio and its lines' times (Speech Router, Speech Segments)."}),
                    "engine": (list(speech_qa.ENGINE_CHOICES), {"default": speech_qa.AUTO, "tooltip": "The ASR engine. auto: by each line's language: zh-TW breeze-asr-25 (Taiwanese Mandarin, Traditional characters), Turkish whisper-large-v3 (OpenAI Whisper large-v3), every other qwen3-asr (Qwen3-ASR-1.7B, 30 languages, the language detected when the line has none). Or one engine for every line. Weights are downloaded into models/asr on first use."}),
                    "word_timestamps": ("BOOLEAN", {"default": False, "tooltip": "Also time each word in the speech (in the report and in metrics' word_times): qwen3-asr with Qwen3-ForcedAligner-0.6B (11 languages: zh, en, pt, ...; not Turkish), whisper-large-v3 and breeze-asr-25 with Whisper's own alignment."}),
                    "precision": (list(speech_qa.PRECISIONS), {"default": speech_qa.INT8, "tooltip": "The engines' weights. INT8 ConvRot (the default): their transformer blocks' Linears in int8 ConvRot on ComfyUI core's int8 kernels. BF16: the release's own file (bf16; whisper-large-v3's fp16)."}),
                },
                "optional": {
                    "script": (SCRIPT_TYPE, {"tooltip": "The script the speech was made from: each speech line is compared with the script line of the same line_id. Not connected: with the speech line's own text. A line without text is transcribed but not scored."}),
                }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report", "metrics")
    FUNCTION = "check"
    CATEGORY = AUDIO
    DESCRIPTION = "Hears each line of the speech back with an ASR engine and compares it with its text: the character error rate (CER) and the word error rate (WER, not for languages written without spaces) per line and over the whole speech, after normalising both texts (case, punctuation, width). 'report' is readable, 'metrics' the JSON record (per line: texts, counts, rates, optional word times in the speech). Every engine runs on the pack's own code, under ComfyUI's model management: nothing to install (but nagisa for Japanese and soynlp for Korean word times with qwen3-asr); the weights are downloaded into models/asr on first use."

    def check(self, speech, engine, word_timestamps, precision, script=None):
        from ..pipelines import speech_qa

        return speech_qa.speech_qa(speech, script, engine, word_timestamps, precision)
