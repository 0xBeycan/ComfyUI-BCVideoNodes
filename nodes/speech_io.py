"""Speech Preview, Save Speech and Load Speech: a BCV_SPEECH heard and seen in the node (the speech view,
web/js/speech_io.js: the waveform and the lines), saved as one FLAC file with its lines in
output/speech/, and loaded back from it (pipelines/speech_io.py)."""

from ..libs.av_types import SPEECH_TYPE
from .common import AUDIO, _chosen_file, _file_changed, _input_files, _missing_file, _workflow_metadata

UI_KEY = "bcv_speech"  # the ui payload the speech view reads (pipelines/speech_io.view_payload)
PREVIEW_PREFIX = "bcv.speech"  # Speech Preview's files in the temp folder
FOLDER_TYPES = ("input", "output", "temp")  # the folders an annotated file name names; none: the input folder
SPEECH_TOOLTIP = "The speech: its audio and its lines' times (Speech Router, Speech Segments, ZONOS3-Mini Speech Edit, RVC Convert, Seed-VC Convert, Load Speech)."


def _speech_files():
    """Load Speech's choices: the audio files of ComfyUI's input folder, then the files Save Speech
    wrote (output/speech/, its subfolders too), annotated "speech/<file> [output]"; each sorted."""
    import os

    import folder_paths

    from ..pipelines.speech_io import SPEECH_FOLDER

    output = folder_paths.get_output_directory()
    saved = [os.path.relpath(os.path.join(folder, name), output).replace(os.sep, "/")
             for folder, _, files in os.walk(os.path.join(output, SPEECH_FOLDER))
             for name in folder_paths.filter_files_content_types(files, ["audio"])]
    return _input_files("audio") + [f"{name} [output]" for name in sorted(saved)]


def _file_reference(name):
    """(file name, subfolder, folder type) of the annotated file `name`, as ComfyUI's /view takes them."""
    folder_type = next((kind for kind in FOLDER_TYPES if name.endswith(f" [{kind}]")), None)
    path = name[:-len(f" [{folder_type}]")] if folder_type else name
    subfolder, _, filename = path.replace("\\", "/").rpartition("/")
    return filename, subfolder, folder_type or "input"


class BCVSpeechPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"speech": (SPEECH_TYPE, {"tooltip": SPEECH_TOOLTIP})}}

    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = AUDIO
    DESCRIPTION = "Shows the speech in the node: its waveform with each line's box (speaker, language, text) on the timeline; plays the whole speech or a clicked line. The audio is written into ComfyUI's temp folder, as a speech file (FLAC, its lines in the file)."

    def preview(self, speech):
        from ..pipelines import speech_io

        return {"ui": {UI_KEY: [speech_io.speech_view_payload(speech, PREVIEW_PREFIX)]}}


class BCVSaveSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "speech": (SPEECH_TYPE, {"tooltip": SPEECH_TOOLTIP}),
                    "filename_prefix": ("STRING", {"default": "ComfyUI", "tooltip": "The file name in output/speech/, with subfolders if it has them (take -> output/speech/take_00001.flac). A counter is appended. %year%, %month%, %day%, %hour%, %minute% and %second% are filled in; %date:...% and %Node.widget% are not (ComfyUI's frontend fills those for its own save nodes only)."}),
                },
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = AUDIO
    DESCRIPTION = "Saves the speech as one lossless FLAC file in output/speech/: the audio at 24 bits, its sample count and rate kept, and its lines (speaker, language, text, start and end) in the file's bcv_speech tag, so Load Speech gives the same speech back, every line on the same samples. The workflow is written into the file too. Shows the speech in the node."

    def save(self, speech, filename_prefix, prompt=None, extra_pnginfo=None):
        from ..pipelines import speech_io

        payload = speech_io.save_speech(speech, filename_prefix, _workflow_metadata(prompt, extra_pnginfo))
        return {"ui": {UI_KEY: [payload]}}


class BCVLoadSpeech:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"speech_file": (_speech_files(), {"audio_upload": True, "tooltip": "A speech file Save Speech wrote: from ComfyUI's input folder (upload one there), or from output/speech/ ([output]). A plain recording has no lines: load it with Load Audio and run Speech Segments."})}}

    RETURN_TYPES = (SPEECH_TYPE, "AUDIO")
    RETURN_NAMES = ("speech", "audio")
    FUNCTION = "load"
    CATEGORY = AUDIO
    DESCRIPTION = "Loads a speech file Save Speech wrote back into a BCV_SPEECH: its audio, sample for sample as saved, and its lines from the file's bcv_speech tag, on the same samples. speech carries both, audio is its AUDIO. Shows the speech in the node."

    def load(self, speech_file):
        from ..pipelines import speech_io

        speech = speech_io.read_speech(_chosen_file(speech_file, "speech", "speech_file"))
        payload = speech_io.view_payload(speech, *_file_reference(speech_file))
        return {"ui": {UI_KEY: [payload]}, "result": (speech, speech["audio"])}

    @classmethod
    def IS_CHANGED(cls, speech_file, **kwargs):
        return _file_changed(speech_file)

    @classmethod
    def VALIDATE_INPUTS(cls, speech_file=None):
        if speech_file is not None and (missing := _missing_file(speech_file, "speech", "speech_file")):
            return missing
        return True
