"""Save Video, Video Comparer and Preview Video: IMAGE frames written as a video file one frame at a time
(libs/video_encode.py), shown in the node by the pack's player (web/js). Save Video gives the settings
it writes with (save_config: codec, crf, preset, pix_fmt); the Video Comparer writes its two clips side
by side into one temporary file (libs/video_compare.py) with those settings, so the comparison looks as
the saved file does, and with Save Video's defaults when save_config is not linked. The comparer adds
a keyframe every second, for its seek bar. Preview Video writes one clip into a temporary file with
fixed, fast settings (PREVIEW_CONFIG), for looking at an intermediate layer."""

from typing import TypedDict

from ..libs.video_encode import CODECS, union, widget_values
from .common import VIDEO, _workflow_metadata, performance_metadata

UI_KEY = "bcv_video"  # the ui payload the web player reads
FIRST_CODEC = next(iter(CODECS))
FPS = ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01,
                 "tooltip": "Frames per second of the video. Wire Get Video Info's loaded_fps to keep the source's timing."})
SAVE_CONFIG = "BCV_SAVE_CONFIG"  # Save Video's settings, for the Video Comparer


class SaveConfig(TypedDict):  # what save_config holds
    codec: str
    crf: int
    preset: str
    pix_fmt: str


DEFAULT_CONFIG: SaveConfig = {"codec": FIRST_CODEC, "crf": CODECS[FIRST_CODEC]["crf"]["default"],  # Save Video's defaults
                              "preset": CODECS[FIRST_CODEC]["preset"]["default"],
                              "pix_fmt": CODECS[FIRST_CODEC]["pix_fmt"]["default"]}
# Preview Video's settings: the fastest h264 encode, in 8 bits; quality is not its job, and the size is kept
PREVIEW_CONFIG: SaveConfig = {"codec": "h264-mp4", "crf": 28, "preset": "ultrafast", "pix_fmt": "yuv420p"}


def _preview(file, subfolder, folder_type, fps, frames, audio, **extra):
    """One entry of the ui payload the player reads."""
    return {"filename": file, "subfolder": subfolder, "type": folder_type, "fps": float(fps), "frames": frames,
            "audio": audio, **extra}


def _counted(images):
    """The frames of `images`, advancing ComfyUI's progress bar as each one is written."""
    from comfy.utils import ProgressBar

    bar = ProgressBar(images.shape[0])
    for frame in images:
        yield frame
        bar.update(1)


class BCVSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        crf = [CODECS[name]["crf"] for name in CODECS]
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The frames, written one at a time."}),
                "fps": FPS,
                "filename_prefix": ("STRING", {"default": "video/ComfyUI", "tooltip": "The file name, with subfolders if it has them (video/ComfyUI -> video/ComfyUI_00001_.mp4). A counter is appended; %date:...% and the other ComfyUI name tokens work."}),
                "codec": (list(CODECS), {"default": FIRST_CODEC, "bcv_codecs": {name: widget_values(name) for name in CODECS},
                                         "tooltip": "The video codec and container. h264-mp4 plays everywhere; h265-mp4 is smaller at the same quality; av1-webm smaller still, slower to encode; vp9-webm plays in every browser. Changing it resets crf, preset and pix_fmt to the codec's defaults. The audio track is AAC in mp4, Opus in webm."}),
                "crf": ("INT", {"default": CODECS[FIRST_CODEC]["crf"]["default"], "min": min(c["min"] for c in crf),
                                "max": max(c["max"] for c in crf), "step": 1,
                                "tooltip": "Constant quality: lower is better quality and a larger file. Range and default follow the codec (h264/h265 0-51, av1 1-63, vp9 0-63)."}),
                "preset": (union("preset"), {"default": CODECS[FIRST_CODEC]["preset"]["default"],
                                             "tooltip": "Encode speed against file size at the same crf: slower presets give a smaller file. h264/h265: ultrafast ... placebo; av1: 0 (slowest) ... 13; vp9: cpu-used 0 (slowest) ... 5."}),
                "pix_fmt": (union("pix_fmt"), {"default": CODECS[FIRST_CODEC]["pix_fmt"]["default"],
                                               "tooltip": "yuv420p plays everywhere. yuv420p10le: 10 bits, less banding, not every player. yuv444p (h264): no chroma subsampling, for editing; browsers do not play it."}),
                "save_output": ("BOOLEAN", {"default": True, "tooltip": "On: into the output folder. Off: into the temp folder, which ComfyUI empties when it starts."}),
                "save_metadata": ("BOOLEAN", {"default": True, "tooltip": "Writes the workflow and the prompt into the file, so dropping the file on ComfyUI loads the workflow, and, with ComfyUI-BCNodes' Process Monitor, the run's performance so far with its node times (bc_performance), also written beside the file as <file>.performance.json. ComfyUI's --disable-metadata turns it off for every saver."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Muxed in and cut to the video's length. Take it from Get Video Info's audio output, not Load Video's: a link to Load Video keeps its whole decoded clip in memory until this node has run, at the end of the run."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = (SAVE_CONFIG,)
    RETURN_NAMES = ("save_config",)
    OUTPUT_TOOLTIPS = ("The codec, crf, preset and pix_fmt this node writes with. Link it to the Video Comparer: it then writes its clips with the same settings, so the comparison looks as this file does.",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = VIDEO
    DESCRIPTION = "Saves the frames as a video file, encoded one frame at a time: BT.709 colour in tv range with its tags, the audio cut to the video's length, the workflow in the file. Plays in the node. save_config gives its settings to the Video Comparer."

    def save(self, images, fps, filename_prefix, codec, crf, preset, pix_fmt, save_output, save_metadata, audio=None,
             prompt=None, extra_pnginfo=None):
        import os

        import folder_paths

        from ..libs.video_encode import check_encoders, check_settings, has_audio, write_video

        # before the folders are made: a setting the codec does not take fails with nothing written
        check_settings(codec, crf, preset, pix_fmt)
        check_encoders(codec)
        root = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, root, images.shape[2], images.shape[1])
        file = f"{name}_{counter:05}_.{CODECS[codec]['extension']}"
        path = os.path.join(folder, file)
        sidecar = os.path.join(folder, f"{name}_{counter:05}_.performance.json")  # the performance, beside the video
        # core checked the folder; the files the node opens are checked too, at the write
        # (docs/process/security.md, Untrusted input)
        if not all(folder_paths.is_within_directory(root, p) for p in (path, sidecar)):
            raise ValueError(f"Save Video: {filename_prefix!r} leads out of ComfyUI's "
                             f"{'output' if save_output else 'temp'} folder. Change filename_prefix, or remove the "
                             "link that leads out.")
        metadata = _workflow_metadata(prompt, extra_pnginfo) if save_metadata else None
        # ComfyUI-BCNodes' Process Monitor, when it publishes it: in the file and beside it
        performance = None
        if metadata is not None:
            performance = performance_metadata()
            if performance is not None:
                metadata["bc_performance"] = performance
        audio = audio if has_audio(audio) else None
        frames = write_video(path, _counted(images), fps, codec, crf, preset, pix_fmt, audio, metadata)
        if performance is not None:
            with open(sidecar, "w", encoding="utf-8") as f:
                f.write(performance)
        entry = _preview(file, subfolder, "output" if save_output else "temp", fps, frames, audio is not None,
                         format=f"video/{CODECS[codec]['extension']}")
        config: SaveConfig = {"codec": codec, "crf": crf, "preset": preset, "pix_fmt": pix_fmt}
        return {"ui": {UI_KEY: [entry]}, "result": (config,)}


class BCVPreviewVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The frames, written one at a time at their own size."}),
                "fps": FPS,
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Muxed in and cut to the video's length. Take it from Get Video Info's audio output, not Load Video's: a link to Load Video keeps its whole decoded clip in memory until this node has run, at the end of the run."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = VIDEO
    DESCRIPTION = "Plays the frames in the node, for looking at an intermediate layer (a mask, a pose video): written as fast as it can be into a temporary file, h264-mp4 at crf 28, preset ultrafast, yuv420p, at the frames' own size, with no metadata. Look at the final video with Save Video or the Video Comparer."

    def preview(self, images, fps, audio=None):
        import os
        import uuid

        import folder_paths

        from ..libs.video_encode import has_audio, write_video

        temp = folder_paths.get_temp_directory()
        os.makedirs(temp, exist_ok=True)
        config = PREVIEW_CONFIG
        codec, crf, preset, pix_fmt = config["codec"], config["crf"], config["preset"], config["pix_fmt"]
        file = f"bcv.preview.{uuid.uuid4().hex[:8]}.{CODECS[codec]['extension']}"
        audio = audio if has_audio(audio) else None
        keyframes = max(1, round(fps))  # a keyframe every second keeps the seek bar responsive
        frames = write_video(os.path.join(temp, file), _counted(images), fps, codec, crf, preset, pix_fmt, audio,
                             keyframe_interval=keyframes)
        entry = _preview(file, "", "temp", fps, frames, audio is not None, format=f"video/{CODECS[codec]['extension']}")
        return {"ui": {UI_KEY: [entry]}}


class BCVVideoComparer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fps": FPS,
            },
            "optional": {
                # The first input is shown as B, the second as A. The keys keep their old names
                # (video_a first) so saved workflows keep their links; only the labels follow the sides.
                "video_a": ("IMAGE", {"display_name": "video_b", "tooltip": "Fills the node."}),
                "video_b": ("IMAGE", {"display_name": "video_a", "tooltip": "Drawn over B from the left edge up to the pointer."}),
                "audio": ("AUDIO", {"tooltip": "Played with the clips, cut to their length. Take it from Get Video Info's audio output, not Load Video's: a link to Load Video keeps its whole decoded clip in memory until this node has run, at the end of the run."}),
                "save_config": (SAVE_CONFIG, {"tooltip": "From Save Video: the clips are written with its codec, crf, preset and pix_fmt, so they look as its file does (a codec the browser cannot play does not play here either). Not linked: Save Video's defaults, h264-mp4 at crf 19, preset slow, yuv420p."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "compare"
    OUTPUT_NODE = True
    CATEGORY = VIDEO
    DESCRIPTION = "Compares two videos in the node: B (the first input) fills the node; while the pointer is over the picture, A (the second input) is drawn from the left edge up to a divider at the pointer. Both are written side by side into one temporary file, so they play in step, with Save Video's settings (save_config), so they look as its file does. An odd width or height is cut to even (the last column or row is dropped). Clips of different length are cut to the shorter, a smaller frame is letterboxed into the larger. With one input connected, that clip plays alone."

    def compare(self, fps, video_a=None, video_b=None, audio=None, save_config=None):
        from ..libs.server import temp_file
        from ..libs.video_compare import side_by_side_frames, side_by_side_geometry
        from ..libs.video_encode import has_audio, write_video

        sides = [(tag, images) for tag, images in (("A", video_b), ("B", video_a)) if images is not None and images.shape[0] > 0]
        if not sides:
            return {"ui": {UI_KEY: []}}
        frames, h, w = side_by_side_geometry(sides)
        config: SaveConfig = save_config or DEFAULT_CONFIG
        codec, crf, preset, pix_fmt = config["codec"], config["crf"], config["preset"], config["pix_fmt"]
        path, file = temp_file("bcv.compare", CODECS[codec]["extension"])
        pictures = side_by_side_frames(sides, frames, h, w)
        audio = audio if has_audio(audio) else None
        keyframes = max(1, round(fps))  # a keyframe every second keeps the seek bar responsive
        write_video(path, pictures, fps, codec, crf, preset, pix_fmt, audio, keyframe_interval=keyframes)
        entry = _preview(file, "", "temp", fps, {tag: int(images.shape[0]) for tag, images in sides}, audio is not None,
                         sides=[tag for tag, _ in sides])
        return {"ui": {UI_KEY: [entry]}}
