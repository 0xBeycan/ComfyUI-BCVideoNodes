"""Save Video and Video Comparer: IMAGE frames written as a video file one frame at a time
(libs/video_encode.py), shown in the node by the pack's player (web/js). The Video Comparer writes
its two clips side by side into one temporary file (libs/video_compare.py) through the same encoder
path: by its quality widget, lossless (VP9 lossless in RGB, write_lossless: the frames' 8-bit pixels
exactly) or fast (Save Video's h264-mp4 at crf 18, its colour conversion and tags)."""

from ..libs.video_encode import CODECS, LOSSLESS, union, widget_values
from .common import VIDEO

UI_KEY = "bcv_video"  # the ui payload the web player reads
FIRST_CODEC = next(iter(CODECS))
FPS = ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01,
                 "tooltip": "Frames per second of the video. Wire Get Video Info's loaded_fps to keep the source's timing."})
COMPARER_CODEC = "h264-mp4"  # the Video Comparer's fast quality
COMPARER_CRF = 18
QUALITY = ("lossless", "fast")  # the Video Comparer's quality widget, the default first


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
                "save_metadata": ("BOOLEAN", {"default": True, "tooltip": "Writes the workflow and the prompt into the file, so dropping the file on ComfyUI loads the workflow. ComfyUI's --disable-metadata turns it off for every saver."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Muxed in and cut to the video's length. Take it from Get Video Info's audio output, not Load Video's: a link to Load Video keeps its whole decoded clip in memory until this node has run, at the end of the run."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = VIDEO
    DESCRIPTION = "Saves the frames as a video file, encoded one frame at a time: BT.709 colour in tv range with its tags, the audio cut to the video's length, the workflow in the file. Plays in the node."

    def save(self, images, fps, filename_prefix, codec, crf, preset, pix_fmt, save_output, save_metadata, audio=None,
             prompt=None, extra_pnginfo=None):
        import os

        import folder_paths
        from comfy.cli_args import args

        from ..libs.video_encode import check_encoders, check_settings, has_audio, write_video

        # before the folders are made: a setting the codec does not take fails with nothing written
        check_settings(codec, crf, preset, pix_fmt)
        check_encoders(codec)
        root = folder_paths.get_output_directory() if save_output else folder_paths.get_temp_directory()
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, root, images.shape[2], images.shape[1])
        file = f"{name}_{counter:05}_.{CODECS[codec]['extension']}"
        path = os.path.join(folder, file)
        # core checked the folder; the file the node opens is checked too, at the write
        # (docs/process/security.md, Untrusted input)
        if not folder_paths.is_within_directory(root, path):
            raise ValueError(f"Save Video: {filename_prefix!r} leads out of ComfyUI's "
                             f"{'output' if save_output else 'temp'} folder. Change filename_prefix, or remove the "
                             "link that leads out.")
        metadata = None
        if save_metadata and not args.disable_metadata:
            metadata = {**(extra_pnginfo or {}), **({"prompt": prompt} if prompt is not None else {})}
        audio = audio if has_audio(audio) else None
        frames = write_video(path, _counted(images), fps, codec, crf, preset, pix_fmt, audio, metadata)
        entry = _preview(file, subfolder, "output" if save_output else "temp", fps, frames, audio is not None,
                         format=f"video/{CODECS[codec]['extension']}")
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
                # Last: a saved workflow's widgets_values ([fps]) still fill fps and leave quality at
                # its default; a prompt without it gets compare()'s default, the same.
                "quality": (list(QUALITY), {"default": QUALITY[0], "tooltip": "lossless: every pixel exactly as the frames hold it, rounded to 8 bits (VP9 lossless in RGB, webm), so fine colour detail, grain and texture show as they are. It plays in Chromium browsers (Chrome, Edge, the ComfyUI desktop app); elsewhere use fast. It costs a larger file (at 2 x 1080p about 0.5 MB a frame, up to 5 MB with film grain, against 0.1 MB for fast) and a slower encode (about 1.5-2x fast's); playing a large grainy clip, the browser can skip frames. fast: H.264 at crf 18 in yuv420p, as Save Video writes it: a small file, but colour at half resolution and the compression soften fine colour detail, grain and texture. Both cut an odd width or height to even: the last column or row is dropped."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "compare"
    OUTPUT_NODE = True
    CATEGORY = VIDEO
    DESCRIPTION = "Compares two videos in the node: B (the first input) fills the node; while the pointer is over the picture, A (the second input) is drawn from the left edge up to a divider at the pointer. Both are written side by side into one temporary file, so they play in step: with quality lossless (the default) every pixel exactly as the frames hold it (VP9 lossless in RGB, a large file; it plays in Chromium browsers: Chrome, Edge, the ComfyUI desktop app, elsewhere use fast), with fast a small H.264 file whose colour is subsampled. Both cut an odd width or height to even (the last column or row is dropped). Clips of different length are cut to the shorter, a smaller frame is letterboxed into the larger. With one input connected, that clip plays alone."

    def compare(self, fps, video_a=None, video_b=None, audio=None, quality=QUALITY[0]):
        import os
        import uuid

        import folder_paths

        from ..libs.video_compare import side_by_side_frames, side_by_side_geometry
        from ..libs.video_encode import has_audio, write_lossless, write_video

        sides = [(tag, images) for tag, images in (("A", video_b), ("B", video_a)) if images is not None and images.shape[0] > 0]
        if not sides:
            return {"ui": {UI_KEY: []}}
        frames, h, w = side_by_side_geometry(sides)
        temp = folder_paths.get_temp_directory()
        os.makedirs(temp, exist_ok=True)
        lossless = quality == "lossless"
        file = f"bcv.compare.{uuid.uuid4().hex[:8]}.{CODECS[LOSSLESS['codec'] if lossless else COMPARER_CODEC]['extension']}"
        path, pictures = os.path.join(temp, file), side_by_side_frames(sides, frames, h, w)
        audio = audio if has_audio(audio) else None
        keyframes = max(1, round(fps))  # a keyframe every second keeps the seek bar responsive
        if lossless:
            write_lossless(path, pictures, fps, audio, keyframe_interval=keyframes)
        else:
            write_video(path, pictures, fps, COMPARER_CODEC, COMPARER_CRF, CODECS[COMPARER_CODEC]["preset"]["default"],
                        CODECS[COMPARER_CODEC]["pix_fmt"]["default"], audio, keyframe_interval=keyframes)
        entry = _preview(file, "", "temp", fps, {tag: int(images.shape[0]) for tag, images in sides}, audio is not None,
                         sides=[tag for tag, _ in sides])
        return {"ui": {UI_KEY: [entry]}}
