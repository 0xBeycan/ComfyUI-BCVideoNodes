"""The Save Video and Video Comparer nodes: their inputs, the file names (prefix, subfolder,
counter), output vs temp, the workflow in the file, the ui payload the player reads; the
comparer's clip, A | B in one file cut to the shorter clip, the smaller side letterboxed, the audio
cut to the clip, written with Save Video's settings (its save_config output; its defaults without
one). ComfyUI's folders are a test's tmp dir (comfy_folders)."""
import inspect
import json

import comfy.cli_args as cli_args
import folder_paths
import pytest
import torch

from names import spec
from video_output_fakes import clip, decode, keyframes, tone, video

REQUIRED = ["images", "fps", "filename_prefix", "codec", "crf", "preset", "pix_fmt", "save_output", "save_metadata"]


@pytest.fixture
def folders(comfy_folders, monkeypatch):
    """ComfyUI's output and temp folders, the workflow written into a file unless a test turns it off."""
    monkeypatch.setattr(cli_args.args, "disable_metadata", False)
    return comfy_folders / "output", comfy_folders / "temp"


def save(**values):
    defaults = {name: options[1]["default"] for name, options in spec("BCVSaveVideo")["required"].items() if name != "images"}
    return video.BCVSaveVideo().save(**{"images": clip(), **defaults, **values})


def test_save_video_inputs():
    types = spec("BCVSaveVideo")
    assert list(types["required"]) == REQUIRED
    assert list(types["optional"]) == ["audio"] and types["optional"]["audio"][0] == "AUDIO"
    assert types["hidden"] == {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}
    codec, options = types["required"]["codec"]
    assert codec == list(video.CODECS) and options["default"] == "h264-mp4"
    assert options["bcv_codecs"] == {name: video.widget_values(name) for name in video.CODECS}
    crf = types["required"]["crf"][1]
    assert (crf["default"], crf["min"], crf["max"]) == (19, 0, 63)
    assert types["required"]["preset"][0] == video.union("preset") and types["required"]["preset"][1]["default"] == "slow"
    assert types["required"]["pix_fmt"][0] == video.union("pix_fmt") and types["required"]["pix_fmt"][1]["default"] == "yuv420p"
    cls = video.BCVSaveVideo
    assert cls.RETURN_TYPES == (video.SAVE_CONFIG,) and cls.RETURN_NAMES == ("save_config",) and cls.OUTPUT_TOOLTIPS[0]
    assert cls.OUTPUT_NODE and cls.CATEGORY == video.VIDEO == "BCVideoNodes/Video"


def test_save_gives_its_settings(folders):
    """save_config: the codec, crf, preset and pix_fmt the file was written with; Save Video's
    defaults are the comparer's when nothing is linked."""
    result = save(filename_prefix="c", codec="vp9-webm", crf=30, preset="2", pix_fmt="yuv420p")["result"]
    assert result == ({"codec": "vp9-webm", "crf": 30, "preset": "2", "pix_fmt": "yuv420p"},)
    defaults = {name: options[1]["default"] for name, options in spec("BCVSaveVideo")["required"].items()
                if name in ("codec", "crf", "preset", "pix_fmt")}
    assert video.DEFAULT_CONFIG == defaults == {"codec": "h264-mp4", "crf": 19, "preset": "slow", "pix_fmt": "yuv420p"}


def test_names_counter_and_folders(folders):
    output, temp = folders
    first = save(filename_prefix="clips/run")["ui"][video.UI_KEY][0]
    second = save(filename_prefix="clips/run")["ui"][video.UI_KEY][0]
    assert (first["filename"], first["subfolder"], first["type"]) == ("run_00001_.mp4", "clips", "output")
    assert second["filename"] == "run_00002_.mp4"
    assert (output / "clips" / "run_00001_.mp4").is_file() and (output / "clips" / "run_00002_.mp4").is_file()
    assert first["frames"] == 9 and first["fps"] == 24.0 and first["audio"] is False and first["format"] == "video/mp4"

    entry = save(filename_prefix="run", save_output=False, codec="vp9-webm", crf=20, preset="1")["ui"][video.UI_KEY][0]
    assert (entry["filename"], entry["type"]) == ("run_00001_.webm", "temp")
    assert (temp / "run_00001_.webm").is_file()


def test_audio_is_muxed_and_none_is_accepted(folders):
    output, _ = folders
    entry = save(filename_prefix="a", fps=30.0, audio=tone(3.0))["ui"][video.UI_KEY][0]
    got = decode(str(output / entry["filename"]))
    assert entry["audio"] is True and got["audio_codec"] == "aac"
    assert got["audio_samples"] <= video.audio_samples(9, 30.0, 44100) + 1024
    for audio in (None, {"waveform": torch.zeros(1, 2, 0), "sample_rate": 44100}):
        entry = save(filename_prefix="b", audio=audio)["ui"][video.UI_KEY][0]
        assert entry["audio"] is False and "audio_codec" not in decode(str(output / entry["filename"]))


def test_the_workflow_in_the_file(folders, monkeypatch):
    output, _ = folders
    workflow = {"nodes": [{"id": 7, "type": "BCVSaveVideo"}]}
    prompt = {"7": {"class_type": "BCVSaveVideo", "inputs": {}}}

    def tags(**values):
        entry = save(filename_prefix="m", prompt=prompt, extra_pnginfo={"workflow": workflow}, **values)["ui"][video.UI_KEY][0]
        return {k.lower(): v for k, v in decode(str(output / entry["filename"]))["metadata"].items()}

    written = tags()
    assert json.loads(written["workflow"]) == workflow and json.loads(written["prompt"]) == prompt
    assert not {"workflow", "prompt"} & set(tags(save_metadata=False))
    monkeypatch.setattr(cli_args.args, "disable_metadata", True)
    assert not {"workflow", "prompt"} & set(tags())


PERFORMANCE = {"elapsed_s": 12.5, "ram_peak_bytes": 3 << 30, "ram_limit_bytes": None, "vram_device_peak_bytes": 5 << 30,
               "vram_allocated_peak_bytes": None, "source": "BCNodes Process Monitor",
               "nodes": [{"id": "3", "node": "3", "class_type": "KSampler", "title": "KSampler", "state": "executed",
                          "seconds": 4.2}]}


@pytest.fixture
def performance(folders, comfy_runtime, monkeypatch):
    """tags(provider, **save values): the metadata tags of a file saved with `provider` (a stand-in for
    ComfyUI-BCNodes' Process Monitor) as PromptServer.instance's bc_performance_metadata; no attribute for
    the provider None. The failure log is fresh for each test."""
    from bcvideonodes.nodes import common

    output, _ = folders
    monkeypatch.setattr(common, "_performance_failed", [])

    def tags(provider, **values):
        monkeypatch.delattr(comfy_runtime.server, common.PERFORMANCE_METADATA, raising=False)
        if provider is not None:
            monkeypatch.setattr(comfy_runtime.server, common.PERFORMANCE_METADATA, provider, raising=False)
        entry = save(filename_prefix="p", prompt={"1": {}}, **values)["ui"][video.UI_KEY][0]
        return {k.lower(): v for k, v in decode(str(output / entry["filename"]))["metadata"].items()}

    return tags


def test_the_process_monitor_s_performance_in_the_file(performance, folders, monkeypatch):
    """In the file's tags and beside it as <file>.performance.json; neither with save_metadata or metadata off."""
    output, _ = folders
    written = performance(lambda: PERFORMANCE)
    assert json.loads(written["bc_performance"]) == PERFORMANCE and json.loads(written["prompt"]) == {"1": {}}
    assert json.loads((output / "p_00001_.performance.json").read_text()) == PERFORMANCE
    assert "bc_performance" not in performance(lambda: PERFORMANCE, save_metadata=False)
    monkeypatch.setattr(cli_args.args, "disable_metadata", True)
    assert "bc_performance" not in performance(lambda: PERFORMANCE)
    assert [f.name for f in output.glob("*.json")] == ["p_00001_.performance.json"]


@pytest.mark.parametrize("provider", [None, lambda: None], ids=["no attribute (BCNodes missing or older)", "None"])
def test_no_performance_writes_nothing_more(performance, provider):
    written = performance(provider)
    assert "bc_performance" not in written and "prompt" in written


def test_a_failing_process_monitor_never_fails_the_save_and_is_logged_once(performance, caplog):
    def fails():
        raise RuntimeError("monitor stopped")

    caplog.set_level("WARNING")
    for provider in (fails, fails, lambda: ["not", "a", "dict"], lambda: {"elapsed_s": object()}):
        written = performance(provider)
        assert "bc_performance" not in written and "prompt" in written
    lines = [r.getMessage() for r in caplog.records if "bc_performance_metadata" in r.getMessage()]
    assert len(lines) == 1 and "monitor stopped" in lines[0]


def test_a_file_outside_the_folder_is_never_written(folders, tmp_path, monkeypatch):
    # core's get_save_image_path refuses a prefix whose folder resolves outside (a "..", a link that leads out); the
    # node checks the file it opens again, at the write (docs/process/security.md, Untrusted input)
    output, _ = folders
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (output / "out").symlink_to(outside)
    for prefix in ("../run", "out/run"):
        with pytest.raises(Exception, match="outside the output folder"):
            save(filename_prefix=prefix)
    monkeypatch.setattr(folder_paths, "get_save_image_path",
                        lambda prefix, root, width, height: (str(outside), "run", 1, "", prefix))
    with pytest.raises(ValueError, match="'run' leads out of ComfyUI's output folder"):
        save(filename_prefix="run")
    assert not any(outside.iterdir())


def test_a_value_the_codec_does_not_take(folders):
    output, _ = folders
    with pytest.raises(ValueError, match="preset 'medium' is not one of av1-webm's"):
        save(codec="av1-webm", crf=23, preset="medium")
    assert not any(output.iterdir())


# ---- Video Comparer ----------------------------------------------------------------------------

def compare(**inputs):
    return video.BCVVideoComparer().compare(**{"fps": 12.0, **inputs})["ui"][video.UI_KEY]


def test_comparer_inputs():
    types = spec("BCVVideoComparer")
    assert list(types["required"]) == ["fps"]
    fps = types["required"]["fps"]
    assert fps[0] == "FLOAT" and {k: fps[1][k] for k in ("default", "min", "max", "step")} == {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01}
    assert {name: t[0] for name, t in types["optional"].items()} == {"video_a": "IMAGE", "video_b": "IMAGE", "audio": "AUDIO",
                                                                      "save_config": video.SAVE_CONFIG}
    assert types["optional"]["save_config"][1]["tooltip"]
    # fps is the only widget: a workflow saved with the old quality widget's value ([fps, quality])
    # fills fps and the frontend drops the value left over
    widgets = [name for section in ("required", "optional") for name, t in types[section].items()
               if t[0] not in ("IMAGE", "AUDIO", video.SAVE_CONFIG)]
    assert widgets == ["fps"]
    cls = video.BCVVideoComparer
    assert inspect.signature(cls.compare).parameters["save_config"].default is None
    assert cls.RETURN_TYPES == () and cls.OUTPUT_NODE and cls.CATEGORY == "BCVideoNodes/Video"


def test_comparer_without_save_config_writes_save_videos_defaults(folders):
    # The first input (key video_a) is the B side, the second (video_b) the A side.
    _, temp = folders
    black = torch.zeros(6, 33, 65, 3)  # odd sizes are cut to even
    white = torch.ones(4, 32, 64, 3)
    (info,) = compare(video_a=white, video_b=black)
    assert info["sides"] == ["A", "B"] and info["frames"] == {"A": 6, "B": 4} and info["fps"] == 12.0 and info["audio"] is False
    assert info["type"] == "temp" and info["subfolder"] == "" and info["filename"].endswith(".mp4")
    got = decode(str(temp / info["filename"]))
    assert (got["width"], got["height"]) == (128, 32) and got["frames"].shape[0] == 4 and "audio_codec" not in got
    assert got["codec"] == "h264" and got["pix_fmt"] == "yuv420p"
    assert (got["colorspace"], got["primaries"], got["trc"], got["color_range"]) == (1, 1, 1, 1)  # Save Video's h264
    settings = (temp / info["filename"]).read_bytes()  # x264's settings SEI
    assert b" crf=19.0 " in settings and b" subme=8 " in settings  # crf 19, preset slow
    assert got["frames"][:, :, :60].max() < 0.02 and got["frames"][:, :, 68:].min() > 0.98

    assert compare(video_a=white)[0]["sides"] == ["B"]
    assert compare(video_b=white)[0]["sides"] == ["A"]
    assert compare() == []


def test_comparer_audio_and_letterbox(folders):
    _, temp = folders
    audio = {"waveform": torch.zeros((1, 2, 48000)), "sample_rate": 16000}
    (info,) = compare(video_a=torch.zeros((12, 8, 16, 3)), video_b=torch.ones((12, 16, 32, 3)), audio=audio)
    got = decode(str(temp / info["filename"]))
    assert info["audio"] is True and (got["width"], got["height"]) == (64, 16) and got["frames"].shape[0] == 12
    assert got["audio_codec"] == "aac" and got["audio_rate"] == 16000
    assert abs(got["audio_samples"] / 16000 - 1.0) < 0.15  # 12 frames at 12 fps: cut to 1 s


def test_comparer_writes_with_save_videos_settings(folders):
    """save_config from Save Video: its codec, crf, preset and pix_fmt, its audio codec; Save Video's
    own run of the same settings gives the config the comparer takes."""
    _, temp = folders
    config = save(filename_prefix="s", save_output=False, codec="vp9-webm", crf=30, preset="2", pix_fmt="yuv420p")["result"][0]
    (info,) = compare(video_a=clip(4, 16, 16), video_b=clip(5, 32, 48), audio=tone(1.0), save_config=config)
    assert info["sides"] == ["A", "B"] and info["frames"] == {"A": 5, "B": 4} and info["filename"].endswith(".webm")
    got = decode(str(temp / info["filename"]))
    assert (got["codec"], got["pix_fmt"], got["width"], got["height"]) == ("vp9", "yuv420p", 96, 32)
    assert got["audio_codec"] == "opus" and got["frames"].shape[0] == 4
    with pytest.raises(ValueError, match="preset 'medium' is not one of av1-webm's"):
        compare(video_a=clip(4, 16, 16), save_config={"codec": "av1-webm", "crf": 23, "preset": "medium", "pix_fmt": "yuv420p"})


def test_comparer_keyframe_every_second(folders):
    _, temp = folders
    for config in (None, {"codec": "vp9-webm", "crf": 30, "preset": "2", "pix_fmt": "yuv420p"}):
        (info,) = compare(video_a=clip(30, 32, 48), save_config=config)
        assert keyframes(str(temp / info["filename"])) == [0, 12, 24], config


# ---- Preview Video -----------------------------------------------------------------------------

def preview(**inputs):
    return video.BCVPreviewVideo().preview(**{"images": clip(), "fps": 24.0, **inputs})


def test_preview_inputs():
    types = spec("BCVPreviewVideo")
    assert list(types["required"]) == ["images", "fps"] and types["required"]["images"][0] == "IMAGE"
    assert types["required"]["fps"] == spec("BCVSaveVideo")["required"]["fps"] == video.FPS  # loaded_fps wires into it
    assert list(types["optional"]) == ["audio"] and types["optional"]["audio"][0] == "AUDIO"
    assert "hidden" not in types  # no prompt, no workflow: nothing is written into the file
    cls = video.BCVPreviewVideo
    assert cls.RETURN_TYPES == () and cls.OUTPUT_NODE and cls.CATEGORY == "BCVideoNodes/Video"
    assert video.PREVIEW_CONFIG == {"codec": "h264-mp4", "crf": 28, "preset": "ultrafast", "pix_fmt": "yuv420p"}


def test_preview_writes_a_fast_temp_file_at_full_size(folders):
    output, temp = folders
    frames = torch.zeros(30, 64, 96, 3)
    frames[:, :, 41] = 1.0  # a one-pixel line, as a thin limb in a mask
    result = preview(images=frames, fps=12.0)
    assert "result" not in result
    (entry,) = result["ui"][video.UI_KEY]
    assert entry["type"] == "temp" and entry["subfolder"] == "" and entry["filename"].startswith("bcv.preview.")
    assert (entry["frames"], entry["fps"], entry["audio"], entry["format"]) == (30, 12.0, False, "video/mp4")
    assert not any(output.iterdir())
    path = temp / entry["filename"]
    got = decode(str(path))
    assert (got["codec"], got["pix_fmt"], got["width"], got["height"]) == ("h264", "yuv420p", 96, 64)
    assert got["frames"].shape[0] == 30 and "audio_codec" not in got
    settings = path.read_bytes()  # x264's settings SEI
    assert b" crf=28.0 " in settings and b" subme=0 " in settings  # crf 28, preset ultrafast
    assert not {"workflow", "prompt"} & {k.lower() for k in got["metadata"]}
    line = got["frames"][..., 0]
    assert line[:, :, 41].min() > 0.5 and line[:, :, 38].max() < 0.2  # the line stays visible, and thin
    assert keyframes(str(path)) == [0, 12, 24]  # a keyframe every second, for the seek bar


def test_preview_audio(folders):
    _, temp = folders
    (entry,) = preview(fps=30.0, audio=tone(3.0))["ui"][video.UI_KEY]
    got = decode(str(temp / entry["filename"]))
    assert entry["audio"] is True and got["audio_codec"] == "aac"
    assert got["audio_samples"] <= video.audio_samples(9, 30.0, 44100) + 1024
    (entry,) = preview(audio={"waveform": torch.zeros(1, 2, 0), "sample_rate": 44100})["ui"][video.UI_KEY]
    assert entry["audio"] is False
