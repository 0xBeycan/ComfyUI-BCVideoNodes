"""Load Video's plan route (nodes/video_input.py, PLAN_ROUTE) on the real server, asked over HTTP as
the browser asks it: what the loader will load, from the loader's own checks and frame selection,
without loading a frame.

- the answer on a clip whose audio runs past its video: the loader's own count (the container's
  duration would give more), the frames an empty frame_count stands for, the source; its info is
  the loader's video_info without the audio (no sample goes into the JSON);
- its frame_range (the seconds slider's span): the loaded rate, the model's frame step and the
  count an empty frame_count loads, the loader's own; it comes with frame_count's errors too;
- every error is the loader's message, word for word, and the source and the empty frame_count's
  count still come with an error they do not depend on;
- the route serves only files of ComfyUI's input folder, and of the output or temp folder a
  value's annotation names ("clip.mkv [output]", what a video dragged from the queue gets),
  each inside its folder (400 otherwise).

The clips are written into the server's folders (comfy_server.base). The loader's own results come
from the pack's loader run in this process on the same files (ComfyUI on PYTHONPATH, as for the unit
tests), and Load Video's, node and validation, from the server. The probe cache and the route's
registration are checked in process (tests/unit/nodes/test_video_input_route.py)."""
import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlencode

import av
import pytest

from _prompt import N
from video_input_fakes import PLAN_WIDGETS as WIDGETS
from video_input_fakes import grey_clip, ramp_audio, video


def _written(base):
    """The paths a test writes under the server's base folder: its top level, input, output and temp."""
    return {*base.iterdir(), *(path for folder in ("input", "output", "temp") for path in (base / folder).rglob("*"))}


@pytest.fixture
def folders(comfy_server):
    """The server's base folder (its input, output and temp folders in it); what the test writes there is removed
    after it, so that each test starts from the folders it found, as from a tmp dir."""
    base = comfy_server.base
    before = _written(base)
    yield base
    for path in sorted(_written(base) - before, reverse=True):
        if path.is_dir() and not path.is_symlink():
            path.rmdir()
        else:
            path.unlink()


def plan(server, query):
    """(status, the JSON answer or the text) of GET PLAN_ROUTE on the server with `query`."""
    try:
        response = urllib.request.urlopen(f"{server.url}{video.PLAN_ROUTE}?{urlencode(query)}", timeout=60)
    except urllib.error.HTTPError as refused:  # a 4xx answer, read as the browser reads it
        response = refused
    with response:
        body = response.read()
        if response.headers.get_content_type() == "application/json":
            return response.status, json.loads(body)
        return response.status, body.decode()


@pytest.fixture
def ask(comfy_server):
    """ask(video_name, **widgets) -> plan's answer for `video_name` and the widgets."""
    return lambda video_name, **widgets: plan(comfy_server, {"video": video_name, **WIDGETS, **widgets})


def load_video(name):
    """A prompt of Load Video on `name` with WIDGETS, its video_info shown in the history (node 2)."""
    return {"1": N("BCVLoadVideo", video=name, **WIDGETS), "2": N("BCVTestVideoInfo", video_info=["1", 2])}


def without_audio(info):
    """The loader's video_info without its audio, what the route answers."""
    return {name: value for name, value in info.items() if name != "audio"}


def loader_error(path, **widgets):
    """The message load_video raises for these widgets."""
    values = {**WIDGETS, **widgets}
    with pytest.raises(ValueError) as error:
        video.load_video(str(path), **values)
    return str(error.value)


# --- the answer ------------------------------------------------------------------------------------

def test_audio_longer_than_the_video_gives_the_loaders_count(folders, ask):
    # 60 frames at 30 fps (2 s) with 2.2 s of sound: the container's duration is the audio's, so a
    # count from it would be 66 (65 after 4n+1); the loader loads 57
    path = grey_clip(folders / "input" / "clip.mkv", 60, audio=ramp_audio(2.2))
    with av.open(path) as container:
        assert container.duration / 1e6 == pytest.approx(2.2, abs=0.01)
    status, answer = ask("clip.mkv")
    assert status == 200 and answer["error"] is None
    assert answer["source"] == {"fps": 30.0, "frames": 60, "width": 64, "height": 32, "start": 0.0, "audio": True}
    assert answer["available"] == 60
    assert answer["info"]["loaded_frame_count"] == 57 and answer["info"]["loaded_fps"] == 30.0
    assert (answer["info"]["loaded_width"], answer["info"]["loaded_height"]) == (832, 480)
    _, audio, info = video.load_video(path, **WIDGETS)
    assert audio is not None and "audio" not in answer["info"]
    assert answer["info"] == without_audio(info)


@pytest.mark.parametrize("widgets, info_frames, available", [
    ({"start_frame": 5, "frame_count": "11"}, 9, 56),
    ({"force_fps": "24", "start_frame": 3}, 45, 46),  # 60 frames at 30 fps keep 48 at 24 fps
    ({"force_fps": "30"}, 57, 60),  # the video's own rate: every frame
    ({"force_fps": "60"}, 117, 119),  # above it: real frames repeated on the 60 fps grid
    ({"force_fps": "31", "start_frame": 3}, 57, 59),  # 61 frames on the 31 fps grid
    ({"model": "SCAIL", "resolution": "704p", "orientation": "portrait", "frame_count": "21"}, 21, 60),
    # model None: no 4n+1; resolution source: the video's own size, or its crop to the other orientation
    ({"model": "None", "resolution": "1080p"}, 60, 60),
    ({"model": "None", "resolution": "source", "orientation": "portrait", "start_frame": 3, "frame_count": "10"}, 10, 58),
    ({"resolution": "source"}, 57, 60),
    ({"resolution": "source", "orientation": "portrait", "frame_count": "10"}, 9, 60),  # 16x32, on Wan's grid
    ({"model": "SCAIL", "resolution": "source", "start_frame": 50}, 9, 11),
    ({"precision": "fp16"}, 57, 60),  # the same frames, stored in float16
    # fps_mode max: force_fps caps the rate; at or above the video's 30 fps, every frame at 30
    ({"force_fps": "24", "start_frame": 3, "fps_mode": "max"}, 45, 46),
    ({"force_fps": "30", "fps_mode": "max"}, 57, 60),
    ({"force_fps": "60", "fps_mode": "max"}, 57, 60),
])
def test_the_answer_is_the_loaders_video_info(folders, ask, widgets, info_frames, available):
    path = grey_clip(folders / "input" / "clip.mkv", 60)
    status, answer = ask("clip.mkv", **widgets)
    values = {**WIDGETS, **widgets}
    _, _, info = video.load_video(path, **values)
    assert status == 200 and answer["error"] is None and answer["info"] == without_audio(info)
    assert answer["info"]["loaded_frame_count"] == info_frames and answer["available"] == available
    assert answer["source"]["audio"] is False


@pytest.mark.parametrize("widgets, has_source, available", [
    ({"force_fps": "fast"}, True, None),
    ({"force_fps": "0"}, True, None),
    ({"frame_count": "0"}, True, 30),
    ({"frame_count": "2.5"}, True, 30),
    ({"start_frame": 31}, True, None),
    ({"start_frame": 25, "frame_count": "10"}, True, 6),
    ({"force_fps": "24", "start_frame": 25}, True, None),
    ({"start_frame": 0}, True, None),
    ({"resolution": "704p"}, True, 30),
    ({"resolution": "1080p"}, True, 30),
    ({"model": "None", "resolution": "512p"}, True, 30),
    ({"model": "SCAIL", "resolution": "source", "orientation": "portrait"}, True, 30),  # 16x32: under the grid
    ({"orientation": "sideways"}, True, 30),
    ({"precision": "fp8"}, True, 30),
    ({"fps_mode": "min"}, True, None),  # the frames kept depend on it, as on force_fps
])
def test_errors_are_the_loaders_messages(folders, ask, widgets, has_source, available):
    path = grey_clip(folders / "input" / "clip.mkv", 30)
    status, answer = ask("clip.mkv", **widgets)
    assert status == 200 and answer["info"] is None
    assert answer["error"] == loader_error(path, **widgets)
    assert (answer["source"] is not None) == has_source and answer["available"] == available


@pytest.mark.parametrize("widgets, frame_range", [
    ({}, {"fps": 30.0, "step": 4, "maximum": 57}),  # 60 frames: 57 on 4n+1
    ({"frame_count": "11"}, {"fps": 30.0, "step": 4, "maximum": 57}),  # frame_count does not change it
    ({"start_frame": 5}, {"fps": 30.0, "step": 4, "maximum": 53}),  # 56 left
    ({"force_fps": "24", "start_frame": 3}, {"fps": 24.0, "step": 4, "maximum": 45}),  # 46 left at 24 fps
    ({"force_fps": "60"}, {"fps": 60.0, "step": 4, "maximum": 117}),  # exact: 119 on the 60 fps grid
    ({"force_fps": "60", "fps_mode": "max"}, {"fps": 30.0, "step": 4, "maximum": 57}),  # max: the video's own 30
    ({"model": "SCAIL", "resolution": "704p"}, {"fps": 30.0, "step": 4, "maximum": 57}),
    ({"model": "None", "resolution": "720p", "start_frame": 3}, {"fps": 30.0, "step": 1, "maximum": 58}),
    # with frame_count's own errors and a resolution of another model: the range still comes
    ({"frame_count": "999"}, {"fps": 30.0, "step": 4, "maximum": 57}),
    ({"frame_count": "0"}, {"fps": 30.0, "step": 4, "maximum": 57}),
    ({"resolution": "704p"}, {"fps": 30.0, "step": 4, "maximum": 57}),
    # what it depends on is wrong: none
    ({"start_frame": 61}, None),
    ({"force_fps": "fast"}, None),
    ({"fps_mode": "min"}, None),
    ({"model": "Other"}, None),
])
def test_the_frame_range_is_what_an_empty_frame_count_loads(folders, ask, widgets, frame_range):
    path = grey_clip(folders / "input" / "clip.mkv", 60)
    status, answer = ask("clip.mkv", **widgets)
    assert status == 200 and answer["frame_range"] == frame_range
    if frame_range is not None and "resolution" not in widgets:
        values = {**WIDGETS, **widgets, "frame_count": ""}
        _, _, info = video.load_video(path, **values)
        assert (info["loaded_frame_count"], info["loaded_fps"]) == (frame_range["maximum"], frame_range["fps"])


def test_a_file_the_loader_cannot_read(folders, ask):
    (folders / "input" / "notes.mp4").write_text("not a video")
    status, answer = ask("notes.mp4")
    assert status == 200 and answer["source"] is None and answer["info"] is None and answer["available"] is None
    assert answer["frame_range"] is None
    assert answer["error"] == loader_error(folders / "input" / "notes.mp4")


@pytest.mark.parametrize("name", ["gone.mp4", "gone.mp4 [output]", "gone.mp4 [temp]"])
def test_a_missing_file_gets_the_validation_message(comfy_server, folders, ask, name):
    status, answer = ask(name)
    assert status == 200
    assert answer == {"source": None, "info": None, "available": None, "frame_range": None,
                      "error": f"Invalid video file: {name}"}
    # what the server's validation of Load Video reports on video
    refused = comfy_server.run(load_video(name))
    errors = [(error["extra_info"]["input_name"], error["details"]) for error in refused.node_errors["1"]["errors"]]
    assert errors == [("video", f"video - {answer['error']}")]


# --- the input, output and temp folders only ------------------------------------------------------

@pytest.mark.parametrize("name, frames", [
    ("clip.mkv", 5), ("sub/clip.mkv", 5), ("clip.mkv [input]", 5),
    ("clip.mkv [output]", 9), ("sub/clip.mkv [output]", 9), ("clip.mkv [temp]", 13), ("sub/clip.mkv [temp]", 13),
])
def test_files_of_the_three_folders_and_their_subfolders(comfy_server, folders, ask, name, frames):
    # a clip of another length in each folder: the answer comes from the folder the value names
    for folder, count in (("input", 5), ("output", 9), ("temp", 13)):
        (folders / folder / "sub").mkdir()
        grey_clip(folders / folder / "clip.mkv", count)
        grey_clip(folders / folder / "sub" / "clip.mkv", count)
    status, answer = ask(name)
    assert status == 200 and answer["error"] is None and answer["info"]["loaded_frame_count"] == frames
    loaded = comfy_server.run(load_video(name))
    assert loaded.error is None, loaded.error
    assert answer["info"] == loaded.outputs["2"]["video_info"][0]


@pytest.mark.parametrize("name", [
    "../outside.mkv", "sub/../../outside.mkv", "{root}/outside.mkv", "/etc/hosts", "link.mkv", "",
    "../outside.mkv [output]", "../input/clip.mkv [output]", "sub/../../outside.mkv [temp]",
    "{root}/outside.mkv [output]", "/etc/hosts [temp]", "link.mkv [output]", "link.mkv [temp]", " [output]",
])
def test_anything_outside_the_three_folders_is_refused(folders, ask, name):
    grey_clip(folders / "outside.mkv", 5)
    for folder in ("input", "output", "temp"):
        grey_clip(folders / folder / "clip.mkv", 5)
        os.symlink(folders / "outside.mkv", folders / folder / "link.mkv")
    status, text = ask(name.format(root=folders))
    assert status == 400 and text == "video must be a file of ComfyUI's input, output or temp folder"


@pytest.mark.parametrize("query, text", [
    ({"video": "clip.mkv", "model": "Wan"}, "missing resolution, orientation, force_fps, start_frame, frame_count, precision, "
                                                  "fps_mode"),
    ({**WIDGETS, "video": "clip.mkv", "start_frame": "two"}, "start_frame is not a whole number"),
])
def test_a_malformed_query_is_refused(comfy_server, query, text):
    assert plan(comfy_server, query) == (400, text)
