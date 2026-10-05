"""Prompt Timeline's surface: its inputs in order with their defaults (no keyframe socket), its outputs
(the positive, the timeline's seconds and the keyframes, read from the files the timeline names), the ui
payloads the editor reads after a run (the timeline's length, the generated frames' rate and its end
frame, the speech view with a speech), IS_CHANGED (the keyframe files' content), and its routes, registered
only on a server: the token meter's (the count for a text, 400 for a body that is not {"text": a string},
a null count with its reason, still a 200, without a Wan text encoder file), the image files of the output
and input folders (newest first, annotated, capped; 400 for another folder) and their thumbnails (the size,
a name outside its folder, a missing file, a file that is not an image, made once per file version and
again when it changes, the ETag's 304)."""
import asyncio
import json
import logging
import sys
import types

import pytest

torch = pytest.importorskip("torch")
web = pytest.importorskip("aiohttp.web")

from timeline_fakes import FakeClip, encode, folders, png, speech, text_encoder_file, timeline, widget  # noqa: E402,F401
from wan_fakes import core  # noqa: E402,F401

pytestmark = pytest.mark.usefixtures("encode")

REQUIRED = ["clip", "clock", "global_prompt", "duration", "use_speech_length", "timeline", "epsilon"]


def test_the_node_surface():
    node = timeline.BCVPromptTimeline
    spec = node.INPUT_TYPES()
    assert list(spec["required"]) == REQUIRED and list(spec["optional"]) == ["speech"]
    required = spec["required"]
    assert [required[name][0] for name in REQUIRED] == ["CLIP", timeline.CLOCK_TYPE, "STRING", "FLOAT", "BOOLEAN", "STRING",
                                                        "FLOAT"]
    assert required["duration"][1]["default"] == 5.0 and required["duration"][1]["min"] == 0.25
    assert required["use_speech_length"][1]["default"] is False and required["epsilon"][1]["default"] == 0.001
    assert required["global_prompt"][1]["multiline"] and required["timeline"][1]["default"] == ""
    # the editor's keyframe spacing, in generated frames
    assert required["timeline"][1][timeline.KEYFRAME_GAP_OPTION] == timeline.KEYFRAME_MIN_GAP == 8
    assert timeline.KEYFRAME_GAP_OPTION == "bcv_keyframe_min_gap"
    assert spec["optional"]["speech"][0] == timeline.SPEECH_TYPE == "BCV_SPEECH"
    assert spec["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}
    assert node.RETURN_TYPES == ("CONDITIONING", "FLOAT", "BCV_KEYFRAMES") == ("CONDITIONING", "FLOAT", timeline.KEYFRAMES_TYPE)
    assert node.RETURN_NAMES == ("positive", "duration", "keyframes")
    assert node.OUTPUT_NODE is True and node.CATEGORY == timeline.WAN


def test_the_run_returns_the_positive_the_seconds_and_the_editor_s_payload(monkeypatch):
    clock = timeline.make_clock(16.0, 2, 30.0)  # the generated frames' wall-clock rate: 15 fps
    out = timeline.BCVPromptTimeline().encode(FakeClip(), clock, "a car", 4.0, False, widget((2.0, "turns left")), 0.001,
                                              unique_id="5")
    positive, seconds, keyframes = out["result"]
    assert seconds == 4.0 and positive[0][1][timeline.NOTE]["node_id"] == "5" and keyframes == {"fps": 15.0, "keys": []}
    # 4 s at 15 fps: 61 frames, ending on frame 60
    assert out["ui"] == {timeline.UI_KEY: [{"duration": 4.0, "frame_rate": 15.0, "end_frame": 60}]}
    assert timeline.UI_KEY == "bcv_timeline"
    payloads = []
    monkeypatch.setattr(timeline, "speech_view_payload", lambda speech, prefix: payloads.append((speech, prefix)) or {"x": 1})
    talk = speech(3.0)
    out = timeline.BCVPromptTimeline().encode(FakeClip(), clock, "a car", 4.0, True, "", 0.001, speech=talk, unique_id="5")
    assert out["result"][1] == 3.0 and payloads == [(talk, timeline.SPEECH_PREFIX)]
    assert out["ui"] == {timeline.UI_KEY: [{"duration": 3.0, "frame_rate": 15.0, "end_frame": 48}], timeline.SPEECH_UI_KEY: [{"x": 1}]}
    assert timeline.SPEECH_UI_KEY == "bcv_speech"


def test_the_run_outputs_the_enabled_keyframes_from_their_files(folders):
    """An output file at 3.2 s (frame 48) and an input file at 1 s (snapped to 16) on a 4 s timeline at 15 fps, a
    disabled one between them: the keyframes output sorted by frame, each file's pixels; the ui payload carries no
    thumbnail (the editor shows the files themselves)."""
    png(folders / "output" / "t2i" / "a.png", [[(255, 0, 0)] * 3] * 2)
    png(folders / "input" / "keyframes" / "b.png", [[(0, 0, 255)] * 2] * 4)
    text = widget((4.0, ""), keyframes=[("t2i/a.png [output]", 3.2, True), ("keyframes/b.png", 1.0, True), ("x.png", 2.0, False)])
    out = timeline.BCVPromptTimeline().encode(FakeClip(), timeline.make_clock(16.0, 2, 30.0), "a car", 4.0, False, text, 0.001,
                                              unique_id="5")
    keyframes = out["result"][2]
    assert keyframes["fps"] == 15.0 and [frame for frame, _ in keyframes["keys"]] == [16, 48]
    assert torch.equal(keyframes["keys"][0][1], torch.tensor([0.0, 0.0, 1.0]).expand(1, 4, 2, 3))
    assert torch.equal(keyframes["keys"][1][1], torch.tensor([1.0, 0.0, 0.0]).expand(1, 2, 3, 3))
    assert list(out["ui"]) == [timeline.UI_KEY]


def test_a_keyframe_file_changed_under_its_name_runs_the_node_again(folders):
    """IS_CHANGED is the enabled files' hash: the same timeline value, a rewritten file, another answer."""
    path = png(folders / "input" / "a.png", [[(255, 0, 0)]])
    text = widget((4.0, ""), keyframes=[("a.png", 2.0, True)])
    first = timeline.BCVPromptTimeline.IS_CHANGED(timeline=text, global_prompt="a car")
    assert timeline.BCVPromptTimeline.IS_CHANGED(timeline=text) == first
    png(path, [[(0, 255, 0)]])
    assert timeline.BCVPromptTimeline.IS_CHANGED(timeline=text) != first


# --- the token route ---------------------------------------------------------------------------------------

class Request:
    """What the route reads of an aiohttp request: its JSON body."""

    def __init__(self, body):
        self.body = body

    async def json(self):
        return json.loads(self.body)


def ask(body):
    response = asyncio.run(timeline.token_route(Request(body)))
    return response.status, (json.loads(response.text) if response.content_type == "application/json" else response.text)


def test_the_route_counts_with_the_text_encoder_s_tokenizer(tmp_path, monkeypatch):
    import folder_paths

    folder = tmp_path / "text_encoders"
    folder.mkdir()
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "text_encoders", ([str(folder)], {".safetensors"}))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    monkeypatch.setattr(timeline, "_TOKENIZERS", {})
    status, answer = ask(json.dumps({"text": "a red car"}))
    assert status == 200 and answer["count"] is None and answer["limit"] == 512
    assert "no Wan text encoder" in answer["reason"]
    text_encoder_file(folder / "umt5.safetensors")
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    status, answer = ask(json.dumps({"text": "a red car stops"}))
    assert status == 200 and answer == {"count": timeline.token_count("a red car stops"), "limit": 512}


@pytest.mark.parametrize("body", ["{not json", json.dumps({"text": 3}), json.dumps(["a"]), json.dumps({})])
def test_a_body_that_is_not_a_text_is_refused(body):
    assert ask(body) == (400, 'the body must be {"text": a string}')


def test_the_routes_are_registered_only_on_a_server(monkeypatch, caplog):
    monkeypatch.delitem(sys.modules, "server", raising=False)
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    assert timeline.register_timeline_routes() is None
    assert "no ComfyUI server: the Prompt Timeline's token meter gets no count, its keyframe gallery no images" in caplog.text
    routes = web.RouteTableDef()
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(PromptServer=types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=routes))))
    assert timeline.register_timeline_routes() == (timeline.token_route, timeline.images_route, timeline.thumb_route)
    assert [(route.method, route.path, route.handler) for route in routes] == [
        ("POST", "/bcvideonodes/prompt_timeline/tokens", timeline.token_route),
        ("GET", "/bcvideonodes/images", timeline.images_route), ("GET", "/bcvideonodes/images/thumb", timeline.thumb_route)]
    assert (timeline.TOKENS_ROUTE, timeline.IMAGES_ROUTE, timeline.THUMB_ROUTE) == (
        "/bcvideonodes/prompt_timeline/tokens", "/bcvideonodes/images", "/bcvideonodes/images/thumb")


# --- the image routes -------------------------------------------------------------------------------------

def get(handler, route, headers=None, **query):
    """(status, the JSON answer, the body bytes or the text, the response) of GET `route` with `query`."""
    from urllib.parse import urlencode

    test_utils = pytest.importorskip("aiohttp.test_utils")
    request = test_utils.make_mocked_request("GET", f"{route}?{urlencode(query)}", headers=headers)
    response = asyncio.run(handler(request))
    if response.content_type == "application/json":
        return response.status, json.loads(response.text), response
    return response.status, (response.body if response.content_type == "image/webp" else response.text), response


def test_the_images_route_lists_a_folder_newest_first(folders, monkeypatch):
    import os

    for name, mtime in [("t2i/a.png", 100), ("b.png", 200)]:
        os.utime(png(folders / "output" / name, [[(1, 2, 3)]]), (mtime, mtime))
    os.utime(png(folders / "input" / "keyframes" / "c.png", [[(1, 2, 3)]]), (50, 50))
    status, answer, _ = get(timeline.images_route, timeline.IMAGES_ROUTE, type="output")
    assert status == 200 and answer == {"type": "output", "images": [{"name": "b.png [output]", "mtime": 200},
                                                                     {"name": "t2i/a.png [output]", "mtime": 100}],
                                        "total": 2, "capped": False}
    assert get(timeline.images_route, timeline.IMAGES_ROUTE, type="input")[1] == {
        "type": "input", "images": [{"name": "keyframes/c.png", "mtime": 50}], "total": 1, "capped": False}
    monkeypatch.setattr(timeline, "IMAGE_LIST_CAP", 1)
    assert get(timeline.images_route, timeline.IMAGES_ROUTE, type="output")[1] == {
        "type": "output", "images": [{"name": "b.png [output]", "mtime": 200}], "total": 2, "capped": True}
    for kind in ("temp", "../output", ""):
        assert get(timeline.images_route, timeline.IMAGES_ROUTE, type=kind)[:2] == (400, "type must be one of output, input")


def test_the_thumb_route(folders):
    import io
    import os

    from PIL import Image

    timeline._thumbnail.cache_clear()
    path = png(folders / "output" / "t2i" / "wide.png", [[(255, 0, 0)] * 600] * 300)
    status, body, response = get(timeline.thumb_route, timeline.THUMB_ROUTE, name="t2i/wide.png [output]")
    assert status == 200 and response.content_type == "image/webp" and timeline.THUMB_SIZE == 256
    assert Image.open(io.BytesIO(body)).size == (256, 128)
    assert Image.open(io.BytesIO(get(timeline.thumb_route, timeline.THUMB_ROUTE, name="t2i/wide.png [output]",
                                     size=100)[1])).size == (100, 50)
    # made once per file version: the second ask is the cache's; a rewritten file is made again
    assert timeline._thumbnail.cache_info().hits == 0
    get(timeline.thumb_route, timeline.THUMB_ROUTE, name="t2i/wide.png [output]", size=100)
    assert timeline._thumbnail.cache_info().hits == 1
    png(path, [[(0, 0, 255)] * 40] * 80)
    os.utime(path, ns=(10**18, 10**18))
    status, body, response = get(timeline.thumb_route, timeline.THUMB_ROUTE, name="t2i/wide.png [output]", size=100)
    assert Image.open(io.BytesIO(body)).size == (40, 80) and timeline._thumbnail.cache_info().misses == 3
    # the browser's copy is still good while the file version and the size stay
    etag = response.headers["ETag"]
    assert response.headers["Cache-Control"] == "no-cache" and etag == f'"{10**18}-100"'
    assert get(timeline.thumb_route, timeline.THUMB_ROUTE, headers={"If-None-Match": etag}, name="t2i/wide.png [output]",
               size=100)[0] == 304


@pytest.mark.parametrize("query, answer", [
    ({"name": "a.png", "size": 15}, (400, "size must be a whole number from 16 to 512")),
    ({"name": "a.png", "size": 513}, (400, "size must be a whole number from 16 to 512")),
    ({"name": "a.png", "size": "big"}, (400, "size must be a whole number from 16 to 512")),
    ({"name": "../secret.png"}, (400, "name must be a file of ComfyUI's input, output or temp folder")),
    ({"name": "/etc/hosts"}, (400, "name must be a file of ComfyUI's input, output or temp folder")),
    ({}, (400, "name must be a file of ComfyUI's input, output or temp folder")),
    ({"name": "gone.png [output]"}, (404, "no file gone.png [output]")),
])
def test_the_thumb_route_refuses(folders, query, answer):
    png(folders / "input" / "a.png", [[(1, 2, 3)]])
    png(folders / "secret.png", [[(1, 2, 3)]])
    assert get(timeline.thumb_route, timeline.THUMB_ROUTE, **query)[:2] == answer


def test_the_thumb_route_refuses_a_file_that_is_not_an_image(folders):
    (folders / "input" / "notes.png").write_bytes(b"not an image")
    status, text, _ = get(timeline.thumb_route, timeline.THUMB_ROUTE, name="notes.png")
    assert status == 400 and text.startswith("notes.png is not an image: ")
