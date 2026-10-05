"""Prompt Timeline's surface: its inputs in order with their defaults (the 16 keyframe sockets), its outputs
(the positive, the timeline's seconds and the keyframes), the ui payloads the editor reads after a run (the
timeline's length, the generated frames' rate and its end frame, the speech view with a speech, the
keyframes' thumbnails), and the token meter's route: registered only on a
server, the count for a text, 400 for a body that is not {"text": a string}, a null count (with its
reason, still a 200) without a Wan text encoder file."""
import asyncio
import json
import logging
import sys
import types

import pytest

torch = pytest.importorskip("torch")
web = pytest.importorskip("aiohttp.web")

from timeline_fakes import FakeClip, encode, speech, text_encoder_file, timeline, widget  # noqa: E402,F401
from wan_fakes import core  # noqa: E402,F401

pytestmark = pytest.mark.usefixtures("encode")

REQUIRED = ["clip", "clock", "global_prompt", "duration", "use_speech_length", "timeline", "epsilon"]


def test_the_node_surface():
    node = timeline.BCVPromptTimeline
    spec = node.INPUT_TYPES()
    sockets = [f"keyframe_{slot}" for slot in range(1, 17)]
    assert list(spec["required"]) == REQUIRED and list(spec["optional"]) == ["speech"] + sockets
    assert timeline.KEYFRAME_SLOTS == 16 and all(spec["optional"][name][0] == "IMAGE" for name in sockets)
    required = spec["required"]
    assert [required[name][0] for name in REQUIRED] == ["CLIP", timeline.CLOCK_TYPE, "STRING", "FLOAT", "BOOLEAN", "STRING",
                                                        "FLOAT"]
    assert required["duration"][1]["default"] == 5.0 and required["duration"][1]["min"] == 0.25
    assert required["use_speech_length"][1]["default"] is False and required["epsilon"][1]["default"] == 0.001
    assert required["global_prompt"][1]["multiline"] and required["timeline"][1]["default"] == ""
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
    assert out["ui"] == {timeline.UI_KEY: [{"duration": 4.0, "frame_rate": 15.0, "end_frame": 60}], timeline.KEYFRAMES_UI_KEY: []}
    assert timeline.UI_KEY == "bcv_timeline" and timeline.KEYFRAMES_UI_KEY == "bcv_keyframes"
    payloads = []
    monkeypatch.setattr(timeline, "speech_view_payload", lambda speech, prefix: payloads.append((speech, prefix)) or {"x": 1})
    talk = speech(3.0)
    out = timeline.BCVPromptTimeline().encode(FakeClip(), clock, "a car", 4.0, True, "", 0.001, speech=talk, unique_id="5")
    assert out["result"][1] == 3.0 and payloads == [(talk, timeline.SPEECH_PREFIX)]
    assert out["ui"] == {timeline.UI_KEY: [{"duration": 3.0, "frame_rate": 15.0, "end_frame": 48}], timeline.KEYFRAMES_UI_KEY: [],
                         timeline.SPEECH_UI_KEY: [{"x": 1}]}
    assert timeline.SPEECH_UI_KEY == "bcv_speech"


def test_the_run_outputs_the_placed_keyframes_and_their_thumbnails(tmp_path, monkeypatch):
    """keyframe_1 at 3.2 s (frame 48) and keyframe_2 at 1 s (snapped to 16) on a 4 s timeline at 15 fps: the
    keyframes output sorted by frame, their thumbnails in the ui payload."""
    import folder_paths

    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path))
    first, second = torch.full((2, 8, 8, 3), 0.25), torch.full((1, 8, 8, 3), 0.75)
    out = timeline.BCVPromptTimeline().encode(FakeClip(), timeline.make_clock(16.0, 2, 30.0), "a car", 4.0, False,
                                              widget((4.0, ""), keyframes={"keyframe_1": 3.2, "keyframe_2": 1.0}), 0.001,
                                              unique_id="5", keyframe_1=first, keyframe_2=second, keyframe_3=None)
    keyframes = out["result"][2]
    assert keyframes["fps"] == 15.0 and [frame for frame, _ in keyframes["keys"]] == [16, 48]
    assert torch.equal(keyframes["keys"][0][1], second) and torch.equal(keyframes["keys"][1][1], first[:1])
    thumbnails = out["ui"][timeline.KEYFRAMES_UI_KEY]
    assert [(entry["input"], entry["frame"]) for entry in thumbnails] == [("keyframe_2", 16), ("keyframe_1", 48)]
    assert all(entry["filename"].startswith(timeline.KEYFRAMES_PREFIX + ".") and (tmp_path / entry["filename"]).exists()
               for entry in thumbnails)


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


def test_the_route_is_registered_only_on_a_server(monkeypatch, caplog):
    monkeypatch.delitem(sys.modules, "server", raising=False)
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    assert timeline.register_token_route() is None
    assert "no ComfyUI server: the Prompt Timeline's token meter gets no count" in caplog.text
    routes = web.RouteTableDef()
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(PromptServer=types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=routes))))
    assert timeline.register_token_route() is timeline.token_route
    assert [(route.method, route.path, route.handler) for route in routes] == [
        ("POST", "/bcvideonodes/prompt_timeline/tokens", timeline.token_route)]
    assert timeline.TOKENS_ROUTE == "/bcvideonodes/prompt_timeline/tokens"
