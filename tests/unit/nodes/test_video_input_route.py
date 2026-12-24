"""Load Video's plan route (nodes/video_input.py, PLAN_ROUTE), the checks that look inside the pack:

- the probe is read once per file version (the handler called with aiohttp's mocked request,
  ComfyUI's folders a test's tmp dir);
- the route is registered on ComfyUI's server (comfy_runtime's PromptServer), and without a
  ComfyUI server there is no route.

What a client sees of the route runs on the real server (tests/execution/test_video_input_route_server.py)."""
import asyncio
import json
import logging
import os
from urllib.parse import urlencode

import pytest
from aiohttp import test_utils, web

from video_input_fakes import PLAN_WIDGETS as WIDGETS
from video_input_fakes import grey_clip, video


@pytest.fixture
def folders(comfy_folders):
    """ComfyUI's folders in tmp_path (comfy_folders); the probe cache emptied."""
    video._probe_file.cache_clear()
    return comfy_folders


def ask(video_name, **widgets):
    """(status, the JSON answer or the text) of GET PLAN_ROUTE for `video_name` and the widgets."""
    query = urlencode({"video": video_name, **WIDGETS, **widgets})
    response = asyncio.run(video.plan_route(test_utils.make_mocked_request("GET", f"{video.PLAN_ROUTE}?{query}")))
    return response.status, (json.loads(response.text) if response.content_type == "application/json" else response.text)


def test_the_probe_is_read_once_per_file_version(folders, monkeypatch):
    path = grey_clip(folders / "input" / "clip.mkv", 9)
    probe, calls = video.probe, []
    monkeypatch.setattr(video, "probe", lambda p: calls.append(p) or probe(p))
    ask("clip.mkv")
    ask("clip.mkv", start_frame=3)
    ask("clip.mkv", force_fps="15")
    assert calls == [path]
    grey_clip(folders / "input" / "clip.mkv", 13)
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))
    _, answer = ask("clip.mkv")
    assert calls == [path, path] and answer["source"]["frames"] == 13


def test_the_route_is_registered_only_on_a_server(comfy_runtime, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    with monkeypatch.context() as outside_comfyui:
        outside_comfyui.setattr(video, "prompt_server", lambda: None)
        assert video.register_plan_route() is None
    assert "no ComfyUI server: Load Video's preview gets no frame count" in caplog.text
    # a new route table on the server: the session's server is left as it was
    routes = web.RouteTableDef()
    monkeypatch.setattr(comfy_runtime.server, "routes", routes)
    assert video.register_plan_route() is video.plan_route
    assert [(route.method, route.path, route.handler) for route in routes if isinstance(route, web.RouteDef)] == [
        ("GET", video.PLAN_ROUTE, video.plan_route)]
    assert len(routes) == 1  # no static route either
    assert video.PLAN_ROUTE == "/bcvideonodes/load_video/plan"
    # every widget the loader reads; not the seconds slider, which it ignores
    widgets = video.BCVLoadVideo.INPUT_TYPES()
    assert video.PLAN_PARAMS == (*widgets["required"], *(name for name in widgets["optional"] if name != video.SECONDS))
    assert list(widgets["optional"])[-2:] == [video.SECONDS, "fps_mode"] and video.SECONDS == "seconds"
