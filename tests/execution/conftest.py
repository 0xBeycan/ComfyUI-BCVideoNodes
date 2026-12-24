"""The execution tests, as ComfyUI's own tests/execution: the real ComfyUI server started on the CPU with this checkout
as its one pack and the test pack beside it (testing_nodes/), prompts queued over its HTTP API and read back as a
client does: the outputs and the prompt as the server ran it from /history, the nodes run, cached or failed from the
websocket, the lines the server logged meanwhile.

    PYTHONPATH="$COMFYUI_DIR" COMFYUI_DIR=/path/to/ComfyUI python -m pytest tests/execution

ComfyUI is on PYTHONPATH for the tests that compute a reference with the pack's own code in this process (Load
Video's plan route against its loader).

COMFYUI_DIR defaults to /opt/ComfyUI. One server runs for the session, in its own base directory in a temporary
folder (models, input, output, temp, user): a test puts the model files its prompt loads under
comfy_server.base / "models".
"""

import asyncio
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest

COMFY = os.environ.get("COMFYUI_DIR", "/opt/ComfyUI")
PACK = Path(__file__).resolve().parents[2]
TESTING_NODES = Path(__file__).resolve().parent / "testing_nodes"
TESTING_PACK = "bcvideonodes_testing"
START_SECONDS = 180
RUN_SECONDS = 600


def pack_name():
    """The pack's name as ComfyUI loads it: its pyproject.toml [project] name, the folder in custom_nodes."""
    match = re.search(r'^name\s*=\s*"([^"]+)"', (PACK / "pyproject.toml").read_text(), re.MULTILINE)
    if match is None:
        raise RuntimeError("pyproject.toml names no [project] name")
    return match.group(1)


def link_pack(name):
    """ComfyUI loads the pack from COMFYUI_DIR/custom_nodes/<name> (the dev image and CI link it there); the link is
    made to point at this checkout, so that a second checkout of the pack (a git worktree) tests its own files, as
    tests/ui/server.ts does."""
    linked = Path(COMFY) / "custom_nodes" / name
    if linked.exists() and not linked.is_symlink():
        raise RuntimeError(f"{linked} is a folder: the execution tests load the pack through a link")
    if not linked.is_symlink() or linked.resolve() != PACK:
        linked.unlink(missing_ok=True)
        linked.symlink_to(PACK)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Result:
    """One prompt as the client saw it. `error` is the server's refusal of the prompt (POST /prompt's answer, with
    `node_errors`) or the execution_error event; `prompt` is the prompt as the server ran it (after the on_prompt
    handlers), `outputs` the history's; `executed` the node ids announced "executing", in order; `cached` those
    the cache served; `log` the lines the server logged meanwhile."""

    def __init__(self, prompt_id=None, outputs=None, prompt=None, executed=(), cached=(), error=None,
                 node_errors=None, log=()):
        self.prompt_id = prompt_id
        self.outputs = outputs or {}
        self.prompt = prompt or {}
        self.executed = list(executed)
        self.cached = list(cached)
        self.error = error
        self.node_errors = node_errors or {}
        self.log = list(log)


class ComfyClient:
    """The server's client: HTTP and the websocket, as ComfyUI's tests/execution ComfyClient."""

    def __init__(self, url, base, log_path):
        self.url = url
        self.base = Path(base)
        self.log_path = log_path

    def get(self, path):
        """GET `path` -> the JSON answer."""
        with urllib.request.urlopen(self.url + path, timeout=60) as response:
            return json.loads(response.read())

    def run(self, prompt, extra_data=None):
        """Queues `prompt` and waits until the server is done with it, at most RUN_SECONDS -> Result."""
        return asyncio.run(asyncio.wait_for(self._run(prompt, extra_data), RUN_SECONDS))

    async def _run(self, prompt, extra_data):
        import aiohttp

        client_id = str(uuid.uuid4())
        offset = os.path.getsize(self.log_path)
        body = {"prompt": prompt, "client_id": client_id}
        if extra_data:
            body["extra_data"] = extra_data
        async with aiohttp.ClientSession() as session:
            ws_url = self.url.replace("http://", "ws://") + f"/ws?clientId={client_id}"
            async with session.ws_connect(ws_url) as ws:
                async with session.post(f"{self.url}/prompt", json=body) as response:
                    answer = await response.json()
                if response.status != 200:
                    return Result(error=answer.get("error"), node_errors=answer.get("node_errors"),
                                  log=self._log_since(offset))
                prompt_id = answer["prompt_id"]
                executed, cached, error = [], [], None
                # the server writes the history, then announces node None: the prompt is done either way
                async for message in ws:
                    if message.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(message.data)
                    data = event.get("data") or {}
                    if data.get("prompt_id") != prompt_id:
                        continue
                    if event["type"] == "executing":
                        if data.get("node") is None:
                            break
                        executed.append(data["node"])
                    elif event["type"] == "execution_cached":
                        cached += data.get("nodes", [])
                    elif event["type"] == "execution_error":
                        error = data
            async with session.get(f"{self.url}/history/{prompt_id}") as response:
                history = (await response.json())[prompt_id]
        return Result(prompt_id, history["outputs"], history["prompt"][2], executed, cached, error,
                      log=self._log_since(offset))

    def _log_since(self, offset):
        with open(self.log_path, encoding="utf-8", errors="replace") as log:
            log.seek(offset)
            return log.read().splitlines()


def _wait_ready(process, url, log_path):
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with {process.returncode}:\n{Path(log_path).read_text()[-4000:]}")
        try:
            with urllib.request.urlopen(url + "/system_stats", timeout=5):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.5)
    raise RuntimeError(f"ComfyUI did not answer in {START_SECONDS} s:\n{Path(log_path).read_text()[-4000:]}")


@pytest.fixture(scope="session")
def comfy_server(tmp_path_factory):
    """The running server, its client (ComfyClient): one for the session."""
    if not (Path(COMFY) / "main.py").is_file():
        raise RuntimeError(f"no ComfyUI at {COMFY}: set COMFYUI_DIR")
    name = pack_name()
    link_pack(name)
    base = tmp_path_factory.mktemp("comfy_server")
    for folder in ("custom_nodes", "models", "input", "output", "temp", "user"):
        (base / folder).mkdir()
    extra = base / "extra_model_paths.yaml"
    extra.write_text(f"{TESTING_PACK}:\n    custom_nodes: {TESTING_NODES}\n")
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = base / "server.log"
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [sys.executable, "main.py", "--cpu", "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch",
             "--base-directory", str(base), "--disable-all-custom-nodes", "--whitelist-custom-nodes", name, TESTING_PACK,
             "--extra-model-paths-config", str(extra), "--disable-metadata"],
            cwd=COMFY, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            _wait_ready(process, url, log_path)
            client = ComfyClient(url, base, log_path)
            # a pack that fails to import is a logged line, not a stop: the start checks it loaded
            if "BCVLoadVideo" not in client.get("/object_info"):
                raise RuntimeError(f"ComfyUI started without the pack:\n{log_path.read_text()[-4000:]}")
            yield client
        finally:
            # Ctrl+C, as a user stops it: ComfyUI's own shutdown runs (main.py's KeyboardInterrupt and its finally
            # block); SIGTERM ends the process without it.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def pytest_configure(config):
    # testmon traces this process only, not the ComfyUI server the prompts run in: it would deselect tests whose
    # nodes changed. pyproject.toml turns it on for every run; these runs clear it with -o addopts=.
    if config.getoption("testmon", default=False):
        raise pytest.UsageError("run the execution tests with -o addopts= (testmon cannot see the server process)")
