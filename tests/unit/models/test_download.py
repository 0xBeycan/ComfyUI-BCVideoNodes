"""The model download: a cut connection is resumed where it stopped, and when it cannot
finish it fails loudly, never leaving a truncated model under the model's name. Where aria2 is installed it
fetches a large file in pieces (the real aria2c), which the plain download never goes on from. The model folders
are ComfyUI's own (folder_paths) in a temporary folder; the network is a local server.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_download.py
"""
import http.server
import os
import random
import re
import sys
import threading
import time

import pytest

from bcvideonodes.models.common import download as dl

BODY = bytes(range(256)) * (3 << 12)   # 3 MiB, position-dependent so a misplaced resume shows


def serve(cut=None, ranges=True, full_on=None):
    """A local server for BODY. `cut`: bytes sent per connection before it closes early;
    `ranges`: whether it honours a Range header (206 from that offset); `full_on`: the
    connection number (from 1) that is sent whole regardless of `cut`."""
    connections = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            connections.append(self.headers.get("Range"))
            start = 0
            match = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range") or "")
            if ranges and match:
                start = int(match.group(1))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(BODY) - 1}/{len(BODY)}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            whole = full_on is not None and len(connections) == full_on
            self.wfile.write(BODY[start:] if whole or cut is None else BODY[start:start + cut])
            self.close_connection = True

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/model.safetensors", connections



def stop(server):
    """Stops a server of serve() or redirect_to() and closes its socket."""
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(dl, "RETRY_WAIT", 0.0)
    monkeypatch.setattr(dl, "HOSTS", (*dl.HOSTS, "127.0.0.1"))  # the tests' own server is a listed host


@pytest.mark.parametrize("url, listed", [
    ("https://huggingface.co/beycanai/utility-models/resolve/main/m.safetensors", True),
    ("https://cdn-lfs.huggingface.co/m.safetensors", True),
    ("https://HuggingFace.co/m.safetensors", True),
    ("https://us.aws.cdn.hf.co/xet-bridge-us/m", True),  # where huggingface.co redirects a file to
    ("https://hf.co.example.com/m.safetensors", False),
    ("https://huggingface.co.example.com/m.safetensors", False),  # the listed name as the start of another host
    ("https://xhuggingface.co/m.safetensors", False),  # as its end, without the dot
    ("https://example.com/huggingface.co/m.safetensors", False),  # in the path
    ("https://example.com/m.safetensors?from=huggingface.co", False),  # in the query
    ("file:///huggingface.co/m.safetensors", False),
])
def test_a_download_comes_only_from_a_listed_host_or_a_subdomain_of_one(url, listed):
    assert dl.listed(url) is listed


def test_a_url_off_the_listed_hosts_is_refused_before_anything_is_fetched(tmp_path):
    with pytest.raises(ValueError, match="huggingface.co"):
        dl.download("https://huggingface.co.example.com/m.safetensors", str(tmp_path / "m.safetensors"))
    assert not any(tmp_path.iterdir())


def redirect_to(location):
    """A local server that answers every request with a 302 to `location`."""
    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", location)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/model.safetensors"


def test_a_redirect_to_a_listed_host_is_followed(tmp_path):
    server, url, _ = serve()
    redirect, start = redirect_to(url)
    try:
        dl.download(start, str(tmp_path / "model.safetensors"))
        assert (tmp_path / "model.safetensors").read_bytes() == BODY
    finally:
        stop(server)
        stop(redirect)


def test_a_redirect_off_the_listed_hosts_is_refused_and_not_followed(tmp_path):
    server, url, connections = serve()
    off = url.replace("127.0.0.1", "localhost")  # the same server under a host that is not listed
    redirect, start = redirect_to(off)
    try:
        with pytest.raises(RuntimeError, match=f"redirects to {re.escape(off)}, which is not on a host"):
            dl.download(start, str(tmp_path / "model.safetensors"))
        assert connections == [] and not any(tmp_path.iterdir())
    finally:
        stop(server)
        stop(redirect)


def test_a_complete_download_is_kept(tmp_path):
    server, url, _ = serve()
    try:
        path = tmp_path / "model.safetensors"
        dl.download(url, str(path))
        assert path.read_bytes() == BODY
        assert not (tmp_path / "model.safetensors.part").exists()
    finally:
        stop(server)


def test_a_cut_download_resumes_where_it_stopped(tmp_path):
    server, url, connections = serve(cut=len(BODY) // 3 + 1)
    try:
        path = tmp_path / "model.safetensors"
        dl.download(url, str(path))
        assert path.read_bytes() == BODY
        assert connections[0] is None and connections[1] == f"bytes={len(BODY) // 3 + 1}-"
        assert len(connections) == 3
    finally:
        stop(server)


def test_the_console_gets_the_start_the_retries_and_the_end_once_and_no_bar(tmp_path, caplog, capsys):
    """A download that comes in a few seconds, over three connections: the start line, a line per
    retry, one end line with the size (ProgressLog), no 10% step, and nothing drawn on the console."""
    server, url, _ = serve(cut=len(BODY) // 3 + 1)
    try:
        with caplog.at_level("INFO"):
            dl.download(url, str(tmp_path / "model.safetensors"))
    finally:
        stop(server)
    assert caplog.messages[0] == f"[BCVideoNodes] downloading model.safetensors from {url}"
    assert [m for m in caplog.messages[1:] if "attempt" not in m] == [caplog.messages[-1]]
    assert re.fullmatch(r"\[BCVideoNodes\] model\.safetensors downloaded: 3 MB in \d+\.\d s", caplog.messages[-1])
    assert sum("retrying from where it stopped" in m for m in caplog.messages) == 2
    assert capsys.readouterr().err == ""


def test_a_server_that_ignores_the_range_starts_over(tmp_path):
    # first connection cut, second answered 200 with the whole file: the .part is rewritten,
    # not appended to
    server, url, connections = serve(cut=len(BODY) // 2, ranges=False, full_on=2)
    try:
        path = tmp_path / "model.safetensors"
        dl.download(url, str(path))
        assert path.read_bytes() == BODY
        assert connections[1] is not None   # it did ask for the rest
    finally:
        stop(server)


def test_a_download_that_never_finishes_says_how_to_get_the_file_and_keeps_the_part(tmp_path):
    server, url, connections = serve(cut=1 << 20, ranges=False)
    try:
        path = tmp_path / "model.safetensors"
        with pytest.raises(RuntimeError) as failure:
            dl.download(url, str(path))
        message = str(failure.value)
        assert "closed after" in message and url in message and str(tmp_path) in message
        assert "by hand" in message
        assert len(connections) == dl.ATTEMPTS
        assert not path.exists()
        part = tmp_path / "model.safetensors.part"
        assert part.read_bytes() == BODY[:1 << 20]
        assert str(part) in message
    finally:
        stop(server)


def test_the_part_a_failed_run_kept_is_continued_by_the_next(tmp_path):
    path = tmp_path / "model.safetensors"
    (tmp_path / "model.safetensors.part").write_bytes(BODY[:1000])
    server, url, connections = serve()
    try:
        dl.download(url, str(path))
        assert path.read_bytes() == BODY
        assert connections == ["bytes=1000-"]
    finally:
        stop(server)


def test_a_file_comfyui_bcnodes_is_downloading_is_waited_for_and_not_fetched(tmp_path, caplog):
    path = tmp_path / "model.safetensors"
    server, url, connections = serve()
    theirs = sys.modules["bc_packs_downloads"].locks.setdefault(os.path.realpath(path), threading.Lock())
    theirs.acquire()

    def finish():
        path.write_bytes(b"theirs")
        theirs.release()

    threading.Timer(0.3, finish).start()
    try:
        with caplog.at_level("INFO"):
            dl.download(url, str(path))
    finally:
        stop(server)
    assert path.read_bytes() == b"theirs" and connections == []
    assert "waiting for it" in caplog.text


def test_cancel_ends_the_wait_for_another_download(tmp_path):
    import comfy.model_management

    path = tmp_path / "model.safetensors"
    theirs = sys.modules["bc_packs_downloads"].locks.setdefault(os.path.realpath(path), threading.Lock())
    with theirs:
        comfy.model_management.interrupt_current_processing()
        with pytest.raises(comfy.model_management.InterruptProcessingException):
            dl.download("https://huggingface.co/x", str(path))
    assert not any(tmp_path.iterdir())


def test_a_refused_request_is_not_retried_and_leaves_no_model(tmp_path):
    class Missing(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Missing)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    path = tmp_path / "model.safetensors"
    (tmp_path / "model.safetensors.part").write_bytes(BODY[:1000])   # left by an earlier run
    try:
        with pytest.raises(RuntimeError, match="by hand"):
            dl.download(f"http://127.0.0.1:{server.server_address[1]}/model.safetensors", str(path))
        assert not path.exists()
    finally:
        stop(server)


def test_a_missing_file_is_fetched_from_its_repo(comfy_folders, monkeypatch):
    # the pack's repo by default; a model registered with its own repo (Sapiens2) from that one
    fetched = []
    monkeypatch.setattr(dl, "download", lambda url, path: fetched.append((url, path)))
    folder = comfy_folders / "models" / "detection"
    assert dl.detection_model_path("a.safetensors") == str(folder / "a.safetensors")
    dl.detection_model_path("b.safetensors", "beycanai/sapiens2-convrot")
    assert fetched == [
        ("https://huggingface.co/beycanai/utility-models/resolve/main/detection/a.safetensors", str(folder / "a.safetensors")),
        ("https://huggingface.co/beycanai/sapiens2-convrot/resolve/main/b.safetensors", str(folder / "b.safetensors")),
    ]


def test_a_missing_file_of_any_model_folder_lands_in_that_folder(comfy_folders, monkeypatch):
    # a file ComfyUI lists is used as it is; a missing one is fetched into models/<folder>
    fetched = []
    models = comfy_folders / "models"
    (models / "vae").mkdir(parents=True)
    (models / "vae" / "here.safetensors").write_bytes(b"")
    monkeypatch.setattr(dl, "download", lambda url, path: fetched.append((url, path)))
    assert dl.model_path("vae", "here.safetensors", "https://x/here") == str(models / "vae" / "here.safetensors")
    assert dl.model_path("latent_upscale_models", "lu.safetensors", "https://x/lu") == \
        str(models / "latent_upscale_models" / "lu.safetensors")
    assert (models / "latent_upscale_models").is_dir()
    assert fetched == [("https://x/lu", str(models / "latent_upscale_models" / "lu.safetensors"))]


def test_a_file_in_a_subfolder_lands_in_that_subfolder_of_its_model_folder(comfy_folders, monkeypatch):
    # model_file of a "/" name: fetched from the same path in the repo into that subfolder of models/<folder>, created
    # (models/diffusion_models, not core's first diffusion_models path, models/unet); found there afterwards
    fetched = []

    def fake_download(url, path):
        fetched.append((url, path))
        open(path, "wb").close()

    monkeypatch.setattr(dl, "download", fake_download)
    path = comfy_folders / "models" / "diffusion_models" / "sub" / "x.safetensors"
    assert dl.model_file("diffusion_models", "sub/x.safetensors", "beycanai/video-models") == str(path)
    assert dl.model_file("diffusion_models", "sub/x.safetensors", "beycanai/video-models") == str(path)
    assert fetched == [("https://huggingface.co/beycanai/video-models/resolve/main/diffusion_models/sub/x.safetensors",
                        str(path))]


def test_model_path_finds_a_file_in_any_path_of_its_folder_and_fetches_a_missing_one(comfy_folders, monkeypatch):
    """A file in a path mapped to the folder name is used where it is; a missing one is fetched from its
    URL into models/<folder>, which is created and registered."""
    fetched = []
    mapped = comfy_folders / "mapped"
    mapped.mkdir()
    (mapped / "have.safetensors").write_bytes(b"")
    monkeypatch.setitem(dl.folder_paths.folder_names_and_paths, "things", ([str(mapped)], set()))
    monkeypatch.setattr(dl, "download", lambda url, path: fetched.append((url, path)))
    assert dl.model_path("things", "have.safetensors", "https://x/have") == str(mapped / "have.safetensors")
    path = comfy_folders / "models" / "things" / "new.safetensors"
    assert dl.model_path("things", "new.safetensors", "https://x/new") == str(path)
    assert fetched == [("https://x/new", str(path))]
    assert path.parent.is_dir()
    assert dl.folder_paths.get_folder_paths("things") == [str(mapped), str(comfy_folders / "models" / "things")]


@pytest.mark.parametrize("name", ["../x.safetensors", "/etc/x.safetensors", "a/../../x.safetensors", ".."])
def test_a_name_that_leads_out_of_its_model_folder_is_refused(comfy_folders, monkeypatch, name):
    # a loader widget's value over a link or in an API prompt reaches model_path unchecked: refused before any
    # lookup or download; a name that stays inside the folder is looked up and fetched as before
    fetched = []
    monkeypatch.setattr(dl, "download", lambda url, path: fetched.append(url))
    with pytest.raises(ValueError, match=r"leads out of ComfyUI's models/things folder"):
        dl.model_path("things", name, "https://huggingface.co/x")
    dl.model_path("things", "sub/../y.safetensors", "https://x/y")
    assert fetched == ["https://x/y"]


def test_progress_log_steps_at_most_every_5_seconds_then_the_end_once(monkeypatch, caplog):
    """ProgressLog: no 0% line; a new 10% step logs once 5 s have passed since the previous line or the start; the end
    (downloaded == total) logs the size and the time once."""
    clock = [100.0]
    monkeypatch.setattr(dl.time, "monotonic", lambda: clock[0])
    progress = dl.ProgressLog("m.safetensors")
    total = 1000 * 10**6
    with caplog.at_level("INFO"):
        for t, done in ((100.5, 1), (102.0, 150), (105.5, 240), (106.0, 390), (111.0, 420), (111.5, 990)):
            clock[0] = t
            progress(done * 10**6, total)
        clock[0] = 112.0
        progress(total, total)
        progress(total, total)
    assert caplog.messages == ["[BCVideoNodes] m.safetensors 20% (240/1000 MB)",
                               "[BCVideoNodes] m.safetensors 40% (420/1000 MB)",
                               "[BCVideoNodes] m.safetensors downloaded: 1000 MB in 12.0 s"]


def test_progress_log_without_a_size_logs_only_the_end(monkeypatch, caplog):
    """A server that sends no Content-Length (total 0): no step lines; _fetch's last call gives the size."""
    clock = [0.0]
    monkeypatch.setattr(dl.time, "monotonic", lambda: clock[0])
    progress = dl.ProgressLog("m.safetensors")
    with caplog.at_level("INFO"):
        for t in (10.0, 20.0):
            clock[0] = t
            progress(int(t) * 10**6, 0)
        progress(30 * 10**6, 30 * 10**6)
    assert caplog.messages == ["[BCVideoNodes] m.safetensors downloaded: 30 MB in 20.0 s"]


# --- aria2 -------------------------------------------------------------------------------------------

SIZE = 64 << 20  # over dl.ARIA2_FROM


class Host:
    """A local server as Hugging Face is: /link redirects to /file?sig=<n>, a link of its own per request, which takes
    ranges. `slow` paces the first link's bytes; `expire` is the number of bytes aria2 gets from the first link before it is
    refused; `refuse` refuses aria2 outright."""

    def __init__(self):
        self.body, self.etag = random.Random(0).randbytes(SIZE), '"a"'
        self.slow, self.expire, self.refuse = False, None, False
        self.links, self.sent, self.aria2, self.plain = 0, 0, [], []  # the ranges each client asked the file for
        host = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def do_GET(self):
                host.answer(self)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/link"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def expired(self, link):
        return self.expire is not None and link == 1 and self.sent >= self.expire

    def answer(self, request):
        if request.path == "/link":
            self.links += 1
            return self.reply(request, 302, Location=f"/file?sig={self.links}")
        link = int(request.path.split("=")[1])
        aria2 = request.headers["User-Agent"].startswith("aria2")
        asked = request.headers.get("Range")
        (self.aria2 if aria2 else self.plain).append(asked)
        if aria2 and (self.refuse or self.expired(link)):
            return self.reply(request, 403)
        start, end = 0, SIZE
        if asked:
            first, last = asked.removeprefix("bytes=").split("-")
            start, end = int(first), int(last) + 1 if last else SIZE
            self.reply(request, 206, end - start, **{"Content-Range": f"bytes {start}-{end - 1}/{SIZE}"})
        else:
            self.reply(request, 200, SIZE)
        try:
            for at in range(start, end, 1 << 16):
                if aria2 and self.expired(link):
                    request.close_connection = True
                    return
                chunk = self.body[at:min(at + (1 << 16), end)]
                request.wfile.write(chunk)
                self.sent += len(chunk) if aria2 else 0
                if self.slow and link == 1:
                    time.sleep(0.02)
        except OSError:  # the client has closed
            request.close_connection = True

    def reply(self, request, status, length=0, **headers):
        request.send_response(status)
        for name, value in {"ETag": self.etag, "Content-Length": str(length), **headers}.items():
            request.send_header(name, value)
        request.end_headers()


@pytest.fixture
def host():
    server = Host()
    yield server
    stop(server.server)


@pytest.fixture
def no_aria2(monkeypatch):
    return lambda: monkeypatch.setattr(dl.shutil, "which", lambda name: None)


def cancelled(host, path, monkeypatch):
    """A download by aria2 that ComfyUI's Cancel stops after some bytes: the names of the files it leaves."""
    import comfy.model_management
    import comfy.utils

    def hook(value, total, preview, **kwargs):  # ComfyUI's own (main.py) raises this on Cancel
        if value > 4 << 20:
            raise comfy.model_management.InterruptProcessingException()

    host.slow = True
    with monkeypatch.context() as patched:
        patched.setattr(comfy.utils, "PROGRESS_BAR_HOOK", hook)
        with pytest.raises(comfy.model_management.InterruptProcessingException):
            dl.download(host.url, str(path))
    host.slow, host.sent = False, 0
    host.aria2.clear()
    return sorted(p.name for p in path.parent.iterdir())


def assert_downloaded(host, path):
    assert path.read_bytes() == host.body
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_aria2_fetches_a_large_file_in_pieces_and_moves_the_nodes_bar(host, tmp_path, monkeypatch):
    import comfy.utils

    bar = []
    monkeypatch.setattr(comfy.utils, "PROGRESS_BAR_HOOK", lambda value, total, *args, **kwargs: bar.append((value, total)))
    path = tmp_path / "m.safetensors"
    dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert any(r and not r.startswith("bytes=0-") for r in host.aria2)  # a connection from the middle of the file
    assert bar[-1] == (SIZE, SIZE)


def test_without_aria2_a_large_file_comes_over_one_connection(host, tmp_path, no_aria2):
    no_aria2()
    path = tmp_path / "m.safetensors"
    dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert host.plain == [None] and host.aria2 == []


def test_cancel_stops_aria2_and_the_next_run_goes_on_with_its_pieces(host, tmp_path, monkeypatch):
    path = tmp_path / "m.safetensors"
    left = cancelled(host, path, monkeypatch)
    # the pieces and aria2's control file, by the name ComfyUI-BCNodes goes on from too, and no .part
    assert left == ["m.safetensors.part.pieces-a", "m.safetensors.part.pieces-a.aria2"]
    dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert host.sent < SIZE


def test_the_plain_download_never_goes_on_from_aria2s_pieces(host, tmp_path, monkeypatch, no_aria2):
    path = tmp_path / "m.safetensors"
    cancelled(host, path, monkeypatch)
    no_aria2()
    host.plain.clear()
    dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert host.plain == [None]


def test_pieces_without_their_control_file_start_over(host, tmp_path, monkeypatch):
    path = tmp_path / "m.safetensors"
    cancelled(host, path, monkeypatch)
    for control in tmp_path.glob("*.aria2"):
        control.unlink()
    dl.download(host.url, str(path))
    assert_downloaded(host, path)


def test_pieces_of_a_file_changed_on_the_host_start_over(host, tmp_path, monkeypatch):
    path = tmp_path / "m.safetensors"
    cancelled(host, path, monkeypatch)
    host.body, host.etag = random.Random(1).randbytes(SIZE), '"b"'
    dl.download(host.url, str(path))
    assert_downloaded(host, path)


def test_a_link_that_runs_out_midway_is_asked_for_again(host, tmp_path):
    host.expire, host.slow = SIZE // 2, True  # paced: aria2 tells its progress once a second
    path = tmp_path / "m.safetensors"
    dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert host.links == 2 and host.sent >= SIZE  # aria2 got all of it


def test_a_file_aria2_is_refused_comes_over_one_connection(host, tmp_path, caplog):
    host.refuse = True
    path = tmp_path / "m.safetensors"
    with caplog.at_level("WARNING"):
        dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert host.aria2 and host.links == 2 and "aria2" in caplog.text


def test_pieces_aria2_is_refused_are_kept_and_the_error_says_where(host, tmp_path, monkeypatch):
    path = tmp_path / "m.safetensors"
    left = cancelled(host, path, monkeypatch)
    host.refuse = True
    with pytest.raises(RuntimeError, match=re.escape(left[0])):
        dl.download(host.url, str(path))
    host.refuse = False
    dl.download(host.url, str(path))
    assert_downloaded(host, path)
    assert host.sent < SIZE


def test_an_earlier_versions_file_is_used_where_it_is_and_the_new_one_wins(comfy_folders):
    """file_held: names[0] when none is there, the earlier file when only it is, names[0] once it is there too."""
    names = ("new_fp16.safetensors", "old_fp32.safetensors")
    folder = comfy_folders / "models" / "tts" / "engine" / "repo"
    folder.mkdir(parents=True)
    assert dl.file_held("tts", "engine/repo", names) == names[0]
    (folder / names[1]).write_bytes(b"")
    assert dl.file_held("tts", "engine/repo", names) == names[1]
    (folder / names[0]).write_bytes(b"")
    assert dl.file_held("tts", "engine/repo", names) == names[0]
