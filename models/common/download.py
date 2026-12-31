"""Model download on first use, from the owner's beycanai Hugging Face repositories: a file missing from its
ComfyUI model folder is fetched into it (the pose loader's and SAM 3.1 Multiplex's models, Kandinsky Video
Upscale's, and the files no core loader reads: the Wan S2V module, the Stand-In weights, CoInteract's
checkpoints and audio encoder, HunyuanVideo-Foley's, the separators'), and so are the missing files of a
model folder (model_dir: the speech engines', RVC's base models, HunyuanVideo-Foley's encoders)."""
import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request

import folder_paths

from ...libs import log

# The hosts the models are downloaded from (docs/process/security.md, Untrusted input): a URL's parsed host, and the
# host of every redirect it follows, is one of them or a subdomain of one; huggingface.co redirects a file to its CDN
# on hf.co.
# The pack sends no token.
HOSTS = ("huggingface.co", "hf.co")


def listed(url):
    """True when the host of `url` is one of HOSTS or a subdomain of one."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return any(host == domain or host.endswith("." + domain) for domain in HOSTS)


class _ListedRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to a listed host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not listed(newurl):
            fp.close()  # the redirect answer is not followed: its connection is closed here, not left to the collector
            raise ValueError(f"{req.full_url} redirects to {newurl}, which is not on a host the pack downloads from "
                             f"({', '.join(HOSTS)}).")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def repo_url(repo):
    """The URL prefix of the files of the Hugging Face repository `repo`."""
    return f"https://huggingface.co/{repo}/resolve/main/"


# The detection and pose models the pack converts are fetched from here (the detection folder
# of beycanai/utility-models), as the safetensors file scripts/convert_models.py writes; a model
# registered with its own repo (models/common/registry.py Entry.repo: Sapiens2) is fetched from
# the top of that one.
MODEL_URL = repo_url("beycanai/utility-models") + "detection/"

# The beycanai repositories of the other models the pack downloads, each in the layout of ComfyUI's models folder
# (model_dir): the speech engines', RVC's and the separators' files; the video models' and their encoders' files.
TTS_MODELS = "beycanai/tts-models"
VIDEO_MODELS = "beycanai/video-models"

# The models live in ComfyUI's own models/detection folder.
DETECTION_FOLDER = "detection"
_detection_path = os.path.join(folder_paths.models_dir, DETECTION_FOLDER)
folder_paths.add_model_folder_path(DETECTION_FOLDER, _detection_path)


# A cut connection is resumed from the bytes already on disk this many times before giving up
# (the Mac's connection to the HF CDN dropped the 1.27 GB ViTPose every 100-200 MB).
ATTEMPTS = 5
RETRY_WAIT = 2.0  # seconds between attempts

# A file of this size or more is fetched by aria2 where aria2c is installed, over this many connections; a smaller one
# it would not split either (its pieces are at least 20 MiB).
ARIA2_FROM = 40 << 20
ARIA2_CONNECTIONS = 8
# One lock per file (its real path) while it downloads, ComfyUI-BCNodes' downloads too: it downloads some of the same
# files, and finds these locks in sys.modules.
_WRITERS = sys.modules.setdefault("bc_packs_downloads", types.ModuleType("bc_packs_downloads")).__dict__.setdefault("locks", {})
_ARIA2_PROGRESS = re.compile(r"\[#\w+ (\d+)B?/\d+B?\b")


def _part_size(part):
    """The bytes a previous attempt left in `part`, 0 when there is none."""
    return os.path.getsize(part) if os.path.exists(part) else 0


def _pieces(part):
    """The files aria2 left unfinished for `part` (_aria2), their control files included."""
    return glob.glob(glob.escape(part) + ".pieces-*")


class ProgressLog:
    """A download's console progress, called as _fetch(..., progress) calls it (the bytes so far, the whole file's
    size, 0 when the server sends none): a line at a new 10% step once EVERY seconds have passed since the previous
    line (or the start), so a file that comes in a few seconds gets none and a slow one at most ten; no 0% line (the
    start line names the download). The end (downloaded == total) logs the size and the time once. The same lines
    as ComfyUI-BCNodes' downloads."""

    EVERY = 5.0

    def __init__(self, name):
        self.name = name
        self.start = self.last = time.monotonic()
        self.step, self.done = 0, False

    def __call__(self, downloaded, total):
        now = time.monotonic()
        if total and downloaded >= total:
            if not self.done:
                self.done = True
                log.info(f"{self.name} downloaded: {total / 1e6:.0f} MB in {now - self.start:.1f} s")
            return
        step = int(10 * downloaded / total) if total else 0
        if step > self.step and now - self.last >= self.EVERY:
            self.step, self.last = step, now
            log.info(f"{self.name} {step * 10}% ({downloaded / 1e6:.0f}/{total / 1e6:.0f} MB)")


def _aria2(program, link, part, etag, report):
    """aria2's download of `link`, the address a listed host answered with, into `part`: True when it is whole, False
    when aria2 fetched nothing, so the plain download takes over, an IOError when it stopped after some. aria2 fills
    the file in pieces, so until it is whole it has a name of its own (ComfyUI-BCNodes' name for it too), which the
    plain download never goes on from; the ETag in it keeps the pieces of a file that changed on the host apart. The
    next call goes on with them."""
    folder, name = os.path.split(f"{part}.pieces-{re.sub(r'[^0-9A-Za-z]', '', etag)}")
    pieces = os.path.join(folder, name)
    kept = os.path.exists(pieces)
    command = [program, "--no-conf=true", "--no-netrc=true", "--follow-torrent=false", "--follow-metalink=false",
               f"--dir={folder}", f"--out={name}", "--file-allocation=none", "--auto-file-renaming=false",
               "--allow-overwrite=true",  # pieces without their control file: from the start
               f"--split={ARIA2_CONNECTIONS}", f"--max-connection-per-server={ARIA2_CONNECTIONS}",
               f"--stop-with-process={os.getpid()}", "--human-readable=false", "--summary-interval=0",
               "--download-result=hide", "--console-log-level=error",
               "--stderr=true",  # into a pipe, its stdout holds the progress lines back until it ends
               link]
    done = 0
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:  # its progress line, once a second
                found = _ARIA2_PROGRESS.search(line)
                if found:
                    done = int(found[1])
                    report(done)
        except BaseException:  # ComfyUI's Cancel, from the progress bar
            process.terminate()  # it writes its control file, then ends
            raise
    if process.returncode == 0:
        os.replace(pieces, part)
        return True
    if not (kept or done):
        log.warning(f"aria2 could not download {os.path.basename(part).removesuffix('.part')} (exit code "
                    f"{process.returncode}); downloading it over one connection")
        return False
    raise IOError(f"aria2 stopped with exit code {process.returncode}")


def _fetch(url, part, progress, aria2=None):
    """One attempt: continue `part` from its size with a Range request, or start it over when
    the server answers with the whole file, reporting to `progress` (a ProgressLog) and to the
    node's progress bar. A large file not started yet goes to `aria2` (aria2c's path, None
    without it). Raises when the connection closes early."""
    from comfy.utils import ProgressBar
    have = _part_size(part)
    headers = {"User-Agent": "ComfyUI-BCVideoNodes"}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.build_opener(_ListedRedirects).open(request, timeout=60) as response:
        length = int(response.headers.get("Content-Length") or 0)
        if have and response.status == 206:
            # "bytes <from>-<to>/<size>"; the size is the whole file's
            size = response.headers.get("Content-Range", "").rpartition("/")[2]
            total = int(size) if size.isdigit() else (have + length if length else 0)
        else:
            # the server ignored the range (or there was nothing to resume): start over
            have, total = 0, length
        comfy_pbar = ProgressBar(total) if total else None

        def report(done):
            if comfy_pbar is not None:
                comfy_pbar.update_absolute(done)
            if done < total:  # the end is reported once it is checked, below
                progress(done, total)

        if aria2 and not have and total >= ARIA2_FROM:
            response.close()
            if not _aria2(aria2, response.url, part, response.headers.get("ETag") or "", report):
                return _fetch(url, part, progress)
            done = os.path.getsize(part)
            report(done)
        else:
            done = have
            with open(part, "ab" if have else "wb") as out:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    out.write(chunk)
                    done += len(chunk)
                    report(done)
        # read() returns b"" when the server closes the connection early, so the loop
        # above ends normally on a cut download; only the length tells
        if total and done != total:
            raise IOError(f"the connection closed after {done} of {total} bytes")
        progress(done, total or done)


def download(url, path):
    """_download, by one thread at a time per file: a file another one is downloading (ComfyUI-BCNodes' downloader)
    is waited for, and is then there."""
    import comfy.model_management

    lock = _WRITERS.setdefault(os.path.realpath(path), threading.Lock())
    if not lock.acquire(blocking=False):
        log.info(f"{os.path.basename(path)} is being downloaded already: waiting for it")
        while not lock.acquire(timeout=0.5):
            comfy.model_management.throw_exception_if_processing_interrupted()
    try:
        if not os.path.isfile(path):
            _download(url, path)
    finally:
        lock.release()


def _download(url, path):
    """Stream `url` to `path` through a .part file, so an interrupted download never leaves
    a truncated model behind, with aria2 where it is installed (_aria2). A cut connection is
    resumed where it stopped, ATTEMPTS times;
    after that the error says where to put the file by hand, and the .part stays for the
    next run to continue from."""
    if not listed(url):
        raise ValueError(f"{url} is not on a host the pack downloads from ({', '.join(HOSTS)}).")
    name = os.path.basename(path)
    part = path + ".part"
    log.info(f"downloading {name} from {url}" + (" (resuming)" if os.path.exists(part) or _pieces(part) else ""))
    progress = ProgressLog(name)
    aria2 = shutil.which("aria2c")
    error = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            _fetch(url, part, progress, aria2)
            error = None
            break
        except urllib.error.HTTPError as e:
            error = e
            e.close()  # the error is the server's answer, still open: only its code and message are kept
            if e.code == 416 and os.path.exists(part):
                # the range starts past the end: the .part is not a prefix of this file
                os.remove(part)
            elif 400 <= e.code < 500 and e.code not in (408, 416, 429):
                break  # a wrong URL or a refused request does not get better by retrying
        except ValueError as e:
            error = e
            break  # a redirect off the listed hosts, or an answer that is not a download, is not retried
        except Exception as e:
            error = e
        if attempt < ATTEMPTS:
            log.info(f"{name}: attempt {attempt} of {ATTEMPTS} stopped ({error}); retrying from where it stopped")
            time.sleep(RETRY_WAIT)
    if error is not None:
        kept = [part] if _part_size(part) else [p for p in _pieces(part) if not p.endswith(".aria2")]
        raise RuntimeError(
            f"Could not download {name} ({error}). Download it by hand from {url} and put it in "
            f"{os.path.dirname(path)} as {name}."
            + (f" What was fetched so far is kept in {kept[0]}; running again continues from there." if kept else "")
        ) from error
    os.replace(part, path)
    for left in _pieces(part):  # of an earlier file, or of this one when the plain download finished it
        os.remove(left)


def model_path(folder, filename, url):
    """Full path of `filename` (a file name, or a "/" path inside the folder) in models/<folder> or any other path of
    the model folder `folder` (extra_model_paths.yaml included); when it is in none, downloaded from `url` into
    models/<folder> first (the folder registered, the file's own folder created)."""
    from .folders import find_in_folder, model_folder

    found = find_in_folder(folder, filename)
    if found:
        return found
    path = os.path.normpath(os.path.join(model_folder(folder), filename))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    download(url, path)
    return path


def model_file(folder, name, repo):
    """model_path of the file `name` (a "/" path for a file in a subfolder) of the model folder `folder`, downloaded
    from `<folder>/<name>` of the Hugging Face repository `repo` (a beycanai repository, in ComfyUI's models/ layout)
    when it is in none of its folders: the same path under models/ as in the repository."""
    return model_path(folder, name, f"{repo_url(repo)}{folder}/{name}")


def file_held(folder, path, names):
    """The file of `names` (one model's, the one the pack downloads first, then its earlier copies: larger, the same
    model) to load from the folder `path` ("" for the model folder itself) of the model folder `folder`: the first one
    that is there, so a copy already downloaded is not downloaded again; names[0] when none is."""
    from .folders import model_folder

    model_folder(folder)
    roots = folder_paths.get_folder_paths(folder)
    return next((name for name in names if any(os.path.isfile(os.path.join(root, path, name)) for root in roots)),
                names[0])


def model_dir(folder, path, files, repo):
    """The folder `path` (a "/" path) of the model folder `folder` holding every file of `files` (paths inside
    it): the first of ComfyUI's `folder` folders (models/<folder> and the extra model paths) where it does;
    otherwise `path` in the first of those folders, its missing files downloaded from `<folder>/<path>/` of
    the Hugging Face repository `repo` (a beycanai repository holds its files in ComfyUI's models/ layout), in
    their order."""
    from .folders import model_folder

    model_folder(folder)
    roots = folder_paths.get_folder_paths(folder)
    for root in roots:
        local = os.path.join(root, path)
        if all(os.path.isfile(os.path.join(local, name)) for name in files):
            return local
    local = os.path.join(roots[0], path)
    for name in files:
        target = os.path.join(local, name)
        if not os.path.isfile(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            download(f"{repo_url(repo)}{folder}/{path}/{name}", target)
    return local


def detection_model_path(filename, repo=None):
    """Full path of `filename` in models/detection, downloaded from the Hugging Face repository
    `repo` (None: the pack's own, MODEL_URL) first when it is not there."""
    return model_path(DETECTION_FOLDER, filename, (MODEL_URL if repo is None else repo_url(repo)) + filename)
