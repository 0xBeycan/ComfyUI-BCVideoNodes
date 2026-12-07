"""The worker process seen from ComfyUI: started with the venv's Python, spoken to in JSON lines
(models/step_audio_editx/worker.py has the protocol), stopped cleanly.

- Started without PYTHONPATH and PYTHONHOME, and on PyTorch's native allocator (`worker_env`), in the
  checkout's folder, in a process group of its own
  (POSIX), so a kill reaches the processes vLLM starts too, and whatever of the group outlives the
  worker is killed when it is closed.
- Two reader threads: stdout's lines (the replies) into a queue, so a reply is awaited with a
  timeout; stderr's lines (the worker's and its libraries' output) into ComfyUI's console, with the
  last TAIL_LINES kept for the error a crash raises.
- A request that gets no reply within its timeout kills the worker; a worker that exits mid-request
  raises with its exit code and its last lines. Either way the session is dead (alive() False) and
  its owner starts a new one.
"""
import collections
import json
import os
import queue
import signal
import subprocess
import threading

from ...libs import log
from .worker import PROTOCOL

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
# the worker's last stderr lines an error quotes
TAIL_LINES = 40
# how long a quit request, then a terminate, may take before the next step of the shutdown
QUIT_TIMEOUT_S = 30.0
TERMINATE_TIMEOUT_S = 10.0
# the environment variables the worker never inherits: they would put ComfyUI's modules on its path
DROPPED_ENV = ("PYTHONPATH", "PYTHONHOME")
# PyTorch's allocator settings, and the entry the worker never inherits from them: ComfyUI runs on cudaMallocAsync
# (its cuda_malloc.py adds the entry to PYTORCH_CUDA_ALLOC_CONF by default), under which vLLM's CUDA graph capture
# fails ("Attempting uncaptured free of a captured allocation", then CUDA error: invalid argument)
ALLOC_CONF_ENV = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
ASYNC_BACKEND = "backend:cudaMallocAsync"

_EOF = None


class WorkerError(RuntimeError):
    """The worker could not be started, failed a request, stopped answering or exited."""


def worker_env(environ):
    """The worker's environment: `environ` without DROPPED_ENV, and without ASYNC_BACKEND in the allocator
    settings (a setting left empty is dropped; the others stay as they are)."""
    env = {key: value for key, value in environ.items() if key not in DROPPED_ENV}
    for name in ALLOC_CONF_ENV:
        if name in env:
            kept = [entry for entry in env[name].split(",") if "".join(entry.split()) != ASYNC_BACKEND]
            if kept:
                env[name] = ",".join(kept)
            else:
                del env[name]
    return env


class Session:
    """One worker process: `python worker.py --repo <repo>`, run in `repo`. `name` names it in
    log lines and errors."""

    def __init__(self, name, python, repo, worker=WORKER):
        self.name = name
        self.command = [python, worker, "--repo", repo]
        self.repo = repo
        self.process = None
        self.replies = queue.Queue()
        self.tail = collections.deque(maxlen=TAIL_LINES)
        self.log_reader = None
        self.next_id = 0

    def start(self, timeout_s):
        """Starts the worker and waits for its ready line; returns it."""
        env = worker_env(os.environ)
        try:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, cwd=self.repo, env=env,
                                            start_new_session=os.name == "posix")
        except OSError as error:
            raise WorkerError(f"{self.name}: cannot start {self.command[0]!r} in {self.repo!r} ({error}).") from error
        threading.Thread(target=self._read_replies, name=f"{self.name} replies", daemon=True).start()
        self.log_reader = threading.Thread(target=self._read_log, name=f"{self.name} log", daemon=True)
        self.log_reader.start()
        ready = self._receive(None, "start", timeout_s)
        if ready.get("event") != "ready" or ready.get("protocol") != PROTOCOL:
            self.kill()
            raise WorkerError(f"{self.name}: the worker started with {ready!r}, expected protocol {PROTOCOL}: "
                              f"{WORKER} and the running code differ; restart ComfyUI.")
        return ready

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def request(self, op, timeout_s, **fields):
        """Sends the request `op` with `fields`; returns the worker's reply. Raises WorkerError when it
        replies with an error (the worker keeps running), and when it gives no reply within
        `timeout_s` seconds or exits (the worker is gone)."""
        self.next_id += 1
        line = json.dumps({"id": self.next_id, "op": op, **fields}) + "\n"
        assert self.process is not None and self.process.stdin is not None  # start() opened it with a stdin pipe
        try:
            self.process.stdin.write(line.encode("utf-8"))
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            raise self._exited(op) from None
        reply = self._receive(self.next_id, op, timeout_s)
        if not reply.get("ok"):
            raise WorkerError(f"{self.name}: {op} failed: {reply.get('error')} (the worker's traceback is in the "
                              f"console above).")
        return reply

    def stop(self):
        """Asks the worker to quit; terminates it, then kills it, when it does not. Idempotent."""
        if self.process is None:
            return
        if self.alive():
            try:
                self.request("quit", QUIT_TIMEOUT_S)
                self.process.wait(timeout=QUIT_TIMEOUT_S)
            except (WorkerError, subprocess.TimeoutExpired) as error:
                log.warning(f"{self.name} did not quit ({error}); terminating it")
                self._signal(signal.SIGTERM)
                try:
                    self.process.wait(timeout=TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    self.kill()
        self._close()

    def kill(self):
        """Kills the worker and the processes it started, at once. Idempotent."""
        if self.process is None:
            return
        if self.alive():
            self._signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
            self.process.wait()
        self._close()

    def _signal(self, sig):
        assert self.process is not None  # stop() and kill() return first when the worker never started
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, sig)
            else:
                self.process.send_signal(sig)
        except ProcessLookupError:
            pass

    def _close(self):
        """Once the worker has exited: closes its stdin (its stdout and stderr are closed by their
        readers at their end), kills what is left of its process group (vLLM's engine process can
        outlive a worker that crashed or was killed, holding its VRAM, and its stderr open), and waits
        for the log reader to have read the worker's last lines."""
        # start() opened the worker with a stdin pipe and started the log reader
        assert self.process is not None and self.process.stdin is not None and self.log_reader is not None
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if os.name == "posix":
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.log_reader.join(timeout=TERMINATE_TIMEOUT_S)

    def _read_replies(self):
        assert self.process is not None and self.process.stdout is not None  # start() opened it with a stdout pipe
        with self.process.stdout as stream:
            for raw in iter(stream.readline, b""):
                self.replies.put(raw.decode("utf-8", errors="replace").strip())
        self.replies.put(_EOF)

    def _read_log(self):
        assert self.process is not None and self.process.stderr is not None  # start() opened it with a stderr pipe
        with self.process.stderr as stream:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                self.tail.append(line)
                log.info(f"{self.name}: {line}")

    def _receive(self, request_id, op, timeout_s):
        try:
            line = self.replies.get(timeout=timeout_s)
        except queue.Empty:
            self.kill()
            raise WorkerError(f"{self.name}: no answer to {op} within {timeout_s:g} s; the worker was stopped and "
                              f"starts again on the next run.{self._last_lines()}") from None
        if line is _EOF:
            raise self._exited(op)
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            reply = None
        if not isinstance(reply, dict) or reply.get("id") != request_id:
            self.kill()
            raise WorkerError(f"{self.name}: the worker answered {op} with {line[:200]!r}, which is not its reply; "
                              f"the worker was stopped.{self._last_lines()}")
        return reply

    def _exited(self, op):
        """The error of a worker that exited during `op`, once its last output is read."""
        assert self.process is not None  # only a started worker can exit
        try:
            code = self.process.wait(timeout=TERMINATE_TIMEOUT_S)
        except subprocess.TimeoutExpired:  # it closed its stdout but did not exit
            self.kill()
            code = self.process.returncode
        self._close()
        return WorkerError(f"{self.name}: the worker exited with code {code} during {op}.{self._last_lines()}")

    def _last_lines(self):
        return ("\nIts last lines:\n" + "\n".join(self.tail)) if self.tail else ""
