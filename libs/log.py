"""Console logging for the preprocess: one line when a step ends with its duration and what
it produced (and one when it starts, should it run long), all under ComfyUI's own logging
(so they show up in the ComfyUI console and log file with the usual [INFO] prefix), and the
frame ranges these lines and the guard reports name frames by. The long-video sampler's
lines beside its progress bar (active_bar, log_beside_bar) are here too."""
import logging
import threading
import time
from contextlib import contextmanager

_log = logging.getLogger("BCVideoNodes")
PREFIX = "[BCVideoNodes]"
# A step still running after this many seconds says so in a start line; one that ends sooner
# gets its closing line alone, which names it too.
ANNOUNCE_AFTER = 5.0


def debug(message):
    _log.debug(f"{PREFIX} {message}")


def info(message):
    _log.info(f"{PREFIX} {message}")


def warning(message):
    _log.warning(f"{PREFIX} {message}")


def _span(start, end):
    """One run of `frame_ranges`: '1-3', or '7' when it is one frame."""
    return f"{start}-{end}" if end > start else str(start)


def frame_ranges(frames):
    """[1, 2, 3, 7, 9, 10] -> '1-3, 7, 9-10'"""
    out, start, prev = [], None, None
    for f in frames:
        if prev is None:
            start = prev = f
        elif f == prev + 1:
            prev = f
        else:
            out.append(_span(start, prev))
            start = prev = f
    if start is not None:
        out.append(_span(start, prev))
    return ", ".join(out)


@contextmanager
def step(name, result=None):
    """Logs `name: done in Ns` (or `failed after`) when left, and `name ...` once the step
    has run ANNOUNCE_AFTER seconds, so a long step says what runs. `result` is a dict the
    step can fill in; its items are appended to the closing line."""
    announce = threading.Timer(ANNOUNCE_AFTER, info, (f"{name} ...",))
    announce.daemon = True
    announce.start()
    t0 = time.perf_counter()
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        announce.cancel()
        seconds = time.perf_counter() - t0
        details = ", ".join(f"{k} {v}" for k, v in (result or {}).items())
        info(f"{name}: {'failed after' if failed else 'done in'} {seconds:.1f}s" + (f" ({details})" if details else ""))


# The long-video sampler's console lines go to the root logger, beside the tqdm bar the
# sampler is driving; kept apart from the [BCVideoNodes] lines above.
def active_bar(total_steps):
    """The console tqdm bar the k-diffusion sampler is driving right now.

    It is created inside the sampler loop, so the only handle is tqdm's own
    registry of live bars; match on the step count. None when tqdm is not
    installed or the bar is disabled."""
    try:
        from tqdm import tqdm
        bars = list(tqdm._instances)
    except (ImportError, AttributeError):
        return None
    for bar in bars:
        if getattr(bar, "total", None) == total_steps and not getattr(bar, "disable", False):
            return bar
    return None


def log_beside_bar(message, *args):
    """logging.info that does not tear through a live tqdm bar: the bar is
    cleared, the line printed, the bar redrawn on its next update."""
    try:
        from tqdm import tqdm
        context = tqdm.external_write_mode()
    except ImportError:
        logging.info(message, *args)
        return
    with context:
        logging.info(message, *args)
