"""Load Video and Conform Video through ComfyUI's executor, in this process (the comfy_runtime fixture): validated and run
under inference mode as POST /prompt runs them. Their frames resize on a few threads (libs/resize.fit_each); what the
cache holds is, bit for bit, the frame-by-frame fit of every decoded frame, and the same prompt again is a cache hit."""
import numpy as np
import torch

from _prompt import N
from video_input_fakes import video, write_clip, yuv_frame

FRAMES = 3 * 8 + 5  # more frames than fit_each keeps in flight with 8 threads


def noise_clip(path, count, width=200, height=120):
    """A clip of `count` frames of random pixels: every resize differs from frame to frame."""
    rng = np.random.default_rng(0)
    frames = [yuv_frame(rng.integers(0, 256, (height, width), dtype=np.uint8),
                        rng.integers(0, 256, (height // 2, width // 2), dtype=np.uint8),
                        rng.integers(0, 256, (height // 2, width // 2), dtype=np.uint8)) for _ in range(count)]
    return write_clip(path, frames)


def test_load_and_conform_hold_the_frame_by_frame_fit(comfy_runtime, comfy_folders):
    path = noise_clip(comfy_folders / "input" / "noise.mkv", FRAMES)
    prompt = {"1": N("BCVLoadVideo", video="noise.mkv", model="Wan", resolution="480p", orientation="auto", force_fps="",
                     start_frame=1, frame_count="", precision="fp16"),
              "2": N("BCVConformVideo", images=["1", 0], fit="crop", method="lanczos"),
              "3": N("GetImageSize", image=["2", 0]), "4": N("PreviewAny", source=["3", 2])}
    ex, valid = comfy_runtime.run(prompt, None, {"client_id": "test"})
    assert valid[0], valid[1]
    assert ex.success, [m[1].get("exception_message") for m in ex.status_messages if m[0] == "execution_error"]
    loaded = ex.caches.outputs.get_local("1").outputs[0][0]
    conformed = ex.caches.outputs.get_local("2").outputs[0][0]

    # Load Video: Wan 480p of a 200x120 clip, landscape: 832x480; the clip's 29 frames cut to 4n+1 = 29
    source = video.probe(path)
    expected = torch.empty((FRAMES, 480, 832, 3), dtype=torch.float16)
    for pixels, positions in video.kept_frames(path, list(range(FRAMES)), source["frames"], to_end=True):
        video.fit(pixels, expected[positions[0]], "crop")
    assert loaded.dtype == torch.float16 and torch.equal(loaded, expected)
    # Conform Video: 832x480 to the nearest platform size, every frame from its float32 levels
    width, height = video.conform_size(832, 480)
    expected = torch.empty((FRAMES, height, width, 3), dtype=torch.float16)
    for index in range(FRAMES):
        video.fit(video.requantized(loaded[index]), expected[index], "crop", "lanczos")
    assert (width, height) != (832, 480) and torch.equal(conformed, expected)

    again, _ = comfy_runtime.run(prompt, ex, {"client_id": "test"})
    assert again.success and again.server.executed() == []  # a cache hit: nothing runs
