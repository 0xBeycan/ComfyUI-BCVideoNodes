"""pipelines/video_input.py: Load Video end to end on small lossless clips (the frames it keeps,
4n+1 and model None's every frame, the orientation and size, resolution source, the audio range,
video_info, every error, precision fp16: the float32 frames kept exactly, a variable frame rate:
its frames, audio and preview), the load again when
the decoder disagrees with the container's count, Load Reference Image and Conform Video (a
float16 clip resized from its float32 levels, a frame at a time)."""
import numpy as np
import pytest
import torch

from video_input_fakes import (VFR_PTS, grey_clip, grey_index, levels, ramp_audio, record_reads, video, write_clip,
                               yuv_frame)


def load(path, model="Wan", resolution="480p", orientation="auto", force_fps="", start_frame=1, frame_count="",
         precision="fp32", fps_mode="exact"):
    # fps_mode exact unless a test says otherwise: force_fps as the loaded rate exactly
    return video.load_video(str(path), model, resolution, orientation, force_fps, start_frame, frame_count, precision,
                            fps_mode)


def frame_indices(images):
    """The grey clip's frame index of every loaded frame (a flat frame stays flat through lanczos)."""
    return [grey_index(float(frame[0, 0, 0])) for frame in images]


# --- frames ---------------------------------------------------------------------------------------

def test_every_frame_cut_to_4n_plus_1(tmp_path):
    images, _, info = load(grey_clip(tmp_path / "clip.mkv", 30))
    assert frame_indices(images) == list(range(29))  # 30 -> 29 = 4 * 7 + 1
    assert images.dtype == torch.float32 and images.is_contiguous()


def test_start_frame_and_frame_count(tmp_path):
    images, _, _ = load(grey_clip(tmp_path / "clip.mkv", 30), start_frame=5, frame_count="11")
    assert frame_indices(images) == list(range(4, 13))  # 11 -> 9 frames from frame 5 (index 4)


@pytest.mark.parametrize("rate, force, expected", [
    (30, "24", [0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20]),
    (60, "30", [0, 2, 4, 6, 8, 10, 12, 14, 16]),
    (30000 / 1001, "24", [0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20]),
])
def test_force_fps_keeps_the_frames_of_its_time_grid(tmp_path, rate, force, expected):
    from fractions import Fraction

    path = grey_clip(tmp_path / "clip.mkv", 22 if rate != 60 else 18, Fraction(rate).limit_denominator(1001))
    images, _, info = load(path, force_fps=force)
    assert frame_indices(images) == expected  # 17 and 9 kept: already 4n + 1
    assert info["loaded_fps"] == float(force) and info["source_fps"] == pytest.approx(rate)


def test_errors_say_what_to_change(tmp_path):
    path = grey_clip(tmp_path / "clip.mkv", 30)
    cases = [
        ({"force_fps": "fast"}, "force_fps must be empty (the source frame rate) or a number above 0, such as 24 or "
                                "29.97; got 'fast'."),
        ({"force_fps": "0"}, "force_fps must be empty"),
        ({"force_fps": "-24"}, "force_fps must be empty"),
        ({"frame_count": "0"}, "frame_count must be empty (every frame from start_frame on) or a whole number of at "
                               "least 1; got '0'."),
        ({"frame_count": "2.5"}, "frame_count must be empty"),
        ({"start_frame": 31}, "start_frame 31 is past the end of the video: it has 30 frames. Set start_frame to 30 or "
                              "less."),
        ({"start_frame": 25, "frame_count": "10"}, "start_frame 25 with frame_count 10 ends at frame 34, past the "
                                                   "video's 30 frames. Set frame_count to 6 or less, or start earlier."),
        # counted after force_fps: 30 frames at 30 fps are 24 frames at 24 fps
        ({"force_fps": "24", "start_frame": 25}, "start_frame 25 is past the end of the video: it has 24 frames at "
                                                 "force_fps 24. Set start_frame to 24 or less."),
        ({"start_frame": 0}, "start_frame must be 1 or more (the first frame is 1); got 0."),
        ({"resolution": "704p"}, "resolution '704p' does not belong to model Wan; pick one of 480p, 720p, source."),
        ({"model": "None", "resolution": "512p"}, "resolution '512p' does not belong to model None; pick one of 480p, "
                                                  "720p, 1080p, source."),
        ({"precision": "fp8"}, "precision must be one of fp32, fp16; got 'fp8'."),
        ({"fps_mode": "min"}, "fps_mode must be one of exact, max; got 'min'."),
    ]
    for widgets, message in cases:
        with pytest.raises(ValueError) as error:
            load(path, **widgets)
        assert str(error.value).startswith(message), widgets


@pytest.mark.parametrize("rate, frames, force, expected", [
    (16, 5, "32", [0, 1, 1, 2, 2, 3, 3, 4, 4]),
    (24, 12, "30", [0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 9, 10]),  # 14 on the grid, cut to 13
    (30, 5, "60", [0, 1, 1, 2, 2, 3, 3, 4, 4]),
])
def test_force_fps_above_the_source_rate_repeats_real_frames(tmp_path, monkeypatch, rate, frames, force, expected):
    # the output batch is allocated once, at its final count; a repeat is a copy of the real frame in it
    allocated, allocate = [], torch.empty

    def recording(*shape, **kwargs):
        allocated.append(tuple(shape[0]) if len(shape) == 1 else shape)
        return allocate(*shape, **kwargs)

    monkeypatch.setattr(torch, "empty", recording)
    images, _, info = load(grey_clip(tmp_path / "clip.mkv", frames, rate), force_fps=force)
    assert frame_indices(images) == expected
    assert allocated == [(len(expected), 480, 832, 3)]
    for position in range(1, len(expected)):
        if expected[position] == expected[position - 1]:
            assert torch.equal(images[position], images[position - 1])
    assert info["loaded_fps"] == float(force) and info["loaded_frame_count"] == len(expected)
    assert info["loaded_duration"] == pytest.approx(len(expected) / float(force))


@pytest.mark.parametrize("rate, frames, force, expected, loaded", [
    (30, 9, "30", list(range(9)), 30.0),
    (30000 / 1001, 9, "30", list(range(9)), 30.0),  # 30, not the video's 29.97
    # a hair below the video's rate: 29.97 exactly, its grid drops frame 1 (10 -> 9 frames)
    (30000 / 1001, 10, "29.97", [0, 2, 3, 4, 5, 6, 7, 8, 9], 29.97),
    (30000 / 1001, 9, "", list(range(9)), None),  # empty: the video's own rate, as it is
])
def test_a_typed_force_fps_is_the_loaded_rate_exactly(tmp_path, rate, frames, force, expected, loaded):
    from fractions import Fraction

    path = grey_clip(tmp_path / "clip.mkv", frames, Fraction(rate).limit_denominator(1001))
    images, _, info = load(path, force_fps=force)
    assert frame_indices(images) == expected
    assert info["loaded_fps"] == (info["source_fps"] if loaded is None else loaded)
    assert info["source_fps"] == pytest.approx(rate, abs=1e-9)


@pytest.mark.parametrize("rate, frames, force, expected, loaded", [
    (16, 9, "30", list(range(9)), None),  # slower than force_fps: its own rate, no repeated frame
    (24, 9, "30", list(range(9)), None),
    (30, 9, "30", list(range(9)), None),  # equal: every frame, at its own rate
    (30000 / 1001, 9, "30", list(range(9)), None),  # 29.97 stays 29.97
    (60, 18, "30", [0, 2, 4, 6, 8, 10, 12, 14, 16], 30.0),  # faster: brought down to force_fps, as exact does
    (30, 22, "24", [0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20], 24.0),
    (16, 9, "", list(range(9)), None),  # empty: the video's own rate
])
def test_fps_mode_max_caps_the_rate_at_force_fps(tmp_path, rate, frames, force, expected, loaded):
    from fractions import Fraction

    path = grey_clip(tmp_path / "clip.mkv", frames, Fraction(rate).limit_denominator(1001))
    images, _, info = load(path, force_fps=force, fps_mode="max")
    assert frame_indices(images) == expected
    assert info["loaded_fps"] == (info["source_fps"] if loaded is None else loaded)
    assert info["source_fps"] == pytest.approx(rate, abs=1e-9)
    assert info["loaded_frame_count"] == len(expected)
    assert info["loaded_duration"] == pytest.approx(len(expected) / info["loaded_fps"])


def test_fps_mode_exact_repeats_frames_above_the_source_rate(tmp_path):
    # the same 16 fps clip and force_fps 32: exact repeats real frames, max keeps the clip's own 16
    path = grey_clip(tmp_path / "clip.mkv", 5, 16)
    images, _, info = load(path, force_fps="32", fps_mode="exact")
    assert frame_indices(images) == [0, 1, 1, 2, 2, 3, 3, 4, 4] and info["loaded_fps"] == 32.0
    images, _, info = load(path, force_fps="32", fps_mode="max")
    assert frame_indices(images) == [0, 1, 2, 3, 4] and info["loaded_fps"] == 16.0


def test_the_default_fps_mode_is_max(tmp_path):
    path = grey_clip(tmp_path / "clip.mkv", 5, 16)
    images, _, info = video.load_video(str(path), "Wan", "480p", "auto", "32", 1, "", "fp32")
    assert frame_indices(images) == [0, 1, 2, 3, 4] and info["loaded_fps"] == 16.0


def test_audio_with_fps_mode_max_spans_the_frames_at_the_sources_rate(tmp_path):
    # a 24 fps clip with force_fps 30 at max: the audio of frames 3-11 at 24 fps, from 2 / 24 s
    samples, rate = ramp_audio(1.0)
    path = grey_clip(tmp_path / "clip.mkv", 24, 24, audio=(samples, rate))
    _, audio, info = load(path, force_fps="30", start_frame=3, frame_count="9", fps_mode="max")
    assert info["loaded_fps"] == 24.0  # 9 frames of 1 / 24 s from 2 / 24 s: samples 4000 to 22000
    assert np.array_equal(audio["waveform"][0].numpy(), (samples[:, 4000:4000 + 18000] / 32768).astype(np.float32))


def test_the_spec_range_example():
    # 200 frames: start 100 + count 50 is valid, start 180 + count 50 is not
    kept = list(range(200))
    assert video.loaded_frames(kept, 100, 50, 4) == list(range(99, 148))  # 50 -> 49
    with pytest.raises(ValueError, match="ends at frame 229, past the video's 200 frames"):
        video.loaded_frames(kept, 180, 50, 4)


@pytest.mark.parametrize("count, loaded", [(1, 1), (4, 1), (5, 5), (8, 5), (9, 9), (80, 77), (81, 81)])
def test_4n_plus_1_counts(count, loaded):
    assert len(video.loaded_frames(list(range(100)), 1, count, 4)) == loaded


@pytest.mark.parametrize("widgets, expected", [
    ({}, list(range(30))),                                       # 30 frames: no cut to 29
    ({"start_frame": 5, "frame_count": "10"}, list(range(4, 14))),  # 10 frames: no cut to 9
    ({"force_fps": "24", "frame_count": "6"}, [0, 2, 3, 4, 5, 7]),  # after force_fps as with Wan, no cut to 5
    ({"resolution": "source", "frame_count": "2"}, [0, 1]),
])
def test_model_none_keeps_every_frame_of_the_range(tmp_path, widgets, expected):
    images, _, info = load(grey_clip(tmp_path / "clip.mkv", 30), **{"model": "None", "resolution": "480p", **widgets})
    assert frame_indices(images) == expected
    assert info["model"] == "None" and info["loaded_frame_count"] == len(expected)


# --- size and orientation -------------------------------------------------------------------------

@pytest.mark.parametrize("width, height, orientation, size", [
    (32, 64, "auto", (480, 832)),       # portrait source
    (64, 32, "auto", (832, 480)),       # landscape source
    (48, 48, "auto", (832, 480)),       # square: landscape
    (64, 32, "portrait", (480, 832)),   # forced: a centre crop of the landscape source
    (32, 64, "landscape", (832, 480)),
])
def test_orientation_and_size(tmp_path, width, height, orientation, size):
    images, _, info = load(grey_clip(tmp_path / "clip.mkv", 1, width=width, height=height), orientation=orientation)
    assert tuple(images.shape) == (1, size[1], size[0], 3)
    assert (info["loaded_width"], info["loaded_height"]) == size
    assert info["orientation"] == ("portrait" if size[1] > size[0] else "landscape")


@pytest.mark.parametrize("resolution, orientation, size", [
    ("480p", "auto", (854, 480)),     # the landscape source gets the ladder's sizes, swapped
    ("720p", "auto", (1280, 720)),
    ("1080p", "auto", (1920, 1080)),
    ("1080p", "portrait", (1080, 1920)),
])
def test_model_none_sizes(tmp_path, resolution, orientation, size):
    images, _, info = load(grey_clip(tmp_path / "clip.mkv", 1, width=64, height=32), model="None",
                           resolution=resolution, orientation=orientation)
    assert tuple(images.shape) == (1, size[1], size[0], 3)
    assert (info["loaded_width"], info["loaded_height"], info["resolution"]) == (*size, resolution)


@pytest.mark.parametrize("model, width, height, orientation, size, turned", [
    # None: the video's own size
    ("None", 64, 32, "auto", (64, 32), "landscape"),
    ("None", 32, 64, "auto", (32, 64), "portrait"),
    ("None", 64, 32, "landscape", (64, 32), "landscape"),     # its own orientation, forced
    ("None", 48, 48, "auto", (48, 48), "landscape"),          # square: landscape
    ("None", 70, 34, "auto", (70, 34), "landscape"),          # no grid
    # the other orientation: the centred crop to the turned aspect, the short side kept
    ("None", 64, 32, "portrait", (16, 32), "portrait"),       # 32 * 32 / 64 = 16
    ("None", 32, 64, "landscape", (32, 16), "landscape"),
    ("None", 1920, 1080, "portrait", (608, 1080), "portrait"),  # 1080 * 1080 / 1920 = 607.5, rounded as the crop rounds
    ("None", 1080, 1920, "landscape", (1080, 608), "landscape"),
    ("None", 720, 1280, "landscape", (720, 405), "landscape"),
    ("None", 48, 48, "portrait", (48, 48), "portrait"),       # a square is its own crop
    # Wan: then each side cut down to a multiple of 16
    ("Wan", 64, 32, "auto", (64, 32), "landscape"),
    ("Wan", 70, 34, "auto", (64, 32), "landscape"),
    ("Wan", 48, 48, "auto", (48, 48), "landscape"),
    ("Wan", 64, 32, "portrait", (16, 32), "portrait"),
    ("Wan", 720, 1280, "landscape", (720, 400), "landscape"),   # 720x405 -> 720x400
    ("Wan", 1920, 1080, "portrait", (608, 1072), "portrait"),   # 608x1080 -> 608x1072
    ("Wan", 1080, 1920, "auto", (1072, 1920), "portrait"),
    ("Wan", 1080, 1920, "landscape", (1072, 608), "landscape"),
    # SCAIL: of 32
    ("SCAIL", 64, 32, "auto", (64, 32), "landscape"),
    ("SCAIL", 70, 34, "auto", (64, 32), "landscape"),
    ("SCAIL", 48, 48, "auto", (32, 32), "landscape"),
    ("SCAIL", 720, 1280, "auto", (704, 1280), "portrait"),
    ("SCAIL", 720, 1280, "landscape", (704, 384), "landscape"),  # 720x405 -> 704x384
    ("SCAIL", 1920, 1080, "portrait", (608, 1056), "portrait"),
    ("SCAIL", 1080, 1920, "landscape", (1056, 608), "landscape"),
])
def test_resolution_source_crops_to_the_orientation_then_cuts_to_the_grid(tmp_path, model, width, height,
                                                                          orientation, size, turned):
    images, _, info = load(grey_clip(tmp_path / "clip.mkv", 1, width=width, height=height), model=model,
                           resolution="source", orientation=orientation)
    assert tuple(images.shape) == (1, size[1], size[0], 3)
    assert (info["loaded_width"], info["loaded_height"], info["orientation"]) == (*size, turned)
    assert (info["source_width"], info["source_height"], info["resolution"]) == (width, height, "source")


def test_resolution_source_smaller_than_the_grid_is_an_error(tmp_path):
    path = grey_clip(tmp_path / "clip.mkv", 1, width=64, height=32)
    with pytest.raises(ValueError) as error:
        load(path, model="SCAIL", resolution="source", orientation="portrait")
    assert str(error.value) == ("resolution source gives 16x32, smaller than model SCAIL's 32-pixel grid; pick model None "
                                "or one of SCAIL's sized resolutions.")


@pytest.mark.parametrize("model, width, height, orientation, rows, columns", [
    ("None", 64, 32, "auto", slice(0, 32), slice(0, 64)),       # the decoded frame itself
    ("None", 64, 32, "portrait", slice(0, 32), slice(24, 40)),  # (64 - 16) // 2 = 24
    ("Wan", 70, 34, "auto", slice(1, 33), slice(3, 67)),        # 64x32, centred
    ("SCAIL", 70, 34, "auto", slice(1, 33), slice(3, 67)),
    # 34x70 as landscape is 34x17, on the grid 32x16, cut centred out of the frame: (70 - 16) // 2 = 27
    ("Wan", 34, 70, "landscape", slice(27, 43), slice(1, 33)),
])
def test_resolution_source_is_the_decoded_pixels(tmp_path, model, width, height, orientation, rows, columns):
    # no resampling: the centred region of the decoded RGB frame / 255
    import av

    luma = (16 + 2 * np.arange(width)[None, :] + np.arange(height)[:, None]).astype(np.uint8)  # ramps across and down
    chroma = np.full((height // 2, width // 2), 128, np.uint8)
    path = write_clip(tmp_path / "clip.mkv", [yuv_frame(luma, chroma, chroma)])
    with av.open(path) as container:
        pixels = video.rgb(next(container.decode(video=0)))
    images, _, _ = load(path, model=model, resolution="source", orientation=orientation)
    assert torch.equal(images[0], torch.from_numpy(pixels[rows, columns].copy()).float().div_(255))


def test_frames_are_the_fit_of_the_decoded_frame(tmp_path):
    # the loader's frame is resize.fit of the decoded RGB frame: the same crop and lanczos
    import av

    path = grey_clip(tmp_path / "clip.mkv", 1, width=64, height=48)
    with av.open(path) as container:
        pixels = video.rgb(next(container.decode(video=0)))
    expected = torch.empty((480, 832, 3))
    video.fit(pixels, expected)
    images, _, _ = load(path)
    assert torch.equal(images[0], expected)


# --- precision ------------------------------------------------------------------------------------

def ramp_clip(path, frames=5, width=70, height=34):
    """Frames with luma ramps across and down and chroma ramps, so they hold many 8-bit levels."""
    def frame(i):
        luma = (16 + 2 * np.arange(width)[None, :] + np.arange(height)[:, None] + i).astype(np.uint8)
        u = (64 + 3 * np.arange(width // 2)[None, :] + np.zeros((height // 2, 1), int)).astype(np.uint8)
        v = (200 - 2 * np.arange(height // 2)[:, None] + np.zeros((1, width // 2), int) - i).astype(np.uint8)
        return yuv_frame(luma, u, v)
    return write_clip(path, [frame(i) for i in range(frames)])


@pytest.mark.parametrize("model, resolution", [("Wan", "480p"), ("None", "source")])
def test_fp16_stores_the_fp32_frames_exactly(tmp_path, model, resolution):
    path = ramp_clip(tmp_path / "clip.mkv")
    exact, audio, info = load(path, model=model, resolution=resolution)
    half, half_audio, half_info = load(path, model=model, resolution=resolution, precision="fp16")
    assert exact.dtype == torch.float32 and half.dtype == torch.float16 and half.is_contiguous()
    assert len(torch.unique(exact)) > 100  # many levels, so the round trip is put to the test
    assert torch.equal(half, exact.half())  # each level's nearest float16
    assert torch.equal(video.requantized(half), exact)
    assert half_info == info and half_audio is None and audio is None


def test_the_default_precision_is_fp16(tmp_path):
    images, _, _ = video.load_video(grey_clip(tmp_path / "clip.mkv", 5), "Wan", "480p", "auto", "", 1, "")
    assert images.dtype == torch.float16


# --- audio and video_info -------------------------------------------------------------------------

def test_audio_is_the_loaded_range(tmp_path):
    samples, rate = ramp_audio(1.0)
    path = grey_clip(tmp_path / "clip.mkv", 30, audio=(samples, rate))
    _, audio, info = load(path, start_frame=5, frame_count="11")  # 9 frames from 4 / 30 s
    assert info["audio"] is audio and list(info)[0] == "audio"  # video_info's first field: the audio output itself
    assert audio["sample_rate"] == 48000
    assert np.array_equal(audio["waveform"][0].numpy(), (samples[:, 6400:6400 + 14400] / 32768).astype(np.float32))


def test_the_4n_plus_1_cut_drops_the_last_frames_and_the_audio_ends_with_them(tmp_path):
    samples, rate = ramp_audio(1.2)
    path = grey_clip(tmp_path / "clip.mkv", 31, audio=(samples, rate))
    images, audio, info = load(path)  # 31 -> 29: frames 30 and 31 (indices 29, 30) dropped
    assert frame_indices(images) == list(range(29)) and info["loaded_duration"] == pytest.approx(29 / 30)
    assert np.array_equal(audio["waveform"][0].numpy(), (samples[:, :46400] / 32768).astype(np.float32))  # 29 / 30 s
    # raised to 60 fps (frame 0 once, then each frame twice), 59 frames of it -> 57, 57 / 60 s of sound
    images, audio, info = load(path, force_fps="60", frame_count="59")
    assert frame_indices(images) == [0] + [index for index in range(1, 29) for _ in range(2)]
    assert np.array_equal(audio["waveform"][0].numpy(), (samples[:, :45600] / 32768).astype(np.float32))


def test_the_log_names_the_cut_and_never_model_none(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    sound = grey_clip(tmp_path / "sound.mkv", 31, audio=ramp_audio(1.2))
    load(sound)
    assert "[BCVideoNodes] 31 frames -> 29 for Wan's 4n+1: the last 2 dropped, audio cut to match" in caplog.messages
    caplog.clear()
    load(grey_clip(tmp_path / "mute.mkv", 31), model="SCAIL", resolution="512p", start_frame=3, frame_count="11")
    assert "[BCVideoNodes] 11 frames -> 9 for SCAIL's 4n+1: the last 2 dropped" in caplog.messages
    caplog.clear()
    load(grey_clip(tmp_path / "even.mkv", 29))  # already 4n+1: nothing cut, no line
    assert not any("4n+1" in message for message in caplog.messages)
    caplog.clear()
    load(sound, model="None", resolution="source")
    assert caplog.messages[0].startswith("[BCVideoNodes] loading source landscape (64x32) from a 64x32 video: done in ")
    assert not any("None" in message or "4n+1" in message for message in caplog.messages)


def test_audio_with_force_fps_spans_the_kept_frames(tmp_path):
    samples, rate = ramp_audio(1.0)
    path = grey_clip(tmp_path / "clip.mkv", 30, audio=(samples, rate))
    _, audio, info = load(path, force_fps="24", start_frame=3, frame_count="9")  # 9 frames at 24 fps from 2 / 24 s
    assert info["loaded_duration"] == pytest.approx(9 / 24)
    assert np.array_equal(audio["waveform"][0].numpy(), (samples[:, 4000:4000 + 18000] / 32768).astype(np.float32))


def test_video_info_keys_order_and_values(tmp_path):
    _, audio, info = load(grey_clip(tmp_path / "clip.mkv", 30, width=64, height=32), resolution="720p")
    assert audio is None
    assert list(info) == ["audio", "model", "resolution", "orientation", "source_fps", "source_frame_count",
                          "source_duration", "source_width", "source_height", "loaded_fps", "loaded_frame_count",
                          "loaded_duration", "loaded_width", "loaded_height"]
    assert list(info) == list(video.VideoInfo.__annotations__)
    assert info == {"model": "Wan", "resolution": "720p", "orientation": "landscape",
                    "source_fps": 30.0, "source_frame_count": 30, "source_duration": 1.0,
                    "source_width": 64, "source_height": 32,
                    "loaded_fps": 30.0, "loaded_frame_count": 29, "loaded_duration": pytest.approx(29 / 30),
                    "loaded_width": 1280, "loaded_height": 720, "audio": None}


# --- a variable frame rate -----------------------------------------------------------------------
# VFR_PTS: 13 frames in 0.5 s, an average of 24 fps; libs/test_video_decode.py derives the grids.

def vfr_clip(path, audio=None):
    return grey_clip(path, len(VFR_PTS), 1000, pts=VFR_PTS, audio=audio)


def test_a_variable_rate_loads_at_its_average_rate_on_the_frames_own_times(tmp_path):
    images, _, info = load(vfr_clip(tmp_path / "vfr.mkv"), model="None", resolution="source")
    assert frame_indices(images) == [0, 2, 3, 5, 5, 6, 6, 8, 9, 9, 11, 12, 12]
    assert (info["source_fps"], info["source_frame_count"], info["loaded_fps"], info["loaded_frame_count"]) == (
        24.0, 13, 24.0, 13)
    assert info["source_duration"] == pytest.approx(0.5 + 1 / 24)  # the last frame's time and one average frame
    assert info["loaded_duration"] == pytest.approx(13 / 24)


def test_a_variable_rate_with_force_fps_and_the_4n_plus_1_cut(tmp_path):
    images, _, info = load(vfr_clip(tmp_path / "vfr.mkv"), force_fps="25", frame_count="12")
    assert frame_indices(images) == [0, 1, 2, 4, 5, 5, 6, 7, 9]  # 12 of the 25 fps grid, cut to 9
    assert info["loaded_fps"] == 25.0


def test_a_variable_rate_audio_starts_at_the_first_frames_own_time(tmp_path):
    # from frame 4 on the 24 fps grid: frames 5, 5, 6, 6; frame 5 is at 0.2 s (sample 9600), four
    # frames at 24 fps last 1 / 6 s (8000 samples)
    samples, rate = ramp_audio(1.0)
    _, audio, info = load(vfr_clip(tmp_path / "vfr.mkv", audio=(samples, rate)), model="None",
                          resolution="source", start_frame=4, frame_count="4")
    assert info["loaded_duration"] == pytest.approx(4 / 24)
    assert np.array_equal(audio["waveform"][0].numpy(), (samples[:, 9600:9600 + 8000] / 32768).astype(np.float32))


def test_a_variable_rate_range_error_names_the_average_rate_grid(tmp_path):
    # empty force_fps: the 13 frames are counted on the 24 fps average grid, and the error says so
    path = vfr_clip(tmp_path / "vfr.mkv")
    with pytest.raises(ValueError) as error:
        load(path, model="None", resolution="source", start_frame=14)
    assert str(error.value) == ("start_frame 14 is past the end of the video: it has 13 frames at its average frame "
                                "rate 24 (the video's frame rate varies). Set start_frame to 13 or less.")
    with pytest.raises(ValueError) as error:
        load(path, model="None", resolution="source", start_frame=10, frame_count="5")
    assert "past the video's 13 frames at its average frame rate 24 (the video's frame rate varies)." in str(error.value)
    with pytest.raises(ValueError) as error:  # a typed force_fps names itself, as on a constant rate
        load(path, model="None", resolution="source", force_fps="25", start_frame=14)
    assert "it has 13 frames at force_fps 25." in str(error.value)


def test_the_preview_of_a_variable_rate_counts_what_loads(tmp_path):
    answer = video.preview(vfr_clip(tmp_path / "vfr.mkv"), "None", "source", "auto", "", 2, "", "fp32", "exact")
    assert answer["error"] is None and answer["available"] == 12 and answer["info"]["loaded_frame_count"] == 12
    assert answer["frame_range"] == {"fps": 24.0, "step": 1, "maximum": 12}
    assert "times" not in answer["source"]  # the frame times stay on the server


# --- the decoder's count wins ---------------------------------------------------------------------

@pytest.mark.parametrize("promised", [27, 33])
def test_a_wrong_container_count_loads_again_with_the_decoders(tmp_path, monkeypatch, promised):
    path = grey_clip(tmp_path / "clip.mkv", 30)
    expected, _, expected_info = load(path)
    probe = video.probe

    def lying_probe(p):
        return {**probe(p), "frames": promised}

    monkeypatch.setattr(video, "probe", lying_probe)
    images, _, info = load(path)
    assert torch.equal(images, expected) and info == expected_info


def test_a_wrong_count_still_raises_for_a_range_past_the_real_end(tmp_path, monkeypatch):
    path = grey_clip(tmp_path / "clip.mkv", 30)
    probe = video.probe
    monkeypatch.setattr(video, "probe", lambda p: {**probe(p), "frames": 40})
    with pytest.raises(ValueError, match="start_frame 25 with frame_count 10 ends at frame 34, past the video's 30"):
        load(path, start_frame=25, frame_count="10")


# --- Load Reference Image -------------------------------------------------------------------------

def rgba_image(path, width, height, seed=0):
    from PIL import Image

    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 4), dtype=np.uint8)
    Image.fromarray(pixels, "RGBA").save(path)
    return pixels


def test_reference_image_is_fitted_and_its_alpha_is_the_mask(tmp_path):
    pixels = rgba_image(tmp_path / "ref.png", 90, 120)
    image, mask, _, _ = video.load_reference_image(str(tmp_path / "ref.png"), 48, 64)
    expected, alpha = torch.empty((64, 48, 3)), torch.empty((64, 48))
    video.fit(pixels[..., :3], expected)
    video.fit(pixels[..., 3], alpha)
    assert image.shape == (1, 64, 48, 3) and torch.equal(image[0], expected)
    assert mask.shape == (1, 64, 48) and torch.equal(mask[0], 1.0 - alpha)


def test_the_source_outputs_are_the_image_as_loaded_at_its_own_resolution(tmp_path):
    pixels = rgba_image(tmp_path / "ref.png", 90, 120)
    _, _, source_image, source_mask = video.load_reference_image(str(tmp_path / "ref.png"), 48, 64)
    # every pixel as stored, / 255, not resized; the mask 1 - alpha / 255
    assert source_image.shape == (1, 120, 90, 3) and source_image.dtype == torch.float32
    assert torch.equal(source_image[0], torch.from_numpy(pixels[..., :3]).float() / 255)
    assert source_mask.shape == (1, 120, 90)
    assert torch.equal(source_mask[0], 1.0 - torch.from_numpy(pixels[..., 3]).float() / 255)


def test_reference_image_without_alpha_gets_cores_empty_mask(tmp_path):
    from PIL import Image

    Image.new("RGB", (20, 10), (255, 0, 0)).save(tmp_path / "ref.png")
    image, mask, source_image, source_mask = video.load_reference_image(str(tmp_path / "ref.png"), 16, 8)
    assert image.shape == (1, 8, 16, 3) and torch.equal(mask, torch.zeros((1, 64, 64)))
    red = torch.zeros((1, 10, 20, 3))
    red[..., 0] = 1.0
    assert torch.equal(source_image, red) and torch.equal(source_mask, torch.zeros((1, 64, 64)))


def test_reference_image_follows_its_exif_orientation(tmp_path):
    from PIL import Image

    stored = Image.new("RGB", (40, 20), (0, 0, 0))
    stored.paste((255, 255, 255), (0, 0, 10, 10))  # white in the top-left corner as stored
    exif = Image.Exif()
    exif[0x0112] = 6  # shown turned 90 degrees clockwise: 20 wide, 40 tall, white top-right
    stored.save(tmp_path / "ref.png", exif=exif)
    image, _, source_image, _ = video.load_reference_image(str(tmp_path / "ref.png"), 20, 40)
    assert image[0, 3, 16].min() > 0.9 and image[0, 3, 3].max() < 0.1
    # the source too: shown 20 wide and 40 tall, the white square in its top-right corner
    assert source_image.shape == (1, 40, 20, 3)
    assert source_image[0, :10, 10:].min() == 1.0 and source_image[0, :, :10].max() == 0.0


# --- Conform Video --------------------------------------------------------------------------------

def test_conform_returns_the_input_itself_at_a_standard_size():
    images = torch.rand((2, 1280, 720, 3))
    assert video.conform_video(images, "crop", "lanczos") is images


def test_conform_crop_fits_frame_by_frame():
    images = torch.rand((2, 1280, 704, 3), generator=torch.Generator().manual_seed(0))
    out = video.conform_video(images, "crop", "lanczos")
    assert out.shape == (2, 1280, 720, 3) and out.dtype == images.dtype
    for index in range(2):
        expected = torch.empty((1280, 720, 3))
        video.fit(images[index], expected, "crop", "lanczos")
        assert torch.equal(out[index], expected)


@pytest.mark.parametrize("fit, method", [("crop", "lanczos"), ("crop", "bicubic"), ("pad", "area")])
def test_conform_resizes_a_half_clip_from_its_float32_levels_a_frame_at_a_time(monkeypatch, fit, method):
    exact = levels(3, 600, 340, 3)
    expected = video.conform_video(exact, fit, method)
    reads = record_reads(monkeypatch)
    out = video.conform_video(exact.half(), fit, method)
    assert out.dtype == torch.float16 and torch.equal(out, expected.half())
    assert reads == [(600, 340, 3)] * 3  # one frame per read


def test_conform_pad_puts_black_bars_around_the_whole_frame():
    images = torch.full((1, 896, 512, 3), 0.5)  # SCAIL 512p, conformed to 480p (480x854)
    out = video.conform_video(images, "pad", "bilinear")
    # contain 512x896 in 480x854: scale min(0.9375, 0.9531) = 0.9375 -> 480x840, 7 rows of bar above
    assert out.shape == (1, 854, 480, 3)
    assert torch.equal(out[0, :7], torch.zeros(7, 480, 3)) and torch.equal(out[0, 847:], torch.zeros(7, 480, 3))
    assert torch.allclose(out[0, 7:847], torch.full((840, 480, 3), 0.5))
