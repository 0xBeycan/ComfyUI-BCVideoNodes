"""libs/av_timing.py and libs/av_types.py: the AV clock in its two chains (16 fps interpolated x2
and relabelled to 30; 25 fps resampled to 30), the Wan latent grid, the S2V chunk and audio-bucket
geometry, the conditioning masks' rows, interpolation and resampling counts and the audio stems'
length rules. Expected values are hand-computed or come from an external reference: core ComfyUI
called directly (get_sample_indices, get_audio_embed_bucket_fps, WanFirstLastFrameToVideo,
WanImageToVideo, WanModel.rope_encode) and the official formulas written out here (Wan2.2
get_i2v_mask, the reference FramePack positions, core FrameInterpolate's count).
"""
import math
import types

import pytest

from av_fakes import av


# --- the types --------------------------------------------------------------------------------------

def test_the_type_names():
    assert (av.CLOCK_TYPE, av.SCRIPT_TYPE, av.SPEECH_TYPE, av.AV_PLAN_TYPE) == (
        "BCV_CLOCK", "BCV_SCRIPT", "BCV_SPEECH", "BCV_AV_PLAN")


def test_the_annotations_fix_the_keys_the_timing_writes():
    clock = av.make_clock(16.0, 2, 30.0)
    assert list(clock) == list(av.Clock.__annotations__)
    plan = av.av_plan(clock, [20, 20])
    assert list(plan) == list(av.AvPlan.__annotations__)
    assert all(list(chunk) == list(av.AvChunk.__annotations__) for chunk in plan["chunks"])


def test_the_keyframes_type():
    # the Prompt Timeline's keyframes: the rate they were placed at and (frame, image) per keyframe
    assert av.KEYFRAMES_TYPE == "BCV_KEYFRAMES" and list(av.Keyframes.__annotations__) == ["fps", "keys"]


def test_the_script_and_speech_keys():
    assert list(av.ScriptLine.__annotations__) == ["line_id", "speaker", "lang", "style", "text", "pause_after_s"]
    assert list(av.Script.__annotations__) == ["lines"]
    assert list(av.SpeechLine.__annotations__) == ["line_id", "speaker", "lang", "text", "start_s", "end_s"]
    assert list(av.Speech.__annotations__) == ["audio", "lines"]


# --- the clock ----------------------------------------------------------------------------------------

def test_the_interpolate_clock_maps_the_audio_at_out_fps_over_multiplier():
    assert av.make_clock(16.0, 2, 30.0) == {"gen_fps": 16.0, "multiplier": 2, "out_fps": 30.0,
                                             "retime": "interpolate", "audio_map_fps": 15.0}
    assert av.make_clock(16, 1, 16)["audio_map_fps"] == 16.0
    assert av.make_clock(16.0, 3, 30.0)["audio_map_fps"] == 10.0


def test_the_resample_clock_maps_the_audio_at_gen_fps():
    clock = av.make_clock(25.0, 2, 30.0, av.RESAMPLE)
    assert clock == {"gen_fps": 25.0, "multiplier": 2, "out_fps": 30.0, "retime": "resample", "audio_map_fps": 25.0}
    # the multiplier plays no part in a resampled clock's timing
    other = av.make_clock(25.0, 5, 30.0, av.RESAMPLE)
    assert other["audio_map_fps"] == 25.0
    assert av.output_count(81, other) == av.output_count(81, clock)


@pytest.mark.parametrize("args", [(0, 2, 30.0), (16.0, 2, 0), (-16.0, 2, 30.0), (float("nan"), 2, 30.0),
                                  (16.0, 2, float("inf")), (16.0, 0, 30.0), (16.0, 1.5, 30.0), (16.0, True, 30.0),
                                  (16.0, 2, 30.0, "relabel"), ("16", 2, 30.0)])
def test_a_wrong_clock_raises(args):
    with pytest.raises(ValueError):
        av.make_clock(*args)


def test_16_fps_interpolated_x2_and_relabelled_to_30():
    clock = av.make_clock(16.0, 2, 30.0)
    # 81 generated frames -> 161 output frames (core FrameInterpolate: (N - 1) * 2 + 1)
    assert av.output_count(81, clock) == 161
    for n in range(81):
        assert av.output_position(n, clock) == 2 * n
        # output frame 2n plays at 2n / 30 = n / 15 s, the time audio bucket n is mapped to
        assert av.frame_time(n, clock) == pytest.approx(2 * n / 30, abs=1e-12)
        assert av.frame_time(n, clock) == pytest.approx(n / 15, abs=1e-12)


def test_25_fps_resampled_to_30_keeps_the_frames_times():
    clock = av.make_clock(25.0, 2, 30.0, av.RESAMPLE)
    # 81 frames span 80 / 25 = 3.2 s; at 30 fps that is 96 intervals, 97 frames
    assert av.output_count(81, clock) == 97
    for n in range(81):
        assert av.frame_time(n, clock) == pytest.approx(n / 25, abs=1e-12)
        assert av.output_position(n, clock) == pytest.approx(n * 1.2, abs=1e-12)
        # where it lands among the output frames, at 30 fps, is the time it is shown at
        assert av.output_position(n, clock) / 30 == pytest.approx(av.frame_time(n, clock), abs=1e-12)
    # every fifth generated frame is an output frame itself: 5 -> 6, 80 -> 96 (the last)
    assert av.resample_source(6, 25.0, 30.0) == (5, 0.0)
    assert av.resample_source(96, 25.0, 30.0) == (80, 0.0)


@pytest.mark.parametrize("clock_args, duration, expected", [
    # 5 s at 30 fps is 150 output frames: 75 generated frames give 149 (4.967 s), 76 give 151
    ((16.0, 2, 30.0), 5.0, 76),
    # 125 frames at 25 -> 30 give floor(124 * 1.2) + 1 = 149, 126 give 151
    ((25.0, 2, 30.0, "resample"), 5.0, 126),
    ((16.0, 1, 16.0), 5.0, 80),
    # 0.7 * 30 is 21.000000000000004 in floats: still 21 frames
    ((30.0, 1, 30.0), 0.7, 21),
    ((16.0, 2, 30.0), 0.0, 1),
    ((16.0, 2, 30.0), 1 / 30, 1),
    ((16.0, 2, 30.0), 2 / 30, 2),
])
def test_frames_to_cover(clock_args, duration, expected):
    assert av.frames_to_cover(duration, av.make_clock(*clock_args)) == expected


@pytest.mark.parametrize("clock_args", [(16.0, 2, 30.0), (16.0, 3, 30.0), (25.0, 2, 30.0, "resample"),
                                        (24.0, 1, 30.0, "resample"), (16.0, 2, 29.97)])
def test_frames_to_cover_is_the_fewest_whose_file_lasts_the_duration(clock_args):
    clock = av.make_clock(*clock_args)
    for step in range(1, 400):
        duration = step * 0.0137
        n = av.frames_to_cover(duration, clock)
        assert av.output_count(n, clock) / clock["out_fps"] >= duration - 1e-9
        assert n == 1 or av.output_count(n - 1, clock) / clock["out_fps"] < duration


def test_frames_to_cover_refuses_a_negative_duration():
    with pytest.raises(ValueError):
        av.frames_to_cover(-0.1, av.make_clock(16.0, 2, 30.0))


# --- the Wan latent grid ------------------------------------------------------------------------------------

@pytest.mark.parametrize("frames, latents", [(1, 1), (2, 1), (4, 1), (5, 2), (6, 2), (9, 3), (77, 20), (80, 20), (81, 21)])
def test_latent_count(frames, latents):
    # core: latent_t = ((length - 1) // 4) + 1
    assert av.latent_count(frames) == ((frames - 1) // 4) + 1 == latents


@pytest.mark.parametrize("latents, frames", [(1, 1), (2, 5), (20, 77), (21, 81), (60, 237)])
def test_frame_count(latents, frames):
    assert av.frame_count(latents) == frames
    assert av.latent_count(frames) == latents


@pytest.mark.parametrize("fn", ["latent_count", "frame_count"])
def test_the_grid_needs_one(fn):
    with pytest.raises(ValueError):
        getattr(av, fn)(0)


def test_each_frame_has_the_latent_that_decodes_it():
    assert list(av.latent_frames(0)) == [0]
    assert list(av.latent_frames(1)) == [1, 2, 3, 4]
    assert list(av.latent_frames(16)) == [61, 62, 63, 64]
    assert [av.latent_of_frame(f) for f in (0, 1, 4, 5, 8, 60, 61, 64, 65)] == [0, 1, 1, 2, 2, 15, 16, 16, 17]
    # the latents partition the frames, in order, as the VAE decodes them: 1 frame, then 4 each
    frames = [f for latent in range(30) for f in av.latent_frames(latent)]
    assert frames == list(range(av.frame_count(30)))
    assert all(av.latent_of_frame(f) == latent for latent in range(30) for f in av.latent_frames(latent))
    # rzgar's speaker mask reads latent 16 from frames 64..67 (vf0 = latent_idx * 4): 3 frames late
    assert [f // 4 for f in av.latent_frames(16)] != [16] * 4
    with pytest.raises(ValueError):
        av.latent_of_frame(-1)
    with pytest.raises(ValueError):
        av.latent_frames(-1)


# --- the conditioning masks' rows -----------------------------------------------------------------------------

def get_i2v_mask_rows(latents, mask_len):
    """Wan2.2 wan/animate.py get_i2v_mask, written out (1 = known), as [latents][4] booleans."""
    import torch

    msk = torch.zeros(1, (latents - 1) * 4 + 1)
    msk[:, :mask_len] = 1
    msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    return [tuple(bool(v) for v in row) for row in msk.view(latents, 4)]


@pytest.mark.parametrize("latents", [1, 2, 3, 6])
def test_start_rows_equal_get_i2v_mask(latents):
    pytest.importorskip("torch")
    for n in range(av.frame_count(latents) + 1):
        assert av.known_rows(latents, n) == get_i2v_mask_rows(latents, n), n


def test_start_rows_by_hand():
    # 2 start frames: frame 1 is row 4, latent 1's first row; core WanImageToVideo leaves latent 1 unknown
    assert av.known_rows(3, 2) == [(True,) * 4, (True, False, False, False), (False,) * 4]
    # 8 start frames: rows 0..10
    assert av.known_rows(3, 8)[2] == (True, True, True, False)
    assert av.known_rows(2, 0) == [(False,) * 4] * 2
    assert av.known_rows(2, 0, 1) == [(False,) * 4, (False, False, False, True)]


class FakeVAE:
    """What the core Wan conditioning nodes ask of a VAE: 8x spatial, a latent of the right size."""
    latent_channels = 16

    def spacial_compression_encode(self):
        return 8

    def encode(self, image):
        import torch

        return torch.zeros(1, 16, (image.shape[0] - 1) // 4 + 1, image.shape[1] // 8, image.shape[2] // 8)


def core_mask(node, latents, **images):
    """Core's concat_mask (0 = known) of `node` at length frame_count(latents), as [latents][4] known."""
    import torch

    nodes_wan = pytest.importorskip("comfy_extras.nodes_wan")
    positive = [[torch.zeros(1, 1, 1), {}]]
    out = getattr(nodes_wan, node).execute(positive, positive, FakeVAE(), 16, 16, av.frame_count(latents), 1, **images)
    mask = out[0][0][1]["concat_mask"][0, :, :, 0, 0]  # [rows of a latent (4, or 1 for whole latents), latents]
    return [tuple(bool(v == 0) for v in mask[:, t]) for t in range(latents)]


@pytest.mark.parametrize("latents", [2, 3, 5])
def test_start_and_end_rows_equal_core_first_last_frame(latents):
    torch = pytest.importorskip("torch")
    frames = av.frame_count(latents)
    for n in (1, 2, 3, 4, 5, 6, 8):
        for m in (1, 2, 5):
            if n > frames or m > frames:
                continue
            got = core_mask("WanFirstLastFrameToVideo", latents, start_image=torch.rand(n, 16, 16, 3),
                            end_image=torch.rand(m, 16, 16, 3))
            assert av.known_rows(latents, n, m) == got, (n, m)


def test_core_image_to_video_rounds_the_start_to_whole_latents():
    torch = pytest.importorskip("torch")
    for n in (1, 2, 3, 4, 5, 6, 9):
        rounded = core_mask("WanImageToVideo", 4, start_image=torch.rand(n, 16, 16, 3))
        known = av.known_rows(4, n)
        # the latents holding a start frame: equal on the 4k+1 grid, where every start latent is whole;
        # otherwise core leaves the partial one unknown
        assert ((n - 1) % 4 == 0) == ([any(rows) for rows in known] == [rows[0] for rows in rounded]), n


@pytest.mark.parametrize("args", [(2, 6), (2, 0, 6), (2, -1)])
def test_more_frames_than_the_clip_raise(args):
    with pytest.raises(ValueError):
        av.known_rows(*args)


# --- S2V chunks and audio buckets ---------------------------------------------------------------------------------

def test_s2v_chunk_frames():
    assert av.s2v_chunk_frames(20, True) == 77
    assert av.s2v_chunk_frames(20, False) == 80
    for k in range(1, 6):
        # the reference's 77 + 80 (K - 1) = 80K - 3, what K chunks of 20 decode to concatenated
        assert av.s2v_chunk_frames(20, True) + (k - 1) * av.s2v_chunk_frames(20, False) == 80 * k - 3
        assert 80 * k - 3 == av.frame_count(20 * k)


def test_the_plan_of_three_20_latent_chunks():
    clock = av.make_clock(16.0, 2, 30.0)
    plan = av.av_plan(clock, [20, 20, 20])
    assert plan == {
        "clock": clock,
        "chunks": [
            {"index": 0, "start_latent": 0, "latent_count": 20, "start_frame": 0, "frame_count": 77,
             "bucket_start": 0, "bucket_count": 80},
            {"index": 1, "start_latent": 20, "latent_count": 20, "start_frame": 77, "frame_count": 80,
             "bucket_start": 80, "bucket_count": 80},
            {"index": 2, "start_latent": 40, "latent_count": 20, "start_frame": 157, "frame_count": 80,
             "bucket_start": 160, "bucket_count": 80},
        ],
        "total_latents": 60, "total_frames": 237, "total_buckets": 240,
    }


@pytest.mark.parametrize("counts", [[20], [20, 13, 7], [1, 1, 1], [5, 30, 20, 2]])
def test_the_plan_matches_core_extend_and_shows_bucket_d_on_frame_d(counts):
    plan = av.av_plan(av.make_clock(16.0, 2, 30.0), counts)
    frame = 0
    for chunk in plan["chunks"]:
        # the chunks' frames follow each other
        assert chunk["start_frame"] == frame
        frame += chunk["frame_count"]
        # core Extend: frame_offset = video_latent.shape[-3] * 4 (the latents before the chunk),
        # batch_frames = latent_t * 4 with latent_t from the node's length, 4L - 3
        assert chunk["bucket_start"] == 4 * chunk["start_latent"]
        assert chunk["bucket_count"] == 4 * av.latent_count(av.frame_count(chunk["latent_count"]))
        # the chunk's latent q reads its window up to bucket 4q (core forward_orig), and the global
        # latent it is decodes to frames ending there: displayed frame d is driven by bucket d
        for q in range(chunk["latent_count"]):
            assert max(av.latent_frames(chunk["start_latent"] + q)) == chunk["bucket_start"] + 4 * q
    assert frame == plan["total_frames"] == av.frame_count(sum(counts))
    assert plan["total_buckets"] == 4 * sum(counts) == plan["total_frames"] + 3


@pytest.mark.parametrize("counts", [[], [0], [20, -1], [20, 1.5], [True]])
def test_a_wrong_plan_raises(counts):
    with pytest.raises(ValueError):
        av.av_plan(av.make_clock(16.0, 2, 30.0), counts)


def core_sample_indices(fps, count=400):
    nodes_wan = pytest.importorskip("comfy_extras.nodes_wan")
    total = math.ceil(count / fps * 30) + 2
    return [int(i) for i in nodes_wan.get_sample_indices(original_fps=30, total_frames=total, target_fps=fps,
                                                         num_sample=count, fixed_start=0)]


@pytest.mark.parametrize("fps", [15, 16, 25, 12.5, 30, 14.985])
def test_bucket_source_index_equals_core_get_sample_indices(fps):
    assert [av.bucket_source_index(i, fps) for i in range(400)] == core_sample_indices(fps)


def test_at_an_exact_half_core_rounds_by_its_float_error():
    # 24 fps: 30 i / 24 = 1.25 i is a half at i = 2, 6, 10, ...; core's float time lands on either
    # side of it, the exact rule halves to even. Everywhere else they agree.
    core = core_sample_indices(24)
    for i in range(400):
        ours = av.bucket_source_index(i, 24)
        if i % 4 == 2:
            assert abs(ours - core[i]) <= 1 and ours % 2 == 0, i
        else:
            assert ours == core[i], i


def test_bucket_source_index_by_hand():
    assert av.FEATURE_RATE == 30
    assert [av.bucket_source_index(i, 15) for i in range(6)] == [0, 2, 4, 6, 8, 10]
    # 16 fps: round(1.875 i), halves to even: 7.5 -> 8, 22.5 -> 22
    assert [av.bucket_source_index(i, 16) for i in (1, 2, 3, 4, 12)] == [2, 4, 6, 8, 22]


@pytest.mark.parametrize("fps", [15, 16])
def test_bucket_source_index_is_what_core_s2v_gathers(fps):
    torch = pytest.importorskip("torch")
    nodes_wan = pytest.importorskip("comfy_extras.nodes_wan")
    features = 157  # feature frames on the 30 Hz grid, each holding its own index
    embed = torch.arange(features, dtype=torch.float32).view(1, features, 1)
    buckets, _ = nodes_wan.get_audio_embed_bucket_fps(embed, fps=fps, batch_frames=80, m=0, video_rate=30)
    for i in range(buckets.shape[0]):
        source = av.bucket_source_index(i, fps)
        # past the audio's end core gathers zero vectors
        assert buckets[i].item() == (source if source < features else 0), i


def test_pose_slices():
    assert av.pose_slice(0, 20) == (0, 77)
    assert av.pose_slice(20, 20) == (80, 157)
    assert av.pose_slice(40, 20) == (160, 237)
    for start, latents in ((0, 20), (20, 20), (33, 7), (5, 1)):
        first, stop = av.pose_slice(start, latents)
        # the slice is core's length, 4L - 3, and core encodes it alone: its latent q >= 1 holds the
        # slice's frames 4q-3..4q, which must be the frames global latent start + q is shown at
        assert stop - first == av.frame_count(latents)
        for q in range(1, latents):
            assert [first + f for f in av.latent_frames(q)] == list(av.latent_frames(start + q))
        # its latent 0 is the slice's first frame alone: the last frame of global latent `start`
        assert first == max(av.latent_frames(start))
    with pytest.raises(ValueError):
        av.pose_slice(0, 0)


def test_framepack_4x_rope_matches_the_reference_positions():
    np = pytest.importorskip("numpy")
    model = pytest.importorskip("comfy.ldm.wan.model")
    # Wan2.2 motioner.py: the 4x bucket holds the 16 oldest of 1 + 2 + 16 motion latents, from
    # start_time_id -19, compressed 4x; s2v_utils.py samples its positions as
    # np.linspace(-f_o, (-t_f - f_o) + 1, seq_f).astype(int) and negates them
    f_o, t_f, seq_f = -(16 + 2 + 1), 16, 16 // 4
    reference = [-int(p) for p in np.linspace(-f_o, (-t_f - f_o) + 1, seq_f).astype(int)]
    assert reference == [-19, -14, -9, -4]

    seen = {}

    def embedder(ids):
        seen["t"] = sorted({float(t) for t in ids[0, :, 0]})
        return ids.unsqueeze(1)

    rope_self = types.SimpleNamespace(patch_size=(1, 2, 2), rope_embedder=embedder)
    model.WanModel.rope_encode(rope_self, h=8, w=8, steps_h=1, steps_w=1, **av.FRAMEPACK_4X_ROPE)
    assert seen["t"] == reference
    # core's own call (comfy/ldm/wan/model.py FramePackMotioner.forward): -19..-16
    model.WanModel.rope_encode(rope_self, 4, 8, 8, t_start=-19, steps_h=1, steps_w=1)
    assert seen["t"] == [-19, -18, -17, -16]


# --- interpolation and resampling ------------------------------------------------------------------------------

@pytest.mark.parametrize("frames", [1, 2, 3, 77, 81, 237])
@pytest.mark.parametrize("multiplier", [1, 2, 3, 4, 16])
def test_interpolated_count_is_core_frame_interpolate(frames, multiplier):
    # core FrameInterpolate: under 2 frames or multiplier 1 the frames pass as they are, else
    # total_pairs * multiplier + 1 with total_pairs = frames - 1
    core = frames if frames < 2 or multiplier < 2 else (frames - 1) * multiplier + 1
    assert av.interpolated_count(frames, multiplier) == core
    # an integer-ratio resample is the same count
    assert av.resample_count(frames, 16.0, 16.0 * multiplier) == core


def test_interpolated_count_by_hand():
    assert av.interpolated_count(81, 2) == 161
    assert av.interpolated_count(237, 2) == 473
    with pytest.raises(ValueError):
        av.interpolated_count(0, 2)


def test_resample_25_to_30():
    assert av.resample_count(81, 25, 30) == 97
    assert av.resample_source(0, 25, 30) == (0, 0.0)
    i, t = av.resample_source(1, 25, 30)
    assert (i, t) == (0, pytest.approx(5 / 6))
    i, t = av.resample_source(7, 25, 30)  # 7 * 25 / 30 = 5.8333
    assert (i, t) == (5, pytest.approx(5 / 6))
    for frames in (2, 5, 81, 100):
        count = av.resample_count(frames, 25, 30)
        # every output frame lies on or between the input frames, and one more would not
        for j in range(count):
            i, t = av.resample_source(j, 25, 30)
            assert 0 <= i < frames and 0 <= t < 1 and (i < frames - 1 or t == 0)
        i, t = av.resample_source(count, 25, 30)
        assert i + t > frames - 1


def test_resample_30_to_24_for_ltx():
    # the final 30 fps clip of 161 frames resampled to 24 fps for LTX: 129 frames, already 1+8k
    assert av.resample_count(161, 30, 24) == 129
    assert av.resample_source(128, 30, 24) == (160, 0.0)
    assert av.ltx_padded_frames(129) == 129


def test_resample_count_needs_a_frame():
    with pytest.raises(ValueError):
        av.resample_count(0, 25, 30)


# --- the long-video and audio stems' lengths -------------------------------------------------------------------

def test_svi_overlap():
    # the official num_overlap_frame: 5 for one motion latent, so an 81-frame chunk adds 76
    assert av.svi_overlap() == av.svi_overlap(1) == 5 and 81 - av.svi_overlap(1) == 76
    assert av.svi_overlap(2) == 9
    for value in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            av.svi_overlap(value)


@pytest.mark.parametrize("count, rate_in, rate_out, expected", [
    (16000, 16000, 40000, 40000),
    (24000, 24000, 40000, 40000),
    (44100, 44100, 16000, 16000),
    (100, 44100, 16000, 36),  # 36.28
    (3, 2, 1, 2),  # 1.5: halves to even
    (5, 2, 1, 2),  # 2.5
    (30, 30.0, 48000, 48000),  # 30 frames at 30 fps: 1 s of 48 kHz
    (9, 30000 / 1001, 44100, 13243),  # 13243.23
])
def test_resampled_length(count, rate_in, rate_out, expected):
    assert av.resampled_length(count, rate_in, rate_out) == expected


def speech_lines(spans, rate):
    return [{"line_id": i, "start_s": start / rate, "end_s": end / rate} for i, (start, end) in enumerate(spans)]


def test_line_spans_on_the_speech_sample_grid():
    # round(start_s * rate), round(end_s * rate); lines may touch, an empty line is a span of its own
    assert av.line_spans(speech_lines([(2, 5), (5, 8), (12, 12)], 10), 20, 10) == [(2, 5), (5, 8), (12, 12)]
    assert av.line_spans(speech_lines([(0, 24000), (24000, 48000)], 48000), 48000, 48000) == [(0, 24000),
                                                                                                (24000, 48000)]
    assert av.line_spans([{"line_id": 0, "start_s": 0.1, "end_s": 0.30001}], 48000, 44100) == [(4410, 13230)]
    assert av.line_spans([], 0, 16000) == []


@pytest.mark.parametrize("spans", [[(2, 5), (4, 8)], [(8, 12), (2, 5)], [(2, 21)], [(5, 2)]])
def test_line_spans_must_be_in_order_apart_and_inside_the_audio(spans):
    with pytest.raises(ValueError, match=r"speech line \d spans .*: a speech's lines must be in order, apart and "
                                         r"inside its audio .2.000 s."):
        av.line_spans(speech_lines(spans, 10), 20, 10)


def test_clip_duration():
    assert av.clip_duration(161, 30.0) == pytest.approx(161 / 30)
    assert av.clip_duration(150, 30) == 5.0


def test_ltx_padded_frames():
    assert [av.ltx_padded_frames(n) for n in (1, 2, 8, 9, 10, 121, 128, 161)] == [1, 9, 9, 9, 17, 121, 129, 161]
    for n in range(1, 200):
        padded = av.ltx_padded_frames(n)
        # the LTX-2.3 Foley workflow's cut, ((n - 1) // 8) * 8 + 1, is up to 7 frames short; the pad is not
        cut = ((n - 1) // 8) * 8 + 1
        assert padded % 8 == 1 and n <= padded < n + 8 and cut <= n
    with pytest.raises(ValueError):
        av.ltx_padded_frames(0)


# --- the end frame and the keyframe grid -----------------------------------------------------------

@pytest.mark.parametrize("frames, end", [(1, 0), (2, 4), (5, 4), (6, 8), (30, 32), (41, 40), (61, 60), (81, 80)])
def test_the_end_frame_is_the_last_frame_of_the_fewest_latents(frames, end):
    # the last frame of latent_count(snap up to 4k + 1) latents: 4 * ceil((frames - 1) / 4)
    assert av.end_frame(frames) == end
    assert end >= frames - 1 and end - (frames - 1) <= 3 and end % 4 == 0


@pytest.mark.parametrize("seconds, fps, frame", [
    (3.2, 15.0, 48),  # exactly on the grid: 48 / 4 = 12
    (1.0, 15.0, 16),  # 15 frames -> 3.75 latents' worth -> 4
    (0.1, 15.0, 0),  # 1.5 -> 0.375 -> 0
    (4.0, 15.0, 60),
    (2.0, 16.0, 32),
    (1.1, 16.0, 16),  # 17.6 -> 4.4 -> 4
])
def test_a_keyframe_snaps_to_the_nearest_multiple_of_4_frames(seconds, fps, frame):
    # off the end line (a 60 s timeline ending on frame 900)
    assert av.keyframe_frame(seconds, fps, 60.0, 900) == frame


@pytest.mark.parametrize("seconds, fps, frame", [
    (2.0, 25.0, 52),  # 12.5 latents' worth: 13, where Python's round (half to even) gives 12, frame 48
    (10.0, 25.0, 252),  # 62.5 -> 63
    (0.75, 24.0, 20),  # 4.5 -> 5
    (0.125, 16.0, 4),  # 0.5 -> 1
])
def test_a_keyframe_halfway_between_two_grid_frames_takes_the_later_as_the_editor_does(seconds, fps, frame):
    # the editor's keyFrame and frameAt round with Math.round (half up): the run puts a keyframe where the
    # editor draws it (off the end line: a 60 s timeline ending on frame 900)
    assert av.keyframe_frame(seconds, fps, 60.0, 900) == frame


@pytest.mark.parametrize("clock_args, duration, frames, end", [
    ((16.0, 2, 30.0), 5.0, 76, 76),  # T on frame 75, the video's last; E its own time 5.067 s, past T
    ((16.0, 2, 30.0), 73 / 15, 74, 76),  # T on frame 73: the grid frame nearest T is 72, not E
    ((16.0, 2, 30.0), 5.1, 77, 76),  # T on frame 76.5: E at 5.067 s, half a frame before T
    ((25.0, 1, 30.0, "resample"), 2.0, 51, 52),  # T on frame 50: 12.5 latents, half up 13: 52, E too
    ((16.0, 1, 16.0), 41 / 16, 41, 40),  # T on frame 41
])
def test_a_keyframe_on_the_end_line_lands_on_the_end_frame(clock_args, duration, frames, end):
    """The timeline's end line is its duration T; the video ends on E = end_frame(frames_to_cover(T)), whose own
    time lies up to 4 frames past T or half a frame before it. A keyframe stored at T, also as the editor stores
    it (6 decimals), lands on E; a time off the line by more than the tolerance takes the nearest grid frame; every
    grid frame before E lies before T, so the end line keeps the frames' order."""
    clock = av.make_clock(*clock_args)
    fps = clock["audio_map_fps"]
    assert av.frames_to_cover(duration, clock) == frames and av.end_frame(frames) == end
    for stored in (duration, round(duration, 6), duration + av.KEYFRAME_TOLERANCE / 2):
        assert av.keyframe_frame(stored, fps, duration, end) == end
    off = duration - 2 * av.KEYFRAME_TOLERANCE
    assert av.keyframe_frame(off, fps, duration, end) == math.floor(off * fps / 4 + 0.5) * 4
    assert (end - 4) / fps < duration and abs(end / fps - duration) < 4 / fps
    assert av.keyframe_frame(end / fps, fps, duration, end) == end  # E's own time, off the line, is E too
