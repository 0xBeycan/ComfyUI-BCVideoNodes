"""The S2V audio-video conditioning against core ComfyUI's own helpers and nodes: the audio buckets of a
whole plan picked by core's get_audio_embed_bucket_fps at the clock's rate (15 fps: feature 2i,
16 fps: core's rounding) and equal to core's wan_sound_to_video at its own 16 fps; the S2V input
copy's offset and compression; silence padding up to the plan's last bucket; a chunk's audio
window, motion and pose slice at its place in the concatenated latent, a pose past its end extended
as tail_padding says (the official indices, tests/sampler_fakes.py); the start concat equal to core's
FLF (pixel rows); each image's official resize kernel; the start-from-ref motion; the speaker gate's latent weights (the +3 fix:
libs/av_timing.latent_of_frame) and its two-speaker timeline; Bernini's context latents equal to core's
BerniniConditioning's on the videos extended to the plan's frames. The audio encoder and the VAE are
stand-ins (tests/s2v_fakes.py: TimeEncoder, FrameVAE). Runs where ComfyUI is importable.
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, s2v  # noqa: E402
from sampler_fakes import EXTENDED  # noqa: E402
from wan_fakes import core, wan  # noqa: E402,F401


def clock(gen=16.0, multiplier=2, out=30.0, retime="interpolate"):
    return av.make_clock(gen, multiplier, out, retime)


def speech(seconds, rate=48000, channels=2):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, channels, round(seconds * rate)) - 0.5, "sample_rate": rate}


def config(**values):
    return s2v.S2VConditioningConfig(**values)


@pytest.fixture
def nodes_wan(core):
    """comfy_extras.nodes_wan, imported with core's `nodes` stubbed (it reads nodes.MAX_RESOLUTION)."""
    import comfy_extras.nodes_wan

    return comfy_extras.nodes_wan


# --- the audio -------------------------------------------------------------------------------------

@pytest.mark.parametrize("fps", [15, 16])
def test_bucket_i_reads_the_feature_core_picks_at_the_map_rate(nodes_wan, fps):
    """A ramp encoder: each bucket's value is the 30 Hz feature it took. At 15 fps that is 2i, at 16
    fps round(1.875 i) (libs/av_timing.bucket_source_index, core's get_sample_indices)."""
    the_clock = clock(gen=fps, multiplier=1, out=fps)
    buckets = 160
    embed = s2v.audio_buckets(TimeEncoder(), speech(4.0), the_clock, s2v.EXACT, 0, buckets)
    assert embed.shape == (1, 2, 3, buckets)
    picked = embed[0, 0, 0].round().long().tolist()
    assert picked == [av.bucket_source_index(i, fps) for i in range(buckets)]
    if fps == 15:
        assert picked == [2 * i for i in range(buckets)]
    assert torch.allclose(embed[0, 1], embed[0, 0] + 1000)  # the layers stay apart


def test_a_16_fps_clip_is_core_s_wan_sound_to_video(nodes_wan):
    """On a 16 fps clock (core's fixed rate) and audio longer than the chunk, the first chunk's
    buckets are core's own: wan_sound_to_video with the same encoder output."""
    audio = speech(6.0)
    encoder = TimeEncoder()
    embed = s2v.audio_buckets(encoder, audio, clock(16, 1, 16), s2v.EXACT, 0, 80)
    encoded = TimeEncoder().encode_audio(encoder.waveforms[0], 16000)
    positive, _, _, _ = nodes_wan.wan_sound_to_video([[torch.zeros(1), {}]], [[torch.zeros(1), {}]], None, 64, 64, 77, 1,
                                                      audio_encoder_output=encoded)
    assert torch.equal(embed, positive[0][1]["audio_embed"])


def test_the_audio_is_padded_with_silence_up_to_the_last_bucket(nodes_wan):
    """A 1 s speech in a 16 s plan: the encoder gets the S2V copy and zero samples after it, enough
    that every bucket is a real feature (no zero vector, the negative's audio)."""
    encoder = TimeEncoder()
    audio = speech(1.0)
    embed = s2v.audio_buckets(encoder, audio, clock(), s2v.EXACT, 0, 240)
    waveform = encoder.waveforms[0]
    copy = av.s2v_copy(audio)["waveform"]
    assert torch.equal(waveform[..., :copy.shape[-1]], copy) and not waveform[..., copy.shape[-1]:].any()
    assert embed[0, 0, 0].round().long().tolist() == [2 * i for i in range(240)]
    assert (embed[0, 0, 0, 1:] != 0).all()


def test_the_offset_shifts_the_s2v_copy_only():
    audio = speech(2.0)
    copy = av.s2v_copy(audio)["waveform"]
    later, fps = s2v.s2v_input(audio, clock(), s2v.EXACT, 3)
    earlier, _ = s2v.s2v_input(audio, clock(), s2v.EXACT, -3)
    assert fps == 15.0
    shift = 3 * 16000 // 15  # 3 frames at 15 fps: 3200 samples
    assert torch.equal(later["waveform"], copy[..., shift:])
    assert not earlier["waveform"][..., :shift].any() and torch.equal(earlier["waveform"][..., shift:], copy)
    assert audio["waveform"].shape[-1] == 96000  # the speech itself is untouched


def test_compressed_maps_at_gen_fps_on_a_faster_copy():
    audio = speech(3.0)
    compressed, fps = s2v.s2v_input(audio, clock(), s2v.COMPRESSED, 0)
    assert fps == 16.0 and compressed["sample_rate"] == 16000
    # 16 x 2 / 30 = 16/15 faster: the 16 kHz copy resampled to 15 kHz, played at 16 kHz
    assert torch.equal(compressed["waveform"], av.resample(av.s2v_copy(audio), 15000)["waveform"])
    with pytest.raises(ValueError, match="retime interpolate"):
        s2v.s2v_input(audio, clock(25.0, 2, 30.0, "resample"), s2v.COMPRESSED, 0)
    with pytest.raises(ValueError, match="mapping"):
        s2v.map_fps(clock(), "relabel")


# --- the speaker gate ------------------------------------------------------------------------------

@pytest.mark.parametrize("start", [1, 4, 5, 63, 64, 65, 66, 67])
def test_a_latent_is_open_from_the_latent_that_shows_the_first_open_frame(start):
    """The +3 fix: a speaker opening at frame s opens latent (s + 3) // 4, the one whose frames
    4g-3..4g show it (libs/av_timing.latent_of_frame), not s // 4, the latent of frames 4g..4g+3."""
    frames = 81
    per_frame = torch.tensor([1.0 if f >= start else 0.0 for f in range(frames)])
    per_latent = s2v._per_latent(per_frame, av.latent_count(frames))
    first = int(per_latent.nonzero()[0])
    assert first == av.latent_of_frame(start)
    assert (first == start // 4) == (start % 4 == 0)  # s // 4 is right on the 4k grid only
    assert per_latent[first:].all() and not per_latent[:first].any()


def lines(*spans):
    return [{"line_id": i, "speaker": who, "lang": "en", "text": "", "start_s": a, "end_s": b} for i, (who, a, b) in enumerate(spans)]


def test_a_speaker_s_mask_is_open_while_they_speak_and_in_the_pauses():
    timeline = lines(("A", 0.0, 1.0), ("B", 1.4, 2.0))  # at 15 fps: A frames 0-14, pause 15-20, B 21-29
    weights = s2v.speaker_weights(timeline, ["A", "B"], 40, 15.0, 0, 0)
    a, b = weights.tolist()
    assert a[:15] == [1.0] * 15 and b[:15] == [0.0] * 15
    assert a[15:21] == b[15:21] == [1.0] * 6
    assert a[21:30] == [0.0] * 9 and b[21:30] == [1.0] * 9
    assert a[30:] == b[30:] == [1.0] * 10  # after the last line: silence, everyone's


def test_the_crossfade_ramps_inside_the_open_run():
    timeline = lines(("A", 0.0, 1.0), ("B", 1.0, 2.0))
    a, b = s2v.speaker_weights(timeline, ["A", "B"], 30, 15.0, 0, 4).tolist()
    assert a[:11] == [1.0] * 11 and a[11:15] == [1.0, 0.75, 0.5, 0.25]  # no ramp at the clip's start
    assert b[15:19] == [0.25, 0.5, 0.75, 1.0] and b[26:] == [1.0] * 4  # nor at its end


def test_the_offset_moves_the_speakers_with_the_audio():
    timeline = lines(("A", 0.0, 1.0), ("B", 1.0, 2.0))
    a, b = s2v.speaker_weights(timeline, ["A", "B"], 30, 15.0, 3, 0).tolist()
    assert b[12] == 1.0 and a[12] == 0.0 and a[11] == 1.0  # frame 12 shows the audio of frame 15


def plan_of(*latents, the_clock=None):
    return av.av_plan(the_clock or clock(), list(latents))


def test_one_mask_gates_its_tokens_on_every_latent():
    plan = plan_of(3)
    mask = torch.zeros(1, 64, 128)
    mask[:, :, :64] = 1.0  # the left half
    gate = s2v.speaker_gate([mask], None, plan, 128, 64, 0, 4, 1.5)
    assert gate.shape == (1, 3, 4, 8) and s2v.token_grid(128, 64) == (4, 8)
    assert torch.equal(gate[0, :, :, :4], torch.full((3, 4, 4), 1.5)) and not gate[0, :, :, 4:].any()


def test_no_mask_is_core_or_a_uniform_scale():
    plan = plan_of(2)
    assert s2v.speaker_gate([], None, plan, 64, 64, 0, 4, 1.0) is None
    assert torch.equal(s2v.speaker_gate([], None, plan, 64, 64, 0, 4, 0.5), torch.full((1, 2, 4, 4), 0.5))


def test_two_masks_follow_the_two_speakers():
    plan = plan_of(9)  # 33 frames at 15 fps
    left, right = torch.zeros(1, 64, 64), torch.zeros(1, 64, 64)
    left[..., :32], right[..., 32:] = 1.0, 1.0
    timeline = lines(("A", 0.0, 1.0), ("B", 1.0, 2.2))  # A frames 0-14, B frames 15-32
    gate = s2v.speaker_gate([left, right], timeline, plan, 64, 64, 0, 0, 1.0)[0]
    # latent 3 shows frames 9-12 (A), latent 4 frames 13-16 (A and B), latent 5 frames 17-20 (B)
    assert gate[3, :, :2].all() and not gate[3, :, 2:].any()
    assert gate[4].all()
    assert gate[5, :, 2:].all() and not gate[5, :, :2].any()
    with pytest.raises(ValueError, match="two speakers"):
        s2v.speaker_gate([left, right], None, plan, 64, 64, 0, 0, 1.0)
    with pytest.raises(ValueError, match="two speakers"):
        s2v.speaker_gate([left, right], lines(("A", 0.0, 1.0)), plan, 64, 64, 0, 0, 1.0)


# --- the clip and its chunks -----------------------------------------------------------------------

def test_the_first_chunk_s_start_concat_is_core_s_flf(nodes_wan):
    """A start image of 1 and of 2 frames: the first chunk's concat image and mask are core's
    WanFirstLastFrameToVideo's (its pixel rows: n + 3 rows known); the next chunk has none."""
    torch.manual_seed(3)
    for n in (1, 2):
        start = torch.rand(n, 64, 64, 3)
        clip = prepared(plan_of(5, 5), start_image=start)
        first, _, _ = s2v.chunk_conditioning(clip, 0, cond(), cond(), FrameVAE())
        second, _, _ = s2v.chunk_conditioning(clip, 1, cond(), cond(), FrameVAE(), torch.zeros(1, 16, 5, 8, 8))
        positive = nodes_wan.WanFirstLastFrameToVideo.execute([[torch.zeros(1), {}]], [[torch.zeros(1), {}]], FrameVAE(), 64, 64, 17, 1,
                                                              start_image=start).args[0]
        for key in ("concat_latent_image", "concat_mask"):
            assert torch.equal(first[0][1][key], positive[0][1][key])
            assert key not in second[0][1]


def test_start_from_ref_puts_the_image_in_the_last_6_motion_frames():
    vae = FrameVAE()
    image = torch.full((1, 64, 64, 3), 0.25)
    motion = s2v.reference_motion(vae, image, 64, 64)
    frames = vae.encoded[0]
    assert frames.shape[0] == s2v.MOTION_FRAMES == 73
    assert torch.equal(frames[-6:], image.expand(6, -1, -1, -1)) and (frames[:-6] == 0.5).all()
    assert motion.shape[2] == s2v.MOTION_LATENTS == 19


def cond():
    return [[torch.zeros(1, 4, 8), {"pooled_output": None}]]


def prepared(the_plan, **kwargs):
    defaults = dict(config=config(), audio_encoder=TimeEncoder(), audio=speech(12.0), lines=None, vae=FrameVAE(),
                    width=64, height=64, tail_padding="last_frame")
    return s2v.prepare(the_plan, **dict(defaults, **kwargs))


def test_each_chunk_reads_its_place_in_the_clip(nodes_wan):
    the_plan = plan_of(20, 12, 20)
    pose = torch.arange(the_plan["total_frames"] + 10, dtype=torch.float32)[:, None, None, None].expand(-1, 64, 64, 3) / 1000
    clip = prepared(the_plan, control_video=pose, ref_image=torch.rand(1, 64, 64, 3))
    concatenated = None
    for index, chunk in enumerate(the_plan["chunks"]):
        positive, negative, latent = s2v.chunk_conditioning(clip, index, cond(), cond(), FrameVAE(), concatenated)
        values = positive[0][1]
        start, count = chunk["start_latent"], chunk["latent_count"]
        assert torch.equal(values["audio_embed"], clip["buckets"][..., 4 * start:4 * (start + count)])
        assert not negative[0][1]["audio_embed"].any() and negative[0][1]["audio_embed"].shape == values["audio_embed"].shape
        assert values["reference_latents"] == [clip["reference"]]
        # pose latent q shows the frames of global latent start + q: its last frame is 4 (start + q)
        pose_frames = (values["control_video"][0, 0, :, 0, 0] * 1000).round().long().tolist()
        assert pose_frames == [4 * (start + q) for q in range(count)]
        assert latent["samples"].shape == (1, 16, count, 8, 8)
        if index == 0:
            assert "reference_motion" not in values
        else:
            assert torch.equal(values["reference_motion"], concatenated[:, :, -19:])
        part = torch.full_like(latent["samples"], float(index + 1))
        concatenated = part if concatenated is None else torch.cat((concatenated, part), dim=2)


def bernini(*streams):
    """A conditioning as BerniniConditioning leaves it: its context latents in the options."""
    return [[torch.zeros(1, 4, 8), {"pooled_output": None, s2v.CONTEXT_LATENTS: list(streams)}]]


def test_bernini_s_source_video_follows_the_chunk(nodes_wan):
    """A context stream of a latent per plan latent (the source video) is cut to each chunk's latents,
    as core cuts it to a context window; a one-latent stream (a reference image) stays whole; on the
    positive and the negative alike."""
    the_plan = plan_of(5, 3, 4)
    source = torch.arange(12, dtype=torch.float32)[None, None, :, None, None].expand(1, 16, 12, 8, 8)
    image = torch.rand(1, 16, 1, 6, 10)
    clip = prepared(the_plan)
    concatenated = torch.zeros(1, 16, 12, 8, 8)
    for index, chunk in enumerate(the_plan["chunks"]):
        start, count = chunk["start_latent"], chunk["latent_count"]
        positive, negative, _ = s2v.chunk_conditioning(clip, index, bernini(source, image), bernini(source, image), FrameVAE(),
                                                       concatenated[:, :, :start] if index else None)
        for conditioning in (positive, negative):
            window, whole = conditioning[0][1][s2v.CONTEXT_LATENTS]
            assert window[0, 0, :, 0, 0].tolist() == list(range(start, start + count))
            assert whole is image


def test_a_context_stream_of_another_length_stays_whole_in_every_chunk(nodes_wan):
    """Core's context-window rule (WAN21.resize_cond_for_context_window): only a stream as long as the
    sampled latent is windowed; a stream of 6 latents on a plan of 8 (5 + 3) is every chunk's whole."""
    the_plan = plan_of(5, 3)
    clip = prepared(the_plan)
    other = torch.rand(1, 16, 6, 8, 8)
    concatenated = torch.zeros(1, 16, 8, 8, 8)
    for index, chunk in enumerate(the_plan["chunks"]):
        motion = concatenated[:, :, :chunk["start_latent"]] if index else None
        positive, negative, _ = s2v.chunk_conditioning(clip, index, bernini(other), bernini(other), FrameVAE(), motion)
        assert positive[0][1][s2v.CONTEXT_LATENTS][0] is other and negative[0][1][s2v.CONTEXT_LATENTS][0] is other


def test_the_gate_rides_in_the_model_conds_of_both(nodes_wan):
    clip = prepared(plan_of(4, 4), config=config(inject_scale=2.0))
    positive, negative, _ = s2v.chunk_conditioning(clip, 1, cond(), cond(), FrameVAE(), torch.zeros(1, 16, 4, 8, 8))
    for conditioning in (positive, negative):
        gate = conditioning[0][1]["model_conds"][s2v.GATE]
        assert torch.equal(gate.cond, torch.full((1, 4, 4, 4), 2.0))


def test_without_a_pose_the_control_is_core_s_zero(nodes_wan):
    import comfy.latent_formats

    positive, _, _ = s2v.chunk_conditioning(prepared(plan_of(5, 5)), 1, cond(), cond(), FrameVAE(), torch.zeros(1, 16, 5, 8, 8))
    zero = comfy.latent_formats.Wan21().process_out(torch.zeros(1, 16, 5, 8, 8))
    assert torch.equal(positive[0][1]["control_video"], zero)


@pytest.mark.parametrize("padding", ["last_frame", "ping_pong"])
def test_the_pose_past_its_end_is_extended_as_tail_padding_says(nodes_wan, padding):
    """A 10-frame pose under a plan of 5 + 5 latents: chunk 1 reads frames 20-37, all past the pose's
    end, as the official padding picks them; its latent q shows frame 4 (5 + q)."""
    pose = (torch.arange(10, dtype=torch.float32) / 1000)[:, None, None, None].expand(-1, 64, 64, 3)
    clip = prepared(plan_of(5, 5), control_video=pose, tail_padding=padding)
    positive, _, _ = s2v.chunk_conditioning(clip, 1, cond(), cond(), FrameVAE(), torch.zeros(1, 16, 5, 8, 8))
    got = (positive[0][1]["control_video"][0, 0, :, 0, 0] * 1000).round().long().tolist()
    assert got == [EXTENDED[padding](10, 37)[4 * (5 + q)] for q in range(5)]


def bernini_config(source, reference_video=None, images=None, size=848):
    return {"source_video": source, "reference_video": reference_video, "reference_images": images or {}, "ref_max_size": size}


@pytest.mark.parametrize("padding", ["last_frame", "ping_pong"])
def test_bernini_s_context_is_core_s_on_the_extended_videos(core, padding):
    """bernini_context through core's own BerniniConditioning: its context latents equal core's node called
    on the source and reference video extended to the plan's 21 frames (the official padding indices),
    the reference images as core's slots; positive and negative alike."""
    from comfy_extras.nodes_bernini import BerniniConditioning

    core.mappings["BerniniConditioning"] = BerniniConditioning
    torch.manual_seed(5)
    source, reference, image = torch.rand(9, 48, 80, 3), torch.rand(30, 40, 24, 3), torch.rand(2, 32, 16, 3)
    vae = FrameVAE()
    positive, negative = s2v.bernini_context(cond(), cond(), vae, bernini_config(source, reference, {"reference_image_0": image}, 32),
                                             64, 64, 21, padding)
    extended = source[EXTENDED[padding](9, 21)]
    expected = BerniniConditioning.execute(cond(), cond(), FrameVAE(), 64, 64, 21, 1, source_video=extended,
                                           reference_video=reference, reference_images={"reference_image_0": image},
                                           ref_max_size=32).args[0][0][1][s2v.CONTEXT_LATENTS]
    for conditioning in (positive, negative):
        streams = conditioning[0][1][s2v.CONTEXT_LATENTS]
        assert len(streams) == len(expected) == 4  # the source, the reference video, a stream per image frame
        assert all(torch.equal(a, b) for a, b in zip(streams, expected))
    assert streams[0].shape[2] == 6  # one latent per plan latent: windowed per chunk


def test_bernini_s_half_clips_reach_core_requantized(core):
    """A half-precision source (Load Video at fp16) is handed to core's node as float32 at the 8-bit levels."""
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        return kwargs["positive"], kwargs["negative"], {"samples": None}

    core.mappings["BerniniConditioning"] = core.node("BerniniConditioning", record)
    source = (torch.arange(5, dtype=torch.float32) * 51 / 255)[:, None, None, None].expand(-1, 8, 8, 3).half()
    s2v.bernini_context(cond(), cond(), FrameVAE(), bernini_config(source), 64, 64, 5, "last_frame")
    assert seen["source_video"].dtype == torch.float32 and torch.equal(seen["source_video"], source.float().mul(255).round().div(255))
    assert seen["reference_images"] == {} and "reference_video" not in seen and seen["length"] == 5


def test_start_from_ref_needs_the_image():
    with pytest.raises(ValueError, match="connect ref_image"):
        prepared(plan_of(4), config=config(start_from_ref=True))


def test_each_s2v_image_is_resized_with_the_official_kernel(nodes_wan):
    """The official S2V resizes the reference, the start-from-ref frames and the pose with torchvision's
    Resize (antialiased bilinear); the I2V-trunk start image is the official Wan I2V's (plain bicubic)."""
    vae = FrameVAE()
    ref, start = torch.rand(1, 112, 96, 3), torch.rand(1, 112, 96, 3)
    pose = torch.rand(30, 112, 96, 3)
    clip = prepared(plan_of(5, 5), vae=vae, ref_image=ref, start_image=start, control_video=pose,
                    config=config(start_from_ref=True))
    reference, motion = vae.encoded[:2]
    assert torch.equal(reference, wan.resized(ref, 64, 64, wan.BILINEAR_AA))
    assert torch.equal(motion[-1], wan.resized(ref, 64, 64, wan.BILINEAR_AA)[0])
    s2v.chunk_conditioning(clip, 0, cond(), cond(), vae)
    control, concat = vae.encoded[2:4]
    assert torch.equal(control, wan.resized(pose[:17], 64, 64, wan.BILINEAR_AA))
    assert torch.equal(concat[0], wan.resized(start, 64, 64, wan.BICUBIC)[0])
