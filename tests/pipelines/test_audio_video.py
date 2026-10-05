"""The S2V audio-video conditioning against core ComfyUI's own helpers and nodes: the audio buckets of a
whole plan picked by core's get_audio_embed_bucket_fps at the clock's rate (15 fps: feature 2i,
16 fps: core's rounding) and equal to core's wan_sound_to_video at its own 16 fps; the S2V input
copy's offset and compression; the speech encoded as it is, the features past it from a second
encode padded with silence up to the plan's last bucket (one padded encode: the pod's experiment, and a
copy shorter than wav2vec2's 400-sample first frame); a
chunk's audio window at its place under the official audio history (3 buckets before 4 x its first
latent: every latent still ends at 4g, the seam latent reads 4S-3..4S, no bucket unread; core's
windows at 4S without it), its motion and pose slice, a pose past its end black (held: the pod's
experiment); the official rolling motion buffer (grey, with reference_only off the reference image in
its last 6 frames, the generated frames rolled in) against the official construction, and on core's own
Wan VAE network its causal encode; the Prompt Timeline's keyframes: the one at 0 s, the reference image,
required, by the trunk: on an I2V trunk its first frame the start concat, equal to core's FLF (pixel rows),
whatever reference_only says (logged), on a 16-channel trunk the reference (reference_only off: the first
chunk's motion too); on an I2V trunk a lock's chunk (a keyframe after 0 s, one on the clip's end) core's FLF
with the image over its last frames, the start image with it on the first chunk, a 16-channel trunk refusing
them; each image's
official resize kernel, and core's bilinear on every one under the resize_kernel switch; the inject
scale's gate; Bernini's context latents equal to core's BerniniConditioning's on the videos held to the
plan's frames. The audio
encoder and the VAE are stand-ins (tests/s2v_fakes.py: TimeEncoder, FrameVAE, TinyWanVAE). Runs where
ComfyUI is importable.
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, TinyWanVAE, s2v  # noqa: E402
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


def test_the_audio_past_the_speech_is_encoded_padded_with_silence_up_to_the_last_bucket(nodes_wan):
    """A 1 s speech in a 16 s plan: the encoder gets the S2V copy as it is, then the copy with zero
    samples after it, enough that every bucket is a real feature (no zero vector, the negative's audio)."""
    encoder = TimeEncoder()
    audio = speech(1.0)
    embed = s2v.audio_buckets(encoder, audio, clock(), s2v.EXACT, 0, 240)
    unpadded, padded = encoder.waveforms
    copy = av.s2v_copy(audio)["waveform"]
    assert torch.equal(unpadded, copy)
    assert torch.equal(padded[..., :copy.shape[-1]], copy) and not padded[..., copy.shape[-1]:].any()
    assert embed[0, 0, 0].round().long().tolist() == [2 * i for i in range(240)]
    assert (embed[0, 0, 0, 1:] != 0).all()


@pytest.mark.parametrize("padded_encode", [False, True])
def test_the_features_inside_the_speech_come_from_the_unpadded_encode(nodes_wan, padded_encode):
    """The official input is the speech as it is (core normalises over the whole input, its attention sees
    all of it): a 1 s speech is 29 features at 30 Hz, buckets 0-14 (feature 2i) read them; the buckets
    after them read the padded encode's features after the speech's last one. The encoder tags a
    feature with the length of the input it came from. padded_encode (the pod's experiment): one encode
    of the padded copy for every bucket."""
    encoder = TimeEncoder(length_tag=True)
    embed = s2v.audio_buckets(encoder, speech(1.0), clock(), s2v.EXACT, 0, 60, padded_encode=padded_encode)
    assert embed.shape == (1, 2, 3, 60) and embed.dtype == torch.float32
    lengths = [waveform.shape[-1] for waveform in encoder.waveforms]
    values = embed[0, 0, 0].double()
    assert values.round().long().tolist() == [2 * i for i in range(60)]
    tags = (values - values.round()) * 1e6  # the input's samples, to float32's precision

    def came_from(length):
        return [abs(tag - length) < 100 for tag in tags.tolist()]

    if padded_encode:
        assert len(lengths) == 1 and lengths[0] > 16000 and all(came_from(lengths[0]))
    else:
        assert len(lengths) == 2 and lengths[0] == 16000 and lengths[1] > 16000  # exactly two encodes
        assert av.bucket_source_index(14, 15) == 28 < 29 <= av.bucket_source_index(15, 15)
        assert came_from(16000) == [True] * 15 + [False] * 45 and came_from(lengths[1]) == [False] * 15 + [True] * 45


def test_wav2vec2_s_first_frame_is_400_samples(nodes_wan):
    """Core's wav2vec2 feature encoder (its conv stack, no padding) makes its first frame of 400 samples
    and refuses fewer, as the TimeEncoder stand-in does."""
    from comfy.audio_encoders.wav2vec2 import ConvFeatureEncoder

    from s2v_fakes import wav2vec_frames

    conv = ConvFeatureEncoder(4, operations=torch.nn)
    assert s2v.WAV2VEC_FRAME_SAMPLES == 400
    assert conv(torch.zeros(1, 400)).shape == (1, 1, 4) and wav2vec_frames(400) == 1
    with pytest.raises(RuntimeError, match="Kernel size can't be greater than actual input size"):
        conv(torch.zeros(1, 399))
    with pytest.raises(RuntimeError, match="Kernel size can't be greater than actual input size"):
        TimeEncoder().encode_audio(torch.zeros(1, 1, 399), 16000)


@pytest.mark.parametrize("seconds, offset, left", [(1.0, 15, 0), (0.22, 3, 320), (0.02, 0, 320)])
def test_a_copy_shorter_than_one_wav2vec2_frame_takes_every_bucket_from_the_padded_encode(nodes_wan, seconds, offset,
                                                                                           left):
    """A speech the offset cuts below wav2vec2's first frame (1 s at offset 15 on a 15 fps map: nothing left;
    0.22 s at offset 3: 320 samples) or a clip that short (20 ms) has no feature inside the speech: every
    bucket comes from one encode of the copy padded with silence, which core's encoder takes."""
    encoder = TimeEncoder(length_tag=True)
    audio = speech(seconds)
    copy, _ = s2v.s2v_input(audio, clock(), s2v.EXACT, offset)
    assert copy["waveform"].shape[-1] == left
    embed = s2v.audio_buckets(encoder, audio, clock(), s2v.EXACT, offset, 17)
    assert embed.shape == (1, 2, 3, 17)
    assert len(encoder.waveforms) == 1 and encoder.waveforms[0].shape[-1] >= s2v.WAV2VEC_FRAME_SAMPLES
    assert torch.equal(encoder.waveforms[0][..., :left], copy["waveform"]) and not encoder.waveforms[0][..., left:].any()
    assert embed[0, 0, 0].round().long().tolist() == [2 * i for i in range(17)]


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


# --- the audio gate --------------------------------------------------------------------------------

def plan_of(*latents, the_clock=None):
    return av.av_plan(the_clock or clock(), list(latents))


def test_the_gate_is_the_inject_scale_on_every_token():
    plan = plan_of(3)
    assert s2v.audio_gate(plan, 64, 64, 1.0) is None  # core: every token at scale 1
    assert s2v.token_grid(128, 64) == (4, 8)
    assert torch.equal(s2v.audio_gate(plan, 128, 64, 1.5), torch.full((1, 3, 4, 8), 1.5))


# --- the clip and its chunks -----------------------------------------------------------------------

def test_on_an_i2v_trunk_the_reference_image_is_the_start_concat_of_core_s_flf(nodes_wan):
    """The reference image on a 36-channel trunk, of 1 and of 2 frames: its first frame is the video's first frame,
    the first chunk's concat image and mask core's WanFirstLastFrameToVideo's of that frame (its pixel rows:
    4 rows known); no reference latent, no motion; the next chunk has no concat."""
    torch.manual_seed(3)
    for n in (1, 2):
        image = torch.rand(n, 64, 64, 3)
        vae = FrameVAE()
        clip = prepared(plan_of(5, 5), vae=vae, channels=s2v.I2V_CHANNELS, reference_image=image)
        assert clip["reference"] is None and clip["motion"] is None and vae.encoded == []
        first, _, _ = s2v.chunk_conditioning(clip, 0, cond(), cond(), FrameVAE())
        second, _, _ = s2v.chunk_conditioning(clip, 1, cond(), cond(), FrameVAE(), torch.zeros(1, 16, 5, 8, 8))
        positive = nodes_wan.WanFirstLastFrameToVideo.execute([[torch.zeros(1), {}]], [[torch.zeros(1), {}]], FrameVAE(), 64, 64, 17, 1,
                                                              start_image=image[:1]).args[0]
        assert "reference_latents" not in first[0][1]
        for key in ("concat_latent_image", "concat_mask"):
            assert torch.equal(first[0][1][key], positive[0][1][key])
            assert key not in second[0][1]


def test_on_a_16_channel_trunk_the_reference_image_is_the_reference():
    """The same image on a 16-channel trunk: its first frame encoded as the reference latent of every chunk,
    no concat."""
    image = torch.rand(2, 64, 64, 3, generator=torch.Generator().manual_seed(4))
    vae = FrameVAE()
    clip = prepared(plan_of(5, 5), vae=vae, reference_image=image)
    assert clip["start_image"] is None and len(vae.encoded) == 1 and torch.equal(vae.encoded[0], image[:1])
    for index in (0, 1):
        positive, _, _ = s2v.chunk_conditioning(clip, index, cond(), cond(), FrameVAE(), None if index == 0 else torch.zeros(1, 16, 5, 8, 8))
        assert positive[0][1]["reference_latents"] == [clip["reference"]] and "concat_latent_image" not in positive[0][1]


def trunk(in_dim):
    import types

    return types.SimpleNamespace(model=types.SimpleNamespace(model_config=types.SimpleNamespace(unet_config={"in_dim": in_dim})))


def flf(nodes_wan, length, start_image=None, end_image=None):
    """Core WanFirstLastFrameToVideo's positive conditioning at 64 x 64 on FrameVAE."""
    return nodes_wan.WanFirstLastFrameToVideo.execute([[torch.zeros(1), {}]], [[torch.zeros(1), {}]], FrameVAE(), 64, 64, length, 1,
                                                      start_image=start_image, end_image=end_image).args[0][0][1]


def test_on_an_i2v_trunk_a_lock_s_chunk_is_core_s_first_last_frame(nodes_wan):
    """Chunks of 5, 5 and 3 latents (frames 0-16, 17-36, 37-48), keyframes on 0 (the start image), 16 and 36 (the
    ends of chunks 0 and 1): chunk 0's concat is core FLF of the start image and the first keyframe at 17 frames,
    chunk 1's core FLF of the second keyframe alone at 17 frames (the keyframe over the chunk's last frame row, known
    there); chunk 2 has no concat. Images at the video's size: no resize either side."""
    torch.manual_seed(5)
    start, first, second = (torch.rand(1, 64, 64, 3) for _ in range(3))
    keys = {"fps": 15.0, "keys": [(0, start), (16, first), (36, second)]}
    image, locks = s2v.s2v_keyframes(keys, 15.0, 49, trunk(36))
    assert image is start and [(lock.frame, lock.image.shape[0]) for lock in locks] == [(16, 1), (36, 1)]
    clip = prepared(plan_of(5, 5, 3), channels=s2v.I2V_CHANNELS, reference_image=image, locks=locks)
    motion = torch.zeros(1, 16, 19, 8, 8)
    chunks = [s2v.chunk_conditioning(clip, index, cond(), cond(), FrameVAE(), None if index == 0 else motion)[0][0][1]
              for index in range(3)]
    for got, want in ((chunks[0], flf(nodes_wan, 17, start, first)), (chunks[1], flf(nodes_wan, 17, end_image=second))):
        for key in ("concat_latent_image", "concat_mask"):
            assert torch.equal(got[key], want[key])
    assert "concat_latent_image" not in chunks[2]


def test_a_keyframe_on_the_clip_s_end_fills_its_end_frames():
    """A keyframe on a 46-frame clip's end frame, 48 (the last of 13 latents; the timeline's end line): it fills
    frames 45-48, the clip's last frame and the 3 past it."""
    start, image = (torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(seed)) for seed in (6, 7))
    _, (lock,) = s2v.s2v_keyframes({"fps": 15.0, "keys": [(0, start), (48, image)]}, 15.0, 46, trunk(36))
    assert lock.frame == 48 and lock.name == "the keyframe at frame 48 (3.20 s)" and lock.image.shape == (4, 64, 64, 3)
    assert all(torch.equal(frame, image[0]) for frame in lock.image)


def test_the_reference_image_is_required_and_a_16_channel_trunk_refuses_the_other_keyframes():
    """No keyframe at 0 s: no reference image, on any trunk. A 16-channel trunk takes the one at 0 s alone and
    refuses any keyframe after it."""
    image = torch.rand(1, 64, 64, 3)
    for keys in ([], [(16, image)]):
        with pytest.raises(ValueError, match="No reference image: place the reference image at 0 s on the Prompt Timeline"):
            s2v.s2v_keyframes({"fps": 15.0, "keys": keys}, 15.0, 49, trunk(36))
    assert s2v.s2v_keyframes({"fps": 15.0, "keys": [(0, image)]}, 15.0, 49, trunk(16)) == (image, [])
    with pytest.raises(ValueError, match="dense S2V has no first/last-frame mask: keyframes after 0 s need an I2V trunk "
                                         "with the S2V module or IS2V"):
        s2v.s2v_keyframes({"fps": 15.0, "keys": [(0, image), (16, image)]}, 15.0, 49, trunk(16))


@pytest.mark.parametrize("reference_only", [True, False])
def test_reference_only_has_no_effect_on_a_36_channel_trunk(caplog, reference_only):
    """A 36-channel trunk always starts the video on the image at 0 s: either way the same start image, no reference
    and no motion, logged once at info, no error."""
    caplog.set_level("INFO", logger="BCVideoNodes")
    image = torch.rand(1, 64, 64, 3)
    vae = FrameVAE()
    clip = prepared(plan_of(4), vae=vae, channels=s2v.I2V_CHANNELS, reference_image=image,
                    config=config(reference_only=reference_only))
    assert clip["reference"] is None and clip["motion"] is None and clip["start_reference"] is None
    assert torch.equal(clip["start_image"], image) and vae.encoded == []
    assert caplog.text.count("the 36-channel trunk always starts the video on the image at 0 s (reference_only has no "
                             "effect there)") == 1


def test_the_trunk_is_read_off_the_models():
    import types

    def model(in_dim):
        return types.SimpleNamespace(model=types.SimpleNamespace(model_config=types.SimpleNamespace(unet_config={"in_dim": in_dim})))

    assert s2v.trunk_channels(model(36), model(36)) == s2v.I2V_CHANNELS == 36 and s2v.trunk_channels(model(16), None) == 16
    with pytest.raises(ValueError, match=r"different trunks \(16 and 36 input channels\)"):
        s2v.trunk_channels(model(36), model(16))


def test_reference_only_off_puts_the_image_in_the_last_6_motion_frames():
    """reference_only off, the official --start_from_ref: the reference image (resized once, the reference
    latent's image) in the last 6 of the 73 grey motion frames, encoded: the first chunk's 19 motion latents. On
    (the default, the official default): no motion."""
    vae = FrameVAE()
    image = torch.full((1, 64, 64, 3), 0.25)
    assert s2v.S2VConditioningConfig().reference_only is True
    clip = prepared(plan_of(4), vae=vae, reference_image=image, config=config(reference_only=False))
    reference, frames = vae.encoded
    assert torch.equal(reference, image) and torch.equal(clip["start_reference"], image)
    assert frames.shape[0] == s2v.MOTION_FRAMES == 73
    assert torch.equal(frames[-6:], image.expand(6, -1, -1, -1)) and (frames[:-6] == 0.5).all()
    assert clip["motion"].shape[2] == s2v.MOTION_LATENTS == 19
    assert prepared(plan_of(4), reference_image=image)["motion"] is None


def official_buffer(chunks, reference=None, size=8):
    """The official motion buffer (speech2video.py:479-507, 658-667) after `chunks` (the frames each chunk
    showed, in order): 73 frames of zeros in [-1, 1] (grey), the reference in the last 6 with
    --start_from_ref, then per chunk n = min(73, its frames), cat(buffer[n:], its last n)."""
    buffer = torch.full((73, size, size, 3), 0.5)
    if reference is not None:
        buffer[-6:] = reference
    for frames in chunks:
        n = min(73, frames.shape[0])
        buffer = torch.cat([buffer[n:], frames[-n:]])
    return buffer


@pytest.mark.parametrize("starts_from_ref", [False, True])
def test_the_motion_buffer_is_the_official_rolling_buffer(starts_from_ref):
    """motion_frames of the frames generated so far is the official buffer rolled chunk by chunk: chunk 0
    of 12 latents (45 frames) leaves 28 grey frames (with reference_only off the image in frames 22-27)
    before them; another chunk of 12 (48 frames) rolls them out; past 73 frames it is their last 73."""
    torch.manual_seed(1)
    reference = torch.full((1, 8, 8, 3), 0.25) if starts_from_ref else None
    chunks = [torch.rand(45, 8, 8, 3), torch.rand(48, 8, 8, 3), torch.rand(20, 8, 8, 3)]
    for done in range(len(chunks) + 1):
        generated = torch.cat(chunks[:done]) if done else None
        got = s2v.motion_frames(generated, 8, 8, reference)
        assert got.shape == (73, 8, 8, 3) and torch.equal(got, official_buffer(chunks[:done], reference)), done
    after_chunk_0 = s2v.motion_frames(chunks[0], 8, 8, reference)
    assert (after_chunk_0[:22] == 0.5).all() and torch.equal(after_chunk_0[28:], chunks[0])
    assert (after_chunk_0[22:28] == (0.25 if starts_from_ref else 0.5)).all()


def test_the_buffer_after_a_12_latent_chunk_on_core_s_vae():
    """Core's own Wan VAE network (causal): after chunk 0 of S = 12 latents the buffer holds 28 grey frames,
    chunk 0's frame 0 at buffer frame 28, inside latent 7 (frames 25-28); latents 0-6 read only grey frames,
    so they are the encode of 73 grey frames' first 7, and chunk 0's frame 0 moves latent 7 and not them."""
    torch.manual_seed(2)
    vae = TinyWanVAE()
    chunk = torch.rand(4 * 12 - 3, 16, 16, 3)
    motion = vae.encode(s2v.motion_frames(chunk, 16, 16))
    grey = vae.encode(torch.full((73, 16, 16, 3), 0.5))
    assert motion.shape[2] == 19 and torch.equal(motion[:, :, :7], grey[:, :, :7])
    moved = chunk.clone()
    moved[0] = 1.0 - moved[0]
    other = vae.encode(s2v.motion_frames(moved, 16, 16))
    assert torch.equal(other[:, :, :7], motion[:, :, :7]) and not torch.equal(other[:, :, 7], motion[:, :, 7])


def cond():
    return [[torch.zeros(1, 4, 8), {"pooled_output": None}]]


def prepared(the_plan, **kwargs):
    defaults = dict(config=config(), audio_encoder=TimeEncoder(), audio=speech(12.0), vae=FrameVAE(), width=64, height=64,
                    channels=16, reference_image=torch.full((1, 64, 64, 3), 0.25))
    return s2v.prepare(the_plan, **dict(defaults, **kwargs))


def test_each_chunk_reads_its_place_in_the_clip(nodes_wan):
    the_plan = plan_of(20, 12, 20)
    pose = torch.arange(the_plan["total_frames"] + 10, dtype=torch.float32)[:, None, None, None].expand(-1, 64, 64, 3) / 1000
    clip = prepared(the_plan, pose_video=pose, reference_image=torch.rand(1, 64, 64, 3))
    for index, chunk in enumerate(the_plan["chunks"]):
        motion = None if index == 0 else torch.full((1, 16, 19, 8, 8), float(index))
        positive, negative, latent = s2v.chunk_conditioning(clip, index, cond(), cond(), FrameVAE(), motion)
        values = positive[0][1]
        start, count = chunk["start_latent"], chunk["latent_count"]
        # the official audio history: the window from bucket 4S - 3 (bucket 0 before 0), 4L long
        assert values["audio_embed"][0, 0, 0].round().long().tolist() == [
            av.bucket_source_index(max(0, 4 * start - 3 + j), 15) for j in range(4 * count)]
        assert not negative[0][1]["audio_embed"].any() and negative[0][1]["audio_embed"].shape == values["audio_embed"].shape
        assert values["reference_latents"] == [clip["reference"]]
        # pose latent q shows the frames of global latent start + q: its last frame is 4 (start + q)
        pose_frames = (values["control_video"][0, 0, :, 0, 0] * 1000).round().long().tolist()
        assert pose_frames == [4 * (start + q) for q in range(count)]
        assert latent["samples"].shape == (1, 16, count, 8, 8)
        if index == 0:
            assert "reference_motion" not in values
        else:  # the loop's motion latents, as they are
            assert values["reference_motion"] is motion


@pytest.mark.parametrize("audio_prefix", [True, False])
def test_with_the_official_audio_history_every_bucket_is_read_and_latent_g_ends_at_4g(nodes_wan, audio_prefix):
    """The index trace of a plan of 20 + 12 + 20 latents at 15 fps (bucket i = feature 2i): chunk r's window
    (prepare's padded buckets from 4 x its first latent S) and the model's read set of its latent q (4q - 5 ..
    4q + 3 of the window, the window's first bucket before it: tests/models/test_wan_s2v.py) put every
    latent's last bucket at 4 (S + q), the seam latent reading 4S-3..4S, chunk 0 core's exactly (bucket 0
    before it), and every bucket of the plan read. Core's windows (audio_prefix off, the pod's experiment):
    latent q of the window from 4S reads 4q - 8 .. 4q, so buckets 4S-3..4S-1 of every seam go unread."""
    the_plan = plan_of(20, 12, 20)
    clip = prepared(the_plan, audio_prefix=audio_prefix)
    assert clip["buckets"].shape[-1] == the_plan["total_buckets"]
    read = set()
    for index, chunk in enumerate(the_plan["chunks"]):
        positive, _, _ = s2v.chunk_conditioning(clip, index, cond(), cond(), FrameVAE())
        window = [value // 2 for value in positive[0][1]["audio_embed"][0, 0, 0].round().long().tolist()]
        start = chunk["start_latent"]
        for q in range(chunk["latent_count"]):
            span = range(4 * q - 5, 4 * q + 4) if audio_prefix else range(4 * q - 8, 4 * q + 1)
            buckets = [window[max(0, j)] for j in span]
            assert buckets[-1] == 4 * (start + q)
            if q == 0 and index > 0:
                assert set(buckets) == (set(range(4 * start - 3, 4 * start + 1)) if audio_prefix else {4 * start})
            read.update(buckets)
    unread = set(range(4 * the_plan["total_latents"] - 3)) - read
    assert unread == (set() if audio_prefix else {80 - 3, 80 - 2, 80 - 1, 128 - 3, 128 - 2, 128 - 1})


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
    for index, chunk in enumerate(the_plan["chunks"]):
        start, count = chunk["start_latent"], chunk["latent_count"]
        positive, negative, _ = s2v.chunk_conditioning(clip, index, bernini(source, image), bernini(source, image), FrameVAE())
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
    for index in range(len(the_plan["chunks"])):
        positive, negative, _ = s2v.chunk_conditioning(clip, index, bernini(other), bernini(other), FrameVAE())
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


@pytest.mark.parametrize("pose_tail", ["black", "last_frame"])
def test_the_pose_past_its_end_is_black_or_held(nodes_wan, pose_tail):
    """A 10-frame pose (frame f's value (f + 1) / 1000) under a plan of 5 + 5 latents: chunk 0 reads frames
    0-16, chunk 1 frames 20-36, past the pose's end black frames (the official tail), or its last frame
    held (the pod's experiment); latent q of chunk 1 shows frame 4 (5 + q)."""
    pose = ((torch.arange(10, dtype=torch.float32) + 1) / 1000)[:, None, None, None].expand(-1, 64, 64, 3)
    clip = prepared(plan_of(5, 5), pose_video=pose, pose_tail=pose_tail)
    tail = 0 if pose_tail == "black" else 10
    for index, expected in ((0, [1, 5, 9, tail, tail]), (1, [tail] * 5)):
        positive, _, _ = s2v.chunk_conditioning(clip, index, cond(), cond(), FrameVAE())
        assert (positive[0][1]["control_video"][0, 0, :, 0, 0] * 1000).round().long().tolist() == expected
    assert s2v.POSE_TAILS == ("black", "last_frame")
    with pytest.raises(ValueError, match="pose_tail must be one of black, last_frame"):
        prepared(plan_of(5), pose_tail="ping_pong")


def test_the_pose_window_past_the_pose_s_end():
    """Frame by frame: the frames inside the pose resized as the window inside it resizes them (with the
    kernel given), then black frames (or the last frame held)."""
    pose = torch.rand(12, 32, 48, 3, generator=torch.Generator().manual_seed(4))
    for kernel in (wan.BILINEAR_AA, wan.CORE_BILINEAR):
        inside = s2v.pose_window(pose, 10, 12, 64, 64, "black", kernel)
        assert torch.equal(inside, wan.resized(pose[10:12], 64, 64, kernel))
        past = s2v.pose_window(pose, 10, 14, 64, 64, "black", kernel)
        assert past.shape == (4, 64, 64, 3) and torch.equal(past[:2], inside) and not past[2:].any()
        held = s2v.pose_window(pose, 10, 14, 64, 64, "last_frame", kernel)
        assert torch.equal(held, wan.resized(pose[[10, 11, 11, 11]], 64, 64, kernel))
        assert not s2v.pose_window(pose, 12, 15, 64, 64, "black", kernel).any()


def bernini_config(source, reference_video=None, images=None, size=848):
    return {"source_video": source, "reference_video": reference_video, "reference_images": images or {}, "ref_max_size": size}


def test_bernini_s_context_is_core_s_on_the_held_videos(core):
    """bernini_context through core's own BerniniConditioning: its context latents equal core's node called
    on the source and reference video held to the plan's 21 frames (their last frame repeated), the
    reference images as core's slots; positive and negative alike."""
    from comfy_extras.nodes_bernini import BerniniConditioning

    core.mappings["BerniniConditioning"] = BerniniConditioning
    torch.manual_seed(5)
    source, reference, image = torch.rand(9, 48, 80, 3), torch.rand(30, 40, 24, 3), torch.rand(2, 32, 16, 3)
    vae = FrameVAE()
    positive, negative = s2v.bernini_context(cond(), cond(), vae, bernini_config(source, reference, {"reference_image_0": image}, 32),
                                             64, 64, 21)
    extended = source[EXTENDED["last_frame"](9, 21)]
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
    s2v.bernini_context(cond(), cond(), FrameVAE(), bernini_config(source), 64, 64, 5)
    assert seen["source_video"].dtype == torch.float32 and torch.equal(seen["source_video"], source.float().mul(255).round().div(255))
    assert seen["reference_images"] == {} and "reference_video" not in seen and seen["length"] == 5


@pytest.mark.parametrize("resize_kernel", ["official", "core_bilinear"])
def test_each_s2v_image_is_resized_with_the_official_kernel(nodes_wan, resize_kernel):
    """The official S2V resizes the reference, its motion frames (reference_only off) and the pose with
    torchvision's Resize (antialiased bilinear); the reference image on an I2V trunk, its start image, is the
    official Wan I2V's (plain bicubic). The pod's resize_kernel core_bilinear: core's bilinear at all four."""
    official = resize_kernel == "official"
    image_kernel, start_kernel = (wan.BILINEAR_AA, wan.BICUBIC) if official else (wan.CORE_BILINEAR, wan.CORE_BILINEAR)
    vae = FrameVAE()
    ref = torch.rand(1, 112, 96, 3)
    pose = torch.rand(30, 112, 96, 3)
    clip = prepared(plan_of(5, 5), vae=vae, reference_image=ref, pose_video=pose, config=config(reference_only=False),
                    resize_kernel=resize_kernel)
    reference, motion = vae.encoded[:2]
    assert torch.equal(reference, wan.resized(ref, 64, 64, image_kernel))
    assert torch.equal(motion[-1], wan.resized(ref, 64, 64, image_kernel)[0])
    s2v.chunk_conditioning(clip, 0, cond(), cond(), vae)
    assert torch.equal(vae.encoded[2], wan.resized(pose[:17], 64, 64, image_kernel))
    start = prepared(plan_of(5, 5), vae=vae, channels=s2v.I2V_CHANNELS, reference_image=ref, resize_kernel=resize_kernel)
    s2v.chunk_conditioning(start, 0, cond(), cond(), vae)
    concat = vae.encoded[3]
    assert torch.equal(concat[0], wan.resized(ref, 64, 64, start_kernel)[0])
    if not official:  # the kernels differ at this size, so each site took the switch's
        assert not torch.equal(reference, wan.resized(ref, 64, 64, wan.BILINEAR_AA))
        assert not torch.equal(concat[0], wan.resized(ref, 64, 64, wan.BICUBIC)[0])
    with pytest.raises(ValueError, match="resize_kernel must be one of official, core_bilinear"):
        prepared(plan_of(5), resize_kernel="bicubic")


# --- the clip's speech -------------------------------------------------------------------------------------

def test_the_clip_s_speech_by_duration(caplog):
    """-1: the speech's whole audio (its trailing silence included); above 0 exactly that long: a longer
    speech cut there (logged; its lines kept), a shorter one as it is (the buckets past it are silence)."""
    caplog.set_level("INFO", logger="BCVideoNodes")
    lines = [{"line_id": 0, "speaker": "A", "lang": "en", "text": "", "start_s": 0.5, "end_s": 1.5}]
    talk = {"audio": speech(2.5), "lines": lines}
    audio, kept, seconds = s2v.clip_speech(talk, s2v.SPEECH_LENGTH)
    assert audio is talk["audio"] and kept is lines and seconds == 2.5 and s2v.SPEECH_LENGTH == -1.0
    audio, kept, seconds = s2v.clip_speech(talk, 1.25)
    assert audio["waveform"].shape == (1, 2, 60000) and torch.equal(audio["waveform"], talk["audio"]["waveform"][..., :60000])
    assert kept is lines and seconds == 1.25 and "duration 1.25 s: the speech (2.500 s) is cut there" in caplog.text
    audio, _, seconds = s2v.clip_speech(talk, 4.0)
    assert audio is talk["audio"] and seconds == 4.0 and "duration 4 s: silence after the speech (2.500 s)" in caplog.text
    for wrong in (0.0, -0.5, -2.0):
        with pytest.raises(ValueError, match=r"duration must be -1 \(the speech's whole length\) or above 0 seconds"):
            s2v.clip_speech(talk, wrong)
