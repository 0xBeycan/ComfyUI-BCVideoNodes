"""HuMo Conditioning's flow (pipelines/humo.py) against core ComfyUI's own WanHuMoImageToVideo: with one
reference of the video's size and the speech exactly as long as the clip reads, the conditioning is
core's (the audio embedding, the references, the negative's zeros, the latent), and so it is with a
longer speech, encoded whole; with several references each is fitted on white and encoded alone, joined
in order into one reference latent; a shorter speech is padded with silence to the frames the windows
read at the clock's rate; whisper-large-v3 only, 30 s at most. The whisper encoder and the VAE are stand-ins (tests/cointeract_fakes.py, tests/s2v_fakes.py).
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from cointeract_fakes import WhisperEncoder, ci  # noqa: E402
from s2v_fakes import FrameVAE  # noqa: E402
from wan_fakes import core  # noqa: E402,F401

SIZE = 64
LENGTH = 21
# the samples a 21-frame clip at 25 fps reads: frames + 2 at 640 samples each
NEEDED = (LENGTH + 2) * 640


def clock(fps=25.0):
    return av.make_clock(fps, 1, 30.0, av.RESAMPLE)


def speech(samples):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, 1, samples) * 0.5 + 0.25, "sample_rate": 16000}


def cond():
    return [[torch.zeros(1, 4, 8), {}]]


@pytest.fixture
def nodes_wan(core):
    import comfy_extras.nodes_wan

    return comfy_extras.nodes_wan


def test_one_reference_is_core_s_humo_conditioning(nodes_wan):
    audio = speech(NEEDED)
    image = torch.rand(1, SIZE, SIZE, 3, generator=torch.Generator().manual_seed(1))
    ours = ci.humo_conditioning(cond(), cond(), FrameVAE(), WhisperEncoder(), clock(), audio, SIZE, SIZE, LENGTH, [image])
    encoded = WhisperEncoder().encode_audio(audio["waveform"], 16000)
    theirs = nodes_wan.WanHuMoImageToVideo.execute(cond(), cond(), FrameVAE(), SIZE, SIZE, LENGTH, 1, ref_image=image,
                                                   audio_encoder_output=encoded).args
    for side in (0, 1):
        mine, core_values = ours[side][0][1], theirs[side][0][1]
        assert torch.equal(mine["audio_embed"], core_values["audio_embed"])
        assert len(mine["reference_latents"]) == len(core_values["reference_latents"]) == 1
        assert torch.equal(mine["reference_latents"][0], core_values["reference_latents"][0])
    assert ours[0][0][1]["audio_embed"].shape == (1, 6, 8, 5, 4) and not ours[1][0][1]["audio_embed"].any()
    assert ours[2]["samples"].shape == theirs[2]["samples"].shape == (1, 16, 6, 8, 8)


def test_every_reference_is_fitted_on_white_and_encoded_alone(core):
    """Two people of a batch and a product, each 32 rows x 16 columns: fitted to 64 x 64 they are 32 x 64
    columns wide, white bars of 16 columns each side, so each frame's mean is half its colour, half white."""
    people = torch.stack([torch.full((32, 16, 3), 0.2), torch.full((32, 16, 3), 0.4)])
    product = torch.full((1, 32, 16, 3), 0.0)
    vae = FrameVAE()
    positive, negative, _ = ci.humo_conditioning(cond(), cond(), vae, WhisperEncoder(), clock(), speech(NEEDED), SIZE, SIZE, LENGTH,
                                                 [people, None, product])
    assert [tuple(images.shape) for images in vae.encoded] == [(1, SIZE, SIZE, 3)] * 3
    assert torch.all(vae.encoded[0][0, :, :16] == 1.0) and torch.all(vae.encoded[0][0, :, 48:] == 1.0)
    reference = positive[0][1]["reference_latents"]
    assert len(reference) == 1 and reference[0].shape == (1, 16, 3, 8, 8)
    assert reference[0][0, 0, :, 0, 0].tolist() == pytest.approx([0.6, 0.7, 0.5], abs=1e-3)
    assert not negative[0][1]["reference_latents"][0].any()


def test_without_references_core_s_zero_reference():
    positive, negative, _ = ci.humo_conditioning(cond(), cond(), FrameVAE(), WhisperEncoder(), clock(), speech(NEEDED), SIZE, SIZE,
                                                 LENGTH)
    for side in (positive, negative):
        assert side[0][1]["reference_latents"][0].shape == (1, 16, 1, 8, 8) and not side[0][1]["reference_latents"][0].any()


@pytest.mark.parametrize("samples", [NEEDED // 3, NEEDED * 4])
def test_a_short_speech_is_padded_with_silence_and_a_long_one_heard_whole(samples):
    encoder = WhisperEncoder()
    audio = speech(samples)
    ci.humo_conditioning(cond(), cond(), FrameVAE(), encoder, clock(), audio, SIZE, SIZE, LENGTH)
    heard = encoder.waveforms[0]
    assert heard.shape == (1, 1, max(samples, NEEDED))
    assert torch.equal(heard[..., :samples], audio["waveform"]) and not heard[..., samples:].any()


def test_a_speech_longer_than_the_clip_is_core_s_humo_conditioning(nodes_wan):
    """Core's WanHuMoImageToVideo encodes the whole speech and interpolates all its whisper frames
    (audio_samples // 640 * 2) before it picks the clip's windows: the same audio embedding."""
    audio = speech(NEEDED * 4)
    ours = ci.humo_conditioning(cond(), cond(), FrameVAE(), WhisperEncoder(), clock(), audio, SIZE, SIZE, LENGTH)
    encoded = WhisperEncoder().encode_audio(audio["waveform"], 16000)
    theirs = nodes_wan.WanHuMoImageToVideo.execute(cond(), cond(), FrameVAE(), SIZE, SIZE, LENGTH, 1,
                                                   audio_encoder_output=encoded).args
    for side in (0, 1):
        assert torch.equal(ours[side][0][1]["audio_embed"], theirs[side][0][1]["audio_embed"])


def test_the_clock_sets_the_frames_read():
    """At 16 fps each frame is 1000 samples: 23 frames, rounded up to whole whisper pairs (640)."""
    encoder = WhisperEncoder()
    positive, _, _ = ci.humo_conditioning(cond(), cond(), FrameVAE(), encoder, clock(16.0), speech(NEEDED), SIZE, SIZE, LENGTH)
    assert encoder.waveforms[0].shape[-1] == 36 * 640
    assert positive[0][1]["audio_embed"].shape == (1, 6, 8, 5, 4)


def test_whisper_large_v3_and_30_s_only():
    with pytest.raises(ValueError, match="whisper-large-v3's 33"):
        ci.humo_conditioning(cond(), cond(), FrameVAE(), WhisperEncoder(layers=25), clock(), speech(NEEDED), SIZE, SIZE, LENGTH)
    with pytest.raises(ValueError, match="at most 30 s"):
        ci.humo_conditioning(cond(), cond(), FrameVAE(), WhisperEncoder(), clock(), speech(NEEDED), SIZE, SIZE, 1001)
