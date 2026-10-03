"""The CoInteract flow (pipelines/cointeract.py) against hand-derived values and core's own helpers: the
audio on a 25 Hz feature grid, chunk r's window 4L + 1 buckets long from 4L x r (the official 81 x r
drifts), the speech read 3 frames late (the +3 phase); the person stretched and the product joined to
it in ONE reference latent; the motion of chunk r >= 1 the last 73 frames before it, encoded (grey
before a short clip); the pose's first frame doubled and its first latent dropped, so latent i covers
the chunk's frames 4i..4i+3; the chunks that cover the speech; the product pad's box, bars and resize;
the chunk loop: each chunk decoded behind the person latent or its motion latents, its last 4L frames
kept, the next chunk's motion read from them, a prompt per chunk, seeds per chunk. The audio encoder
and the VAE are stand-ins (tests/s2v_fakes.py); core's sampling nodes are stubbed (tests/wan_fakes.py).
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from cointeract_fakes import ci  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, comfy_cpu, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402,F401
from wan_fakes import core  # noqa: E402,F401

SIZE = 64
RATE = 16000


def clock():
    return av.make_clock(25.0, 1, 30.0, av.RESAMPLE)


def ramp(seconds):
    """Mono 16 kHz speech whose sample s is s / 1e6: a waveform's first value tells where it starts."""
    return {"waveform": (torch.arange(round(seconds * RATE), dtype=torch.float64) / 1e6).float()[None, None], "sample_rate": RATE}


def flat(value, height=SIZE, width=SIZE):
    return torch.full((1, height, width, 3), value)


def cond(tag=0.0):
    return [[torch.full((1, 4, 8), tag), {}]]


def config(chunk_latents=2, audio_offset_frames=3):
    return ci.CoInteractConfig(chunk_latents=chunk_latents, audio_offset_frames=audio_offset_frames)


def prepare(chunks=3, encoder=None, vae=None, product=None, pose=None, **values):
    return ci.prepare(clock(), config(**values), encoder or TimeEncoder(feature_rate=25), ramp(2.0), vae or FrameVAE(), SIZE, SIZE,
                      flat(0.25), chunks, product, pose)


# --- the audio -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("offset, first_sample", [(3, 1920), (0, 0)])
def test_chunk_r_reads_4l_plus_1_buckets_from_4l_r_on_a_25_hz_grid(core, offset, first_sample):
    """The ramp encoder's bucket value is the 25 Hz feature it took: chunk r (L = 2) reads 8r .. 8r + 8, never
    the official 9r; the speech reaches the encoder 3 frames (3 x 640 samples) late for the +3 phase."""
    encoder = TimeEncoder(feature_rate=25)
    clip = prepare(encoder=encoder, audio_offset_frames=offset)
    assert float(encoder.waveforms[0][0, 0, 0]) == pytest.approx(first_sample / 1e6)
    assert clip["buckets"].shape == (1, 2, 3, 3 * 8 + 1)
    for index in range(3):
        motion = torch.rand(8 * index, SIZE, SIZE, 3) if index else None
        positive, negative, _, _ = ci.chunk_conditioning(clip, index, cond(), cond(), FrameVAE(), motion)
        window = positive[0][1]["audio_embed"]
        assert window[0, 0, 0].round().long().tolist() == list(range(8 * index, 8 * index + 9))
        assert not negative[0][1]["audio_embed"].any() and negative[0][1]["audio_embed"].shape == window.shape


def test_the_speech_is_padded_with_silence_to_the_last_window(core):
    encoder = TimeEncoder(feature_rate=25)
    ci.prepare(clock(), config(), encoder, ramp(0.2), FrameVAE(), SIZE, SIZE, flat(0.25), 3)
    heard = encoder.waveforms[0]
    assert heard.shape[-1] > 0.2 * RATE and not heard[..., round(0.2 * RATE) - 1920:].any()


# --- the reference, the motion and the pose -------------------------------------------------------------------

def test_the_person_is_stretched_and_the_product_joins_it_in_one_reference_latent(core):
    person = torch.zeros(1, 32, 128, 3)
    person[:, :, :32] = 1.0  # its left quarter white: stretched, a quarter of the frame stays white
    vae = FrameVAE()
    clip = ci.prepare(clock(), config(), TimeEncoder(feature_rate=25), ramp(1.0), vae, SIZE, SIZE, person, 1, flat(0.75))
    assert vae.encoded[0].shape == (1, SIZE, SIZE, 3) and float(vae.encoded[0].mean()) == pytest.approx(0.25, abs=0.01)
    assert clip["reference"].shape == (1, 16, 2, 8, 8) and clip["person"].shape == (1, 16, 1, 8, 8)
    assert float(clip["reference"][0, 0, 1, 0, 0]) == pytest.approx(0.75)
    positive, negative, _, prefix = ci.chunk_conditioning(clip, 0, cond(), cond(), vae)
    for conditioning in (positive, negative):  # core keeps reference_latents[-1]: one tensor, both images
        assert len(conditioning[0][1]["reference_latents"]) == 1
        assert conditioning[0][1]["reference_latents"][0] is clip["reference"]
    assert prefix is clip["person"] and "reference_motion" not in positive[0][1]


def test_the_person_and_product_stretch_is_pil_s_default_resize():
    """Official batch_infer.py: Image.open(...).convert("RGB").resize((width, height)), no filter given,
    which in Pillow is BICUBIC; ProductImageEmbedder resizes the product the same way."""
    import numpy as np
    from PIL import Image

    image = torch.rand(1, 40, 90, 3, generator=torch.Generator().manual_seed(3))
    pixels = torch.round(image[0] * 255).to(torch.uint8).numpy()
    official = np.array(Image.fromarray(pixels).convert("RGB").resize((SIZE, 48)))
    assert torch.equal(ci.stretched(image, SIZE, 48)[0], torch.from_numpy(official).float() / 255)


def test_chunk_r_moves_with_the_last_73_frames_before_it_encoded(core):
    vae = FrameVAE()
    clip = prepare(vae=vae)
    frames = torch.arange(100, dtype=torch.float32).div(1000).reshape(100, 1, 1, 1).expand(100, SIZE, SIZE, 3)
    positive, negative, _, prefix = ci.chunk_conditioning(clip, 1, cond(), cond(), vae, frames)
    assert torch.allclose(vae.encoded[-1], frames[27:])
    assert prefix.shape == (1, 16, 19, 8, 8)
    assert positive[0][1]["reference_motion"] is prefix and negative[0][1]["reference_motion"] is prefix
    ci.chunk_conditioning(clip, 1, cond(), cond(), vae, frames[:10])  # a short clip: grey before it
    assert vae.encoded[-1].shape[0] == 73 and torch.all(vae.encoded[-1][:63] == ci.MOTION_GREY)
    assert torch.allclose(vae.encoded[-1][63:], frames[:10])
    with pytest.raises(ValueError, match="connect motion_images"):
        ci.chunk_conditioning(clip, 1, cond(), cond(), vae)
    with pytest.raises(ValueError, match="outside the clip's 3 chunks"):
        ci.chunk_conditioning(clip, 3, cond(), cond(), vae, frames)


def test_the_pose_doubles_its_first_frame_and_drops_the_first_latent(core):
    """FrameVAE's latent q holds frame 4q of what it encodes: with the first frame doubled and latent 0
    dropped, latent i holds pose frame start + 4i + 3, the last of the chunk's frames 4i..4i+3 it covers;
    past the pose's end the frames are black."""
    import comfy.latent_formats

    pose = torch.arange(1, 21, dtype=torch.float32).div(100).reshape(20, 1, 1, 1).expand(20, SIZE, SIZE, 3)
    vae = FrameVAE()
    clip = prepare(vae=vae, pose=pose)
    frames = torch.rand(16, SIZE, SIZE, 3)
    _, _, _, _ = ci.chunk_conditioning(clip, 1, cond(), cond(), vae, frames[:8])
    assert torch.allclose(vae.encoded[-1][0], pose[8]) and torch.allclose(vae.encoded[-1][1:], pose[8:16])
    positive, negative, latent, _ = ci.chunk_conditioning(clip, 2, cond(), cond(), vae, frames)
    control = positive[0][1]["control_video"]
    assert control.shape == latent["samples"].shape == (1, 16, 2, 8, 8)
    assert control[0, 0, :, 0, 0].tolist() == pytest.approx([0.20, 0.0])  # frame 19, then black
    assert negative[0][1]["control_video"] is control
    without = prepare()
    positive, _, latent, _ = ci.chunk_conditioning(without, 0, cond(), cond(), FrameVAE())
    assert torch.equal(positive[0][1]["control_video"], comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent["samples"])))


# --- the chunks and the product image ---------------------------------------------------------------------

def test_the_chunks_cover_the_speech():
    """5 s at 30 fps is 150 frames; 25 -> 30 resampling gives floor((n - 1) x 1.2) + 1 of n, so 126
    generated frames: two chunks of 80."""
    assert av.frames_to_cover(5.0, clock()) == 126
    assert ci.chunk_plan(ramp(5.0), clock(), 20) == (2, 126)
    assert ci.chunk_plan(ramp(5.0), clock(), 20, max_chunks=1) == (1, 80)
    assert ci.chunk_plan(ramp(5.0), clock(), 20, max_chunks=5) == (2, 126)
    assert ci.chunk_plan(ramp(5.0), clock(), 10) == (4, 126)


def test_the_product_pad_box_bars_and_resize():
    """100 x 50 into 64 x 64 at 1 / 1.25: min(0.64, 1.28) x 0.8 = 0.512, 51 x 26 at (6, 19), lanczos; a 10 x 10
    image grows (5.12): 51 x 51 at (6, 6), bilinear (core's common_upscale)."""
    import comfy.utils

    wide = torch.rand(1, 50, 100, 3, generator=torch.Generator().manual_seed(3))
    padded = ci.product_pad(wide, SIZE, SIZE)
    assert ci.contain_box(100, 50, SIZE, SIZE, ci.PRODUCT_SCALE) == (6, 19, 51, 26)
    inside = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    inside[19:45, 6:57] = True
    assert not padded[0][~inside].any() and padded[0][inside].min() >= 0 and padded[0][inside].any()
    small = torch.rand(2, 10, 10, 3, generator=torch.Generator().manual_seed(4))
    grown = ci.product_pad(small, SIZE, SIZE)
    expected = comfy.utils.common_upscale(small.movedim(-1, 1), 51, 51, "bilinear", "disabled").movedim(1, -1)
    assert torch.equal(grown[:, 6:57, 6:57], expected) and not grown[:, :6].any() and not grown[:, 57:].any()
    with pytest.raises(ValueError, match="scale must be above 0"):
        ci.product_pad(small, SIZE, SIZE, 0)


# --- the chunk loop -------------------------------------------------------------------------------------------

@pytest.fixture
def stubs(core):
    """SamplerCustom: the empty latent plus its seed, latent t plus t / 100 (each chunk's latents carry its
    seed and their order); VAEDecode: 4T - 3 frames, frame 0 latent 0's value, frames 4g-3..4g latent g's."""

    def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        samples = latent_image["samples"].clone()
        samples += noise_seed + torch.arange(samples.shape[2]).reshape(1, 1, -1, 1, 1) / 100
        out = dict(latent_image, samples=samples)
        return out, dict(out)

    def decode(vae, samples):
        latent = samples["samples"]
        values = latent[0, 0, :, 0, 0]
        per_frame = torch.cat([values[:1], values[1:].repeat_interleave(4)])
        return (per_frame.reshape(-1, 1, 1, 1).expand(-1, latent.shape[3] * 8, latent.shape[4] * 8, 3).clone(),)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", sample)
    core.mappings["VAEDecode"] = core.node("VAEDecode", decode)
    return core


@pytest.fixture
def model(comfy_cpu, tmp_path):
    paths = write_files(str(tmp_path), tiny_s2v())
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


def test_each_chunk_is_decoded_behind_its_prefix_and_its_last_frames_kept(stubs, model):
    vae = FrameVAE()
    clip = prepare(vae=vae)
    prompts = [cond(1.0), cond(2.0)]
    images = ci.generate("Test", model, prompts, cond(), vae, clip, 20, 7.0, "euler", "simple", 4, 1.0, 7.0, 7, "increment")
    assert images.shape == (20, SIZE, SIZE, 3)
    expected = [7.0] * 4 + [7.01] * 4 + [8.0] * 4 + [8.01] * 4 + [9.0] * 4  # each chunk's sampled latents, the last cut
    assert images[:, 0, 0, 0].tolist() == pytest.approx(expected)
    sampled = stubs.of("SamplerCustom")
    assert [call["noise_seed"] for call in sampled] == [7, 8, 9] and all(call["cfg"] == 7.0 for call in sampled)
    assert [float(call["positive"][0][0][0, 0, 0]) for call in sampled] == [1.0, 2.0, 2.0]  # prompt min(r, count - 1)
    shifted = stubs.of("ModelSamplingSD3")[0]
    assert shifted["shift"] == 7.0 and s2v.is_patched(shifted["model"])
    decoded = stubs.of("VAEDecode")
    assert [call["samples"]["samples"].shape[2] for call in decoded] == [3, 21, 21]
    assert torch.equal(decoded[0]["samples"]["samples"][:, :, :1], clip["person"])
    for index in (1, 2):
        motion = sampled[index]["positive"][0][1]["reference_motion"]
        assert torch.equal(decoded[index]["samples"]["samples"][:, :, :19], motion)
    # chunk 2's motion: the 16 frames before it, grey in front (FrameVAE's latent q is frame 4q's mean)
    motion = sampled[2]["positive"][0][1]["reference_motion"][0, 0, :, 0, 0]
    assert motion[-1].item() == pytest.approx(8.01) and motion[0].item() == pytest.approx(ci.MOTION_GREY)
