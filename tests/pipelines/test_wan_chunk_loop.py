"""The Wan chunk loop (pipelines/wan_chunk_loop.py) on stubbed core nodes: the SVI Pro chain in latent
space (each chunk conditioned on the anchor and the previous chunk's last latents, its new latents
appended), the T2V first chunk (its latent 0 the anchor), the experts per chunk, the seeds, one
decode of the latents the output needs, the decode skipped when images is not linked, and the
colour anchor. A fake sampler writes seed and latent index into every latent it samples."""
import pytest

from wan_fakes import PixelVAE, core, wan  # noqa: F401  (core is a fixture)

torch = pytest.importorskip("torch")

WIDTH, HEIGHT = 32, 24  # latent 4 x 3
LENGTH = 17  # 5 latents; with 1 motion latent every later chunk adds 3 latents, 12 frames


class LoopSampler:
    """SamplerCustom that fills the first pass's latent t with seed * 1000 + t and adds 0.25 on the
    second (no noise) pass, so every assembled latent names its chunk and its place."""

    @staticmethod
    def run(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        samples = latent_image["samples"]
        if add_noise:
            index = torch.arange(samples.shape[2], dtype=samples.dtype).view(1, 1, -1, 1, 1)
            samples = (noise_seed * 1000 + index).expand_as(samples).clone()
        else:
            samples = samples + 0.25
        out = dict(latent_image, samples=samples)
        return out, dict(out)


@pytest.fixture
def loop(core):
    core.mappings["SamplerCustom"] = core.node("SamplerCustom", LoopSampler.run)
    return core


def start_image():
    return torch.rand(1, 40, 36, 3, generator=torch.Generator().manual_seed(0))


def run(chunks=3, total_frames=0, motion_latents=1, seed=7, seed_mode="increment", color_anchor_strength=0.0,
        start=True, t2v=False, decode=True, vae=None, **overrides):
    kwargs = dict(node_name="Test", high_model="high", low_model="low", positive=[["pos", {}]], negative=[["neg", {}]],
                  vae=vae or PixelVAE(), width=WIDTH, height=HEIGHT, frames_per_chunk=LENGTH, chunks=chunks,
                  total_frames=total_frames, motion_latents=motion_latents, shift=5.0, sampler_name="euler",
                  scheduler="simple", steps=4, split_step=2, cfg=1.0, seed=seed, seed_mode=seed_mode,
                  color_anchor_strength=color_anchor_strength, start_image=start_image() if start else None,
                  t2v_high_model="t2v_high" if t2v else None, t2v_low_model="t2v_low" if t2v else None, decode=decode)
    kwargs.update(overrides)
    return wan.generate(**kwargs)


def sampled(seed):
    """A chunk's 5 latents as LoopSampler leaves them after both passes, one value per latent."""
    return [seed * 1000 + t + 0.25 for t in range(5)]


def latent_values(latent):
    return latent[0, 0, :, 0, 0].tolist()


def test_the_chunks_hand_their_latents_on(loop):
    vae = PixelVAE()
    images, latent = run(vae=vae)
    assembled = latent["samples"]
    # chunk 0 whole, then each later chunk's latents after its anchor and motion latent
    assert latent_values(assembled) == sampled(7) + sampled(8)[2:] + sampled(9)[2:]
    assert assembled.shape == (1, 16, 11, 3, 4)
    # one VAE encode (the anchor, alone) and one decode of the whole latent
    assert len(vae.encoded) == 1 and vae.encoded[0].shape[0] == 1
    (decode,) = loop.of("VAEDecode")
    assert torch.equal(decode["samples"]["samples"], assembled)
    assert images.shape == (wan.frame_count(11), HEIGHT, WIDTH, 3) == (LENGTH + 2 * wan.svi_new_frames(LENGTH), HEIGHT, WIDTH, 3)


def test_every_chunk_is_conditioned_on_the_anchor_and_the_last_latents(loop):
    import comfy.utils

    run(motion_latents=1)
    # the start image resized as core's Wan nodes resize it, encoded alone
    anchor = PixelVAE().encode(comfy.utils.common_upscale(start_image().movedim(-1, 1), WIDTH, HEIGHT, "bilinear",
                                                          "center").movedim(1, -1))
    highs = [call for call in loop.of("SamplerCustom") if call["add_noise"]]
    assert len(highs) == 3
    for call, last in zip(highs, [None, sampled(7)[4], sampled(8)[4]]):
        concat = call["positive"][0][1]["concat_latent_image"]
        assert torch.equal(concat[:, :, :1], anchor), "the anchor, every chunk"
        if last is not None:
            assert bool((concat[:, :, 1] == last).all()), "the previous chunk's last latent"


def test_two_motion_latents(loop):
    _, latent = run(chunks=2, motion_latents=2)
    assert latent_values(latent["samples"]) == sampled(7) + sampled(8)[3:]
    second = [call for call in loop.of("SamplerCustom") if call["add_noise"]][1]
    concat = second["positive"][0][1]["concat_latent_image"]
    assert concat[0, 0, 1:3, 0, 0].tolist() == sampled(7)[3:5]


def test_the_experts_and_their_split(loop):
    run()
    calls = loop.of("SamplerCustom")
    assert [call["model"][1] for call in calls] == ["high", "low"] * 3
    assert all(call["model"][2] == 5.0 for call in calls)
    sigmas = [call["sigmas"].tolist() for call in calls[:2]]
    assert sigmas == [pytest.approx([1.0, 0.9375, 0.8333]), pytest.approx([0.8333, 0.625, 0.0])]
    # the schedule is read off the shifted high expert
    (schedule,) = loop.of("BasicScheduler")
    assert schedule["model"] == ("shifted", "high", 5.0) and schedule["steps"] == 4 and schedule["scheduler"] == "simple"


def test_a_t2v_first_chunk_anchors_the_rest(loop):
    vae = PixelVAE()
    _, latent = run(start=False, t2v=True, vae=vae)
    calls = loop.of("SamplerCustom")
    assert [call["model"][1] for call in calls] == ["t2v_high", "t2v_low", "high", "low", "high", "low"]
    assert "concat_latent_image" not in calls[0]["positive"][0][1]
    assert vae.encoded == []  # nothing is encoded: the anchor is the T2V chunk's latent 0
    for call in calls[2::2]:
        concat = call["positive"][0][1]["concat_latent_image"]
        assert concat[0, 0, 0, 0, 0].item() == sampled(7)[0]
    assert latent_values(latent["samples"]) == sampled(7) + sampled(8)[2:] + sampled(9)[2:]


def test_total_frames_runs_the_chunks_it_needs_and_decodes_what_it_keeps(loop):
    images, latent = run(chunks=1, total_frames=30)  # 17 + 12 = 29 < 30: three chunks
    assert latent["samples"].shape[2] == 11
    (decode,) = loop.of("VAEDecode")
    assert decode["samples"]["samples"].shape[2] == 9  # 33 frames reach 30
    assert images.shape[0] == 30
    assert wan.chunk_count(29, LENGTH, 12) == 2 and wan.chunk_count(17, LENGTH, 12) == 1 and wan.chunk_count(5, LENGTH, 12) == 1


@pytest.mark.parametrize("seed_mode, seeds", [("increment", [7, 8, 9]), ("fixed", [7, 7, 7])])
def test_seeds(loop, seed_mode, seeds):
    run(seed_mode=seed_mode)
    assert [call["noise_seed"] for call in loop.of("SamplerCustom")] == [s for s in seeds for _ in range(2)]


def test_no_decode_when_images_is_not_wanted(loop):
    images, latent = run(decode=False)
    assert loop.of("VAEDecode") == []
    assert images.shape == (0, HEIGHT, WIDTH, 3) and latent["samples"].shape[2] == 11


@pytest.mark.parametrize("start, t2v_high, t2v_low, message", [
    (False, None, None, "Connect start_image"),
    (True, "t2v_high", "t2v_low", "both connected"),
    (False, "t2v_high", None, "both T2V experts"),
])
def test_the_first_chunk_needs_one_source(loop, start, t2v_high, t2v_low, message):
    with pytest.raises(ValueError, match=message):
        run(start=start, t2v_high_model=t2v_high, t2v_low_model=t2v_low)


def test_a_chunk_too_short_for_the_motion_latents_raises(loop):
    with pytest.raises(ValueError, match="4k\\+1"):
        run(frames_per_chunk=9, motion_latents=2)


# --- the colour anchor ----------------------------------------------------------------------------------------

def drifting_clip(spans, total):
    """Frames whose chunks after the first carry a growing colour cast."""
    base = 0.3 + 0.4 * torch.rand(total, HEIGHT, WIDTH, 3, generator=torch.Generator().manual_seed(4))
    clip = base.clone()
    for index, (start, count) in enumerate(spans[1:], 1):
        cast = torch.tensor([1.0 + 0.06 * index, 1.0, 1.0 - 0.05 * index])
        clip[start:start + count] = (base[start:start + count] * cast + 0.02 * index).clamp(0, 1)
    return clip


def lab_statistics(images):
    lab = wan.srgb_to_lab(images).reshape(-1, 3)
    return lab.mean(dim=0).tolist() + lab.std(dim=0, unbiased=False).tolist()


@pytest.mark.parametrize("strength", [0.0, 1.0])
@pytest.mark.parametrize("total_frames, spans", [
    (0, [(0, LENGTH), (17, 12), (29, 12)]),  # three chunks, every frame they make: 41
    (35, [(0, LENGTH), (17, 12), (29, 6)]),  # the last chunk's frames cut at total_frames
])
def test_the_color_anchor_moves_every_later_chunk_to_the_first(loop, strength, total_frames, spans):
    clip = drifting_clip(spans, 41)
    loop.mappings["VAEDecode"] = loop.node("VAEDecode", lambda vae, samples: (clip.clone(),))
    images, _ = run(total_frames=total_frames, color_anchor_strength=strength)
    assert images.shape[0] == spans[-1][0] + spans[-1][1]
    reference = lab_statistics(clip[:LENGTH])
    assert torch.equal(images[:LENGTH], clip[:LENGTH])
    for start, count in spans[1:]:
        got = lab_statistics(images[start:start + count])
        if strength:
            assert got == pytest.approx(reference, abs=0.02)
        else:
            assert torch.equal(images[start:start + count], clip[start:start + count])
            assert got != pytest.approx(reference, abs=0.5)
