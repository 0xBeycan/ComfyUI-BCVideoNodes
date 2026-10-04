"""The Wan I2V long-video loop (pipelines/wan_chunk_loop.py) on stubbed core nodes, in both conditionings:
the frames and the chunk plan from the duration, the clock and last_chunk; svi_pro's chain in latent
space (each chunk conditioned on the anchor and the previous chunk's last latents, its new latents
appended, one decode); standard's chain on decoded frames (each chunk started from the last frames
so far, which it regenerates and which are trimmed back off; the end image on the last chunk only);
continue_from in both (the given clip once, then the new frames); the experts, the seeds, the decode
skipped when images is not linked, and the colour anchor. A fake sampler writes seed and latent
index into every latent it samples; the frame-placement faithful PixelVAE decodes them."""
import pytest

from wan_fakes import PixelVAE, core, wan  # noqa: F401  (core is a fixture)

torch = pytest.importorskip("torch")

WIDTH, HEIGHT = 32, 24  # latent 4 x 3
LENGTH = 17  # 5 latents; with an overlap of 5 frames (1 motion latent) every later chunk adds 12 frames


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


def clock():
    """16 generated frames a second, saved at 16: duration d is ceil(16 d) frames."""
    return wan.make_clock(16.0, 1, 16.0)


def start_image():
    return torch.rand(1, 40, 36, 3, generator=torch.Generator().manual_seed(0))


def run(frames=41, conditioning="svi_pro", motion_latents=1, continue_motion_max_frames=5, seed=7,
        seed_mode="increment", last_chunk="fit", color_anchor_strength=0.0, start=True, decode=True, vae=None, **overrides):
    kwargs = dict(node_name="Test", high_model="high", low_model="low", positive=[["pos", {}]], negative=[["neg", {}]],
                  vae=vae or PixelVAE(), clock=clock(), width=WIDTH, height=HEIGHT, duration=frames / 16,
                  conditioning=conditioning, frames_per_chunk=LENGTH, motion_latents=motion_latents,
                  continue_motion_max_frames=continue_motion_max_frames, shift=5.0, sampler_name="euler",
                  scheduler="simple", steps=4, denoise=1.0, split_step=2, cfg=1.0, cfg_low=-1.0, seed=seed, seed_mode=seed_mode,
                  last_chunk=last_chunk, start_image=start_image() if start else None,
                  color_anchor_strength=color_anchor_strength, decode=decode)
    kwargs.update(overrides)
    return wan.generate(**kwargs)


def sampled(seed, count=5):
    """A chunk's latents as LoopSampler leaves them after both passes, one value per latent."""
    return [seed * 1000 + t + 0.25 for t in range(count)]


def latent_values(latent):
    return latent[0, 0, :, 0, 0].tolist()


def first_passes(recorder):
    return [call for call in recorder.of("SamplerCustom") if call["add_noise"]]


def chunk_lengths(recorder):
    return [wan.frame_count(call["latent_image"]["samples"].shape[2]) for call in first_passes(recorder)]


def given_clip(latents=5):
    """A clip's latent as a T2V run leaves it, its latents 500 + t."""
    return (500.0 + torch.arange(latents, dtype=torch.float32)).view(1, 1, -1, 1, 1).expand(1, 16, latents, 3, 4).clone()


# --- the frames and the plan ------------------------------------------------------------------------------------

@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
@pytest.mark.parametrize("make_clock, duration, last_chunk, plan, total", [
    ((16.0, 1, 16.0), 41 / 16, "fit", [17, 17, 17], 41),  # 17 + 12 + 12
    ((16.0, 1, 16.0), 30 / 16, "fit", [17, 17, 9], 30),  # the last chunk snapped up to 1 + 4 + 4
    ((16.0, 1, 16.0), 30 / 16, "full", [17, 17, 17], 30),
    ((16.0, 1, 16.0), 30 / 16, "min29", [17, 17, 17], 30),  # 29 capped at frames_per_chunk
    ((16.0, 2, 30.0), 2.0, "fit", [17, 17, 9], 31),  # 60 frames at 30 fps: 31 generated, interpolated x2
    ((25.0, 1, 30.0, "resample"), 0.5, "fit", [13], 13),  # 15 frames at 30 fps: 13 generated at 25
])
def test_the_frames_and_the_chunks_come_from_the_duration_the_clock_and_last_chunk(loop, conditioning, make_clock, duration,
                                                                                   last_chunk, plan, total):
    images, latent = run(conditioning=conditioning, last_chunk=last_chunk, clock=wan.make_clock(*make_clock),
                         duration=duration)
    assert total == wan.frames_to_cover(duration, wan.make_clock(*make_clock))
    assert chunk_lengths(loop) == plan
    assert images.shape == (total, HEIGHT, WIDTH, 3)
    # the latent: the fewest latents the frames decode from
    assert latent["samples"].shape[2] == wan.latent_count(wan.snap_up(total))


# --- svi_pro ------------------------------------------------------------------------------------------------------

def test_svi_pro_chunks_hand_their_latents_on_and_decode_once(loop):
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
    assert images.shape == (41, HEIGHT, WIDTH, 3) and images[17, 0, 0, 0].item() == sampled(8)[2]


def test_svi_pro_conditions_every_chunk_on_the_anchor_and_the_last_latents(loop):
    import comfy.utils

    run()
    # the start image resized as core's Wan nodes resize it, encoded alone
    anchor = PixelVAE().encode(comfy.utils.common_upscale(start_image().movedim(-1, 1), WIDTH, HEIGHT, "bilinear",
                                                          "center").movedim(1, -1))
    highs = first_passes(loop)
    assert len(highs) == 3
    for call, last in zip(highs, [None, sampled(7)[4], sampled(8)[4]]):
        concat = call["positive"][0][1]["concat_latent_image"]
        assert torch.equal(concat[:, :, :1], anchor), "the anchor, every chunk"
        if last is not None:
            assert bool((concat[:, :, 1] == last).all()), "the previous chunk's last latent"


def test_svi_pro_two_motion_latents(loop):
    # overlap 9: 17 + 8 = 25 frames in two chunks
    _, latent = run(frames=25, motion_latents=2)
    assert latent_values(latent["samples"]) == sampled(7) + sampled(8)[3:]
    concat = first_passes(loop)[1]["positive"][0][1]["concat_latent_image"]
    assert concat[0, 0, 1:3, 0, 0].tolist() == sampled(7)[3:5]


def test_a_short_first_svi_pro_chunk_is_the_anchor_and_padding(loop):
    images, latent = run(frames=5)  # one chunk of 2 latents: the anchor and one padding latent
    assert chunk_lengths(loop) == [5] and images.shape[0] == 5 and latent["samples"].shape[2] == 2


def test_svi_pro_continues_a_given_clip(loop):
    vae = PixelVAE()
    given = given_clip(5)  # 17 frames
    images, latent = run(frames=41, start=False, continue_from=given, vae=vae)
    # the clip once, then two chunks of 12 new frames each (seeds 7 and 8: the first new chunk is chunk 0)
    assert chunk_lengths(loop) == [17, 17]
    assert latent_values(latent["samples"]) == [500.0 + t for t in range(5)] + sampled(7)[2:] + sampled(8)[2:]
    first = first_passes(loop)[0]["positive"][0][1]["concat_latent_image"]
    assert first[0, 0, 0, 0, 0].item() == 500.0, "the clip's latent 0 is the anchor"
    assert first[0, 0, 1, 0, 0].item() == 504.0, "its last latent the first new chunk's motion"
    assert vae.encoded == []  # nothing is encoded: the anchor is the clip's latent 0
    (decode,) = loop.of("VAEDecode")  # the whole video, the clip included, decoded once
    assert torch.equal(decode["samples"]["samples"], latent["samples"])
    assert images.shape[0] == 41 and torch.equal(images[:17], PixelVAE().decode(given))


def test_svi_pro_end_image_is_not_implemented_yet(loop):
    with pytest.raises(ValueError, match="end_image on svi_pro is not implemented yet"):
        run(end_image=torch.rand(1, HEIGHT, WIDTH, 3))


# --- standard -----------------------------------------------------------------------------------------------------

def test_standard_chunks_start_from_the_last_frames_which_are_trimmed_off(loop):
    vae = PixelVAE()
    images, latent = run(conditioning="standard", vae=vae)
    decodes = loop.of("VAEDecode")
    assert len(decodes) == 3 and len(vae.encoded) == 3  # each chunk's clip encoded, each chunk decoded
    chunks = [PixelVAE().decode(call["samples"]["samples"]) for call in decodes]
    # chunk 0 whole, then each later chunk's frames after the 5 it started from
    assert torch.equal(images, torch.cat((chunks[0], chunks[1][5:], chunks[2][5:])))
    # chunk k started from the output's last 5 frames before it, known on their own rows
    for index in (1, 2):
        start = 17 + 12 * (index - 1)
        assert torch.equal(vae.encoded[index][:5], images[start - 5:start])
        mask = first_passes(loop)[index]["positive"][0][1]["concat_mask"]
        assert torch.equal(mask, wan.concat_mask(5, 5, 0, 3, 4))
    # chunk 0 from the start image (one frame), as the official Wan I2V
    assert torch.equal(first_passes(loop)[0]["positive"][0][1]["concat_mask"], wan.concat_mask(5, 1, 0, 3, 4))
    # the latent: each chunk's latents after the 2 its 5 seed frames take
    assert latent_values(latent["samples"]) == sampled(7) + sampled(8)[2:] + sampled(9)[2:]


def test_standard_continue_motion_max_frames_snaps_to_the_grid(loop):
    images, _ = run(frames=25, conditioning="standard", continue_motion_max_frames=11)  # 9 frames: 17 + 8
    assert chunk_lengths(loop) == [17, 17]
    assert torch.equal(first_passes(loop)[1]["positive"][0][1]["concat_mask"], wan.concat_mask(5, 9, 0, 3, 4))
    assert images.shape[0] == 25


@pytest.mark.parametrize("last_chunk, held", [("fit", 4), ("full", 12)])
def test_standard_ends_on_the_end_image_on_the_last_chunk_only(loop, last_chunk, held):
    import comfy.utils

    vae, end = PixelVAE(), torch.rand(1, 40, 36, 3, generator=torch.Generator().manual_seed(5))
    run(frames=30, conditioning="standard", last_chunk=last_chunk, end_image=end, vae=vae)
    # 17 + 12 frames, then 1 more: the last chunk's frame total - 1 and every frame past it hold the end image
    masks = [call["positive"][0][1]["concat_mask"] for call in first_passes(loop)]
    lengths = chunk_lengths(loop)
    assert torch.equal(masks[0], wan.concat_mask(5, 1, 0, 3, 4)) and torch.equal(masks[1], wan.concat_mask(5, 5, 0, 3, 4))
    latents = wan.latent_count(lengths[-1])
    assert torch.equal(masks[-1], wan.concat_mask(latents, 5, held, 3, 4))
    assert lengths[-1] - held == 5  # the 5 frames it starts from, then the end image from the output's 30th frame on
    fitted = comfy.utils.common_upscale(end.movedim(-1, 1), WIDTH, HEIGHT, "bilinear", "center").movedim(1, -1)
    assert all(torch.equal(frame, fitted[0]) for frame in vae.encoded[-1][-held:])


def test_standard_continues_a_given_clip(loop):
    vae = PixelVAE()
    given = given_clip(5)  # 17 frames
    images, latent = run(frames=41, conditioning="standard", start=False, continue_from=given, vae=vae)
    clip = PixelVAE().decode(given)
    assert chunk_lengths(loop) == [17, 17]
    # the clip decoded once, whole; its last 5 frames start the first new chunk; the output holds it once
    assert torch.equal(loop.of("VAEDecode")[0]["samples"]["samples"], given)
    assert torch.equal(vae.encoded[0][:5], clip[-5:])
    assert images.shape[0] == 41 and torch.equal(images[:17], clip)
    assert latent_values(latent["samples"]) == [500.0 + t for t in range(5)] + sampled(7)[2:] + sampled(8)[2:]


def test_standard_decodes_to_chain_but_keeps_no_frames_when_images_is_not_wanted(loop):
    images, latent = run(conditioning="standard", decode=False)
    assert len(loop.of("VAEDecode")) == 2  # chunks 0 and 1, for the next chunk's start; not the last
    assert images.shape == (0, HEIGHT, WIDTH, 3) and latent["samples"].shape[2] == 11


# --- both -------------------------------------------------------------------------------------------------------------

def test_the_experts_and_their_split(loop):
    run(denoise=0.5)
    calls = loop.of("SamplerCustom")
    assert [call["model"][1] for call in calls] == ["high", "low"] * 3
    assert all(call["model"][2] == 5.0 for call in calls)
    sigmas = [call["sigmas"].tolist() for call in calls[:2]]
    assert sigmas == [pytest.approx([1.0, 0.9375, 0.8333]), pytest.approx([0.8333, 0.625, 0.0])]
    # the schedule is read off the shifted high expert
    (schedule,) = loop.of("BasicScheduler")
    assert schedule["model"] == ("shifted", "high", 5.0) and schedule["steps"] == 4 and schedule["scheduler"] == "simple"
    assert schedule["denoise"] == 0.5


def test_sigmas_override_replaces_the_schedule(loop):
    run(sigmas_override=torch.tensor([1.0, 0.5, 0.0]), split_step=1)
    assert loop.of("BasicScheduler") == []
    assert [call["sigmas"].tolist() for call in loop.of("SamplerCustom")[:2]] == [[1.0, 0.5], [0.5, 0.0]]


@pytest.mark.parametrize("conditioning, split", [("svi_pro", 2), ("standard", 1)])
def test_split_step_minus_1_is_the_conditioning_s_official_boundary(loop, conditioning, split):
    """svi_pro: SVI 2.0 Pro's switch_DiT_boundary 0.875; standard: I2V A14B's 0.900. 0.89 lies between."""
    run(conditioning=conditioning, split_step=-1, sigmas_override=torch.tensor([1.0, 0.89, 0.5, 0.0]), cfg=3.5, cfg_low=2.0)
    calls = loop.of("SamplerCustom")[:2]
    assert [len(call["sigmas"]) - 1 for call in calls] == [split, 3 - split]
    assert [call["cfg"] for call in calls] == [3.5, 2.0]


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
def test_split_step_minus_1_at_the_lightx2v_preset_is_split_2(loop, conditioning):
    run(conditioning=conditioning, split_step=2)
    preset = [(call["sigmas"].tolist(), call["cfg"]) for call in loop.of("SamplerCustom")]
    loop.calls.clear()
    run(conditioning=conditioning, split_step=-1)
    assert [(call["sigmas"].tolist(), call["cfg"]) for call in loop.of("SamplerCustom")] == preset


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
@pytest.mark.parametrize("seed_mode, seeds", [("increment", [7, 8, 9]), ("fixed", [7, 7, 7])])
def test_seeds(loop, conditioning, seed_mode, seeds):
    run(conditioning=conditioning, seed_mode=seed_mode)
    assert [call["noise_seed"] for call in loop.of("SamplerCustom")] == [s for s in seeds for _ in range(2)]


def test_no_decode_when_images_is_not_wanted(loop):
    images, latent = run(decode=False)
    assert loop.of("VAEDecode") == []
    assert images.shape == (0, HEIGHT, WIDTH, 3) and latent["samples"].shape[2] == 11


@pytest.mark.parametrize("start, given, message", [
    (False, False, "exactly one of them"),
    (True, True, "exactly one of them"),
])
def test_the_video_starts_from_one_source(loop, start, given, message):
    with pytest.raises(ValueError, match=message):
        run(start=start, continue_from=given_clip() if given else None)


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
def test_a_given_clip_must_be_shorter_than_the_duration_and_the_video_s_size(loop, conditioning):
    with pytest.raises(ValueError, match="Raise duration above the clip's"):
        run(frames=17, conditioning=conditioning, start=False, continue_from=given_clip(5))
    with pytest.raises(ValueError, match="Set width and height"):
        run(conditioning=conditioning, start=False, continue_from=given_clip(5), width=48)


def test_a_given_clip_too_short_to_continue(loop):
    with pytest.raises(ValueError, match="Lower continue_motion_max_frames"):
        run(conditioning="standard", start=False, continue_from=given_clip(1))
    with pytest.raises(ValueError, match="Lower motion_latents"):
        run(frames=41, motion_latents=2, start=False, continue_from=given_clip(1))


def test_a_chunk_not_above_the_overlap_raises(loop):
    with pytest.raises(ValueError, match="must exceed the overlap"):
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
@pytest.mark.parametrize("frames, spans", [
    (41, [(0, LENGTH), (17, 12), (29, 12)]),  # three chunks, every frame they make
    (35, [(0, LENGTH), (17, 12), (29, 6)]),  # the last chunk's frames cut at the duration
])
def test_the_svi_pro_color_anchor_moves_every_later_chunk_to_the_first(loop, strength, frames, spans):
    clip = drifting_clip(spans, 41)
    loop.mappings["VAEDecode"] = loop.node("VAEDecode", lambda vae, samples: (clip.clone(),))
    images, _ = run(frames=frames, color_anchor_strength=strength)
    assert images.shape[0] == frames
    reference = lab_statistics(clip[:LENGTH])
    assert torch.equal(images[:LENGTH], clip[:LENGTH])
    for start, count in spans[1:]:
        got = lab_statistics(images[start:start + count])
        if strength:
            assert got == pytest.approx(reference, abs=0.02)
        else:
            assert torch.equal(images[start:start + count], clip[start:start + count])
            assert got != pytest.approx(reference, abs=0.5)


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_the_standard_color_anchor_maps_each_chunk_s_overlap_onto_its_start(loop, strength):
    # chunk k decodes to the base frames it spans with its own colour cast: anchored, every chunk is
    # moved back onto the base (one transfer from its 5 regenerated frames onto the 5 it started from)
    base = 0.3 + 0.4 * torch.rand(41, HEIGHT, WIDTH, 3, generator=torch.Generator().manual_seed(6))
    decodes = []

    def decode(vae, samples):
        index, frames = len(decodes), wan.frame_count(samples["samples"].shape[2])
        start = 0 if index == 0 else 17 + 12 * (index - 1) - 5
        cast = torch.tensor([1.0 + 0.06 * index, 1.0, 1.0 - 0.05 * index])
        decodes.append(start)
        return ((base[start:start + frames] * cast + 0.02 * index).clamp(0, 1),)

    loop.mappings["VAEDecode"] = loop.node("VAEDecode", decode)
    images, _ = run(conditioning="standard", color_anchor_strength=strength)
    assert torch.equal(images[:17], base[:17])
    for start in (17, 29):
        got, want = lab_statistics(images[start:start + 12]), lab_statistics(base[start:start + 12])
        off = max(abs(g - w) for g, w in zip(got, want))  # Lab units (L 0 to 100)
        assert off < 0.1 if strength else off > 1.0
