"""The Wan conditioning (pipelines/wan_conditioning.py) against core and the official layouts: equal
to core WanImageToVideo where its start mask is right (1, 5, 9 start frames) and to core
WanFirstLastFrameToVideo for start + end frames (at core's resize, the kernel core_bilinear); the
start rows of Wan2.2's get_i2v_mask (wan/animate.py) for any start count; the caller's kernel; SVI 2.0
Pro's y (diffsynth/pipelines/wan_video_svi_pro.py) after core's own WAN21.concat_cond; the end-locked
SVI Pro chunk (FLF design B): its end latent from one in-sequence encode, its y and mask, equal to core
FLF's at the first and last slot. Fake VAE, synthetic frames; no model runs."""
import pytest

from wan_fakes import PixelVAE, concat_cond, wan

torch = pytest.importorskip("torch")
nodes_wan = pytest.importorskip("comfy_extras.nodes_wan")

WIDTH, HEIGHT = 32, 24  # latent 4 x 3


def cond(tag):
    return [[torch.full((1, 2, 4), float(tag)), {"tag": tag}]]


def frames(count, seed, height=HEIGHT, width=WIDTH):
    return torch.rand(count, height, width, 3, generator=torch.Generator().manual_seed(seed))


def ours(length, kernel=None, **images):
    return wan.image_to_video(cond(1), cond(2), PixelVAE(), WIDTH, HEIGHT, length, 1, **images,
                              kernel=kernel or wan.CORE_BILINEAR)


def values(output):
    positive, negative, latent = output
    return positive[0][1], negative[0][1], latent["samples"]


def get_i2v_mask(latents, mask_len):
    """Wan2.2 wan/animate.py get_i2v_mask (1 = known), [4, latents] at one pixel: mask_len frames
    known, frame 0 repeated over the 4 rows of latent 0."""
    msk = torch.zeros(1, (latents - 1) * 4 + 1, 1, 1)
    msk[:, :mask_len] = 1
    msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    return msk.view(1, msk.shape[1] // 4, 4, 1, 1).transpose(1, 2)[0, :, :, 0, 0]


# --- image to video ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("starts", [1, 5, 9])
def test_equal_to_core_image_to_video_on_the_4k_plus_1_grid(starts):
    start = frames(starts, 1, 40, 36)  # resized (bilinear, center crop) as core does
    out = ours(21, start_images=start)
    core_out = nodes_wan.WanImageToVideo.execute(cond(1), cond(2), PixelVAE(), WIDTH, HEIGHT, 21, 1, start_image=start).args
    mine, theirs = values(out), values(core_out)
    assert torch.equal(mine[0]["concat_latent_image"], theirs[0]["concat_latent_image"])
    assert torch.equal(mine[2], theirs[2])
    # core's mask is one row per latent, concat_cond repeats it over the 4: compared as the model reads them
    shape = mine[2].shape
    assert torch.equal(concat_cond(out[0], shape), concat_cond(core_out[0], shape))
    assert torch.equal(concat_cond(out[1], shape), concat_cond(core_out[1], shape))


@pytest.mark.parametrize("starts, ends", [(1, 1), (1, 0), (0, 1), (2, 3), (5, 5), (8, 1), (21, 0)])
def test_equal_to_core_first_last_frame(starts, ends):
    images = {}
    core_images = {}
    if starts:
        images["start_images"] = core_images["start_image"] = frames(starts, 2)
    if ends:
        images["end_images"] = core_images["end_image"] = frames(ends, 3)
    mine = values(ours(21, **images))
    theirs = values(nodes_wan.WanFirstLastFrameToVideo.execute(cond(1), cond(2), PixelVAE(), WIDTH, HEIGHT, 21, 1,
                                                               **core_images).args)
    for key in ("concat_latent_image", "concat_mask"):
        assert torch.equal(mine[0][key], theirs[0][key]), key
        assert torch.equal(mine[1][key], theirs[1][key]), key
    assert torch.equal(mine[2], theirs[2])


@pytest.mark.parametrize("starts", [1, 2, 3, 4, 5, 6, 8, 9])
def test_the_start_rows_are_wan_get_i2v_mask_for_any_count(starts):
    out = ours(21, start_images=frames(starts, 4))
    model_mask = concat_cond(out[0], values(out)[2].shape)[0, :4, :, 0, 0]  # official polarity, [4, latents]
    assert torch.equal(model_mask, get_i2v_mask(6, starts))


def test_the_partial_latent_rows_by_hand():
    # 2 start frames: frame 1 is row 0 of latent 1; 8: frames 5-7 are rows 0-2 of latent 2 (1 = known)
    two = concat_cond(ours(21, start_images=frames(2, 5))[0], (1, 16, 6, 3, 4))[0, :4, :3, 0, 0]
    assert two.t().tolist() == [[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]]
    eight = concat_cond(ours(21, start_images=frames(8, 6))[0], (1, 16, 6, 3, 4))[0, :4, :4, 0, 0]
    assert eight.t().tolist() == [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0]]
    # core WanImageToVideo leaves both partial latents unknown
    core_two = nodes_wan.WanImageToVideo.execute(cond(1), cond(2), PixelVAE(), WIDTH, HEIGHT, 21, 1, start_image=frames(2, 5)).args
    assert concat_cond(core_two[0], (1, 16, 6, 3, 4))[0, :4, 1, 0, 0].tolist() == [0, 0, 0, 0]


def test_gray_padding_without_images_and_the_length_on_the_latent_grid():
    vae = PixelVAE()
    positive, _, latent = wan.image_to_video(cond(1), cond(2), vae, WIDTH, HEIGHT, 80, 2, kernel=wan.BICUBIC)
    assert vae.encoded[-1].shape[0] == 77 and bool((vae.encoded[-1] == 0.5).all())
    assert latent["samples"].shape == (2, 16, 20, 3, 4)
    assert bool((positive[0][1]["concat_mask"] == 1).all())


@pytest.mark.parametrize("kernel", ["bicubic", "bicubic_aa", "bilinear_aa", "core_bilinear"])
def test_the_start_and_end_frames_are_resized_with_the_caller_s_kernel(kernel):
    vae, start, end = PixelVAE(), frames(1, 7, 40, 36), frames(1, 8, 40, 36)
    wan.image_to_video(cond(1), cond(2), vae, WIDTH, HEIGHT, 9, 1, start_images=start, end_images=end, kernel=kernel)
    (clip,) = vae.encoded
    assert torch.equal(clip[0], wan.resized(start, WIDTH, HEIGHT, kernel)[0])
    assert torch.equal(clip[-1], wan.resized(end, WIDTH, HEIGHT, kernel)[0])
    assert bool((clip[1:-1] == 0.5).all())


def test_a_half_start_is_requantized_to_the_float32_load():
    levels = torch.randint(0, 256, (2, HEIGHT, WIDTH, 3), generator=torch.Generator().manual_seed(3)).float() / 255
    half = values(ours(9, start_images=levels.half()))
    full = values(ours(9, start_images=levels))
    assert torch.equal(half[0]["concat_latent_image"], full[0]["concat_latent_image"])


# --- SVI 2.0 Pro ---------------------------------------------------------------------------------------------

def official_svi_pro_y(anchor, previous, motion_latents, latents):
    """diffsynth/pipelines/wan_video_svi_pro.py's y (1 = known): [msk (4), lat (16)], lat = [the
    anchor's latent, the previous clip's last k latents, zeros] in the normalised latent space, msk
    the standard I2V mask (latent 0 known)."""
    import comfy.latent_formats

    normalise = comfy.latent_formats.Wan21().process_in
    lat = torch.zeros(1, 16, latents, *anchor.shape[-2:])
    lat[:, :, :1] = normalise(anchor[:, :, :1])
    if previous is not None:
        lat[:, :, 1:1 + motion_latents] = normalise(previous[:, :, -motion_latents:])
    msk = torch.zeros(1, 4, latents, *anchor.shape[-2:])
    msk[:, :, 0] = 1
    return torch.cat((msk, lat), dim=1)


def latents_of(seed, count):
    return torch.randn(1, 16, count, 3, 4, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("motion_latents", [1, 2])
@pytest.mark.parametrize("first", [True, False])
def test_svi_pro_is_the_official_layout_after_core_normalisation(motion_latents, first):
    anchor, previous = latents_of(1, 2), None if first else latents_of(2, 21)
    positive, negative, latent = wan.svi_pro(cond(1), cond(2), anchor, previous, motion_latents, 81)
    assert latent["samples"].shape == (1, 16, 21, 3, 4) and not latent["samples"].any()
    expected = official_svi_pro_y(anchor, previous, motion_latents, 21)
    for conditioning in (positive, negative):
        assert torch.allclose(concat_cond(conditioning, (1, 16, 21, 3, 4)), expected, atol=1e-6)
    # the padding normalises to exactly zero
    assert not concat_cond(positive, (1, 16, 21, 3, 4))[:, 4:, 1 + (0 if first else motion_latents):].any()


def test_svi_pro_errors():
    with pytest.raises(ValueError, match="motion latents"):
        wan.svi_pro(cond(1), cond(2), latents_of(1, 1), latents_of(2, 5), 2, 9)  # 3 latents: anchor + 2 leaves none
    with pytest.raises(ValueError, match="motion latents"):
        wan.svi_pro(cond(1), cond(2), latents_of(1, 1), None, 2, 1)  # 1 latent: the anchor alone
    # the first chunk carries no motion latents: the anchor and padding, as the official first clip
    assert wan.svi_pro(cond(1), cond(2), latents_of(1, 1), None, 2, 5)[2]["samples"].shape[2] == 2
    with pytest.raises(ValueError, match="previous chunk"):
        wan.svi_pro(cond(1), cond(2), latents_of(1, 1), latents_of(2, 1), 2, 81)


# --- the end-locked SVI Pro chunk (FLF design B) ----------------------------------------------------------------

@pytest.mark.parametrize("hold", [0, 3])
def test_the_end_latent_is_the_last_latent_of_one_in_sequence_encode(hold):
    vae = PixelVAE()
    anchor = frames(1, 9)  # at the video's size: the anchor frame as it was encoded
    end = frames(1, 10, 40, 36)
    code = wan.end_latent(vae, anchor, end, 81, hold + 1, WIDTH, HEIGHT, wan.BICUBIC_AA)
    (clip,) = vae.encoded  # one encode, of the whole clip: never the end image alone
    fitted = wan.resized(end, WIDTH, HEIGHT, wan.BICUBIC_AA)[0]
    assert clip.shape == (81, HEIGHT, WIDTH, 3)
    assert torch.equal(clip[0], anchor[0])
    assert all(torch.equal(frame, fitted) for frame in clip[80 - hold:])
    assert bool((clip[1:80 - hold] == 0.5).all())
    assert torch.equal(code, PixelVAE().encode(clip)[:, :, -1:])


def test_end_locked_y_is_core_first_last_frame_at_the_first_and_last_slot():
    # B at 81 frames, hold 0, after one motion latent: slot 0 and slot 20 are what core
    # WanFirstLastFrameToVideo encodes for (anchor, end) at 81 frames, and so is the mask
    vae, anchor_image, end_image = PixelVAE(), frames(1, 11), frames(1, 12)
    anchor = vae.encode(anchor_image)
    code = wan.end_latent(vae, anchor_image, end_image, 81, 1, WIDTH, HEIGHT, wan.CORE_BILINEAR)
    positive, negative, latent = wan.svi_pro(cond(1), cond(2), anchor, latents_of(3, 21), 1, 81, code, 1)
    core_out = values(nodes_wan.WanFirstLastFrameToVideo.execute(cond(1), cond(2), PixelVAE(), WIDTH, HEIGHT, 81, 1,
                                                                 start_image=anchor_image, end_image=end_image).args)
    for ours_values in (positive[0][1], negative[0][1]):
        y = ours_values["concat_latent_image"]
        assert torch.equal(y[:, :, 0], core_out[0]["concat_latent_image"][:, :, 0])
        assert torch.equal(y[:, :, 20], core_out[0]["concat_latent_image"][:, :, 20])
        assert torch.equal(ours_values["concat_mask"], core_out[0]["concat_mask"])
    assert latent["samples"].shape == (1, 16, 21, 3, 4) and not latent["samples"].any()


@pytest.mark.parametrize("motion_latents, end_frames", [(1, 1), (1, 4), (2, 2)])
def test_end_locked_svi_pro_slots_and_rows(motion_latents, end_frames):
    import comfy.latent_formats

    # sentinels: the anchor 1, the video's latent g 100 + g (the seed ends on latent 22, mid chunk), the end 3
    anchor = torch.ones(1, 16, 1, 3, 4)
    video = (100.0 + torch.arange(23, dtype=torch.float32)).view(1, 1, -1, 1, 1).expand(1, 16, 23, 3, 4)
    previous = video[:, :, 23 - motion_latents:]
    end = torch.full((1, 16, 1, 3, 4), 3.0)
    positive, _, _ = wan.svi_pro(cond(1), cond(2), anchor, previous, motion_latents, 81, end, end_frames)
    y, mask = positive[0][1]["concat_latent_image"], positive[0][1]["concat_mask"]
    padding = comfy.latent_formats.Wan21().process_out(torch.zeros(1, 16, 1, 3, 4))
    assert y[0, 0, :, 0, 0].tolist()[:1 + motion_latents] == [1.0] + [100.0 + g for g in range(23 - motion_latents, 23)]
    assert torch.equal(y[:, :, 1 + motion_latents:20], padding.expand(1, 16, 19 - motion_latents, 3, 4))
    assert bool((y[:, :, 20] == 3.0).all())
    assert torch.equal(comfy.latent_formats.Wan21().process_in(padding), torch.zeros_like(padding))  # exactly zero
    assert torch.equal(mask, wan.concat_mask(21, 1, end_frames, 3, 4))
    known = [4 * latent + row for latent in range(21) for row in range(4) if mask[0, row, latent, 0, 0] == 0]
    assert known == [0, 1, 2, 3] + list(range(84 - end_frames, 84))


def test_an_end_locked_chunk_needs_a_free_latent():
    with pytest.raises(ValueError, match="and the end latent"):
        wan.svi_pro(cond(1), cond(2), latents_of(1, 1), latents_of(2, 5), 1, 9, latents_of(3, 1), 1)  # 3 latents
    assert wan.svi_pro(cond(1), cond(2), latents_of(1, 1), latents_of(2, 5), 1, 13, latents_of(3, 1), 1)[2][
        "samples"].shape[2] == 4
