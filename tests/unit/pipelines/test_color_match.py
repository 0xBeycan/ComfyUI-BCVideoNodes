"""Color Match (pipelines/color_match.py) against ComfyUI core's own code: its colour transfers
(comfy/ldm/seedvr/color_fix.py) called frame by frame as written out below, and core's Post-Process
SeedVR2 Output (comfy_extras/nodes_seedvr.py), which resizes a reference of another size. Every
frame is matched on its own, so the chunks the free memory gives change nothing; a single reference
image matches every frame; a float16 clip gives float16 frames, each value read at its 8-bit level;
`strength` mixes the match with the frame; an alpha channel passes through; the inputs are never
written into (core's lab writes into its reference argument). flashvsr_wavelet against FlashVSR+'s
colour correction written out below. Small CPU tensors."""

import pytest

from color_match_fakes import color

torch = pytest.importorskip("torch")
color_fix = pytest.importorskip("comfy.ldm.seedvr.color_fix")
nodes_seedvr = pytest.importorskip("comfy_extras.nodes_seedvr")
mm = pytest.importorskip("comfy.model_management")

METHODS = ["lab", "wavelet", "adain"]
CORE = {"lab": color_fix.lab_color_transfer, "wavelet": color_fix.wavelet_color_transfer,
        "adain": color_fix.adain_color_transfer}


def clip(frames, height=24, width=32, seed=1, channels=3):
    return torch.rand(frames, height, width, channels, generator=torch.Generator().manual_seed(seed))


def core_per_frame(images, reference, method):
    """Core's transfer of `method` on each frame alone, in its -1..1 range, NCHW, float32: frame i
    against reference frame i, or against the single reference frame."""
    out = torch.empty(images.shape[0], images.shape[1], images.shape[2], 3)
    for i in range(images.shape[0]):
        content = images[i:i + 1, ..., :3].float().permute(0, 3, 1, 2) * 2 - 1
        style = reference[i if reference.shape[0] > 1 else 0][None, ..., :3].float().permute(0, 3, 1, 2) * 2 - 1
        out[i] = ((CORE[method](content, style) + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0)
    return out


def match(images, reference, method, strength=1.0, levels=5):
    with torch.inference_mode():
        return color.color_match(images, reference, method, strength, levels)


@pytest.mark.parametrize("method", METHODS)
def test_each_frame_is_cores_transfer_against_its_reference_frame(method):
    images, reference = clip(4), clip(4, seed=2)
    out = match(images, reference, method)
    assert out.dtype == torch.float32 and out.shape == images.shape
    torch.testing.assert_close(out, core_per_frame(images, reference, method), rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_a_larger_reference_gives_cores_post_process_output(method):
    images, reference = clip(3, 16, 24), clip(3, 32, 48, seed=2)
    expected = nodes_seedvr.SeedVR2PostProcessing.execute(images, reference, method).args[0]
    torch.testing.assert_close(match(images, reference, method), expected)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("size", [(12, 16), (36, 40)])
def test_a_reference_of_another_size_is_resized_as_core_resizes_it(method, size):
    # core's Post-Process crops the frames to a smaller reference; its resize is what Color Match takes
    images, reference = clip(3), clip(3, *size, seed=2)
    resized = nodes_seedvr.SeedVR2PostProcessing._resize_reference(reference[None], 24, 32)[0]
    torch.testing.assert_close(match(images, reference, method), core_per_frame(images, resized, method))


@pytest.mark.parametrize("method", METHODS)
def test_a_single_reference_matches_every_frame(method):
    images, reference = clip(3), clip(1, seed=2)
    torch.testing.assert_close(match(images, reference, method), core_per_frame(images, reference, method),
                               rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", [*METHODS, "flashvsr_wavelet"])
def test_the_chunks_change_nothing(method, monkeypatch):
    images, reference = clip(5), clip(5, seed=2)
    whole = match(images, reference, method)
    # room for about one frame at a time
    monkeypatch.setattr(mm, "get_free_memory", lambda *args, **kwargs: 24 * 32 * 3 * 4 * 20)
    assert torch.equal(match(images, reference, method), whole)


def test_another_reference_count_stops_with_what_to_do():
    with pytest.raises(ValueError, match=r"reference has 2 frames.*one reference frame per video frame \(4\).*single image"):
        match(clip(4), clip(2), "lab")


def test_an_unknown_method_stops():
    with pytest.raises(ValueError, match="method"):
        match(clip(1), clip(1), "hsv")


@pytest.mark.parametrize("method", METHODS)
def test_a_float16_clip_gives_float16_frames_read_at_their_8_bit_levels(method):
    levels = torch.randint(0, 256, (3, 24, 32, 3), generator=torch.Generator().manual_seed(3)).float() / 255
    reference = clip(3, seed=2)
    out = match(levels.half(), reference.half(), method)
    assert out.dtype == torch.float16
    assert torch.equal(out, core_per_frame(levels, (reference.half().float() * 255).round() / 255, method).half())


def test_strength_mixes_the_match_with_the_frame():
    images, reference = clip(2), clip(2, seed=2)
    matched = core_per_frame(images, reference, "adain")
    torch.testing.assert_close(match(images, reference, "adain", 0.25), images + 0.25 * (matched - images),
                               rtol=0, atol=1e-6)
    torch.testing.assert_close(match(images, reference, "adain", 0.0), images, rtol=0, atol=1e-6)


def test_an_alpha_channel_passes_through():
    images, reference = clip(2, channels=4), clip(2, seed=2)
    out = match(images, reference, "wavelet")
    assert torch.equal(out[..., 3], images[..., 3])
    torch.testing.assert_close(out[..., :3], core_per_frame(images, reference, "wavelet"), rtol=0, atol=1e-6)


@pytest.mark.parametrize("frames", [3, 1])
def test_the_inputs_are_never_written_into(frames):
    images, reference = clip(3), clip(frames, seed=2)
    kept = images.clone(), reference.clone()
    for method in [*METHODS, "flashvsr_wavelet"]:
        match(images, reference, method, 0.5)
    assert torch.equal(images, kept[0]) and torch.equal(reference, kept[1])


def wavelet_low(value, levels):
    """FlashVSR+'s low frequencies, written out: `levels` 3x3 gaussian blurs of [N, 3, H, W], the
    taps 2^level apart, the edge replicated."""
    import torch.nn.functional as F

    kernel = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16
    weight = kernel.expand(3, 1, 3, 3)
    for level in range(levels):
        radius = 2 ** level
        value = F.conv2d(F.pad(value, (radius,) * 4, mode="replicate"), weight, dilation=radius, groups=3)
    return value


def flashvsr_per_frame(images, reference, levels):
    """FlashVSR+'s colour correction on each frame against its reference frame (or the single one),
    in 0..1: the frame's detail over the reference's low frequencies, clamped."""
    frames = images[..., :3].float().permute(0, 3, 1, 2)
    style = reference[..., :3].float().permute(0, 3, 1, 2).expand(frames.shape[0], -1, -1, -1)
    return (frames - wavelet_low(frames, levels) + wavelet_low(style, levels)).clamp(0, 1).permute(0, 2, 3, 1)


@pytest.mark.parametrize("frames", [3, 1])
@pytest.mark.parametrize("levels", [1, 5])
def test_flashvsr_wavelet_is_flashvsr_plus_colour_correction(frames, levels):
    images, reference = clip(3), clip(frames, seed=2)
    out = match(images, reference, "flashvsr_wavelet", levels=levels)
    assert out.dtype == torch.float32 and out.shape == images.shape
    torch.testing.assert_close(out, flashvsr_per_frame(images, reference, levels), rtol=0, atol=1e-6)


def test_flashvsr_wavelet_levels_set_what_counts_as_colour():
    images, reference = clip(2), clip(2, seed=2)
    assert not torch.equal(match(images, reference, "flashvsr_wavelet", levels=2),
                           match(images, reference, "flashvsr_wavelet", levels=5))


def test_flashvsr_wavelet_at_strength_0_leaves_the_frames_unchanged():
    images, reference = clip(2), clip(2, seed=2)
    torch.testing.assert_close(match(images, reference, "flashvsr_wavelet", 0.0), images, rtol=0, atol=1e-6)
    matched = flashvsr_per_frame(images, reference, 5)
    torch.testing.assert_close(match(images, reference, "flashvsr_wavelet", 0.25), images + 0.25 * (matched - images),
                               rtol=0, atol=1e-6)


def test_the_node_returns_the_matched_frames():
    images, reference = clip(2), clip(1, seed=2)
    with torch.inference_mode():
        (out,) = color.BCVColorMatch().match(images, reference, "adain", 1.0, 5)
        (flash,) = color.BCVColorMatch().match(images, reference, "flashvsr_wavelet", 1.0, 3)
    torch.testing.assert_close(out, core_per_frame(images, reference, "adain"), rtol=0, atol=1e-6)
    torch.testing.assert_close(flash, flashvsr_per_frame(images, reference, 3), rtol=0, atol=1e-6)
    assert set(color.METHODS) == {*METHODS, "flashvsr_wavelet"}
