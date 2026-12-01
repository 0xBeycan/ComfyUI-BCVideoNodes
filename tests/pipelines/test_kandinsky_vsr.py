"""Kandinsky Video Upscale's flow (pipelines/kandinsky_vsr.py): the pass plan and its crossfade, the run's
sizes, the stages' VRAM and decode_segment auto, the attention widget, the frames as the encoder takes
them, the band stitch against the official Hann stitch written out, the output's crossfaded writes, and
end-to-end runs of tiny random models on the CPU: every frame kept at the scaled size, a half input
giving a half output of the same pixels, a long clip as crossfaded passes equal to the passes run alone,
target_resolution as the official antialiased resize of the result, the decode segments, the seed.

The one-pass flow was checked bit-identical to the official ComfyUI node's (kandinskylab video-sr
2c9f25d) on tiny random models when it was written; the official code is not in this repo.

    PYTHONPATH=/path/to/ComfyUI python -m pytest tests/pipelines/test_kandinsky_vsr.py
"""
import itertools
import sys
import types

import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True
pytest.importorskip("comfy.ops")

from kandinsky_vsr_fakes import TINY_BASES, kvsr, tiny_models  # noqa: E402

GIB = 1 << 30


# --- the passes ----------------------------------------------------------------------------------

@pytest.mark.parametrize("frames, chunk, overlap, expected", [
    (100, 361, 16, [(0, 100)]),
    (361, 361, 16, [(0, 361)]),
    (800, 361, 16, [(0, 361), (345, 706), (690, 800)]),
    (800, 300, 16, [(0, 297), (281, 578), (562, 800)]),   # 300 snapped down to 1 + 8 * 37
    (20, 9, 0, [(0, 9), (9, 18), (18, 20)]),
    (362, 361, 16, [(0, 361), (345, 362)]),
])
def test_the_passes_overlap_and_the_last_ends_at_the_clip_end(frames, chunk, overlap, expected):
    assert kvsr.plan_passes(frames, chunk, overlap) == expected


def test_an_overlap_as_long_as_a_pass_is_refused():
    with pytest.raises(ValueError, match="chunk_overlap \\(297\\) must be at least 0 and below chunk_frames"):
        kvsr.plan_passes(800, 300, 297)
    with pytest.raises(ValueError, match="no frames"):
        kvsr.plan_passes(0, 361, 16)


def test_the_crossfade_ramps_linearly_inside_the_overlap():
    assert kvsr.crossfade_weights(3) == [0.25, 0.5, 0.75]
    assert kvsr.crossfade_weights(1) == [0.5]
    assert kvsr.crossfade_weights(0) == []


# --- the sizes -----------------------------------------------------------------------------------

def test_the_sizes_of_a_720p_clip():
    two = kvsr.sizes(720, 1280, "2x", 0.2, "none")
    assert (two.tiling_scale, two.pre, two.padded, two.base, two.sr, two.out) == (
        2, (720, 1280), (720, 1280), (512, 768), (1440, 2560), (1440, 2560))
    assert (two.grid.tile_h, two.grid.tile_w) == (256, 384)
    wide = kvsr.sizes(720, 1280, "2.25x", 0.2, "none")
    assert (wide.pre, wide.padded, wide.sr) == ((816, 1440), (816, 1440), (1632, 2880))
    four = kvsr.sizes(720, 1280, "4x", 0.2, "none")
    assert (four.grid.tile_h, four.grid.tile_w, four.sr) == (128, 192, (2880, 5120))
    assert kvsr.sizes(720, 1280, "2x", 0.2, "hd").out == (720, 1280)
    with pytest.raises(ValueError, match="scale must be one of"):
        kvsr.sizes(720, 1280, "3x", 0.2, "none")


# --- the VRAM --------------------------------------------------------------------------------------

def test_the_decode_vram_scales_with_the_tile_pixels():
    assert kvsr.DECODE_MEASURED_PIXELS == 512 * 768
    assert kvsr.decode_bytes(1, 512 * 768) == 18.2 * GIB
    assert kvsr.decode_bytes(2, 512 * 512) == pytest.approx(24.4 * GIB * 2 / 3)


@pytest.mark.parametrize("free_gib, pixels, expected", [
    (40, 512 * 768, 4), (31, 512 * 768, 2), (24.4, 512 * 768, 2), (24.3, 512 * 768, 1),
    (23.0, 512 * 768, 1),    # the 5090 case that ran out of memory with the allocated-peak table
    (5, 512 * 768, 1),       # nothing fits: the smallest, core frees what it can
    (22, 512 * 512, 4),      # 32 * 2/3 = 21.3
    (17, 512 * 512, 2),      # 24.4 * 2/3 = 16.3
    (13, 512 * 512, 1),      # 18.2 * 2/3 = 12.1
])
def test_auto_takes_the_largest_decode_segment_that_fits(free_gib, pixels, expected):
    assert kvsr.auto_decode_segment(free_gib * GIB, pixels) == expected


def test_the_stage_vram_follows_the_official_estimates():
    size = kvsr.sizes(720, 1280, "2x", 0.2, "none")
    tokens = 91 * 32 * 48  # 361 frames -> 91 latent frames of a 512x768 tile
    assert kvsr.stage_bytes(size, 361, 2) == {"encode": 17 * 720 * 1280 * 4096, "latent_upscaler": tokens * 48 * 1024,
                                              "dit": 2 * tokens * 96 * 1024}
    small = kvsr.sizes(100, 100, "2x", 0.2, "none")
    assert kvsr.stage_bytes(small, 9, 1)["encode"] == 17 * 512 * 512 * 4096


# --- the attention -------------------------------------------------------------------------------

def test_comfyui_attention_installs_nothing():
    assert kvsr.attention_options("comfyui") == {}
    with pytest.raises(ValueError, match="attention must be one of"):
        kvsr.attention_options("flash")


def test_sage_without_the_package_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "sageattention", None)
    with pytest.raises(RuntimeError, match="pip install sageattention"):
        kvsr.attention_options("sage")


def test_sage_runs_sageattn_on_the_heads_layout(monkeypatch):
    calls = []

    def sageattn(q, k, v, tensor_layout, is_causal):
        calls.append((q.shape, tensor_layout, is_causal))
        return q + v

    monkeypatch.setitem(sys.modules, "sageattention", types.SimpleNamespace(sageattn=sageattn))
    override = kvsr.attention_options("sage")["optimized_attention_override"]
    q, k, v = (torch.randn(2, 3, 5, 4) for _ in range(3))  # [B, heads, L, head_dim]
    out = override(None, q, k, v, heads=3, skip_reshape=True, transformer_options={})
    assert calls == [((2, 3, 5, 4), "HND", False)]
    assert torch.equal(out, (q + v).transpose(1, 2).reshape(2, 5, 12))


# --- the frames as the encoder takes them --------------------------------------------------------

@pytest.fixture
def tiny_bases(monkeypatch):
    monkeypatch.setattr(kvsr, "BASE_RESOLUTIONS", TINY_BASES)


def levels(frames, height, width, seed=0):
    """An IMAGE clip on 8-bit levels."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (frames, height, width, 3), generator=g).float() / 255


def test_the_source_is_8_bit_held_at_the_tail_and_padded(tiny_bases):
    images = levels(3, 50, 60)
    size = kvsr.sizes(50, 60, "2x", 0.2, "none")
    assert (size.pre, size.padded) == ((50, 60), (64, 64))
    video = kvsr.source_video(images, size)
    assert video.shape == (9, 3, 64, 64) and video.dtype == torch.uint8
    pixels = (images * 255).round().to(torch.uint8).permute(0, 3, 1, 2)
    assert torch.equal(video[:3, :, :50, :60], pixels)
    assert all(torch.equal(video[i], video[2]) for i in range(3, 9))  # the last frame held to 1 + 8k
    assert torch.equal(video[:3, :, 50:52, :60], pixels[:, :, 47:49].flip(2))  # mirrored at the bottom: rows 48, 47
    # a half clip reads as the same 8-bit pixels
    assert torch.equal(kvsr.source_video(images.half(), size), video)


def test_2_25x_pre_upscales_with_rounded_bilinear(tiny_bases):
    import torch.nn.functional as F

    images = levels(1, 70, 120)
    size = kvsr.sizes(70, 120, "2.25x", 0.2, "none")
    assert size.pre == (80, 128)
    pixels = (images * 255).round().permute(0, 3, 1, 2)
    expected = F.interpolate(pixels, size=(80, 128), mode="bilinear", align_corners=False).round().clamp(0, 255)
    assert torch.equal(kvsr.source_video(images, size)[:1, :, :80, :128], expected.to(torch.uint8))


# --- the stitch ----------------------------------------------------------------------------------

def test_the_band_stitch_equals_the_official_hann_stitch():
    grid = kvsr.TileGrid(4, 6, (0, 2, 4), (0, 3))
    scale, frames, sr = 2, 2, (14, 17)
    g = torch.Generator().manual_seed(0)
    tiles = [torch.randint(0, 256, (3, frames, 8, 12), generator=g, dtype=torch.uint8) for _ in range(6)]
    # official stitch_tiles_hanning, then .clamp(0, 255).to(uint8) and the padding crop
    window = kvsr.hann_window_2d(8, 12)
    acc, weights = torch.zeros(3, frames, 16, 18), torch.zeros(1, 1, 16, 18)
    for tile, (top, left) in zip(tiles, itertools.product(grid.tops, grid.lefts)):
        acc[:, :, top * 2:top * 2 + 8, left * 2:left * 2 + 12] += tile.float() * window
        weights[:, :, top * 2:top * 2 + 8, left * 2:left * 2 + 12] += window
    expected = (acc / weights.clamp(min=1e-6)).clamp(0, 255).to(torch.uint8)[..., :14, :17]

    emitted = []
    stitcher = kvsr.Stitcher(grid, scale, frames, sr, lambda top, pixels: emitted.append((top, pixels.clone())))
    for index, tile in enumerate(tiles):
        stitcher.add(index, tile)
    stitcher.finish()
    assert [top for top, _ in emitted] == [0, 4, 8]  # each finished band once, in order
    assert torch.equal(torch.cat([pixels for _, pixels in emitted], dim=2), expected)


def test_the_output_crossfades_the_earlier_pass_into_the_later():
    for dtype in (torch.float32, torch.float16):
        output = kvsr.Output(4, (1, 2), dtype)
        output.write(0, slice(None), torch.full((4, 1, 2, 3), 90, dtype=torch.uint8), [])
        output.write(2, slice(None), torch.full((2, 1, 2, 3), 210, dtype=torch.uint8), [1 / 3, 2 / 3])
        found = output.images[:, 0, 0, 0].float() * 255
        assert output.images.dtype == dtype
        assert found.tolist() == pytest.approx([90, 90, 90 * 2 / 3 + 210 / 3, 90 / 3 + 210 * 2 / 3], abs=0.1)


# --- end to end, tiny models -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def models():
    return tiny_models()


@pytest.fixture
def tiny(models, monkeypatch, tiny_bases):
    dit, kvae, upscalers = models
    monkeypatch.setattr(kvsr, "load_dit", lambda name: dit)
    monkeypatch.setattr(kvsr, "load_kvae", lambda name: kvae)
    monkeypatch.setattr(kvsr, "load_latent_upscaler", lambda scale: upscalers[scale])
    return models


def run(images, scale="2x", seed=42, target="none", use_nabla=False, chunk_frames=361, chunk_overlap=16,
        decode_segment="4", attention="comfyui"):
    with torch.inference_mode():
        return kvsr.upscale(images, "dit.safetensors", "vae.safetensors", scale, seed, 2, 0.2, target, use_nabla,
                            chunk_frames, chunk_overlap, decode_segment, attention)


def test_one_pass_keeps_every_frame_at_the_scaled_size(tiny):
    images = levels(5, 70, 120)
    out = run(images)
    assert out.shape == (5, 140, 240, 3) and out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1 and out.std() > 0
    assert torch.equal((out * 255).round() / 255, out)  # 8-bit levels, as the official output
    assert torch.equal(run(images), out)
    assert not torch.equal(run(images, seed=43), out)


@pytest.mark.parametrize("scale, size, expected", [("2.25x", (70, 120), (160, 256)), ("4x", (40, 30), (160, 120))])
def test_2_25x_and_4x_sizes(tiny, scale, size, expected):
    assert run(levels(2, *size), scale=scale).shape == (2, *expected, 3)


def test_a_half_input_gives_a_half_output_of_the_same_pixels(tiny):
    images = levels(5, 70, 120)
    full, half = run(images), run(images.half())
    assert half.dtype == torch.float16
    assert torch.equal((half.float() * 255).round(), (full * 255).round())


def test_a_long_clip_is_crossfaded_passes_each_equal_to_the_pass_alone(tiny):
    images = levels(20, 70, 120, seed=1)
    out = run(images, chunk_frames=9, chunk_overlap=2)
    alone = [run(images[a:b], chunk_frames=9, chunk_overlap=2) for a, b in ((0, 9), (7, 16), (14, 20))]
    w = torch.tensor([1 / 3, 2 / 3]).view(2, 1, 1, 1)
    assert torch.allclose(out[0:7], alone[0][0:7])
    assert torch.allclose(out[7:9], alone[0][7:9] * (1 - w) + alone[1][0:2] * w, atol=1e-6)
    assert torch.allclose(out[9:14], alone[1][2:7])
    assert torch.allclose(out[14:16], alone[1][7:9] * (1 - w) + alone[2][0:2] * w, atol=1e-6)
    assert torch.allclose(out[16:20], alone[2][2:6])


def test_the_target_resolution_is_the_official_antialiased_resize_of_the_result(tiny, monkeypatch):
    import torch.nn.functional as F

    from bcvideonodes.models.kandinsky6_vsr import geometry

    monkeypatch.setattr(geometry, "TARGET_RESOLUTIONS", {"hd": ((70, 120), (70, 70), (120, 70))})
    images = levels(3, 70, 120)
    sr = run(images)
    out = run(images, target="hd")
    assert out.shape == (3, 70, 120, 3)
    pixels = (sr * 255).round().permute(0, 3, 1, 2)
    expected = F.interpolate(pixels, size=(70, 120), mode="bilinear", antialias=True, align_corners=False)
    assert torch.equal(out, expected.clamp(0, 255).round().permute(0, 2, 3, 1) / 255)


def test_the_decode_segments_barely_change_the_result(tiny):
    images = levels(9, 70, 120, seed=2)
    official = run(images, decode_segment="4")
    for segment in ("1", "2"):
        assert (run(images, decode_segment=segment) - official).abs().max() <= 2 / 255
    # auto on the CPU decodes a latent frame per segment
    assert torch.equal(run(images, decode_segment="auto"), run(images, decode_segment="1"))
    with pytest.raises(ValueError, match="decode_segment must be one of"):
        run(images, decode_segment="3")


def test_nabla_and_sage_need_cuda(tiny, monkeypatch):
    images = levels(2, 70, 120)
    assert torch.equal(run(images, use_nabla=True), run(images))
    monkeypatch.setitem(sys.modules, "sageattention", types.SimpleNamespace(sageattn=None))
    with pytest.raises(RuntimeError, match="sage runs on a CUDA GPU"):
        run(images, attention="sage")


def test_an_upscaler_of_another_kvae_is_refused(tiny, monkeypatch):
    dit, kvae, upscalers = tiny
    monkeypatch.setattr(kvsr, "load_latent_upscaler", lambda scale: upscalers[scale]._replace(scaling_factor=0.5))
    with pytest.raises(ValueError, match="scaling factor"):
        run(levels(2, 70, 120))
