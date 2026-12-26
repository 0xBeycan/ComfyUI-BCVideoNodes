"""Kandinsky Video Upscale's flow (pipelines/kandinsky_vsr.py): the long clip's DiT windows, their latent
join and their batches, the run's sizes, the stages' VRAM and decode_segment auto, the attention widget,
the frames as the encoder takes them, the latent upscaler in pieces against its whole-sequence call, the
cell stitch against the official Hann stitch written out, the output's writes, and end-to-end runs of
tiny random models on the CPU: one pass keeping every frame at the scaled size, a half input giving a
half output of the same pixels, target_resolution as the official antialiased resize, the decode
segments, the seed; a long clip run tile by tile, its noise one draw per tile, its windows joined in
latent space equal to one window where the DiT treats every frame alike.

The one-pass flow was checked bit-identical to the official ComfyUI node's (kandinskylab video-sr
2c9f25d) on tiny random models; the official code is not in this repo.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_kandinsky_vsr.py
"""
import itertools
import sys
import types

import comfy.cli_args as cli_args
import pytest
import torch

cli_args.args.disable_xformers = True

from kandinsky_vsr_fakes import TINY_BASES, kvsr, tiny_models

GIB = 1 << 30


# --- the long clip's windows ----------------------------------------------------------------------

@pytest.mark.parametrize("pixel, latent", [(0, 0), (1, 0), (2, 1), (5, 1), (6, 2), (8, 2), (16, 4), (24, 6)])
def test_the_overlap_is_rounded_to_whole_latent_frames(pixel, latent):
    assert kvsr.window_overlap(pixel) == latent


@pytest.mark.parametrize("length, window, overlap, expected", [
    (30, 91, 2, [(0, 30)]),
    (91, 91, 2, [(0, 91)]),
    (200, 91, 2, [(0, 91), (89, 180), (178, 200)]),
    (10, 3, 1, [(0, 3), (2, 5), (4, 7), (6, 9), (8, 10)]),
    (9, 3, 0, [(0, 3), (3, 6), (6, 9)]),
])
def test_the_windows_overlap_and_the_last_ends_at_the_end(length, window, overlap, expected):
    assert kvsr.plan_windows(length, window, overlap) == expected


def test_an_overlap_as_long_as_a_window_is_refused():
    with pytest.raises(ValueError, match="chunk_overlap \\(3 latent frames\\) must be at least 0 and below"):
        kvsr.plan_windows(10, 3, 3)


def test_the_join_ramps_linearly_inside_the_overlap():
    assert kvsr.join_weights(3) == [0.25, 0.5, 0.75]
    assert kvsr.join_weights(1) == [0.5]
    assert kvsr.join_weights(0) == []


def test_windows_of_one_length_are_batched():
    windows = [(0, 3), (2, 5), (4, 7), (6, 8)]
    assert kvsr.window_batches(windows, 2) == [[(0, 3), (2, 5)], [(4, 7)], [(6, 8)]]
    assert kvsr.window_batches(windows, 1) == [[w] for w in windows]
    assert kvsr.window_batches(windows, 16) == [[(0, 3), (2, 5), (4, 7)], [(6, 8)]]


def test_the_upscaler_piece_keeps_a_call_near_the_window():
    assert kvsr.upscaler_piece(91, 18) == 55   # 55 + 2 * 18 = 91
    assert kvsr.upscaler_piece(91, 24) == 46   # at least half a window
    assert kvsr.upscaler_piece(31, 24) == 16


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
    assert kvsr.stage_bytes(size, 91, 91, 2) == {"encode": 17 * 720 * 1280 * 4096,
                                                 "latent_upscaler": tokens * 48 * 1024, "dit": 2 * tokens * 96 * 1024}
    assert kvsr.stage_bytes(size, 46, 91, 1)["latent_upscaler"] == 46 * 32 * 48 * 48 * 1024
    small = kvsr.sizes(100, 100, "2x", 0.2, "none")
    assert kvsr.stage_bytes(small, 3, 3, 1)["encode"] == 17 * 512 * 512 * 4096


# --- the attention -------------------------------------------------------------------------------

def test_comfyui_attention_installs_nothing():
    assert kvsr.attention_options("comfyui") == {}
    with pytest.raises(ValueError, match="attention must be one of"):
        kvsr.attention_options("flash")


def test_sage_without_the_package_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "sageattention", None)
    with pytest.raises(RuntimeError) as error:
        kvsr.attention_options("sage")
    # the prebuilt wheels first, the build script when none fits
    assert "https://huggingface.co/beycanai/sageattention-wheels" in str(error.value)
    assert "tools/install_sageattention.sh" in str(error.value)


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
    video = kvsr.source_frames(images, size, 0, 9)
    assert video.shape == (9, 3, 64, 64) and video.dtype == torch.uint8
    pixels = (images * 255).round().to(torch.uint8).permute(0, 3, 1, 2)
    assert torch.equal(video[:3, :, :50, :60], pixels)
    assert all(torch.equal(video[i], video[2]) for i in range(3, 9))  # the last frame held to 1 + 8k
    assert torch.equal(video[:3, :, 50:52, :60], pixels[:, :, 47:49].flip(2))  # mirrored at the bottom: rows 48, 47
    # a half clip reads as the same 8-bit pixels; any range is those frames
    assert torch.equal(kvsr.source_frames(images.half(), size, 0, 9), video)
    assert torch.equal(kvsr.source_frames(images, size, 2, 7), video[2:7])


def test_2_25x_pre_upscales_with_rounded_bilinear(tiny_bases):
    import torch.nn.functional as F

    images = levels(1, 70, 120)
    size = kvsr.sizes(70, 120, "2.25x", 0.2, "none")
    assert size.pre == (80, 128)
    pixels = (images * 255).round().permute(0, 3, 1, 2)
    expected = F.interpolate(pixels, size=(80, 128), mode="bilinear", align_corners=False).round().clamp(0, 255)
    assert torch.equal(kvsr.source_frames(images, size, 0, 1)[:, :, :80, :128], expected.to(torch.uint8))


# --- the stitch ----------------------------------------------------------------------------------

def test_the_cell_stitch_equals_the_official_hann_stitch():
    grid = kvsr.TileGrid(4, 6, (0, 2, 4), (0, 3))
    scale, frames, sr = 2, 10, (14, 17)
    g = torch.Generator().manual_seed(0)
    tiles = [torch.randint(0, 256, (3, frames, 8, 12), generator=g, dtype=torch.uint8) for _ in range(6)]
    # official stitch_tiles_hanning, then .clamp(0, 255).to(uint8) and the padding crop
    window = kvsr.hann_window_2d(8, 12)
    acc, weights = torch.zeros(3, frames, 16, 18), torch.zeros(1, 1, 16, 18)
    for tile, (top, left) in zip(tiles, itertools.product(grid.tops, grid.lefts)):
        acc[:, :, top * 2:top * 2 + 8, left * 2:left * 2 + 12] += tile.float() * window
        weights[:, :, top * 2:top * 2 + 8, left * 2:left * 2 + 12] += window
    expected = (acc / weights.clamp(min=1e-6)).clamp(0, 255).to(torch.uint8)[..., :14, :17]

    canvas, written = torch.zeros_like(expected), torch.zeros(expected.shape, dtype=torch.int32)

    def emit(start, top, left, pixels):
        region = (slice(None), slice(start, start + pixels.shape[1]), slice(top, top + pixels.shape[2]),
                  slice(left, left + pixels.shape[3]))
        canvas[region] = pixels
        written[region] += 1

    stitcher = kvsr.Stitcher(grid, scale, frames, sr, emit)
    for index, tile in enumerate(tiles):
        stitcher.add(index, tile)
    assert torch.equal(canvas, expected)
    assert written.min() == written.max() == 1  # every pixel once
    assert not stitcher.kept  # nothing left waiting


def test_the_output_writes_regions_as_values_over_255():
    for dtype in (torch.float32, torch.float16):
        output = kvsr.Output(3, (4, 5), dtype)
        output.images.zero_()
        output.write(1, 2, 1, torch.full((2, 2, 3, 3), 51, dtype=torch.uint8))
        assert output.images.dtype == dtype
        assert torch.equal(output.images[1:3, 2:4, 1:4].float(), torch.full((2, 2, 3, 3), 51 / 255).to(dtype).float())
        assert output.images[0].abs().max() == 0 and output.images[1:3, :2].abs().max() == 0


# --- the latent upscaler in pieces ---------------------------------------------------------------

def test_the_upscalers_temporal_radius_is_the_sum_of_its_temporal_pads():
    from kandinsky_vsr_fakes import LU_RELEASE_X2, LU_RELEASE_X4, LU_TINY_X2, LU_TINY_X4

    with torch.device("meta"):
        radii = {name: kvsr.temporal_radius(kvsr.LatentUpscalerModule(config, entry))
                 for name, config, entry in (("tiny x2", LU_TINY_X2, "x2"), ("tiny x4", LU_TINY_X4, "x4"),
                                             ("release x2", LU_RELEASE_X2, "x2"), ("release x4", LU_RELEASE_X4, "x4"))}
    # x4: input conv 1 + 2 per residual block (pre, mid, post) + output conv 1; x2: the stem 1, 2 per block
    # (adapter, mid, post), the output conv 1
    assert radii == {"tiny x2": 1 + 2 * (1 + 1 + 1) + 1, "tiny x4": 1 + 2 * (2 + 1 + 1) + 1,
                     "release x2": 1 + 2 * (2 + 3 + 3) + 1, "release x4": 1 + 2 * (5 + 3 + 3) + 1}


def _pieces(upscaler, tile, scale, dtype, **pieces):
    out = torch.empty((tile.shape[0], tile.shape[2] * scale, tile.shape[3] * scale, tile.shape[1]), dtype=dtype)
    with torch.no_grad():
        return kvsr.upscale_tile(upscaler, tile.to(dtype), 0.9, out, **pieces)


@pytest.mark.parametrize("scale", [2, 4])
def test_the_upscaler_in_pieces_with_its_radius_equals_one_whole_call(models, scale):
    """In float64 the pieces equal the whole-sequence call to rounding (the radius is exact); in float32
    the convolutions round differently on a shorter input, by about 1e-6; one frame less of context
    misses by orders of magnitude more."""
    import copy

    upscaler = models[2][scale]
    radius = kvsr.temporal_radius(upscaler.module)
    tile = torch.randn(23, 4, 3, 4)  # [T', C, h, w]
    exact = upscaler._replace(module=copy.deepcopy(upscaler.module).double())
    whole = _pieces(exact, tile, scale, torch.float64)
    assert torch.allclose(_pieces(exact, tile, scale, torch.float64, piece=4, radius=radius), whole, rtol=0, atol=1e-12)
    short = _pieces(exact, tile, scale, torch.float64, piece=4, radius=radius - 1)
    assert (short - whole).abs().max() > 1e-6
    single = _pieces(upscaler, tile, scale, torch.float32)
    assert (_pieces(upscaler, tile, scale, torch.float32, piece=4, radius=radius) - single).abs().max() < 1e-5


# --- the DiT windows -----------------------------------------------------------------------------------

def test_windows_of_a_frame_wise_dit_join_into_the_whole_sequence(models):
    from kandinsky_vsr_fakes import SAMPLING, PositionFreeDiT

    dit = models[0]._replace(module=PositionFreeDiT(), compute_dtype=torch.float32, sampling=dict(SAMPLING))
    start = torch.randn(10, 3, 4, 4)
    settings = {"transformer_options": {}}
    whole = kvsr.sample_windows(dit, start, [(0, 10)], 1, settings)
    for batch in (1, 3):
        joined = kvsr.sample_windows(dit, start, kvsr.plan_windows(10, 3, 1), batch, settings)
        assert torch.allclose(joined, whole, rtol=0, atol=1e-6)


def test_the_windows_read_slices_of_one_start_and_join_with_the_ramp(models):
    """A DiT that records its inputs and returns a constant per window: each window gets its slice of
    the one start, and the join weighs the later window (j + 1) / (overlap + 1) on the overlap."""
    from kandinsky_vsr_fakes import SAMPLING

    seen = []

    class Recording:
        out_visual_dim, n_grid = 4, 3

        def __call__(self, x, timestep, transformer_options=None):
            seen.append(x[:, :4].clone())
            # x0 = the window's index for every frame: velocity (state - index) / sigma on every grid point
            index = float((len(seen) - 1) // 2)  # 2 steps a window
            sigma = timestep[0] / 1000
            return ((x[:, :4] - index) / sigma).repeat(1, 3, 1, 1, 1)

    dit = models[0]._replace(module=Recording(), compute_dtype=torch.float32, sampling=dict(SAMPLING))
    start = torch.randn(8, 2, 2, 4)
    joined = kvsr.sample_windows(dit, start, [(0, 4), (2, 6), (4, 8)], 1, {"transformer_options": {}})
    # the first step of each window sees its slice of the start, (B, C, T, H, W)
    for window, (a, b) in zip(seen[0::2], [(0, 4), (2, 6), (4, 8)]):
        assert torch.equal(window[0].permute(1, 2, 3, 0), start[a:b])
    expected = torch.tensor([0, 0, 1 / 3, 2 / 3, 1 + 1 / 3, 1 + 2 / 3, 2, 2]).view(-1, 1, 1, 1).expand_as(joined)
    assert torch.allclose(joined, expected, atol=1e-5)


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


def run(images, scale="2x", seed=42, target="none", use_nabla=False, chunk_frames=361, chunk_overlap=8,
        decode_segment="4", attention="comfyui", batch=2):
    with torch.inference_mode():
        return kvsr.upscale(images, "dit.safetensors", "vae.safetensors", scale, seed, batch, 0.2, target, use_nabla,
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


def test_a_long_clip_runs_tile_by_tile_with_one_noise_draw_per_tile(tiny, monkeypatch):
    images = levels(20, 70, 120, seed=1)
    draws = []
    real = kvsr.degraded_start

    def recorded(lq, seed, scale, kind):
        draws.append((tuple(lq.shape), seed))
        return real(lq, seed, scale, kind)

    monkeypatch.setattr(kvsr, "degraded_start", recorded)
    out = run(images, chunk_frames=9, chunk_overlap=4)
    assert out.shape == (20, 140, 240, 3) and out.dtype == torch.float32
    assert torch.equal((out * 255).round() / 255, out) and out.std() > 0
    # 20 frames -> 25 -> 7 latent frames of a 4x6 latent tile upscaled to 8x12, one draw a tile, seed + index
    assert draws == [((7, 8, 12, 4), 42 + index) for index in range(4)]
    half = run(images.half(), chunk_frames=9, chunk_overlap=4)
    assert half.dtype == torch.float16 and torch.equal((half.float() * 255).round(), (out * 255).round())


@pytest.mark.parametrize("decode_segment", ["auto", "2"])
@pytest.mark.parametrize("chunk_frames", [361, 9])
def test_every_stage_makes_the_room_it_loads_its_model_with(tiny, monkeypatch, chunk_frames, decode_segment):
    """The encode, the latent upscaler, the DiT and the decode of one pass and of a long clip each make the room
    they ask core for (models/shared/memory.py): under dynamic VRAM memory_required alone frees nothing."""
    from memory_fakes import record_rooms

    loads, rooms = record_rooms(monkeypatch)
    run(levels(20, 70, 120), chunk_frames=chunk_frames, chunk_overlap=4, decode_segment=decode_segment)
    dit, kvae, upscalers = tiny
    assert {id(models[0]) for models, _ in loads} == {id(dit.patcher), id(kvae.patcher), id(upscalers[2].patcher)}
    assert rooms == loads


def test_a_long_clip_of_a_frame_wise_dit_equals_one_pass(tiny, monkeypatch):
    """With a DiT that treats every latent frame alike, the windows see the same inputs and noise as one
    pass, the latent upscaler's pieces give its whole-sequence result, and the join of equal windows is
    that value: the long path equals one pass (tiles_batch_size 1, whose noise is drawn per tile alike)."""
    from kandinsky_vsr_fakes import PositionFreeDiT

    dit, kvae, upscalers = tiny
    monkeypatch.setattr(kvsr, "load_dit", lambda name: dit._replace(module=PositionFreeDiT()))
    images = levels(20, 70, 120, seed=3)
    one = run(images, chunk_frames=361, batch=1)
    long = run(images, chunk_frames=9, chunk_overlap=4, batch=1)
    assert (long - one).abs().max() <= 1 / 255
    assert (long == one).float().mean() > 0.999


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
