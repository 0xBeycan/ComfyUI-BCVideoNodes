"""Kandinsky 6.0 VSR 2.0 (models/kandinsky6_vsr/): the metadata the model files carry read into the module
and sampler configs, the Diffusers -> native DiT names, the run's sizes against the official formulas
(scale request, pre-upscale, source padding, closest base, even tile grid, Hann window, delivery tier,
frame grid), the π-Flow sampler's math against the official formulas written out, the NABLA token
order, the KVAE's encode and decode segments, tiny seeded configs of the KVAE, the latent upscalers
and the SR DiT forward on the CPU, and the loader: the operations it picks, the models it builds from
a state dict and its metadata, its downloads and its unload.

The vendored KVAE and upscalers and the ported DiT were checked bit-identical to kandinskylab's code
(video-sr commit 2c9f25d) on tiny random configs when they were written; the official code is not in
this repo, so these tests state the behaviour.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_kandinsky6_vsr.py
"""
import json
import math
import types

import comfy.cli_args as cli_args
import pytest
import torch

cli_args.args.disable_xformers = True

from kandinsky_vsr_fakes import (DIT_TINY, KVAE_DECODER, KVAE_ENCODER, LU_TINY_X2, LU_TINY_X4, SAMPLING,
                                 SCALING_FACTOR, dit_metadata, kvsr, random_state, scheduler_config, transformer_config,
                                 vae_config)


# --- the metadata ------------------------------------------------------------------------------

def test_the_dit_config_is_read_from_the_transformer_and_scheduler_metadata():
    module, sampling = kvsr.dit_config(dit_metadata(), "dit.safetensors")
    assert module == DIT_TINY
    assert sampling == SAMPLING


@pytest.mark.parametrize("metadata, message", [
    ({}, "carries no kandinsky6-sr.transformer_config metadata"),
    (dit_metadata(scheduler=scheduler_config(_class_name="FlowMatchEulerDiscreteScheduler")), "2-step distilled"),
    (dit_metadata(transformer=transformer_config(use_text=True)), "text-free"),
    (dit_metadata(transformer=transformer_config(out_visual_dim=13)), "not a multiple of the π-Flow grid"),
])
def test_a_dit_file_the_node_does_not_run_is_refused(metadata, message):
    with pytest.raises(ValueError, match=message):
        kvsr.dit_config(metadata, "dit.safetensors")


def test_the_kvae_config_maps_the_flat_fields_onto_the_encoder_and_the_decoder():
    scaling, encoder, decoder = kvsr.kvae_config({kvsr.VAE_CONFIG: json.dumps(vae_config())}, "vae.safetensors")
    assert scaling == SCALING_FACTOR
    assert encoder == {"in_channels": 3, "ch": 16, "ch_mult": [0.5, 1, 1, 1, 1], "num_res_blocks": 1, "resolution": 0,
                       "z_channels": 64, "double_z": True, "temporal_compress_times": 4, "fix_pxs": True,
                       "norm_type": "rms_norm", "downsample_version": 2, "temporal_compress_start_level": 1,
                       "padding_mode": "zeros"}
    # the decoder's width and multipliers are the decoder_ fields, its output the out_channels
    assert decoder == {"out_ch": 3, "ch": 16, "ch_mult": [0.5, 1, 1, 1, 1], "num_res_blocks": 1, "resolution": 0,
                       "z_channels": 64, "temporal_compress_times": 4, "norm_type": "rms_norm",
                       "temporal_compress_start_level": 1, "padding_mode": "zeros"}


def test_a_kvae_other_than_the_release_is_refused():
    with pytest.raises(ValueError, match="norm_type='group_norm'"):
        kvsr.kvae_config({kvsr.VAE_CONFIG: json.dumps(vae_config(norm_type="group_norm"))}, "vae.safetensors")


def test_the_latent_upscaler_config_names_its_entry():
    def metadata(scale, model):
        return {kvsr.LATENT_UPSCALER_CONFIG: json.dumps({"target_scale": scale, "model": model,
                                                         "scaling_factor": SCALING_FACTOR})}

    assert kvsr.latent_upscaler_config(metadata("2x", LU_TINY_X2), "x2") == ("x2", LU_TINY_X2, SCALING_FACTOR)
    assert kvsr.latent_upscaler_config(metadata("4x", LU_TINY_X4), "x4") == ("x4", LU_TINY_X4, SCALING_FACTOR)
    with pytest.raises(ValueError, match="x2_tail_mode='shared'"):
        kvsr.latent_upscaler_config(metadata("2x", LU_TINY_X4), "x2")
    with pytest.raises(ValueError, match="2x or 4x"):
        kvsr.latent_upscaler_config(metadata("3x", LU_TINY_X4), "x3")


# --- the DiT's names ---------------------------------------------------------------------------

def test_the_diffusers_names_map_onto_the_native_layers_without_copies():
    a, b, c, d, e = (torch.zeros(1) for _ in range(5))
    state = {"time_embeddings.timestep_embedder.linear_1.weight": a,
             "time_embeddings.timestep_embedder.linear_2.bias": b,
             "visual_transformer_blocks.3.feed_forward.net.0.proj.weight": c,
             "visual_transformer_blocks.3.feed_forward.net.2.weight": d,
             "visual_transformer_blocks.3.self_attention.to_query.weight": e}
    native = kvsr.native_dit_state(state)
    assert list(native) == ["time_embeddings.in_layer.weight", "time_embeddings.out_layer.bias",
                            "visual_transformer_blocks.3.feed_forward.in_layer.weight",
                            "visual_transformer_blocks.3.feed_forward.out_layer.weight",
                            "visual_transformer_blocks.3.self_attention.to_query.weight"]
    assert all(native[k] is v for k, v in zip(native, (a, b, c, d, e)))
    with pytest.raises(ValueError, match="two SR DiT tensors"):
        kvsr.native_dit_state({"x.feed_forward.net.2.w": a, "x.feed_forward.out_layer.w": b})


# --- the sizes ---------------------------------------------------------------------------------

def test_the_scales_decompose_into_a_tiling_scale_and_a_pre_upscale():
    assert kvsr.SCALES == {"2x": (2, 1.0), "2.25x": (2, 1.125), "4x": (4, 1.0)}


@pytest.mark.parametrize("size, factor, expected", [
    ((720, 1280), 1.125, (816, 1440)),   # round(810 / 16) * 16 = 816
    ((512, 768), 1.125, (576, 864)),     # exact
    ((480, 854), 1.125, (544, 960)),     # 540 -> 544, 960.75 -> 960
    ((720, 1280), 1.0, (720, 1280)),
])
def test_the_pre_upscale_rounds_each_side_to_the_vae_stride(size, factor, expected):
    assert kvsr.pre_upscaled_size(*size, factor) == expected


def test_the_closest_base_and_the_tile_follow_the_aspect_ratio():
    assert kvsr.closest_base(720, 1280) == (512, 768)
    assert kvsr.closest_base(1280, 720) == (768, 512)
    assert kvsr.closest_base(500, 520) == (512, 512)
    assert kvsr.tile_size(720, 1280, 2) == (256, 384)
    assert kvsr.tile_size(720, 1280, 4) == (128, 192)


@pytest.mark.parametrize("size, scale, expected", [
    ((720, 1280), 2, (720, 1280)),   # on the stride and above a tile already
    ((320, 568), 2, (320, 576)),     # the width onto the stride
    ((100, 100), 2, (256, 256)),     # up to one 256x256 tile
    ((240, 426), 2, (256, 432)),     # one tile high
])
def test_the_source_is_padded_onto_the_stride_and_one_tile(size, scale, expected):
    assert kvsr.padded_source_size(*size, scale) == expected


def test_the_padding_mirrors_and_falls_back_to_repeating_the_edge():
    frames = torch.arange(2 * 3 * 4, dtype=torch.uint8).reshape(1, 2, 3, 4)
    padded = kvsr.pad_bottom_right(frames, 2, 1)
    assert padded.dtype == torch.uint8 and padded.shape == (1, 2, 5, 5)
    assert torch.equal(padded[..., 3, :4], frames[..., 1, :]) and torch.equal(padded[..., 4, :4], frames[..., 0, :])
    assert torch.equal(padded[..., :3, 4], frames[..., :, 2])
    # a strip as long as the source cannot be mirrored: the edge is repeated
    repeated = kvsr.pad_bottom_right(frames, 3, 0)
    assert torch.equal(repeated[..., 3:, :], frames[..., 2:3, :].expand(1, 2, 3, 4))
    assert kvsr.pad_bottom_right(frames, 0, 0) is frames


def test_the_even_grid_spreads_the_fewest_tiles():
    # the official docstring's case: 976 wide, 384 tiles, stride at most 288 (overlap 0.25)
    assert kvsr.axis_positions_even(976, 384, 0.25, 16) == (0, 192, 400, 592)
    assert kvsr.axis_positions_even(384, 384, 0.2, 16) == (0,)
    base, grid = kvsr.tile_grid(720, 1280, 2, 0.2)
    assert base == (512, 768)
    # tops: span 29 units, stride <= 12 -> 4 tiles; lefts: span 56 units, stride <= 19 -> 4 tiles
    assert grid == kvsr.TileGrid(256, 384, (0, 160, 304, 464), (0, 304, 592, 896))
    assert kvsr.latent_grid(grid) == kvsr.TileGrid(16, 24, (0, 10, 19, 29), (0, 19, 37, 56))
    with pytest.raises(ValueError, match="not aligned"):
        kvsr.latent_grid(kvsr.TileGrid(256, 384, (0, 8), (0,)))


def test_the_hann_window_keeps_a_weight_at_its_edges():
    window = kvsr.hann_window_2d(3, 5)
    rows = [0.5 - 0.5 * math.cos(2 * math.pi * (k + 1) / 5) for k in range(3)]
    columns = [0.5 - 0.5 * math.cos(2 * math.pi * (k + 1) / 7) for k in range(5)]
    assert torch.allclose(window, torch.tensor(rows)[:, None] * torch.tensor(columns)[None, :])
    assert window.min() > 0


@pytest.mark.parametrize("target, sr, expected", [
    ("hd", (864, 1536), (720, 1280)),        # 16:9 onto the hd bucket, x 0.833
    ("fullhd", (1088, 1952), (1070, 1920)),  # the width binds (x 0.984), the height even
    ("2k", (1440, 1440), None),              # already inside the square bucket
    ("hd", (600, 1000), None),               # never upscaled
    ("none", (864, 1536), None),
])
def test_the_target_resolution_fits_the_closest_bucket_of_its_tier(target, sr, expected):
    assert kvsr.target_size(target, *sr) == expected


def test_an_unknown_target_resolution_is_refused():
    with pytest.raises(ValueError, match="target_resolution must be one of"):
        kvsr.target_size("4k", 720, 1280)


@pytest.mark.parametrize("frames, aligned", [(1, 1), (2, 9), (9, 9), (10, 17), (361, 361), (362, 369)])
def test_a_pass_is_padded_to_1_plus_8k_frames(frames, aligned):
    assert kvsr.aligned_frames(frames) == aligned


def test_the_latent_frames_of_a_pass():
    assert [kvsr.latent_frames(n) for n in (1, 9, 121, 361)] == [1, 3, 31, 91]


# --- the sampler -------------------------------------------------------------------------------

def test_the_timestep_shift():
    t = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(kvsr.shift_timesteps(t, 5.0), torch.tensor([0.0, 2.5 / 3.0, 1.0]))


@pytest.mark.parametrize("nfe, expected", [
    (2, [(1.0, 1 / 3, 2 / 3), (1 / 3, 0.0, 1 / 3)]),
    (4, [(1.0, 5 / 7, 2 / 7), (5 / 7, 3 / 7, 2 / 7), (3 / 7, 1 / 7, 2 / 7), (1 / 7, 0.0, 1 / 7)]),
])
def test_the_segments_end_with_half_a_step(nfe, expected):
    # base segment 1 / (nfe - (1 - 0.5)), the last one 0.5 of it
    found = kvsr.segments(nfe, 0.5, 1e-6)
    assert len(found) == nfe
    for (src, dst, seg), (e_src, e_dst, e_seg) in zip(found, expected):
        assert src == pytest.approx(e_src) and dst == pytest.approx(e_dst) and seg == pytest.approx(e_seg)


@pytest.mark.parametrize("noise_type", ["ddpm", "linear"])
def test_the_degraded_start_mixes_the_seeded_noise(noise_type):
    lq = torch.randn(6, 4, 5, 3)
    found = kvsr.degraded_start(lq, 7, 0.7, noise_type)
    eps = torch.randn(lq.shape, generator=torch.Generator().manual_seed(7))
    expected = (math.sqrt(1 - 0.49) * lq if noise_type == "ddpm" else 0.3 * lq) + 0.7 * eps
    assert torch.allclose(found, expected)
    assert torch.equal(found, kvsr.degraded_start(lq, 7, 0.7, noise_type))


def test_the_rollout_of_a_constant_x0_follows_the_flow_exactly():
    # one grid point: x0 = x - sigma * u everywhere, and dx/dsigma = (x - x0) / sigma has the solution
    # x0 + (x - x0) * sigma / sigma_src, which Euler steps on this ODE reach exactly
    x = torch.randn(3, 2, 2, 4)
    u = torch.randn(3, 1, 2, 2, 4)
    raw_src, raw_dst, shift = 0.8, 0.3, 5.0
    sigma_src = shift * raw_src / (1 + (shift - 1) * raw_src)
    sigma_dst = shift * raw_dst / (1 + (shift - 1) * raw_dst)
    sigma = torch.full((3, 1, 1, 1), sigma_src)
    policy = kvsr.DXPolicy(u, x, sigma, torch.full((3,), raw_src - raw_dst), shift=shift, mode="grid", eps=1e-6)
    end, sigma_end, _ = kvsr.policy_rollout_fm(x, sigma, torch.full((3,), raw_src), torch.full((3,), raw_dst), 128, policy)
    x0 = x - sigma_src * u[:, 0]
    assert torch.allclose(sigma_end, torch.full((3, 1, 1, 1), sigma_dst))
    assert torch.allclose(end, x0 + (x - x0) * sigma_dst / sigma_src, atol=1e-5)


def test_the_policy_interpolates_its_x0_grid_linearly():
    grid = torch.tensor([[[0.0], [10.0], [30.0]]])  # one token, 3 grid points
    assert kvsr.DXPolicy._interpolate(grid, torch.tensor([[0.25]])).item() == pytest.approx(5.0)
    assert kvsr.DXPolicy._interpolate(grid, torch.tensor([[0.75]])).item() == pytest.approx(20.0)
    assert kvsr.DXPolicy._interpolate(grid, torch.tensor([[1.5]])).item() == pytest.approx(30.0)


def test_the_sampler_calls_the_dit_once_a_step_with_zero_conditioning():
    """A DiT whose every grid point predicts x0 = 0 (u = x / sigma): the state ends at 0; each call gets
    (B, 2C + 1, T, H, W) with the C conditioning and the mask channel zero, at t = sigma * 1000."""
    calls = []

    class ZeroX0:
        out_visual_dim = 4

        def __call__(self, x, t, transformer_options=None):
            calls.append((x.clone(), t.clone(), transformer_options))
            sigma = t[0] / 1000
            state = x[:, :4]
            return (state / sigma).repeat(1, 3, 1, 1, 1)

    start = torch.randn(2 * 3, 5, 6, 4)  # batch 2, 3 latent frames
    end = kvsr.sample(ZeroX0(), start, 2, SAMPLING, torch.float32, {"a": 1})
    assert end.shape == start.shape and end.abs().max() < 1e-5
    assert len(calls) == 2
    assert torch.allclose(calls[0][1], torch.tensor([1000.0, 1000.0]))
    assert torch.allclose(calls[1][1], torch.tensor([5 / 7 * 1000] * 2))  # shift(1/3) = 5/7
    first = calls[0][0]
    assert first.shape == (2, 9, 3, 5, 6) and first[:, 4:].abs().max() == 0
    # (B*T, H, W, C) -> (B, C, T, H, W)
    assert torch.equal(first[1, :4, 2], start[5].permute(2, 0, 1))
    assert calls[0][2] == {"a": 1}


# --- NABLA's token order -------------------------------------------------------------------------

def test_the_fractal_order_walks_8x8_blocks_and_comes_back():
    shape = (2, 8, 16)
    tokens = torch.arange(2 * 8 * 16).reshape(1, 2, 8, 16, 1)
    flat = kvsr.fractal_flatten_batch(tokens, shape)
    # the first block is the first frame's columns 0-7, row by row; then its columns 8-15
    assert flat[0, :16, 0].tolist() == list(range(8)) + list(range(16, 24))
    assert flat[0, 64:72, 0].tolist() == list(range(8, 16))
    assert torch.equal(kvsr.fractal_unflatten_batch(flat, shape), tokens)
    ids = torch.arange(2 * 8 * 16 * 3).reshape(2, 8, 16, 3)
    assert torch.equal(kvsr.fractal_flatten_grid(ids, shape), flat[0, :, 0:1].expand(-1, 3) * 3 + torch.arange(3))
    with pytest.raises(ValueError, match="divisible by 8"):
        kvsr.validate_shape((1, 12, 16))


# --- the KVAE ----------------------------------------------------------------------------------

@pytest.mark.parametrize("frames, expected", [(9, [9]), (25, [17, 8]), (361, [17] + [16] * 21 + [8])])
def test_the_encode_segments(frames, expected):
    assert kvsr.encode_segments(frames) == expected


@pytest.mark.parametrize("latent_frames, per_segment, expected", [
    (31, 4, [5, 4, 4, 4, 4, 4, 4, 2]),   # the official default split
    (5, 4, [5]), (6, 4, [5, 1]), (1, 4, [1]),
    (31, 1, [1] * 31),
    (31, 2, [2] * 15 + [1]),
])
def test_the_decode_segments(latent_frames, per_segment, expected):
    assert kvsr.decode_segments(latent_frames, per_segment) == expected


def test_a_decode_segment_size_the_measurements_do_not_cover_is_refused():
    with pytest.raises(ValueError, match="use 1, 2 or 4"):
        kvsr.decode_segments(31, 3)


@pytest.fixture(scope="module")
def tiny_kvae():
    module = kvsr.KVAEModule(KVAE_ENCODER, KVAE_DECODER).eval()
    module.load_state_dict(random_state(module, 1))
    return module


def test_the_tiny_kvae_encodes_and_decodes_in_segments(tiny_kvae):
    video = torch.rand(1, 3, 25, 32, 48) * 2 - 1
    with torch.no_grad():
        latent = tiny_kvae.encode(lambda a, b: video[:, :, a:b], 25)
        decoded = {n: torch.cat(list(tiny_kvae.decode(latent, n)), dim=2) for n in (1, 2, 4)}
    assert latent.shape == (1, 4, 7, 2, 3) and torch.isfinite(latent).all()
    assert all(d.shape == (1, 3, 25, 32, 48) and torch.isfinite(d).all() for d in decoded.values())
    # the causal cache carries the frames across segments: the segmentation barely matters
    scale = decoded[4].abs().max()
    assert (decoded[1] - decoded[4]).abs().max() < 1e-3 * scale
    assert (decoded[2] - decoded[4]).abs().max() < 1e-3 * scale


def test_the_kvae_reads_each_encode_segment_once(tiny_kvae):
    asked = []
    video = torch.rand(1, 3, 25, 32, 48)

    def segment(a, b):
        asked.append((a, b))
        return video[:, :, a:b]

    with torch.no_grad():
        tiny_kvae.encode(segment, 25)
    assert asked == [(0, 17), (17, 25)]


# --- the latent upscalers ----------------------------------------------------------------------

@pytest.mark.parametrize("config, entry", [(LU_TINY_X2, "x2"), (LU_TINY_X4, "x4")])
def test_the_tiny_upscalers_upscale_h_and_w(config, entry):
    module = kvsr.LatentUpscalerModule(config, entry).eval()
    module.load_state_dict(random_state(module, 2))
    z = torch.randn(1, 4, 3, 5, 6)
    with torch.no_grad():
        out = module(z)
    scale = int(entry[1:])
    assert out.shape == (1, 4, 3, 5 * scale, 6 * scale) and torch.isfinite(out).all()


def test_the_x2_file_holds_the_x4_path_which_the_x2_entry_leaves_out():
    """The released x2 file is the bank entry built with the x2 entry: the whole x4 path, the 2x
    training head and the x2 modules. Leaving out UNUSED["x2"] leaves exactly the x2 module's tensors."""
    with torch.device("meta"):
        x4_names = set(kvsr.LatentUpscalerModule(LU_TINY_X4, "x4").state_dict())
        x2_names = set(kvsr.LatentUpscalerModule(LU_TINY_X2, "x2").state_dict())
    head = {"mid_output_head.0.gamma", "mid_output_head.2.weight", "mid_output_head.2.bias"}
    file_names = x4_names | head | x2_names
    assert {n for n in file_names if not n.startswith(kvsr.UNUSED["x2"])} == x2_names
    assert {n for n in x4_names | head if not n.startswith(kvsr.UNUSED["x4"])} == x4_names
    assert any(n.startswith("x2_branch.mid_blocks.") for n in x2_names)
    assert any(n.startswith("x2_branch.output_proj.norm.") for n in x2_names)


# --- the SR DiT --------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_dit():
    import comfy.ops

    module = kvsr.Kandinsky6SRDiT(DIT_TINY, dtype=torch.float32, operations=comfy.ops.disable_weight_init).eval()
    module.load_state_dict(random_state(module, 3))
    return module


def test_the_tiny_dit_returns_its_n_grid_head(tiny_dit):
    x = torch.randn(2, 9, 3, 4, 6)
    with torch.no_grad():
        out = tiny_dit(x, torch.tensor([1000.0, 500.0]))
    assert out.shape == (2, 12, 3, 4, 6) and out.dtype == torch.float32 and torch.isfinite(out).all()
    # the samples of a batch are independent
    with torch.no_grad():
        alone = tiny_dit(x[1:], torch.tensor([500.0]))
    assert torch.allclose(out[1:], alone, atol=1e-5)


def test_nabla_runs_on_cuda_only(tiny_dit):
    x = torch.randn(1, 9, 1, 8, 8)
    with torch.no_grad():
        plain = tiny_dit(x, torch.tensor([700.0]))
        flagged = tiny_dit(x, torch.tensor([700.0]), transformer_options={kvsr.NABLA: True})
    assert torch.equal(plain, flagged)


def test_the_rope_positions_are_the_index_over_the_scale_factor(tiny_dit):
    from comfy.ldm.flux.layers import EmbedND

    t, h, w = 2, 3, 4
    ids = torch.stack(torch.meshgrid(torch.arange(t) / 1.0, torch.arange(h) / 2.0, torch.arange(w) / 2.0,
                                     indexing="ij"), dim=-1)
    expected = EmbedND(dim=16, theta=10000, axes_dim=[4, 6, 6])(ids.reshape(1, -1, 3)).movedim(1, 2)
    assert torch.equal(tiny_dit.rope_encode_3d(t, h, w), expected)


# --- the loader --------------------------------------------------------------------------------

def test_a_plain_dit_file_gets_core_operations_for_its_dtype():
    import comfy.ops

    operations, dtype, compute = kvsr.dit_operations({"a.weight": torch.zeros(4, 4, dtype=torch.bfloat16)})
    assert issubclass(operations, comfy.ops.disable_weight_init)
    assert dtype in (torch.bfloat16, torch.float32) and compute in (torch.bfloat16, torch.float32)


def test_an_int8_convrot_dit_file_gets_the_mixed_precision_operations(monkeypatch):
    import comfy.model_management as mm

    picked = {}
    real = mm.unet_manual_cast

    def manual_cast(weight_dtype, device, supported):
        picked["weight_dtype"], picked["supported"] = weight_dtype, supported
        return real(weight_dtype, device, supported)

    monkeypatch.setattr(mm, "unet_manual_cast", manual_cast)
    conf = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True}).encode()), dtype=torch.uint8)
    operations, dtype, compute = kvsr.dit_operations({"a.weight": torch.zeros(4, 4, dtype=torch.int8),
                                                      "a.weight_scale": torch.ones(4, 1), "a.comfy_quant": conf})
    assert operations.__name__ == "MixedPrecisionOps"
    # core's quantized load: no weight dtype for the manual cast, among the DiT's dtypes
    assert picked == {"weight_dtype": None, "supported": [torch.bfloat16, torch.float32]}
    assert compute in (torch.bfloat16, torch.float32)


def _diffusers_state(module):
    """`module`'s state under the file's Diffusers names (the inverse of native_dit_state)."""
    back = {"time_embeddings.in_layer.": "time_embeddings.timestep_embedder.linear_1.",
            "time_embeddings.out_layer.": "time_embeddings.timestep_embedder.linear_2.",
            ".feed_forward.in_layer.": ".feed_forward.net.0.proj.", ".feed_forward.out_layer.": ".feed_forward.net.2."}
    out = {}
    for name, tensor in random_state(module, 5).items():
        for native, diffusers in back.items():
            name = name.replace(native, diffusers)
        out[name] = tensor
    return out


def test_the_dit_is_built_from_its_file_state_and_metadata(tiny_dit):
    state = _diffusers_state(tiny_dit)
    dit = kvsr.build_dit(dict(state), dit_metadata(), "dit.safetensors")
    assert dit.sampling == SAMPLING and dit.patcher.model is dit.module
    assert dit.compute_dtype in (torch.bfloat16, torch.float32)
    assert torch.equal(dit.module.state_dict()["visual_transformer_blocks.1.feed_forward.out_layer.weight"].float(),
                       state["visual_transformer_blocks.1.feed_forward.net.2.weight"].to(dit.module.dtype).float())
    del state["pooled_bias"]
    with pytest.raises(ValueError, match="missing \\['pooled_bias'\\]"):
        kvsr.build_dit(state, dit_metadata(), "dit.safetensors")


def test_the_kvae_and_the_upscaler_are_built_from_their_files_state_and_metadata():
    encoder = dict(KVAE_ENCODER, z_channels=64)
    decoder = dict(KVAE_DECODER, z_channels=64)
    module = kvsr.KVAEModule(encoder, decoder)
    state = random_state(module, 6)
    kvae = kvsr.build_kvae(dict(state), {kvsr.VAE_CONFIG: json.dumps(vae_config())}, "vae.safetensors")
    assert kvae.scaling_factor == SCALING_FACTOR and kvae.patcher.model is kvae.module
    assert torch.equal(kvae.module.state_dict()["decoder.conv_out.conv.weight"].float(),
                       state["decoder.conv_out.conv.weight"].to(next(kvae.module.parameters()).dtype).float())

    # the x2 file: the x2 module's tensors plus the x4 path's, which are left out
    x2 = kvsr.LatentUpscalerModule(LU_TINY_X2, "x2")
    file_state = {**random_state(kvsr.LatentUpscalerModule(LU_TINY_X4, "x4"), 7), **random_state(x2, 8)}
    metadata = {kvsr.LATENT_UPSCALER_CONFIG: json.dumps({"target_scale": "2x", "model": LU_TINY_X2,
                                                         "scaling_factor": SCALING_FACTOR})}
    upscaler = kvsr.build_latent_upscaler(dict(file_state), metadata, "x2.safetensors", 2)
    assert set(upscaler.module.state_dict()) == set(x2.state_dict())
    with pytest.raises(ValueError, match="4x tiling needs the 4x one"):
        kvsr.build_latent_upscaler(dict(file_state), metadata, "x2.safetensors", 4)
    with pytest.raises(ValueError, match="does not hold the Kandinsky 6.0 VSR KVAE"):
        kvsr.build_kvae({}, {kvsr.VAE_CONFIG: json.dumps(vae_config())}, "vae.safetensors")


def test_the_choices_offer_the_default_before_it_is_downloaded(comfy_folders):
    (comfy_folders / "models" / "vae").mkdir(parents=True)
    (comfy_folders / "models" / "vae" / "b.safetensors").write_bytes(b"")
    assert kvsr.choices("vae", kvsr.DEFAULT_VAE) == sorted(["b.safetensors", kvsr.DEFAULT_VAE])
    assert kvsr.choices("diffusion_models", kvsr.DEFAULT_DIT) == [kvsr.DEFAULT_DIT]


def test_the_default_files_are_downloaded_from_the_repo_and_others_are_looked_up(comfy_folders, monkeypatch):
    from bcvideonodes.models.common import download

    fetched = []
    monkeypatch.setattr(download, "model_path", lambda folder, name, url: fetched.append((folder, name, url)) or "/m/" + name)
    assert kvsr.loader._path("vae", kvsr.DEFAULT_VAE) == "/m/" + kvsr.DEFAULT_VAE
    assert kvsr.loader._path("latent_upscale_models", kvsr.LATENT_UPSCALERS[4]) == "/m/" + kvsr.LATENT_UPSCALERS[4]
    base = "https://huggingface.co/beycanai/video-models/resolve/main/"
    assert fetched == [("vae", kvsr.DEFAULT_VAE, base + "vae/" + kvsr.DEFAULT_VAE),
                       ("latent_upscale_models", kvsr.LATENT_UPSCALERS[4],
                        base + "latent_upscale_models/" + kvsr.LATENT_UPSCALERS[4])]
    assert set(kvsr.DOWNLOADS) == {("diffusion_models", kvsr.DEFAULT_DIT), ("vae", kvsr.DEFAULT_VAE),
                                   *(("latent_upscale_models", n) for n in kvsr.LATENT_UPSCALERS.values())}
    with pytest.raises(FileNotFoundError, match="models/diffusion_models"):
        kvsr.loader._path("diffusion_models", "other.safetensors")


def test_a_name_not_in_the_folders_list_is_refused_even_when_a_file_answers_it(comfy_folders):
    # ComfyUI checks a dropdown value against its list only when it is typed in: over a link or in an API prompt any
    # string reaches the loader, and core's get_full_path answers any file of the folder
    # (docs/process/security.md, Untrusted input)
    import folder_paths

    folder = comfy_folders / "models" / "diffusion_models"
    folder.mkdir(parents=True)
    (folder / "wan.safetensors").write_bytes(b"")
    (folder / "notes.txt").write_bytes(b"")
    assert kvsr.loader._path("diffusion_models", "wan.safetensors") == str(folder / "wan.safetensors")
    for name in ("notes.txt", "sub/../wan.safetensors"):
        assert folder_paths.get_full_path("diffusion_models", name)  # a file answers it
        with pytest.raises(FileNotFoundError, match="models/diffusion_models"):
            kvsr.loader._path("diffusion_models", name)


def test_a_model_is_held_until_another_file_of_it_is_asked_for(monkeypatch):
    """Each model's file is held by the model center, under the model's own kind, while it is asked for again; another
    file of that model drops it and leaves the other models held; unload drops them all."""
    import comfy.utils

    built = []

    def build(state, metadata, path):
        built.append(path)
        return types.SimpleNamespace(module=torch.nn.Linear(2, 2))  # 6 float32s

    monkeypatch.setattr(kvsr, "_path", lambda folder, name: f"/m/{folder}/{name}")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path, safe_load, return_metadata: ({}, {}))
    monkeypatch.setattr(kvsr, "build_dit", build)
    monkeypatch.setattr(kvsr, "build_kvae", build)
    first = kvsr.load_dit("a.safetensors")
    assert kvsr.load_dit("a.safetensors") is first and built == ["/m/diffusion_models/a.safetensors"]
    kvae = kvsr.load_kvae("k.safetensors")
    kvsr.load_dit("b.safetensors")
    assert built == ["/m/diffusion_models/a.safetensors", "/m/vae/k.safetensors", "/m/diffusion_models/b.safetensors"]
    assert kvsr.load_kvae("k.safetensors") is kvae
    assert kvsr.unload() == {"b.safetensors": 24, "k.safetensors": 24} and kvsr.unload() == {}
