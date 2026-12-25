"""The `kvsr` Names the Kandinsky Video Upscale test bodies read pack names through (tests/names.py), and
what its test files share: tiny configs of the SR DiT, the KVAE and the latent upscalers, the
metadata a model file of beycanai/video-models carries, and tiny models in CPU ModelPatchers.

Standard library only at module level; torch and ComfyUI are imported inside the helpers.
"""
import json

from names import Names, Ref, refs, seams

kvsr = Names("kandinsky_vsr", {
    **refs("models.kandinsky6_vsr.config", "TRANSFORMER_CONFIG", "SCHEDULER_CONFIG", "VAE_CONFIG",
           "LATENT_UPSCALER_CONFIG", "dit_config", "kvae_config", "latent_upscaler_config"),
    **refs("models.kandinsky6_vsr.keys", "native_dit_state"),
    **refs("models.kandinsky6_vsr.geometry", "SCALES", "TARGET_RESOLUTIONS", "aligned_frames", "latent_frames",
           "pre_upscaled_size", "closest_base", "tile_size", "padded_source_size", "pad_bottom_right",
           "axis_positions_even", "tile_grid", "latent_grid", "hann_window_2d", "target_size", "TileGrid"),
    **seams("models.kandinsky6_vsr.geometry", "BASE_RESOLUTIONS"),
    **refs("models.kandinsky6_vsr.piflow", "DXPolicy", "shift_timesteps", "policy_rollout_fm", "segments"),
    **seams("models.kandinsky6_vsr.piflow", "degraded_start", "sample"),
    **refs("models.kandinsky6_vsr.nabla", "local_patching", "local_merge", "fractal_flatten_batch",
           "fractal_unflatten_batch", "fractal_flatten_grid", "validate_shape"),
    **refs("models.kandinsky6_vsr.dit", "Kandinsky6SRDiT", "NABLA"),
    **refs("models.kandinsky6_vsr.kvae.model", "encode_segments", "decode_segments"),
    "KVAEModule": Ref("models.kandinsky6_vsr.kvae.model", "KVAE"),
    **refs("models.kandinsky6_vsr.latent_upscaler.model", "UNUSED", "temporal_radius"),
    "LatentUpscalerModule": Ref("models.kandinsky6_vsr.latent_upscaler.model", "LatentUpscaler"),
    **refs("models.kandinsky6_vsr.loader", "REPO", "DEFAULT_DIT", "DEFAULT_VAE",
           "LATENT_UPSCALERS", "DOWNLOADS", "DIT_FOLDER", "VAE_FOLDER", "LATENT_UPSCALER_FOLDER", "unload", "choices",
           "dit_operations", "build_latent_upscaler"),
    **seams("models.kandinsky6_vsr.loader", "load_dit", "load_kvae", "load_latent_upscaler", "build_dit", "build_kvae",
            "_path"),
    "loader": Ref("models.kandinsky6_vsr.loader"),
    **refs("pipelines.kandinsky_vsr", "AUTO", "DECODE_SEGMENTS", "COMFYUI", "SAGE", "ATTENTIONS", "DECODE_BYTES",
           "DECODE_MEASURED_PIXELS", "Sizes", "sizes", "window_overlap", "plan_windows", "join_weights",
           "window_batches", "upscaler_piece", "decode_bytes", "auto_decode_segment", "stage_bytes",
           "attention_options", "source_frames", "upscale_tile", "sample_windows", "Stitcher", "Output", "upscale"),
    **seams("pipelines.kandinsky_vsr", "encode"),
    **refs("nodes.kandinsky_vsr", "BCVKandinskyVideoUpscale", "CHUNK_FRAMES", "CHUNK_OVERLAP", "_KEPT"),
})

# a tiny SR DiT: 2 heads of 16, 2 blocks, 4 latent channels, a 3-wide π-Flow head
DIT_TINY = {"in_visual_dim": 4, "out_visual_dim": 4, "n_grid": 3, "time_dim": 16, "model_dim": 32, "ff_dim": 48,
            "patch_size": (1, 1, 1), "num_visual_blocks": 2, "axes_dims": (4, 6, 6), "rope_scale_factor": (1.0, 2.0, 2.0),
            "attention": {"type": "nabla", "P": 0.8, "wT": 11, "wH": 7, "wW": 7, "add_sta": True, "method": "topcdf"}}
# the released sampler settings (scheduler_config.json, transformer sr_params)
SAMPLING = {"lq_noise_scale": 0.7, "lq_noise_type": "ddpm", "nfe": 2, "n_grid": 3, "shift": 5.0, "eps": 1e-6,
            "final_step_size_scale": 0.5, "num_policy_substeps": 128}
# a tiny KVAE: the release's layout (5 levels, temporal compression at levels 1 and 2), 4 latent channels
KVAE_ENCODER = dict(in_channels=3, ch=16, ch_mult=[0.5, 1, 1, 1, 1], num_res_blocks=1, resolution=0, z_channels=4,
                    double_z=True, temporal_compress_times=4, fix_pxs=True, norm_type="rms_norm", downsample_version=2,
                    temporal_compress_start_level=1, padding_mode="zeros")
KVAE_DECODER = dict(out_ch=3, ch=16, ch_mult=[0.5, 1, 1, 1, 1], num_res_blocks=1, resolution=0, z_channels=4,
                    temporal_compress_times=4, norm_type="rms_norm", temporal_compress_start_level=1, padding_mode="zeros")
# a tiny latent upscaler entry of the released architecture
LU_TINY = dict(architecture="multi_scale", bare_stem=True, bottleneck_channels=None, depthwise=False, dims=3,
               expand_ratio=1, gradient_checkpointing=False, grn=False, hidden_channels=16, in_channels=4, input_skip=False,
               kernel_size=3, layer_scale_init=None, modulated_norm=True, modulated_output_proj=True, num_mid_blocks=1,
               num_post_blocks=1, num_pre_blocks=2, stage_channels=[16, 8, 8], stochastic_depth_rate=0.0,
               temporal_mix=False, temporal_padding="replicate", upsample_mode="pxs_v2", upsample_padding_mode="zeros",
               upscale_factor=4, loss_weight_2x=0.0, loss_weight_4x=1.0)
LU_TINY_X2 = dict(LU_TINY, enable_x2_entry=True, x2_adapter_blocks=1, x2_adapter_sources=[0], x2_finisher="pxs_residual",
                  x2_tail_mode="private_full")
LU_TINY_X4 = dict(LU_TINY, enable_x2_entry=False)
SCALING_FACTOR = 0.910344004631042
# tiny base resolutions (H, W) for end-to-end runs, on the VAE stride at 2x and 4x: tiles of 64x64,
# 64x96 or 96x64 source pixels at 2x
TINY_BASES = ((128, 128), (128, 192), (192, 128))


def transformer_config(**changes):
    """The bundle's transformer/config.json of the tiny DiT (out_visual_dim n_grid times its own)."""
    config = {
        "attention_params": {"512": {"P": 0.8, "add_sta": True, "method": "topcdf", "type": "nabla", "wH": 7, "wT": 11,
                                     "wW": 7}},
        "axes_dims": [4, 6, 6], "ff_dim": 48, "in_visual_dim": 4, "model_dim": 32, "num_visual_blocks": 2,
        "out_visual_dim": 12, "patch_size": [1, 1, 1], "time_dim": 16, "use_text": False, "visual_cond": True,
        "sr_params": {"lq_noise_scale": 0.7, "lq_noise_type": "ddpm", "scale_factor": {"512": [1.0, 2.0, 2.0]},
                      "visual_size": [512], "scheduler_scale": 5.0, "fps": 24},
    }
    config.update(changes)
    return config


def scheduler_config(**changes):
    config = {"_class_name": "PiflowScheduler", "eps": 1e-06, "final_step_size_scale": 0.5, "n_grid": 3, "nfe": 2,
              "num_policy_substeps": 128, "num_train_timesteps": 1000, "shift": 5.0}
    config.update(changes)
    return config


def vae_config(**changes):
    """The bundle's flat vae/config.json of the tiny KVAE."""
    config = {"scaling_factor": SCALING_FACTOR, "spatial_factor": 16, "temporal_factor": 4, "vae_type": "video-kvae",
              "in_channels": 3, "out_channels": 3, "z_channels": 64, "ch": 16, "ch_mult": [0.5, 1, 1, 1, 1],
              "decoder_ch": 16, "decoder_ch_mult": [0.5, 1, 1, 1, 1], "num_res_blocks": 1, "resolution": 0,
              "padding_mode": "zeros", "temporal_compress_times": 4, "temporal_compress_start_level": 1,
              "norm_type": "rms_norm", "double_z": True, "downsample_version": 2, "fix_pxs": True}
    config.update(changes)
    return config


def dit_metadata(transformer=None, scheduler=None):
    return {"kandinsky6-sr.transformer_config": json.dumps(transformer or transformer_config()),
            "kandinsky6-sr.scheduler_config": json.dumps(scheduler or scheduler_config())}


def random_state(module, seed):
    """A random state dict of `module`'s tensor names and shapes, norms and gammas around 1."""
    import torch

    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, tensor in module.state_dict().items():
        around_one = name.endswith(("gamma", "norm.weight"))
        out[name] = (torch.randn(tensor.shape, generator=g) * 0.2 + (1.0 if around_one else 0.0)).to(tensor.dtype)
    return out


def tiny_models(seed=0):
    """(DiT, KVAE, {2: LatentUpscaler, 4: LatentUpscaler}) of the loader, tiny, random, float32, each in a
    ModelPatcher on the CPU."""
    import comfy.model_patcher
    import comfy.ops
    import torch

    cpu = torch.device("cpu")

    def patcher(module):
        return comfy.model_patcher.ModelPatcher(module, load_device=cpu, offload_device=cpu)

    dit = kvsr.Kandinsky6SRDiT(DIT_TINY, dtype=torch.float32, operations=comfy.ops.disable_weight_init).eval()
    dit.load_state_dict(random_state(dit, seed))
    vae = kvsr.KVAEModule(KVAE_ENCODER, KVAE_DECODER).eval()
    vae.load_state_dict(random_state(vae, seed + 1))
    with torch.no_grad():  # the decoder's output near [-1, 1], so the pixels are not all clamped
        vae.decoder.conv_out.conv.weight.mul_(0.05)
    upscalers = {}
    for scale, config in ((2, LU_TINY_X2), (4, LU_TINY_X4)):
        module = kvsr.LatentUpscalerModule(config, f"x{scale}").eval()
        module.load_state_dict(random_state(module, seed + scale))
        upscalers[scale] = kvsr.loader.LatentUpscaler(patcher(module), module, SCALING_FACTOR)
    return (kvsr.loader.DiT(patcher(dit), dit, torch.float32, dict(SAMPLING)),
            kvsr.loader.KVAE(patcher(vae), vae, SCALING_FACTOR), upscalers)


# the released latent upscaler bank entries (latent_upscaler_config.json of the Diffusers bundle)
LU_RELEASE_X4 = dict(LU_TINY, hidden_channels=2048, num_mid_blocks=3, num_post_blocks=3, num_pre_blocks=5,
                     stage_channels=[2048, 1024, 512], in_channels=64, enable_x2_entry=False)
LU_RELEASE_X2 = dict(LU_RELEASE_X4, enable_x2_entry=True, x2_adapter_blocks=2, x2_adapter_sources=[0, 4],
                     x2_finisher="pxs_residual", x2_tail_mode="private_full")


class PositionFreeDiT:
    """A stand-in SR DiT whose prediction at a latent frame depends on that frame's input alone (no
    attention, no RoPE), so a frame denoises the same in any window: each grid point's velocity is
    the state scaled by (grid + 1) / n_grid plus 0.1. Has the attributes the pipeline reads."""

    def __init__(self, channels=4, n_grid=3):
        self.out_visual_dim, self.n_grid = channels, n_grid
        self.attention_config, self.num_heads, self.head_dim = {}, 1, 1

    def __call__(self, x, timestep, transformer_options=None):
        import torch

        state = x[:, :self.out_visual_dim].float()
        return torch.cat([state * (g + 1) / self.n_grid + 0.1 for g in range(self.n_grid)], dim=1).to(x.dtype)
