"""The configurations a Kandinsky 6.0 VSR 2.0 model file carries in its safetensors metadata, read into
what the modules and the sampler take. The files of beycanai/video-models carry the official Diffusers
bundle's JSON (kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers): the SR DiT its
transformer and scheduler configs, the KVAE its vae config, each latent upscaler its bank entry. The
official ComfyUI node reads the same JSON from the files beside the weights.

Only what this pack runs is accepted: the π-Flow distilled DiT (scheduler PiflowScheduler), the KVAE
and the upscaler entries of the release; anything else is refused with what to pick instead."""
import json

TRANSFORMER_CONFIG = "kandinsky6-sr.transformer_config"
SCHEDULER_CONFIG = "kandinsky6-sr.scheduler_config"
VAE_CONFIG = "kandinsky6-sr.vae_config"
LATENT_UPSCALER_CONFIG = "kandinsky6-sr.latent_upscaler_config"

PIFLOW_SCHEDULER = "PiflowScheduler"
# the SR DiT's training resolution, whose attention and RoPE parameters it runs with
VISUAL_SIZE = 512
KVAE_NAME = "video-kvae"
SPATIAL_FACTOR, TEMPORAL_FACTOR = 16, 4
# the flat KVAE fields the encoder takes under the same names (official KVAE_ENCODER_FIELDS) ...
KVAE_ENCODER_FIELDS = ("in_channels", "ch", "ch_mult", "num_res_blocks", "resolution", "z_channels", "double_z",
                       "temporal_compress_times", "fix_pxs", "norm_type", "downsample_version",
                       "temporal_compress_start_level", "padding_mode")
# ... and the decoder's, native name -> flat field (official KVAE_DECODER_FIELDS)
KVAE_DECODER_FIELDS = {"out_ch": "out_channels", "ch": "decoder_ch", "ch_mult": "decoder_ch_mult",
                       "num_res_blocks": "num_res_blocks", "resolution": "resolution", "z_channels": "z_channels",
                       "temporal_compress_times": "temporal_compress_times", "norm_type": "norm_type",
                       "temporal_compress_start_level": "temporal_compress_start_level", "padding_mode": "padding_mode"}
# the KVAE the vendored modules (kvae/) are reduced to
KVAE_RELEASE = {"vae_type": KVAE_NAME, "spatial_factor": SPATIAL_FACTOR, "temporal_factor": TEMPORAL_FACTOR,
                "z_channels": 64, "temporal_compress_times": TEMPORAL_FACTOR, "norm_type": "rms_norm",
                "downsample_version": 2, "fix_pxs": True}
# the upscaler entries the vendored modules (latent_upscaler/) are reduced to: every entry, then the x2 one
LATENT_UPSCALER_RELEASE = {"architecture": "multi_scale", "dims": 3, "bare_stem": True, "modulated_norm": True,
                           "modulated_output_proj": True, "input_skip": False, "upsample_mode": "pxs_v2",
                           "temporal_padding": "replicate", "depthwise": False, "grn": False,
                           "layer_scale_init": None, "bottleneck_channels": None, "global_skip": False,
                           "motion_attention": None, "upscale_factor": 4}
LATENT_UPSCALER_X2_RELEASE = {"enable_x2_entry": True, "x2_tail_mode": "private_full", "x2_finisher": "pxs_residual"}
# the official config's defaults of the fields a released entry leaves out
LATENT_UPSCALER_DEFAULTS = {"global_skip": False, "motion_attention": None, "enable_x2_entry": False,
                            "x2_tail_mode": "shared", "x2_finisher": "none"}
TARGET_SCALES = {"2x": "x2", "4x": "x4"}


def _json(metadata, key, path, what):
    """The JSON of `key` in the file's metadata; raises ValueError, saying which file to use, without it."""
    text = (metadata or {}).get(key)
    if text is None:
        raise ValueError(f"{path} carries no {key} metadata: it is not a Kandinsky 6.0 VSR 2.0 {what} file of "
                         f"beycanai/video-models. Pick one of those files, or a file converted the same way.")
    return json.loads(text)


def dit_config(metadata, path):
    """(module config, sampling settings) of the SR DiT in `path`: the module config the DiT is built
    from (dit.Kandinsky6SRDiT) and the sampler's settings (piflow.sample, piflow.degraded_start)."""
    transformer = _json(metadata, TRANSFORMER_CONFIG, path, "SR DiT")
    scheduler = _json(metadata, SCHEDULER_CONFIG, path, "SR DiT")
    if scheduler.get("_class_name") != PIFLOW_SCHEDULER:
        raise ValueError(f"{path}: its scheduler is {scheduler.get('_class_name')!r}; this node samples the 2-step "
                         f"distilled SR DiT ({PIFLOW_SCHEDULER}). Pick kandinsky6_vsr_2.0_int8_convrot.safetensors.")
    if transformer.get("use_text", False):
        raise ValueError(f"{path}: the Kandinsky 6.0 VSR DiT is text-free; this transformer config has use_text on.")
    sr_params = transformer["sr_params"]
    n_grid = int(scheduler["n_grid"])
    out_dim = int(transformer["out_visual_dim"])
    if out_dim % n_grid:
        raise ValueError(f"{path}: out_visual_dim {out_dim} is not a multiple of the π-Flow grid ({n_grid}).")
    module = {
        "in_visual_dim": int(transformer["in_visual_dim"]),
        "out_visual_dim": out_dim // n_grid,
        "n_grid": n_grid,
        "time_dim": int(transformer["time_dim"]),
        "model_dim": int(transformer["model_dim"]),
        "ff_dim": int(transformer["ff_dim"]),
        "patch_size": tuple(int(v) for v in transformer["patch_size"]),
        "num_visual_blocks": int(transformer["num_visual_blocks"]),
        "axes_dims": tuple(int(v) for v in transformer["axes_dims"]),
        "rope_scale_factor": tuple(float(v) for v in sr_params["scale_factor"][str(VISUAL_SIZE)]),
        "attention": dict(transformer["attention_params"][str(VISUAL_SIZE)]),
    }
    sampling = {
        "lq_noise_scale": float(sr_params["lq_noise_scale"]),
        "lq_noise_type": str(sr_params["lq_noise_type"]),
        "nfe": int(scheduler["nfe"]),
        "n_grid": n_grid,
        "shift": float(scheduler["shift"]),
        "eps": float(scheduler["eps"]),
        "final_step_size_scale": float(scheduler["final_step_size_scale"]),
        "num_policy_substeps": int(scheduler["num_policy_substeps"]),
    }
    return module, sampling


def _check_release(config, release, path, what, defaults=None):
    values = {key: config.get(key, (defaults or {}).get(key)) for key in release}
    wrong = [f"{key}={values[key]!r} (release: {value!r})" for key, value in release.items() if values[key] != value]
    if wrong:
        raise ValueError(f"{path}: this {what} is not the released Kandinsky 6.0 VSR 2.0 one the pack runs: "
                         f"{', '.join(wrong)}. Pick the file of beycanai/video-models.")


def kvae_config(metadata, path):
    """(scaling factor, encoder params, decoder params) of the KVAE in `path` (official kvae_architecture
    of a flat config.json)."""
    config = _json(metadata, VAE_CONFIG, path, "KVAE")
    _check_release(config, KVAE_RELEASE, path, "KVAE")
    missing = [name for name in sorted({*KVAE_ENCODER_FIELDS, *KVAE_DECODER_FIELDS.values(), "scaling_factor"})
               if name not in config]
    if missing:
        raise ValueError(f"{path}: the KVAE config has no {', '.join(missing)}.")
    return (float(config["scaling_factor"]), {name: config[name] for name in KVAE_ENCODER_FIELDS},
            {native: config[flat] for native, flat in KVAE_DECODER_FIELDS.items()})


def latent_upscaler_config(metadata, path):
    """(entry "x2" or "x4", model config, scaling factor) of the latent upscaler in `path`."""
    config = _json(metadata, LATENT_UPSCALER_CONFIG, path, "latent upscaler")
    scale = config.get("target_scale")
    if scale not in TARGET_SCALES:
        raise ValueError(f"{path}: target_scale {scale!r}; a latent upscaler file is 2x or 4x.")
    model = config["model"]
    _check_release(model, {**LATENT_UPSCALER_RELEASE, **(LATENT_UPSCALER_X2_RELEASE if scale == "2x" else {})},
                   path, "latent upscaler", LATENT_UPSCALER_DEFAULTS)
    return TARGET_SCALES[scale], model, float(config["scaling_factor"])
