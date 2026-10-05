"""The `s2v` Names the audio-driven Wan (S2V) test bodies read pack names through (tests/names.py):
the S2V model package and its module download, the audio-video conditioning, the segment planner,
the S2V chunk loop and their nodes. Also the tiny synthetic Wan S2V model the model tests build through core's own
classes: core's WanModel_S2V at width 128 with 2 blocks and random weights, written as the files
the loader reads (a trunk, the S2V module, a full S2V file), and a CPU-only loading context; the
stand-in audio encoder and VAEs (TimeEncoder, FrameVAE) and core's own Wan VAE network at width 8
(TinyWanVAE). Standard library only at module level, but pytest."""
import os

import pytest

from names import Names, Ref, refs, seams

s2v = Names("s2v", {
    **refs("models.wan_s2v.loader", "S2V_MODULES", "DETECTION_KEY", "S2V_MODULE", "MODULE_FOLDER", "WEIGHT_DTYPES",
           "weight_dtype_options", "s2v_module_path", "unet_prefix", "attach_module", "load_s2v_model", "MODULE_WORD",
           "module_files", "module_file_path"),
    **refs("models.wan_s2v.patches", "GATE", "WRAPPER_KEY", "INJECTOR_FORWARD", "FRAMEPACK_FORWARD", "CONTEXT_FORWARD",
           "HEAD_FORWARD", "IMAGE_TO_VIDEO", "OFFICIAL", "TEMPORAL", "CORE",
           "token_gate", "is_patched", "s2v_patched", "_gated_injector", "_framepack_forward", "_framepack_temporal_forward",
           "_context_forward_orig", "_core_layout_forward_orig", "_context_head", "_call", "AUDIO_ENCODER_FORWARD",
           "MOTION_FRAMES", "MOTION_LATENTS", "_prefixed_audio_encoder"),
    **refs("models.wan_s2v.in_context", "MAX_TRAINED_SOURCE_ID", "timestep_entries", "still_tokens", "core_misplaces",
           "ContextTokens"),
    **refs("models.wan_s2v.guidance", "V2V", "V2V_APG", "GUIDANCES", "APG_ETA", "APG_NORM_THRESHOLD", "apg", "guided"),
    **refs("pipelines.audio_video", "EXACT", "COMPRESSED", "MAPPINGS", "WAV2VEC_RATE", "WAV2VEC_FRAME_SAMPLES", "MOTION_GREY", "AUDIO_PREFIX_SHIFT",
           "START_FROM_REF_FRAMES", "BLACK", "POSE_TAILS", "S2VConditioningConfig", "map_fps", "s2v_input", "audio_buckets",
           "token_grid", "audio_gate", "I2V_CHANNELS", "trunk_channels", "motion_frames", "decode_chunk",
           "checked_pose_tail", "pose_window", "prepare", "with_model_cond", "CONTEXT_LATENTS", "BERNINI_VIDEOS",
           "bernini_context", "context_window", "chunk_conditioning"),
    **refs("pipelines.segment_planner", "MIN_LAST_LATENTS", "MIN_LOCK_LATENTS", "plan_segments", "clip_latents",
           "last_chunk_latents", "seam_frames", "in_speech", "plan_text"),
    **refs("pipelines.audio_video", "s2v_locks"),
    **refs("libs.chunking", "Lock", "keyframe_name", "END_IMAGE"),
    **refs("pipelines.s2v_long_video", "AB_DEFAULTS", "generate", "LATENT", "CONTINUATIONS"),
    **refs("pipelines.audio_video", "clip_speech", "SPEECH_LENGTH"),
    **refs("models.common.download", "model_path", "repo_url"),
    **seams("models.common.download", "download"),
    **refs("nodes.wan_audio", "REFERENCE_IMAGES"),
    "wan_audio": Ref("nodes.wan_audio"),
    **refs("libs.av_types", "Bernini", "BERNINI_TYPE"),
})

WIDTH = 128  # the tiny model's width: one 128-wide head, as core detects num_heads = dim // 128


def cpu_options():
    """Model options that keep a load on the CPU."""
    import torch

    return {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")}


def tiny_s2v(in_dim=16, seed=0, width=WIDTH):
    """Core's WanModel_S2V, `width` wide (128 by default; a 128-wide head each, as core detects them),
    2 blocks, `in_dim` input channels (16: a T2V trunk, 36: I2V), random weights: its state dict."""
    import comfy.ops
    import torch
    from comfy.ldm.wan.model import WanModel_S2V

    torch.manual_seed(seed)
    net = WanModel_S2V(dim=width, ffn_dim=2 * width, num_heads=width // 128, num_layers=2, in_dim=in_dim,
                       operations=comfy.ops.disable_weight_init)
    return {key: torch.randn(value.shape) * 0.05 for key, value in net.state_dict().items()}


def is_module_key(key):
    return key.split(".", 1)[0] in s2v.S2V_MODULES


def write_files(folder, state_dict, prefix="", metadata=None, extra_trunk=None):
    """Writes the full S2V file, the trunk (prefixed with `prefix`, with `metadata` and the
    `extra_trunk` tensors) and the module (unprefixed) of `state_dict` into `folder`: their paths."""
    from safetensors.torch import save_file

    paths = {name: os.path.join(folder, f"{name}.safetensors") for name in ("full", "trunk", "module")}
    save_file(state_dict, paths["full"])
    trunk = {prefix + key: value for key, value in state_dict.items() if not is_module_key(key)}
    trunk.update(extra_trunk or {})
    save_file(trunk, paths["trunk"], metadata=metadata)
    save_file({key: value for key, value in state_dict.items() if is_module_key(key)}, paths["module"])
    return paths


@pytest.fixture
def comfy_cpu():
    """ComfyUI importable, xformers off (as the other core-backed tests set it)."""
    cli_args = pytest.importorskip("comfy.cli_args")
    cli_args.args.disable_xformers = True
    return cli_args


def wav2vec_frames(samples):
    """The frames core's wav2vec2 feature extractor makes of `samples` samples: its conv stack,
    kernels 10, 3, 3, 3, 3, 2, 2 and strides 5, 2, 2, 2, 2, 2, 2, no padding
    (comfy/audio_encoders/wav2vec2.py FeatureExtractor)."""
    frames = samples
    for kernel, stride in ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)):
        frames = (frames - kernel) // stride + 1
    return frames


class TimeEncoder:
    """A stand-in for core's audio encoder (encode_audio(waveform, sample_rate)) with wav2vec2's frame
    count, whose features are a ramp that core's 50 Hz -> `feature_rate` (30: core's grid; 25:
    CoInteract's) linear interpolation turns into each feature's own index: a bucket's value is the
    feature index it picked (plus, with `length_tag`, the samples of the input it came from / 1e6,
    which tells two encodes apart). `layers` x `dim` wide; it records the waveforms it was handed."""

    def __init__(self, layers=2, dim=3, feature_rate=30, length_tag=False):
        self.layers, self.dim, self.feature_rate, self.length_tag = layers, dim, feature_rate, length_tag
        self.waveforms = []

    def encode_audio(self, waveform, sample_rate):
        import torch

        assert sample_rate == 16000
        self.waveforms.append(waveform)
        frames = wav2vec_frames(waveform.shape[-1])
        if frames < 1:  # core's conv stack refuses an input shorter than its first frame
            raise RuntimeError("Kernel size can't be greater than actual input size")
        grid = int(frames / 50.0 * self.feature_rate)
        ramp = torch.arange(frames, dtype=torch.float64) * (grid - 1) / (frames - 1)
        if self.length_tag:
            ramp += waveform.shape[-1] / 1e6
        layer = ramp.float()[None, :, None].expand(1, frames, self.dim)
        return {"encoded_audio_all_layers": tuple(layer + 1000 * k for k in range(self.layers))}


class FrameVAE:
    """A Wan-shaped VAE stand-in: encode(images [frames, H, W, 3]) gives [1, 16, latents, H / 8, W / 8],
    latent q holding the mean of the last frame it would decode to (frame 0 for latent 0, 4q after),
    so a test reads which frames a latent was made of. It records what it encoded."""

    latent_channels = 16

    def __init__(self):
        self.encoded = []

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def encode(self, images):
        import torch

        self.encoded.append(images)
        frames, height, width = images.shape[:3]
        latents = (frames - 1) // 4 + 1
        values = torch.stack([images[min(4 * q, frames - 1)].float().mean() for q in range(latents)])
        return values[None, None, :, None, None].expand(1, 16, latents, height // 8, width // 8).clone()


class TinyWanVAE:
    """Core's own Wan VAE network (comfy/ldm/wan/vae.py WanVAE: causal in time, the first frame alone, then
    4 frames per latent, 8x spatially) at width 8, 16 latent channels, random weights, as a VAE:
    encode(images [frames, H, W, 3] in 0..1) -> [1, 16, latents, H / 8, W / 8], decode(latent) ->
    [frames, H, W, 3]. It records what it encoded and decoded."""

    latent_channels = 16

    def __init__(self, seed=0):
        import comfy.ldm.wan.vae
        import torch

        torch.manual_seed(seed)
        self.net = comfy.ldm.wan.vae.WanVAE(dim=8, z_dim=16, num_res_blocks=1, temperal_downsample=[False, True, True])
        with torch.no_grad():
            for parameter in self.net.parameters():
                parameter.copy_(torch.randn_like(parameter) * 0.3)
        self.encoded, self.decoded = [], []

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def encode(self, images):
        import torch

        self.encoded.append(images)
        with torch.no_grad():
            return self.net.encode(images.movedim(-1, 0).unsqueeze(0) * 2 - 1)

    def decode(self, latent):
        import torch

        self.decoded.append(latent)
        with torch.no_grad():
            return (self.net.decode(latent)[0].movedim(0, -1) + 1) / 2
