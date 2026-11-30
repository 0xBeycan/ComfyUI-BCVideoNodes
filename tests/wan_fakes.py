"""The `wan` Names the Wan video path's test bodies read pack names through (tests/names.py): the
shared sampling stack, the Wan conditioning, the Wan I2V chunk loop and the T2V clip, the chunk plan,
the frame retiming and the colour match, and their nodes. Also the `core` fixture: ComfyUI's `nodes` module stubbed with recording
stand-ins for the core nodes the pack calls (comfy.* stays ComfyUI's own), a frame-placement
faithful VAE, core's own WAN21.concat_cond to compare conditionings as the model reads them, and
core's own Load Latent (load_latent) to read a saved latent back as ComfyUI does.
Standard library only at module level, but pytest."""
import functools
import os
import sys
import types

import pytest

from names import Names, Ref, Seam, refs

wan = Names("wan", {
    **refs("pipelines.sampling", "sampling_stack", "sample_experts", "chunk_seed", "_StepLogger", "expert_split",
           "sampler_choices", "SOLVERS", "AB_DEFAULTS", "_wan_dpmpp", "_wan_unipc"),
    **refs("libs.sigmas", "wan_flow_sigmas", "wan_beta_sigmas", "boundary_split", "WAN_UNIPC", "WAN_DPMPP", "WAN_FLOW", "T2V_BOUNDARY",
           "I2V_BOUNDARY", "SVI_PRO_BOUNDARY"),
    **refs("pipelines.wan_conditioning", "image_to_video", "svi_pro", "concat_mask", "end_latent", "_fitted"),
    **refs("pipelines.wan_chunk_loop", "generate", "experts", "decoded", "SVI_PRO", "STANDARD", "CONDITIONINGS",
           "EXPERIMENTS", "LATENT_FOLDER"),
    "i2v_ab_defaults": Ref("pipelines.wan_chunk_loop", "AB_DEFAULTS"),
    "t2v": Ref("pipelines.wan_t2v", "generate"),
    "t2v_patched_experts": Seam(Ref("pipelines.wan_t2v", "patched_experts")),
    **refs("libs.chunking", "plan_chunks", "LAST_CHUNK", "FIT", "FULL", "MIN29", "snap_up", "end_locked", "placed",
           "Chunk"),
    **refs("libs.resize", "resized", "BILINEAR_AA", "BICUBIC_AA", "BICUBIC", "CORE_BILINEAR"),
    **refs("pipelines.frame_resample", "interpolate", "resample", "_film_frames"),
    **refs("libs.color", "moments", "mkl_transfer", "reinhard_transfer", "lab_transfer", "apply_transfer", "LinearTransfer",
           "LabTransfer", "match_segments", "fixed_segments", "srgb_to_lab", "RATIO_LIMITS", "REINHARD", "MKL", "METHODS",
           "BATCH"),
    **refs("libs.av_timing", "frame_count", "latent_count", "known_rows", "interpolated_count",
           "resample_count", "resample_source", "make_clock", "av_plan", "frames_to_cover", "end_frame", "INTERPOLATE",
           "RESAMPLE"),
    **refs("libs.av_types", "CLOCK_TYPE", "STAND_IN_TYPE", "KEYFRAMES_TYPE"),
    **refs("nodes.wan", "BCVWanT2VSampler", "BCVWanI2VLongVideoSampler"),
    **refs("", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"),
    **refs("nodes.interpolation", "BCVFrameInterpolate", "BCVFrameResample"),
    **refs("nodes.color", "BCVSegmentColorMatch", "plan_segments"),
    **refs("nodes.common", "WAN", "VIDEO", "CHUNK_SEED", "DENOISE", "SIGMAS_OVERRIDE", "SIGMAS_OVERRIDE_MODELS"),
    **refs("nodes.wan_audio", "S2V_WIDTH", "S2V_HEIGHT"),
    **refs("nodes.unused_outputs", "STAMP"),
    **refs("models.common.core_nodes", "call_node"),
})

LATENT_DOWN = 8


class Recorder:
    """What the stubbed core nodes were called with, in call order."""

    def __init__(self):
        self.calls = []

    def of(self, node_id):
        return [kwargs for name, kwargs in self.calls if name == node_id]


def _node(node_id, recorder, run):
    """A V1-shaped core node `node_id` that records its keyword arguments and returns run(**kwargs)."""

    def call(self, **kwargs):
        recorder.calls.append((node_id, kwargs))
        return run(**kwargs)

    return type(node_id, (), {"FUNCTION": "call", "INPUT_TYPES": classmethod(lambda cls: {"required": {}}), "call": call})


class FakeSamplerCustom:
    """SamplerCustom's outputs (out, denoised): the latent with every sample raised by one per call, so
    the passes a latent went through are counted on it."""

    @staticmethod
    def run(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        out = dict(latent_image, samples=latent_image["samples"] + 1)
        return out, dict(out)


class PixelVAE:
    """Frame-placement faithful, like the Wan VAE's grid: F frames encode to (F - 1) // 4 + 1 latents
    (frames past the 1+4k grid dropped), latent 0 holding frame 0 alone, latent t >= 1 frames
    4t-3..4t. Each frame's RGB, average-pooled by LATENT_DOWN, goes to channels 3s..3s+2 of its
    latent, s its place in it (0 for frame 0); channels 12..15 stay 0. Decoding gives a frame per
    place back (4L - 3 frames), at LATENT_DOWN x the latent's size. Records what it encodes."""

    latent_channels = 16

    def __init__(self):
        self.encoded = []

    @staticmethod
    def spacial_compression_encode():
        return LATENT_DOWN

    spacial_compression_decode = spacial_compression_encode

    def encode(self, pixels):
        import torch

        self.encoded.append(pixels.clone())
        frames = (pixels.shape[0] - 1) // 4 * 4 + 1
        pooled = torch.nn.functional.avg_pool2d(pixels[:frames].movedim(-1, 1).float(), LATENT_DOWN)  # [F, 3, h, w]
        latent = torch.zeros(1, 16, (frames - 1) // 4 + 1, *pooled.shape[-2:])
        latent[0, 0:3, 0] = pooled[0]
        for f in range(1, frames):
            place = (f - 1) % 4
            latent[0, 3 * place:3 * place + 3, (f - 1) // 4 + 1] = pooled[f]
        return latent

    def decode(self, latent):
        import torch

        frames = [latent[0, 0:3, 0]] + [latent[0, 3 * p:3 * p + 3, t] for t in range(1, latent.shape[2]) for p in range(4)]
        images = torch.stack(frames).movedim(1, -1)  # [F, h, w, 3]
        return images.repeat_interleave(LATENT_DOWN, 1).repeat_interleave(LATENT_DOWN, 2)


def vae_decode(vae, samples):
    """Core VAEDecode's output for the PixelVAE: the frames, [F, H, W, 3]."""
    return (vae.decode(samples["samples"]),)


def concat_cond(positive, frames_shape):
    """What core's WAN21.concat_cond (comfy/model_base.py:1630) hands the Wan 2.2 I2V model for the
    conditioning of `positive`'s first entry: [mask (4, official polarity: 1 = known), normalised
    latent (16)] over a noise latent of `frames_shape` [B, 16, T, h, w]. Run on core's own method,
    with an I2V model's input width (36 channels)."""
    import torch
    import comfy.latent_formats
    import comfy.model_base

    latent_format = comfy.latent_formats.Wan21()
    model = types.SimpleNamespace(
        diffusion_model=types.SimpleNamespace(patch_embedding=types.SimpleNamespace(weight=torch.zeros(1, 36, 1, 2, 2))),
        latent_format=latent_format, process_latent_in=latent_format.process_in, image_to_video=False)
    values = positive[0][1]
    return comfy.model_base.WAN21.concat_cond(model, noise=torch.zeros(frames_shape), device="cpu",
                                              concat_latent_image=values["concat_latent_image"].clone(),
                                              concat_mask=values.get("concat_mask"))


@pytest.fixture
def core(monkeypatch):
    """A Recorder of the stubbed core nodes: ComfyUI's `nodes` module replaced by one holding them.
    Under `python -m pytest` the repo root is on sys.path and `nodes` would be the pack's own."""
    recorder = Recorder()
    stub = types.ModuleType("nodes")
    stub.MAX_RESOLUTION = 16384
    stub.NODE_CLASS_MAPPINGS = {
        "SamplerCustom": _node("SamplerCustom", recorder, FakeSamplerCustom.run),
        "KSamplerSelect": _node("KSamplerSelect", recorder, lambda sampler_name: (("sampler", sampler_name),)),
        "ModelSamplingSD3": _node("ModelSamplingSD3", recorder, model_sampling_sd3),
        "BasicScheduler": _node("BasicScheduler", recorder, lambda model, scheduler, steps, denoise: (lightx2v_sigmas(),)),
        "VAEDecode": _node("VAEDecode", recorder, vae_decode),
    }
    monkeypatch.setitem(sys.modules, "nodes", stub)
    recorder.mappings = stub.NODE_CLASS_MAPPINGS
    recorder.node = lambda node_id, run: _node(node_id, recorder, run)
    return recorder


def model_sampling_sd3(model, shift):
    """Core ModelSamplingSD3 (comfy_extras/nodes_model_advanced.py): a clone of a real patcher, which the
    pack then patches in place, its shift kept on it as `stub_shift` for the asserts; a stand-in model (a
    string) tagged instead, ("shifted", model, shift)."""
    if not hasattr(model, "clone"):
        return (("shifted", model, shift),)
    shifted = model.clone()
    shifted.stub_shift = shift
    return (shifted,)


def lightx2v_sigmas():
    import torch

    return torch.tensor([1.0, 0.9375, 0.8333, 0.625, 0.0])


@functools.lru_cache(maxsize=None)
def _core_nodes():
    """ComfyUI's own nodes.py, loaded under another name: under `python -m pytest` the pack's nodes/ is `nodes`
    (and the core fixture stubs that name)."""
    import importlib.util

    import comfy.utils

    path = os.path.join(os.path.dirname(os.path.dirname(comfy.utils.__file__)), "nodes.py")
    spec = importlib.util.spec_from_file_location("comfyui_core_nodes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_latent(name):
    """Core's Load Latent on `name` (an annotated file name, "latents/x.latent [output]"), validated as ComfyUI
    validates it: its LATENT."""
    load = _core_nodes().LoadLatent
    assert load.VALIDATE_INPUTS(name) is True
    return load().load(name)[0]
