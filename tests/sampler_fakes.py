"""The sampler tests' models and records: the chunk loop runs core's real nodes (WanAnimateToVideo,
WanAnimate2ToVideo, WanSCAILToVideo, ModelSamplingSD3, BasicScheduler, KSamplerSelect, SamplerCustom,
TrimVideoLatent, VAEDecode) on scripted models (a MODEL whose diffusion model follows the pose, VAEs that
keep the frame count, a CLIP vision model that returns what it is handed), and every core call the loop
makes is recorded in `Calls` by a wrapper around the real function that calls through (record_calls,
which the `node_module` fixture installs: tests/unit/conftest.py). Also the concat-mask references, the
official padding, and the `sampler` Names the test bodies read the sampler through (tests/names.py).
"""

import functools
import gc
import types
from typing import Any

import comfy.ldm.wan.model
import comfy.ldm.wan.model_animate
import comfy.ops
import torch

from _prompt import node_class
from names import Names, Ref, refs, seams

ANIMATE1 = "BCVWanAnimateLongVideoSampler"
ANIMATE2 = "BCVWanAnimate2LongVideoSampler"
SCAIL2 = "BCVSCAIL2LongVideoSampler"
LATENT_DOWN = 8

sampler = Names("sampler", {
    **refs("nodes.sampler", "BCVWanAnimateLongVideoSampler", "BCVWanAnimate2LongVideoSampler", "BCVSCAIL2LongVideoSampler",
           "_combo_default"),
    **refs("nodes.sigmas", "BCVDynamicSigmas"),
    "_StepLogger": Ref("pipelines.long_video", "_StepLogger"),
    "_fix_replacement_mask": Ref("models.wan_animate.mask_repair", "fix_replacement_mask"),
    "_replacement_mask_rows": Ref("models.wan_animate.mask_repair", "replacement_mask_rows"),
    "_seed_frame_attention_bias": Ref("models.wan_animate2.attention", "seed_frame_attention_bias"),
    "_AttentionCounts": Ref("models.wan_animate2.attention", "AttentionCounts"),
    **{"_" + name: Ref("models.wan_animate2.attention", name) for name in ("SAGE", "FLASH", "SDPA")},
    **refs("models.wan_animate2.adapter", "WanAnimate2Adapter"),
    "_call_node": Ref("models.common.core_nodes", "call_node"),
    **refs("libs.sigmas", "bc_beta_sigmas", "dynamic_sigmas", "wan_animate_1_sigmas"),
    **refs("models.common.animate", "AnimateAdapter", "WHILE_SAMPLING"),
    "registry": Ref("models.common.registry"),
    **refs("models.wan_animate.adapter", "WanAnimateAdapter"),
    **refs("models.scail2.adapter", "SCAIL2Adapter", "mask_convention"),
    **refs("libs.color", "srgb_to_lab"),
    **seams("pipelines.long_video", "lab_transfer", "requantized"),
    **seams("libs.mask", "painted_black"),
})

# The adapters, beside core ComfyUI's real classes.
adapters = Names("adapters", {
    **refs("models.wan_animate2.adapter", "WanAnimate2Adapter"),
    **refs("models.wan_animate2.attention", "AttentionCounts", "SAGE", "FLASH", "SDPA", "CORE", "flash_with_lse",
           "fused_forward_gen", "fused_gen_attention", "lse_kernels", "seed_frame_attention_bias"),
    **refs("models.scail2.adapter", "SCAIL2Adapter", "ROPE_ENCODE"),
})
fused = Names("fused", seams("models.wan_animate2.attention", "COMBINE_TOKENS"))
pose_cache = Names("pose_cache", refs("models.wan_animate2.pose_cache", "reusing_pose_cache"))
CPU = torch.device("cpu")


def sampling(patched, inside, devices=None):
    """``inside()`` run as core's CFGGuider runs its sampler on ``patched`` (comfy/samplers.py
    sample and inner_sample): within the SAMPLER_SAMPLE wrappers the sampling options take from the
    patcher (comfy/sampler_helpers.py prepare_model_patcher), on a guider sampling ``patched``.
    ``devices``, {device: patcher}, are core's multigpu clones, put in the options as
    prepare_model_patcher_multigpu_clones puts them. Core ComfyUI's own functions; returns what
    ``inside`` returns."""
    import comfy.model_patcher
    import comfy.patcher_extension
    import comfy.sampler_helpers

    options = comfy.model_patcher.create_model_options_clone(patched.model_options)
    comfy.sampler_helpers.prepare_model_patcher(patched, {}, options)
    if devices:
        options["multigpu_clones"] = devices
    wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, options,
                                                        is_model_options=True)
    sampler = types.SimpleNamespace(sample=lambda guider: inside())
    return comfy.patcher_extension.WrapperExecutor.new_class_executor(sampler.sample, sampler, wrappers).execute(
        types.SimpleNamespace(model_patcher=patched, model_options=options))


class LSEKernel:
    """attend_with_lse (Patch Sage Attention's, as Wan Animate 2's attention calls it) written
    out: (B, N, H*D) in, softmax(q k^T / sqrt(d)) v as (B, N, H, D) and the logsumexp of the
    logits as (B, H, N) float32, computed in float64. `refuse` names the call (1-based) that is
    refused with the reason "refused"; None refuses none."""

    def __init__(self, refuse=None):
        self.calls = 0
        self.refuse = refuse

    def __call__(self, q, k, v, heads, **kwargs):
        self.calls += 1
        if self.calls == self.refuse:
            return "refused"
        b, _, channels = q.shape
        d = channels // heads
        split = [t.reshape(b, -1, heads, d).transpose(1, 2).double() for t in (q, k, v)]
        logits = split[0] @ split[1].transpose(-1, -2) * d ** -0.5
        out = torch.softmax(logits, -1) @ split[2]
        return out.transpose(1, 2).to(q.dtype), torch.logsumexp(logits, -1).float()


# --- the scripted models -------------------------------------------------------------------------

class FakeVAE:
    """Frame-count faithful, as core's Wan VAE: 4k+1 pixels <-> k+1 latents, 8x smaller. Encodes to
    zeros and decodes to white frames, output-processed as core's VAE.decode returns them."""

    def encode(self, pixels):
        frames = pixels.shape[0]
        latents = ((frames - 1) // 4) + 1
        return torch.zeros(1, 16, latents, pixels.shape[1] // LATENT_DOWN, pixels.shape[2] // LATENT_DOWN)

    def decode(self, latent):
        latents = latent.shape[2]
        frames = (latents - 1) * 4 + 1
        h = latent.shape[3] * LATENT_DOWN
        w = latent.shape[4] * LATENT_DOWN
        return torch.ones((1, frames, h, w, 3))


class IndexVAE(FakeVAE):
    """Frame-count faithful like FakeVAE, and value faithful: pixel frame 0 lives in channel 0 of
    latent 0, pixel frame 4k - 3 + j in channel j of latent k. A frame's value is read from its
    first pixel, and decoded back as a constant frame of the nearest whole value: the frames carry
    frame indices, and core's sampler (the flow step x - v * sigma, the latent format's scaling in
    and out) leaves a generated latent within float32 rounding of the pose latent it follows."""

    def encode(self, pixels):
        frames = pixels.shape[0]
        latent = torch.zeros(1, 16, ((frames - 1) // 4) + 1, pixels.shape[1] // LATENT_DOWN, pixels.shape[2] // LATENT_DOWN)
        values = pixels[:, 0, 0, 0]
        latent[0, 0, 0] = values[0]
        for f in range(1, frames):
            latent[0, (f - 1) % 4, (f - 1) // 4 + 1] = values[f]
        return latent

    def decode(self, latent):
        latents = latent.shape[2]
        values = torch.stack([latent[0, 0, 0, 0, 0]] + [latent[0, j, k, 0, 0] for k in range(1, latents) for j in range(4)])
        h, w = latent.shape[3] * LATENT_DOWN, latent.shape[4] * LATENT_DOWN
        return values.round().view(1, -1, 1, 1, 1).expand(1, len(values), h, w, 3).clone()


def pose_following(self, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kwargs):
    """The forward of a scripted diffusion model (core's WanModel.forward signature) that generates
    the pose conditioning: at every step its denoised latent is, from latent frame `pose_frame` on,
    the pose latents core hands it (pose_video_latent, through the model's extra_conds), their first
    pixel spread over the frame; the frames before (Wan Animate's reference) and every frame on a
    step without the pose are the sampler's own x. Core's flow model takes the output v as
    denoised = x - v * sigma (comfy/model_sampling.py CONST), the sigma core puts in the transformer
    options."""
    latent = x[:, :16]
    pose_latents = kwargs.get("pose_latents")
    if pose_latents is None:
        return torch.zeros_like(latent)
    target = latent.clone()
    frames = min(latent.shape[2] - self.pose_frame, pose_latents.shape[2])
    target[:, :, self.pose_frame:self.pose_frame + frames] = pose_latents[:, :16, :frames, :1, :1]
    return (latent - target) / transformer_options["sigmas"].view(-1, 1, 1, 1, 1).to(latent.dtype)


class PoseFollowing(torch.nn.Module):
    """The diffusion model of the scripted Wan Animate and Wan Animate 2 MODELs (pose_following).
    Core reads the input channels the model takes from its patch embedding (comfy/model_base.py
    WAN21.concat_cond); nothing else is a weight."""

    forward = pose_following

    def __init__(self, in_dim, pose_frame):
        super().__init__()
        self.dtype = torch.float32
        self.patch_embedding = torch.nn.Conv3d(in_dim, 1, 1)
        self.pose_frame = pose_frame


class SCAIL2PoseFollowing(comfy.ldm.wan.model.SCAIL2WanModel):
    """Core's SCAIL-2 diffusion model, tiny (its weights never read), with the scripted forward
    (pose_following): the SCAIL-2 adapter wraps the model's own rope_encode, which this keeps."""

    forward = pose_following

    def __init__(self, in_dim, pose_frame):
        super().__init__(in_dim=in_dim, dim=128, ffn_dim=32, freq_dim=16, text_dim=8, num_heads=1, num_layers=1,
                         operations=comfy.ops.disable_weight_init, device=CPU, dtype=torch.float32)
        self.pose_frame = pose_frame


# per sampler: core's model config (comfy/supported_models.py), the diffusion model, its input channels (the 16
# latent channels and the concat channels core adds: the Animate nodes' concat latent and mask, SCAIL-2's history
# mask) and the latent frame the pose latents start at (the Animate nodes' latent starts with the reference's)
MODELS = {ANIMATE1: ("WAN22_Animate", PoseFollowing, 36, 1), ANIMATE2: ("WAN_Animate2", PoseFollowing, 36, 1),
          SCAIL2: ("WAN21_SCAIL2", SCAIL2PoseFollowing, 20, 0)}


def scripted_model(node, in_dim=None):
    """The MODEL of `node`'s core model as ComfyUI loads it (its supported_models config and
    model_base class, under a ModelPatcher on the CPU), with the scripted diffusion model that
    follows the pose; `in_dim` other input channels than the model's."""
    import comfy.model_patcher
    import comfy.supported_models

    name, diffusion, channels, pose_frame = MODELS[node]
    config_cls = getattr(comfy.supported_models, name)
    config = config_cls(dict(config_cls.unet_config, disable_unet_model_creation=True))
    model = config.get_model({})
    model.diffusion_model = diffusion(in_dim or channels, pose_frame)
    return comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)


class AnimateLike(PoseFollowing):
    """The scripted Wan Animate diffusion model (follows the pose from latent frame `pose_frame`)
    with core's after_patch_embedding on a pose patch embedding, the method the patch replaces."""

    def __init__(self, pose_frame=1):
        super().__init__(36, pose_frame)
        self.pose_patch_embedding = torch.nn.Conv3d(16, 4, kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def after_patch_embedding(self, x, pose_latents, face_pixel_values):
        model: Any = self  # core's method on this stand-in: it reads only the modules set above
        return comfy.ldm.wan.model_animate.AnimateWanModel.after_patch_embedding(model, x, pose_latents, face_pixel_values)


def animate_like_model(pose_frame=1):
    model = scripted_model(ANIMATE1)
    model.model.diffusion_model = AnimateLike(pose_frame)
    return model


def conditioning(value=0.0):
    """A CONDITIONING of one entry: a [1, 1, 8] text embedding of `value`, no values."""
    return [[torch.full((1, 1, 8), value), {}]]


CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)  # wan/modules/clip.py _clip
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def official_clip_pixels(image):
    """The official CLIP input for the frame the VAE gets, ``image`` [1, H, W, 3] in [0, 1], written
    out: in [-1, 1] (SCAIL-2 generate.py load_image_to_tensor_chw_normalized; Wan2.2 wan/animate.py
    and Wan-Animate-2 pipelines/wan_animate_2_pipeline.py: / 127.5 - 1), stretched to 224 with
    F.interpolate bicubic, align_corners False, mapped back to [0, 1] and normalized (CLIPModel.visual:
    SCAIL-2 wan/modules/clip.py, Wan2.2 wan/modules/animate/clip.py, Wan-Animate-2 wanxiang/eval_i2v.py)."""
    image = image.movedim(-1, 1) * 2.0 - 1.0
    image = torch.nn.functional.interpolate(image, size=(224, 224), mode="bicubic", align_corners=False)
    return (image.mul(0.5).add(0.5) - CLIP_MEAN) / CLIP_STD


class FakeCLIPVision:
    """comfy/clip_vision.py ClipVisionModel of the ViT-H config as clip_vision_encode_official
    reads it, its patcher a ModelPatcher core loads; its model records the pixel values it was
    handed and returns (last hidden state, penultimate hidden states, image embeds, mm_projected) as
    core's CLIPVisionModelProjection does, each the pixel values themselves, so what reached the
    model is visible in the output."""

    model_type = "clip_vision_model"
    image_size = 224
    image_mean = [0.48145466, 0.4578275, 0.40821073]  # comfy/clip_vision.py defaults
    image_std = [0.26862954, 0.26130258, 0.27577711]
    load_device = "cpu"

    def __init__(self):
        import comfy.model_patcher

        self.calls = []  # (pixel_values, intermediate_output) per model call
        self.patcher = comfy.model_patcher.ModelPatcher(torch.nn.Module(), load_device=CPU, offload_device=CPU)

    def model(self, pixel_values, intermediate_output=None):
        self.calls.append((pixel_values, intermediate_output))
        return pixel_values, pixel_values, pixel_values, None


# --- the records of the core calls ---------------------------------------------------------------

class Calls:
    """The chunk loop's core calls of a test (record_calls): per Animate node call what it was
    handed and what of it core reads (`animate`), per SamplerCustom call (`sampler`), and the
    progress bars made (`progress`, ComfyUI's own)."""

    animate = []
    sampler = []
    progress = []


def wrap_core(monkeypatch, node_id, wrapper):
    """Replaces the function core's node `node_id` runs with wrapper(call, **inputs), `call(**inputs)`
    running the function it replaced (its outputs: a V3 node's NodeOutput, a V1 node's tuple): a V3
    node's execute, which its EXECUTE_NORMALIZED calls, a V1 node's FUNCTION, which the loop calls on an
    instance (models/common/core_nodes.py call_node)."""
    cls = node_class(node_id)
    if cls.FUNCTION == "EXECUTE_NORMALIZED":
        real = cls.execute.__func__
        monkeypatch.setattr(cls, "execute", classmethod(lambda c, **inputs: wrapper(functools.partial(real, c), **inputs)))
    else:
        real = getattr(cls, cls.FUNCTION)
        monkeypatch.setattr(cls, cls.FUNCTION, lambda self, **inputs: wrapper(functools.partial(real, self), **inputs))


def _first(video, offset):
    """The value of the first frame core reads of `video` seeked to `offset` (its first pixel), None
    when there is no video or the offset has run past it."""
    return None if video is None or video.shape[0] <= offset else float(video[offset, 0, 0, 0])


def _frames(video):
    return None if video is None else int(video.shape[0])


def _value(conditioning, key):
    """`key` of the first conditioning entry that holds it, None when none does."""
    return next((entry[1][key] for entry in conditioning if key in entry[1]), None)


def _animate(inputs, outputs):
    length, offset = inputs["length"], outputs[5] - inputs["length"]  # core returns the offset it seeked from + length
    motion, kept = inputs.get("continue_motion"), inputs["continue_motion_max_frames"]
    return {"length": length, "offset_in": offset, "continue": None if motion is None else int(motion[-kept:].shape[0]),
            "max_frames": kept, "pose": _first(inputs.get("pose_video"), offset), "pose_in": _frames(inputs.get("pose_video")),
            "clip": inputs.get("clip_vision_output"), "face": inputs.get("face_video"),
            "background": inputs.get("background_video"), "mask": inputs.get("character_mask")}


def _animate2(inputs, outputs):
    length, offset = inputs["length"], outputs[5] - inputs["length"]
    motion, kept = inputs.get("continue_motion"), node_class("WanAnimate2ToVideo").CONTINUE_MOTION_FRAMES
    return {"length": length, "offset_in": offset, "continue": None if motion is None else int(motion[-kept:].shape[0]),
            "pose": _first(inputs.get("pose_video"), offset), "pose_in": _frames(inputs.get("pose_video")),
            "pose_strength": inputs["pose_strength"], "positive_pose": inputs.get("positive_pose"),
            "clip": inputs.get("clip_vision_output"), "clip_pose": inputs.get("clip_vision_output_pose")}


def _scail2(inputs, outputs):
    length, offset = inputs["length"], outputs[3] - inputs["length"]
    previous = inputs.get("previous_frames")
    kept = None if previous is None or previous.shape[0] == 0 else previous[-inputs["previous_frame_count"]:]
    # the pose and mask frames core encodes, from the latent frames they encode to (4k+1 pixel frames)
    pose = _value(outputs[0], "pose_video_latent")
    mask = _value(outputs[0], "driving_mask_28ch")
    return {"length": length, "offset_in": offset, "width": inputs["width"], "height": inputs["height"],
            "previous": None if kept is None else int(kept.shape[0]),
            "previous_first": None if kept is None else float(kept[0, 0, 0, 0]),
            "pose": _first(inputs.get("pose_video"), offset), "pose_frames": None if pose is None else 4 * pose.shape[2] - 3,
            "pose_in": _frames(inputs.get("pose_video")),
            "mask": _first(inputs.get("pose_video_mask"), offset), "mask_frames": None if mask is None else 4 * mask.shape[1] - 3,
            "replacement_mode": inputs["replacement_mode"], "pose_strength": inputs["pose_strength"],
            "pose_start": inputs["pose_start"], "pose_end": inputs["pose_end"],
            "previous_frame_count": inputs["previous_frame_count"], "clip": inputs.get("clip_vision_output"),
            "reference_mask": inputs.get("reference_image_mask"), "reference": inputs.get("reference_image")}


RECORDS = {"WanAnimateToVideo": _animate, "WanAnimate2ToVideo": _animate2, "WanSCAILToVideo": _scail2}


def record_calls(monkeypatch):
    """Records the chunk loop's core calls in `Calls`, each by a wrapper that calls the real function."""
    import comfy.utils

    Calls.animate, Calls.sampler, Calls.progress = [], [], []

    def animate(record, call, **inputs):
        outputs = call(**inputs)
        Calls.animate.append(record(inputs, outputs.args))
        return outputs

    def sample(call, **inputs):
        Calls.sampler.append({"seed": inputs["noise_seed"], "model": inputs["model"], "sigmas": inputs["sigmas"],
                              "positive": inputs["positive"], "negative": inputs["negative"]})
        return call(**inputs)

    for node_id, record in RECORDS.items():
        wrap_core(monkeypatch, node_id, functools.partial(animate, record))
    wrap_core(monkeypatch, "SamplerCustom", sample)
    bar = comfy.utils.ProgressBar.__init__

    def made(self, *args, **kwargs):
        bar(self, *args, **kwargs)
        Calls.progress.append(self)

    monkeypatch.setattr(comfy.utils.ProgressBar, "__init__", made)


# --- the concat-mask references --------------------------------------------------------------------

def core_concat_mask(latent_length, lat_h, lat_w, ref_motion_latent_length, ref_images_num, character_mask):
    """comfy_extras/nodes_wan.py WanAnimateToVideo mask construction, verbatim
    apart from the resize (the test masks are already latent sized).
    0 == known; concat_cond inverts it for the model."""
    mask = torch.zeros((1, 4, 1, lat_h, lat_w))
    mask_refmotion = torch.ones((1, 1, latent_length * 4, lat_h, lat_w))
    if ref_motion_latent_length > 0:
        mask_refmotion[:, :, :ref_motion_latent_length * 4] = 0.0
    if character_mask is not None:
        character_mask = character_mask.unsqueeze(1).movedim(0, 1).unsqueeze(1)  # (1, 1, T, h, w)
        if character_mask.shape[2] > ref_images_num:
            mask_refmotion[:, :, ref_images_num:character_mask.shape[2]] = character_mask[:, :, ref_images_num:]
    mask_refmotion = mask_refmotion.view(1, mask_refmotion.shape[2] // 4, 4, lat_h, lat_w).transpose(1, 2)
    return torch.cat((mask, mask_refmotion), dim=2)


def reference_concat_mask(latent_length, lat_h, lat_w, seed_frames, character_mask):
    """Wan2.2 wan/animate.py get_i2v_mask + the ref latent, in core's
    polarity (0 == known). mask_pixel_values there is 1 - character mask."""
    if character_mask is None:
        msk = torch.ones(1, (latent_length - 1) * 4 + 1, lat_h, lat_w)
    else:
        msk = character_mask.unsqueeze(0).clone()
    msk[:, :seed_frames] = 0
    msk = torch.cat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w).transpose(1, 2)
    return torch.cat((torch.zeros((1, 4, 1, lat_h, lat_w)), msk), dim=2)


# --- the driving videos and the run ----------------------------------------------------------------

def official_padding(length, target_len):
    """The frame indices the official padding (Wan 2.2 wan/animate.py inputs_padding,
    Wan-Animate-2 multiclip_utils.py zigzag_padding) picks for a `length`-frame input padded to
    `target_len`: its loop, run on the indices. At length 1 the official loop indexes past the
    end; the degenerate case repeats frame 0."""
    if length == 1:
        return [0] * target_len
    idx, flip, target = 0, False, []
    while len(target) < target_len:
        target.append(idx)
        idx += -1 if flip else 1
        if idx == 0 or idx == length - 1:
            flip = not flip
    return target[:target_len]


def held_last(length, target_len):
    """The frame indices of a `length`-frame input held at its last frame up to `target_len` frames."""
    return [min(i, length - 1) for i in range(target_len)]


# the tail_padding widget's values, each with the frame indices of its extended input
EXTENDED = {"last_frame": held_last, "ping_pong": official_padding}


def driving_videos(frames):
    """Face and background videos of `frames` frames carrying the frame index, like the pose."""
    index = torch.arange(frames, dtype=torch.float32)
    return dict(face_video=index.view(-1, 1, 1, 1).expand(-1, 8, 8, 3).contiguous(),
                background_video=index.view(-1, 1, 1, 1).expand(-1, 64, 32, 3).contiguous())


NODE_DEFAULTS = {
    ANIMATE1: dict(continue_motion_max_frames=5),
    ANIMATE2: dict(reference_image_strength=1.0, pose_strength=1.0, pose_start_percent=0.0, pose_end_percent=1.0, attn_log_scale=0.0),
    SCAIL2: dict(replacement_mode=False, pose_strength=1.0, pose_start_percent=0.0, pose_end_percent=1.0,
                 previous_frame_count=5),
}


def reference_mask(replacement_mode=False, frames=1):
    """A colored reference mask of run()'s 64 x 32 size: a blue person in the middle, on white
    (animation mode) or black (replacement mode)."""
    background = 0.0 if replacement_mode else 1.0
    mask = torch.full((frames, 64, 32, 3), background)
    mask[:, 16:48, 8:24] = torch.tensor([0.0, 0.0, 1.0])
    return mask


def run(module, pose_frames, node=ANIMATE2, total_frames=0, frames_per_chunk=81, seed=7, seed_mode="increment", **overrides):
    # the models of earlier runs first: core's free_memory indexes current_loaded_models while a dead model's weakref
    # finalizer can shrink that list, and a collection inside it raises IndexError (tests/unit/conftest.py Runtime.run)
    gc.collect()
    pose_video = torch.arange(pose_frames, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 64, 32, 3).contiguous()
    kwargs = dict(
        model=scripted_model(node),
        positive=conditioning(1.0),
        negative=conditioning(),
        vae=FakeVAE(),
        reference_image=torch.zeros(1, 64, 32, 3),
        pose_video=pose_video,
        width=32,
        height=64,
        frames_per_chunk=frames_per_chunk,
        total_frames=total_frames,
        shift=5.0,
        sampler_name="lcm",
        scheduler="simple",
        steps=6,
        denoise=1.0,
        cfg=1.0,
        seed=seed,
        seed_mode=seed_mode,
        clip_vision=FakeCLIPVision(),
    )
    kwargs.update(NODE_DEFAULTS[node])
    kwargs["last_chunk"] = getattr(module, node).DEFAULT_LAST_CHUNK  # the widget default, as the graph executor fills it
    kwargs["tail_padding"] = "last_frame"  # the widget default of every sampler
    if node == SCAIL2:
        # the colored driving mask: the frame index as well, so its seek is visible; in replacement
        # mode one higher, so its first frame is white, the background that mode renders it on
        replacement_mode = overrides.get("replacement_mode", False)
        kwargs["pose_video_mask"] = pose_video.clone() + (1.0 if replacement_mode else 0.0)
        kwargs["reference_image_mask"] = reference_mask(replacement_mode)
    kwargs.update(overrides)
    return getattr(module, node)().generate(**kwargs)
