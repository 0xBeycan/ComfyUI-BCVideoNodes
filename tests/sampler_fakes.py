"""The sampler test fakes: stand-ins for the core nodes the chunk loop calls (V3- and
V1-shaped), the concat-mask references, and the `node_module` fixture, which stubs ComfyUI
(comfy.*, nodes), binds the pack as `walong` and returns the `sampler` Names the test bodies
read the sampler through (tests/names.py). torch is real, so the tensor plumbing is exercised.
"""

import importlib
import os
import sys
import types

import pytest

from names import Names, Ref, refs, seams

torch = pytest.importorskip("torch")

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ANIMATE1 = "BCVWanAnimateLongVideoSampler"
ANIMATE2 = "BCVWanAnimate2LongVideoSampler"
SCAIL2 = "BCVSCAIL2LongVideoSampler"
CONTINUE_MOTION_FRAMES = 1  # WanAnimate2ToVideo's class constant
LATENT_DOWN = 8

sampler = Names("sampler", {
    **refs("nodes.sampler", "BCVWanAnimateLongVideoSampler", "BCVWanAnimate2LongVideoSampler", "BCVSCAIL2LongVideoSampler",
           "_combo_default"),
    **refs("nodes.common", "CHUNK_SEED", "DENOISE", "SIGMAS_OVERRIDE"),
    "_StepLogger": Ref("pipelines.sampling", "_StepLogger"),
    "SOLVERS": Ref("pipelines.sampling", "SOLVERS"),
    "_fix_replacement_mask": Ref("models.wan_animate.mask_repair", "fix_replacement_mask"),
    "_replacement_mask_rows": Ref("models.wan_animate.mask_repair", "replacement_mask_rows"),
    "_seed_frame_attention_bias": Ref("models.wan_animate2.attention", "seed_frame_attention_bias"),
    "_AttentionCounts": Ref("models.wan_animate2.attention", "AttentionCounts"),
    **{"_" + name: Ref("models.wan_animate2.attention", name) for name in ("SAGE", "FLASH", "SDPA")},
    **refs("models.wan_animate2.adapter", "WanAnimate2Adapter"),
    "_call_node": Ref("models.common.core_nodes", "call_node"),
    **refs("libs.sigmas", "wan_beta_sigmas"),
    **refs("models.common.animate", "AnimateAdapter", "WHILE_SAMPLING"),
    "registry": Ref("models.common.registry"),
    **refs("models.wan_animate.adapter", "WanAnimateAdapter"),
    **refs("models.scail2.adapter", "SCAIL2Adapter", "mask_convention", "HISTORY_WRAPPER"),
    **refs("libs.color", "srgb_to_lab"),
    **seams("pipelines.long_video", "lab_transfer", "requantized"),
    **seams("libs.mask", "painted_black"),
}, alias="walong")

# The adapters under the conftest's binding, beside core ComfyUI's real classes (no fixture stubs).
adapters = Names("adapters", {
    **refs("models.wan_animate2.adapter", "WanAnimate2Adapter"),
    **refs("models.wan_animate2.attention", "AttentionCounts", "SAGE", "FLASH", "SDPA", "CORE", "flash_with_lse",
           "fused_forward_gen", "fused_gen_attention", "lse_kernels", "seed_frame_attention_bias"),
    **refs("models.scail2.adapter", "SCAIL2Adapter", "ROPE_ENCODE"),
})
fused = Names("fused", seams("models.wan_animate2.attention", "COMBINE_TOKENS"))


def sampling(patched, inside, devices=None):
    """``inside()`` run as core's CFGGuider runs its sampler on ``patched`` (comfy/samplers.py
    sample and inner_sample): within the SAMPLER_SAMPLE wrappers the sampling options take from the
    patcher (comfy/sampler_helpers.py prepare_model_patcher), on a guider sampling ``patched``.
    ``devices``, {device: patcher}, are core's multigpu clones, put in the options as
    prepare_model_patcher_multigpu_clones puts them. Core ComfyUI's own functions, where ComfyUI is
    importable; returns what ``inside`` returns."""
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


class FakeVAE:
    """Frame-count faithful: 4k+1 pixels <-> k+1 latents. Pixel content is
    the frame index so alignment can be checked end to end."""

    def encode(self, pixels):
        frames = pixels.shape[0]
        latents = ((frames - 1) // 4) + 1
        return torch.zeros(1, 16, latents, pixels.shape[1] // LATENT_DOWN, pixels.shape[2] // LATENT_DOWN)

    def decode(self, latent):
        latents = latent.shape[2]
        frames = (latents - 1) * 4 + 1
        h = latent.shape[3] * LATENT_DOWN
        w = latent.shape[4] * LATENT_DOWN
        return torch.full((1, frames, h, w, 3), 1.5)  # past the valid range on purpose, so the clamp is observable

    # comfy/sd.py:510
    process_output = staticmethod(lambda image: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0))


def original_rope_encode(*args, **kwargs):
    """The stand-in for core's SCAILWanModel.rope_encode the SCAIL-2 adapter wraps: returns what
    it was called with."""
    return "core rope_encode", args, kwargs


ORIGINAL_OBJECTS = {"diffusion_model.rope_encode": original_rope_encode}


class FakeModel:
    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.wrappers = {}  # comfy/model_patcher.py ModelPatcher.wrappers: {wrapper type: {key: [wrapper]}}
        self.object_patches = {}  # ModelPatcher.object_patches: {dotted name: object}

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def get_model_object(self, name):
        """comfy/model_patcher.py: the object patch, else the model's own object (here a stand-in)."""
        return self.object_patches.get(name, ORIGINAL_OBJECTS[name])

    def clone(self):
        import copy
        clone = FakeModel()
        clone.model_options = copy.deepcopy(self.model_options)
        clone.wrappers = {kind: {key: list(found) for key, found in keyed.items()} for kind, keyed in self.wrappers.items()}
        clone.object_patches = dict(self.object_patches)
        if hasattr(self, "shift"):
            clone.shift = self.shift
        return clone


class Calls:
    animate = []
    sampler = []


class FakeNodeOutput:
    def __init__(self, *args):
        self.args = args


# --- V3-shaped fakes: FUNCTION resolves to a classmethod, return has .args ---

class FakeWanAnimateToVideo:
    """Mirrors comfy_extras/nodes_wan.py WanAnimateToVideo.execute where the
    loop depends on it: the overlap is the continue_motion_max_frames widget,
    the offset moves back by the kept frames, and a pose video the offset has
    run past is dropped (not an error)."""

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "INT", "INT", "INT")
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"length": ("INT", {"default": 77}), "batch_size": ("INT", {"default": 1}),
                             "continue_motion_max_frames": ("INT", {"default": 5}), "video_frame_offset": ("INT", {"default": 0})},
                "optional": {"continue_motion": ("IMAGE", {}), "face_video": ("IMAGE", {}), "background_video": ("IMAGE", {}), "character_mask": ("MASK", {})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, positive, negative, vae, width, height, length, batch_size, continue_motion_max_frames, video_frame_offset,
                           reference_image=None, clip_vision_output=None, face_video=None, pose_video=None, continue_motion=None,
                           background_video=None, character_mask=None):
        latent_length = ((length - 1) // 4) + 1
        trim_latent = vae.encode(reference_image[:length]).shape[2]
        ref_motion_latent_length = 0
        if continue_motion is not None:
            continue_motion = continue_motion[-continue_motion_max_frames:]
            video_frame_offset = max(0, video_frame_offset - continue_motion.shape[0])
            ref_motion_latent_length += ((continue_motion.shape[0] - 1) // 4) + 1
        if pose_video is not None:
            pose_video = None if pose_video.shape[0] <= video_frame_offset else pose_video[video_frame_offset:]
        Calls.animate.append({
            "length": length, "offset_in": video_frame_offset,
            "continue": None if continue_motion is None else continue_motion.shape[0],
            "continue_max": None if continue_motion is None else float(continue_motion.max()),
            "max_frames": continue_motion_max_frames,
            "pose": None if pose_video is None else float(pose_video[0, 0, 0, 0]),
            "clip": clip_vision_output, "face": face_video, "background": background_video, "mask": character_mask,
        })
        trim_image = max(0, ref_motion_latent_length * 4 - 3)
        if character_mask is not None:  # core: a single frame is repeated, a video is seeked and resized to latent size
            character_mask = character_mask.repeat(length, 1, 1) if character_mask.shape[0] == 1 else character_mask[video_frame_offset:][:length]
            character_mask = fake_common_upscale(character_mask.unsqueeze(1), width // LATENT_DOWN, height // LATENT_DOWN, "nearest-exact", "center").squeeze(1)
        mask = core_concat_mask(latent_length, height // LATENT_DOWN, width // LATENT_DOWN, ref_motion_latent_length, trim_image, character_mask)
        positive = [[c[0], {**c[1], "concat_mask": mask}] for c in positive]
        negative = [[c[0], {**c[1], "concat_mask": mask}] for c in negative]
        latent = {"samples": torch.zeros(batch_size, 16, latent_length + trim_latent, height // LATENT_DOWN, width // LATENT_DOWN)}
        return FakeNodeOutput(positive, negative, latent, trim_latent, trim_image, video_frame_offset + length)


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


class FakeWanAnimate2ToVideo:
    """Mirrors comfy_extras/nodes_wan.py WanAnimate2ToVideo.execute: the
    overlap is the class constant, an offset past the pose video is an error."""

    CONTINUE_MOTION_FRAMES = CONTINUE_MOTION_FRAMES
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "INT", "INT", "INT")
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"length": ("INT", {"default": 81}), "batch_size": ("INT", {"default": 1})},
                "optional": {"continue_motion": ("IMAGE", {})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, positive, negative, vae, width, height, length, batch_size, video_frame_offset,
                           reference_image=None, pose_video=None, clip_vision_output=None, positive_pose=None,
                           clip_vision_output_pose=None, continue_motion=None, pose_strength=1.0,
                           pose_start_percent=0.0, pose_end_percent=1.0, reference_image_strength=1.0):
        latent_length = ((length - 1) // 4) + 1
        trim_latent = 1
        ref_motion_latent_length = 0
        if continue_motion is not None:
            continue_motion = continue_motion[-cls.CONTINUE_MOTION_FRAMES:]
            video_frame_offset = max(0, video_frame_offset - continue_motion.shape[0])
            ref_motion_latent_length += ((continue_motion.shape[0] - 1) // 4) + 1
        if pose_video is not None:
            if pose_video.shape[0] <= video_frame_offset:
                raise ValueError("pose_video has {} frames but video_frame_offset is {}".format(pose_video.shape[0], video_frame_offset))
        Calls.animate.append({"length": length, "offset_in": video_frame_offset, "continue": None if continue_motion is None else continue_motion.shape[0],
                              "pose": None if pose_video is None else float(pose_video[video_frame_offset, 0, 0, 0]),
                              "pose_strength": pose_strength, "positive_pose": positive_pose, "clip": clip_vision_output,
                              "clip_pose": clip_vision_output_pose})
        latent = {"samples": torch.zeros(batch_size, 16, latent_length + trim_latent, height // LATENT_DOWN, width // LATENT_DOWN)}
        return FakeNodeOutput(positive, negative, latent, trim_latent, max(0, ref_motion_latent_length * 4 - 3), video_frame_offset + length)


class FakeWanSCAILToVideo:
    """Mirrors comfy_extras/nodes_scail.py WanSCAILToVideo.execute where the loop depends on it:
    4 outputs; the last previous_frame_count of previous_frames are kept, the offset moves back
    by as many; the pose video and its mask are seeked by that offset (dropped once it runs past
    them) and cut jointly to the shorter one on the 4k+1 grid, capped at length; the kept frames
    are VAE-encoded into the first latent frames, which a noise_mask marks known; the returned
    offset is the moved-back offset + length. The pose video goes into the conditioning as
    pose_video_latent, VAE-encoded (without core's half-resolution resize) and scaled by
    pose_strength."""

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "INT")
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"width": ("INT", {"default": 512}), "height": ("INT", {"default": 896}), "length": ("INT", {"default": 81}),
                             "batch_size": ("INT", {"default": 1}), "pose_strength": ("FLOAT", {"default": 1.0}),
                             "pose_start": ("FLOAT", {"default": 0.0}), "pose_end": ("FLOAT", {"default": 1.0}),
                             "video_frame_offset": ("INT", {"default": 0}), "previous_frame_count": ("INT", {"default": 5})},
                "optional": {"pose_video": ("IMAGE", {}), "pose_video_mask": ("IMAGE", {}), "replacement_mode": ("BOOLEAN", {"default": False}),
                             "reference_image": ("IMAGE", {}), "reference_image_mask": ("IMAGE", {}),
                             "clip_vision_output": ("CLIP_VISION_OUTPUT", {}), "previous_frames": ("IMAGE", {})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, positive, negative, vae, width, height, length, batch_size, pose_strength, pose_start, pose_end,
                           video_frame_offset, previous_frame_count, replacement_mode=False, reference_image=None,
                           clip_vision_output=None, pose_video=None, pose_video_mask=None, reference_image_mask=None,
                           previous_frames=None):
        latent = torch.zeros(batch_size, 16, ((length - 1) // 4) + 1, height // LATENT_DOWN, width // LATENT_DOWN)
        pose_in = None if pose_video is None else pose_video.shape[0]
        previous = None
        if previous_frames is not None and previous_frames.shape[0] > 0:
            previous = previous_frames[-previous_frame_count:]
            video_frame_offset = max(0, video_frame_offset - previous.shape[0])
        if pose_video is not None:
            pose_video = None if pose_video.shape[0] <= video_frame_offset else pose_video[video_frame_offset:]
        if pose_video_mask is not None:
            pose_video_mask = None if pose_video_mask.shape[0] <= video_frame_offset else pose_video_mask[video_frame_offset:]
        kept = [v.shape[0] for v in (pose_video, pose_video_mask) if v is not None]
        if kept:
            kept = ((min(min(kept), length) - 1) // 4) * 4 + 1
            pose_video = None if pose_video is None else pose_video[:kept]
            pose_video_mask = None if pose_video_mask is None else pose_video_mask[:kept]
        Calls.animate.append({
            "length": length, "offset_in": video_frame_offset, "width": width, "height": height,
            "previous": None if previous is None else previous.shape[0],
            "previous_first": None if previous is None else float(previous[0, 0, 0, 0]),
            "pose": None if pose_video is None else float(pose_video[0, 0, 0, 0]),
            "pose_frames": None if pose_video is None else pose_video.shape[0],
            "pose_in": pose_in,
            "mask": None if pose_video_mask is None else float(pose_video_mask[0, 0, 0, 0]),
            "mask_frames": None if pose_video_mask is None else pose_video_mask.shape[0],
            "replacement_mode": replacement_mode, "pose_strength": pose_strength, "pose_start": pose_start, "pose_end": pose_end,
            "previous_frame_count": previous_frame_count, "clip": clip_vision_output, "reference_mask": reference_image_mask,
            "reference": reference_image,
        })
        values = {"ref_mask_flag": not replacement_mode}
        if pose_video is not None:
            values["pose_video_latent"] = vae.encode(pose_video[:, :, :, :3]) * pose_strength
        positive = [[c[0], {**c[1], **values}] for c in positive]
        negative = [[c[0], {**c[1], **values}] for c in negative]
        out = {"samples": latent}
        if previous is not None:
            encoded = vae.encode(previous[:, :, :, :3])
            frames = min(encoded.shape[2], latent.shape[2])
            latent[:, :, :frames] = encoded[:, :, :frames]
            noise_mask = torch.ones(1, 1, latent.shape[2], latent.shape[-2], latent.shape[-1])
            noise_mask[:, :, :frames] = 0.0
            out["noise_mask"] = noise_mask
        return FakeNodeOutput(positive, negative, out, video_frame_offset + length)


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


class FakeOutput:
    """comfy/clip_vision.py Output: attributes set and read by key."""

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, item):
        setattr(self, key, item)


class FakeCLIPVision:
    """comfy/clip_vision.py ClipVisionModel of the ViT-H config as clip_vision_encode_official
    reads it; its model records the pixel values it was handed and returns (last hidden state,
    penultimate hidden states, image embeds, mm_projected) as core's CLIPVisionModelProjection
    does, each the pixel values themselves, so what reached the model is visible in the output."""

    model_type = "clip_vision_model"
    image_size = 224
    image_mean = [0.48145466, 0.4578275, 0.40821073]  # comfy/clip_vision.py defaults
    image_std = [0.26862954, 0.26130258, 0.27577711]
    load_device = "cpu"
    patcher = "patcher"

    def __init__(self):
        self.calls = []  # (pixel_values, intermediate_output) per model call

    def model(self, pixel_values, intermediate_output=None):
        self.calls.append((pixel_values, intermediate_output))
        return pixel_values, pixel_values, pixel_values, None


class FakeSamplerCustom:
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"add_noise": ("BOOLEAN", {"default": True}), "cfg": ("FLOAT", {"default": 8.0})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        Calls.sampler.append({"seed": noise_seed, "model": model, "sigmas": sigmas, "positive": positive, "negative": negative})
        return FakeNodeOutput(dict(latent_image), dict(latent_image))


class FakeKSamplerSelect:
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sampler_name": (["lcm", "euler"], {})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, sampler_name):
        return FakeNodeOutput(("sampler", sampler_name))


class FakeBasicScheduler:
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"scheduler": (["simple"], {}), "steps": ("INT", {"default": 20}), "denoise": ("FLOAT", {"default": 1.0})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, model, scheduler, steps, denoise):
        assert getattr(model, "shift", None) is not None, "sigmas must be built from the shift-patched model"
        if denoise <= 0.0:
            return FakeNodeOutput(torch.FloatTensor([]))
        return FakeNodeOutput(torch.linspace(1.0, 0.0, steps + 1))


class FakeTrimVideoLatent:
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"trim_amount": ("INT", {"default": 0})}}

    @classmethod
    def EXECUTE_NORMALIZED(cls, samples, trim_amount):
        out = samples.copy()
        out["samples"] = samples["samples"][:, :, trim_amount:]
        return FakeNodeOutput(out)


# --- V1-shaped fakes: FUNCTION names an instance method, returns a tuple ---

class FakeModelSamplingSD3:
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "shift": ("FLOAT", {"default": 3.0})}}

    def patch(self, model, shift, multiplier=1000, sampling="flow"):
        m = model.clone()
        m.shift = shift
        return (m,)


class FakeVAEDecode:
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    def decode(self, vae, samples):
        images = vae.process_output(vae.decode(samples["samples"]))
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


class FakeProgressBar:
    instances = []

    def __init__(self, total, node_id=None):
        self.total = total
        self.current = 0
        FakeProgressBar.instances.append(self)

    def update(self, value):
        self.current += value


def fake_common_upscale(samples, width, height, upscale_method, crop):
    """comfy/utils.py common_upscale for 4-D input: "center" crops to the target aspect first."""
    if crop == "center":
        old_width, old_height = samples.shape[-1], samples.shape[-2]
        old_aspect, new_aspect = old_width / old_height, width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        samples = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    return torch.nn.functional.interpolate(samples, size=(height, width), mode=upscale_method)


def resolve_attr(obj, attr):
    """comfy/utils.py resolve_attr: the object the last part of the dotted name `attr` is an
    attribute of, and that part."""
    *path, name = attr.split(".")
    for part in path:
        obj = getattr(obj, part)
    return obj, name


@pytest.fixture
def node_module(monkeypatch):
    comfy = types.ModuleType("comfy")
    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.throw_exception_if_processing_interrupted = lambda: None
    comfy_mm.load_model_gpu = lambda patcher: None
    comfy_mm.intermediate_device = lambda: torch.device("cpu")
    comfy_clip_vision = types.ModuleType("comfy.clip_vision")
    comfy_clip_vision.Output = FakeOutput
    comfy_samplers = types.ModuleType("comfy.samplers")
    comfy_samplers.SAMPLER_NAMES = ["euler", "lcm"]
    comfy_samplers.SCHEDULER_NAMES = ["normal", "simple", "beta"]
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.ProgressBar = FakeProgressBar
    comfy_utils.common_upscale = fake_common_upscale
    comfy_utils.resolve_attr = resolve_attr
    comfy_patcher_extension = types.ModuleType("comfy.patcher_extension")
    comfy_patcher_extension.WrappersMP = types.SimpleNamespace(  # comfy/patcher_extension.py
        APPLY_MODEL="apply_model", SAMPLER_SAMPLE="sampler_sample")
    comfy.model_management = comfy_mm
    comfy.clip_vision = comfy_clip_vision
    comfy.patcher_extension = comfy_patcher_extension
    comfy.samplers = comfy_samplers
    comfy.utils = comfy_utils

    core_nodes = types.ModuleType("nodes")
    core_nodes.MAX_RESOLUTION = 16384
    core_nodes.NODE_CLASS_MAPPINGS = {
        "WanAnimateToVideo": FakeWanAnimateToVideo,
        "WanAnimate2ToVideo": FakeWanAnimate2ToVideo,
        "WanSCAILToVideo": FakeWanSCAILToVideo,
        "SamplerCustom": FakeSamplerCustom,
        "KSamplerSelect": FakeKSamplerSelect,
        "BasicScheduler": FakeBasicScheduler,
        "TrimVideoLatent": FakeTrimVideoLatent,
        "ModelSamplingSD3": FakeModelSamplingSD3,
        "VAEDecode": FakeVAEDecode,
    }

    for name, module in {
        "comfy": comfy,
        "comfy.model_management": comfy_mm,
        "comfy.clip_vision": comfy_clip_vision,
        "comfy.samplers": comfy_samplers,
        "comfy.utils": comfy_utils,
        "comfy.patcher_extension": comfy_patcher_extension,
        "nodes": core_nodes,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    # load the package under a hyphen-free alias so relative imports resolve
    package = types.ModuleType("walong")
    package.__path__ = [PACKAGE_ROOT]
    monkeypatch.setitem(sys.modules, "walong", package)
    for stale in [name for name in sys.modules if name.startswith("walong.")]:
        monkeypatch.delitem(sys.modules, stale, raising=False)
    importlib.import_module("walong.nodes.sampler")

    Calls.animate = []
    Calls.sampler = []
    FakeProgressBar.instances = []
    return sampler


# --- the frame-index model: output frame i shows driving frame i when the chunks are aligned ---

class IndexVAE(FakeVAE):
    """Frame-count faithful like FakeVAE, and value faithful: pixel frame 0 lives in channel 0 of
    latent 0, pixel frame 4k - 3 + j in channel j of latent k. A frame's value is read from its
    first pixel, and decoded back as a constant frame; no output clamp."""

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
        return values.view(1, -1, 1, 1, 1).expand(1, len(values), h, w, 3).clone()

    process_output = staticmethod(lambda image: image)


class PoseFollowingSampler(FakeSamplerCustom):
    """Generates the pose conditioning (`pose_video_latent`): the latent frames the noise mask leaves open become the pose conditioning's latents; the
    known ones (the previous frames) stay."""

    @classmethod
    def EXECUTE_NORMALIZED(cls, model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        FakeSamplerCustom.EXECUTE_NORMALIZED(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image)
        samples = latent_image["samples"]
        generated = positive[0][1]["pose_video_latent"][..., :1, :1].expand_as(samples)
        known = latent_image.get("noise_mask")
        out = dict(latent_image, samples=generated if known is None else torch.where(known > 0, generated, samples))
        return FakeNodeOutput(out, dict(out))


@pytest.fixture
def aligned(node_module, monkeypatch):
    """The sampler Names, with PoseFollowingSampler as SamplerCustom."""
    monkeypatch.setitem(sys.modules["nodes"].NODE_CLASS_MAPPINGS, "SamplerCustom", PoseFollowingSampler)
    return node_module


def pose_conditioned(core):
    """`core` that also puts the pose window it reads (`length` frames from the moved-back
    offset), VAE-encoded behind the reference latent it trims, into the conditioning as
    pose_video_latent, and records how long the pose it was handed is."""

    class PoseConditioned(core):
        @classmethod
        def EXECUTE_NORMALIZED(cls, **kwargs):
            output = core.EXECUTE_NORMALIZED(**kwargs)
            positive, negative, latent, trim_latent, trim_image, offset = output.args
            length, pose_video, vae = kwargs["length"], kwargs["pose_video"], kwargs["vae"]
            window = pose_video[offset - length:offset]
            assert window.shape[0] == length, "the pose must reach the end of every chunk"
            encoded = vae.encode(window)
            reference = torch.zeros(*encoded.shape[:2], trim_latent, *encoded.shape[3:])
            values = {"pose_video_latent": torch.cat((reference, encoded), dim=2)}
            Calls.animate[-1]["pose_in"] = pose_video.shape[0]
            positive = [[c[0], {**c[1], **values}] for c in positive]
            return type(output)(positive, negative, latent, trim_latent, trim_image, offset)

    return PoseConditioned


@pytest.fixture
def animate_aligned(aligned, monkeypatch):
    """`aligned`, with both Animate fakes pose-conditioned."""
    mappings = sys.modules["nodes"].NODE_CLASS_MAPPINGS
    monkeypatch.setitem(mappings, "WanAnimateToVideo", pose_conditioned(FakeWanAnimateToVideo))
    monkeypatch.setitem(mappings, "WanAnimate2ToVideo", pose_conditioned(FakeWanAnimate2ToVideo))
    return aligned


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
    kwargs = dict(
        model=FakeModel(),
        positive=[["pos", {}]],
        negative=[["neg", {}]],
        vae=FakeVAE(),
        reference_image=torch.zeros(1, 64, 32, 3),
        pose_video=torch.arange(pose_frames, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 64, 32, 3).contiguous(),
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
        kwargs["pose_video_mask"] = kwargs["pose_video"].clone() + (1.0 if replacement_mode else 0.0)
        kwargs["reference_image_mask"] = reference_mask(replacement_mode)
    kwargs.update(overrides)
    return getattr(module, node)().generate(**kwargs)
