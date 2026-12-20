"""AnimateAdapter: what one core conditioning node needs from the long-video chunk loop
(pipelines/long_video.py). The class attributes and hooks default to the Wan Animate contract
(WanAnimateToVideo, WanAnimate2ToVideo); a node with another contract overrides them. A subclass
per core node lives in its model package and registers itself in the "animate" family under
ANIMATE_NODE.
"""

from .core_nodes import clip_vision_encode_official

# how core's WanAnimateToVideo and WanAnimate2ToVideo resize the reference and the pose video for
# the VAE (comfy_extras/nodes_wan.py: common_upscale, center crop)
ANIMATE_RESIZE = "area"
# the key of the SAMPLER_SAMPLE wrapper set_while_sampling installs
WHILE_SAMPLING = "bcvideonodes_while_sampling"
# the key of the SAMPLER_SAMPLE wrapper hook_while_sampling installs
HOOKS_WHILE_SAMPLING = "bcvideonodes_hooks_while_sampling"
_UNSET = object()  # an attribute the module did not hold of its own


def set_while_sampling(patched, objects):
    """Sets ``objects`` ({dotted name under the model: object}, the names core's object patches
    take) on the model of the patcher ``patched`` while it samples, and takes them off after: a
    SAMPLER_SAMPLE wrapper on ``patched``, around each sampling call, which puts back an attribute
    the module held of its own and deletes one it did not, so its class's method shows again.
    With core's multigpu clones they go on every device's model, as their copied object patches
    would.

    Not core's object patch: for a method, its replacement holds the module it is set on, and the
    restore core does later sets the module's own bound method on it, so either way the module is
    left in a reference cycle. Once ComfyUI drops the model, the module outlives it with its
    weights, in VRAM or RAM, after ComfyUI's record of the loaded model is gone, until Python's
    garbage collector runs (tests/unit/models/test_animate_model_record.py)."""
    import comfy.patcher_extension
    import comfy.utils

    def while_sampling(executor, guider, *args, **kwargs):
        # the patchers the guider samples with: {device: patcher} under multigpu, else its own
        patchers = guider.model_options.get("multigpu_clones", {None: guider.model_patcher}).values()
        held = []
        try:
            for patcher in patchers:
                for name, value in objects.items():
                    module, attribute = comfy.utils.resolve_attr(patcher.model, name)
                    held.append((module, attribute, vars(module).get(attribute, _UNSET)))
                    setattr(module, attribute, value)
            return executor(guider, *args, **kwargs)
        finally:
            for module, attribute, before in reversed(held):
                if before is _UNSET:
                    delattr(module, attribute)
                else:
                    setattr(module, attribute, before)

    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, WHILE_SAMPLING, while_sampling)


def hook_while_sampling(patched, hooks):
    """Registers ``hooks`` ({dotted name of a module under the model: a torch forward hook}) on the
    model of the patcher ``patched`` while it samples, and removes them after: a SAMPLER_SAMPLE
    wrapper on ``patched``, around each sampling call, as set_while_sampling's (on every device's
    model with core's multigpu clones). For a child module, which set_while_sampling cannot swap
    (nn.Module keeps it apart from its attributes)."""
    import comfy.patcher_extension
    import comfy.utils

    def while_sampling(executor, guider, *args, **kwargs):
        patchers = guider.model_options.get("multigpu_clones", {None: guider.model_patcher}).values()
        handles = []
        try:
            for patcher in patchers:
                for name, hook in hooks.items():
                    handles.append(comfy.utils.get_attr(patcher.model, name).register_forward_hook(hook))
            return executor(guider, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()

    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, HOOKS_WHILE_SAMPLING, while_sampling)


def check_pose_percents(start, end):
    """Raises when the pose conditioning would start after it ends."""
    if start > end:
        raise ValueError("pose_start_percent ({}) must not be greater than pose_end_percent ({}).".format(start, end))


def mask_window(mask, first, length, height, width):
    """Frames ``first`` .. ``first + length`` of the mask video ``mask`` [T, H, W] (a single frame,
    [1, H, W] or [H, W], is repeated) resized to ``height`` x ``width`` as core resizes a mask
    (nearest-exact, center crop), [length, height, width]; the frames past its end are 1. None when
    a mask video ends before ``first``."""
    import comfy.utils
    import torch

    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.shape[0] == 1:
        mask = mask.expand(length, -1, -1)
    elif mask.shape[0] > first:
        mask = mask[first:first + length]
    else:
        return None
    mask = comfy.utils.common_upscale(mask.unsqueeze(1).float(), width, height, "nearest-exact", "center").squeeze(1)
    frames = torch.ones((length, height, width), dtype=mask.dtype, device=mask.device)
    frames[:mask.shape[0]] = mask
    return frames


def core_frame(image, width, height, upscale_method):
    """The first frame of ``image`` [B, H, W, C] as a core conditioning node resizes it for the VAE:
    center-cropped to the ``width`` x ``height`` aspect and resized with ``upscale_method``
    (comfy/utils.py common_upscale), [1, height, width, C]. The official pipelines CLIP-encode the
    frame the VAE gets, so the samplers' official CLIP encodes start from this."""
    import comfy.utils

    return comfy.utils.common_upscale(image[:1].movedim(-1, 1), width, height, upscale_method, "center").movedim(1, -1)


class AnimateAdapter:
    """The hooks of one core conditioning node, for one run: the loop creates an instance per
    generate call, so per-run state set in ``prepare`` lives on it.

    The per-chunk hooks see the chunk as the core node sees it: ``offset`` is the
    video_frame_offset of its call and ``animate_inputs`` the inputs it gets. On a chunk that
    reads past the end of a held video those are the chunk's window of the videos it seeks and
    the offset into that window (pipelines/long_video.py), so a hook indexes what it is handed."""

    ANIMATE_NODE = ""  # the core node id it adapts, and its registry name
    # the fewest outputs the core node must return, and what to tell the user when it returns fewer
    OUTPUTS = 6  # positive, negative, latent, trim_latent, trim_image, video_frame_offset
    UPDATE_HINT = "Update ComfyUI: this node needs the {} that returns trim_latent / trim_image / video_frame_offset."
    # the videos the core node seeks by video_frame_offset: extended past their end up to the
    # last frame the plan samples, as the tail_padding widget says (libs/video.TAIL_PADDING)
    # ("pose_video" is the loop's own input, the rest pass through)
    HELD_VIDEOS = ("pose_video", "face_video", "background_video")
    # the other videos the core node seeks by video_frame_offset, never extended: a chunk that
    # reads past the end of a held video gets them cut to its window with the held ones
    SEEKED_VIDEOS = ()
    # (a held video, a mask the core node gets too) or None: with both connected the loop paints
    # the video black wherever the mask is above 0 (libs/mask.painted_black), a chunk's window at a
    # time, the mask's window taken as the video's (held alike; a single frame repeated over it)
    PAINTED = None
    # True while the loop samples chunk 1 of a run whose plain_first_chunk says so: the hooks then
    # build the conditioning of a plain first chunk, without the run's experimental additions
    plain_chunk = False

    def __init__(self, node_name, last_chunk):
        self.node_name = node_name  # the node's class name, for the log lines
        self.last_chunk = last_chunk  # the last_chunk widget (libs/chunking.LAST_CHUNK), for the log lines

    def prepare(self, animate_cls, animate_inputs, reference_image, width, height, frames_per_chunk):
        """Validate / normalize the pass-through inputs before the loop and
        return how many frames of the anchor the core node keeps (its last
        ones): the loop seeds every chained chunk with just those output frames,
        and trims back off what they decode to (the overlap).
        Inputs that are the node's own (not the core node's) are popped here."""
        raise NotImplementedError

    def reference(self, reference_image, width, height):
        """The reference as this model's official code prepares it before the core node resizes it
        to ``width`` x ``height`` (and before encode_reference_clip). Default: unchanged, core
        centre-crops it."""
        return reference_image

    def encode_reference_clip(self, clip_vision, animate_inputs, reference_image, width, height):
        """The reference's clip_vision_output as official Wan Animate (Wan2.2 wan/animate.py) and
        Wan Animate 2 (pipelines/wan_animate_2_pipeline.py) encode it: the reference the VAE gets,
        here as core crops and resizes it (core_frame), through clip_vision_encode_official."""
        image = core_frame(reference_image, width, height, ANIMATE_RESIZE)
        animate_inputs["clip_vision_output"] = clip_vision_encode_official(clip_vision, image)

    def before_chunks(self, vae, width, height):
        """Called once after ``prepare``, before the first chunk, with the run's VAE and generation size."""
        return None

    def plain_first_chunk(self):
        """True: chunk 1 runs without the run's experimental additions (``plain_chunk`` set, patch_model
        applied only after it), every later chunk with them. Default: False."""
        return False

    def check_videos(self, pose_video, animate_inputs):
        """Checks between the pass-through videos, before any is held. Raises on a mismatch."""
        return None

    def patch_model(self, patched, animate_inputs):
        """Model-level patches applied once per run, after ModelSamplingSD3, on `patched`: the
        run's own clone (ModelSamplingSD3's), patched in place and returned, never cloned again.
        ComfyUI's record of a loaded model (model_management.LoadedModel) follows a sampling
        patcher that dies to its parent. An interrupt leaves the patcher to the garbage collector
        (its traceback holds the sampler's frames), and a second clone would make that parent a
        temporary that dies in the same collection: the record is lost, and every later model
        load warns "memory leak with model ..." and runs a full garbage collection. A method of
        the model is replaced through set_while_sampling, never as an object patch."""
        return patched

    def continuation(self, anchor, offset):
        """The core-node inputs that chain a chunk to the one before: the previous decoded
        frames (None on the first chunk) and the chunk's video_frame_offset."""
        return {"continue_motion": anchor, "video_frame_offset": offset}

    def chunk_inputs(self, index, offset, anchor, pose_video, animate_inputs):
        """Core-node inputs that change per chunk beyond the continuation and
        length; merged over the pass-through inputs."""
        return {}

    def unpack(self, outputs, anchor):
        """The core node's outputs as (positive, negative, latent, trim_latent, trim_image,
        video_frame_offset): the latent frames to drop after sampling, the decoded frames to
        drop after decoding, and the offset of the next chunk."""
        return tuple(outputs[:self.OUTPUTS])

    def after_animate(self, positive, negative, trim_image, length, offset, animate_inputs):
        """Repairs on the core node's conditioning before it is sampled.
        ``offset`` is the video_frame_offset the core node was called with."""
        return None

    def anchor_region(self, first, length, height, width, animate_inputs):
        """Where the colour anchor (the samplers' color_anchor_strength) measures and corrects a
        chunk: [length, height, width] weights in 0..1 for its ``length`` decoded frames, which show
        driving frames ``first`` onwards, or None for the whole frame. Only the character where the
        core node takes the background from the source again every chunk (replacement mode)."""
        return None

    def after_chunk(self, index):
        """Called once per chunk after it is sampled and decoded; ``index`` counts the chunks from 0."""
        return None

    def after_run(self):
        """Called once when the run ends, also after an error or an interrupt: frees what the run held."""
        return None
