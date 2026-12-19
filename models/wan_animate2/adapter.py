"""WanAnimate2ToVideo (Wan Animate 2) in the long-video loop: the overlap is the node's
CONTINUE_MOTION_FRAMES, attn_log_scale installs the seed-frame attention bias and
fused_self_attention the fused generation self-attention (attention.py), reuse_pose_cache swaps core's WanAnimate2Cache
for one whose host buffers every chunk of the run reuses (pose_cache.py), and clip_vision encodes the reference's CLIP
vision once per run and the pose CLIP vision per chunk, both as official does (clip_vision_encode_official on the frame
the VAE gets)."""

import logging

from ..common.animate import ANIMATE_RESIZE, AnimateAdapter, check_pose_percents, core_frame, set_while_sampling
from ..common.core_nodes import clip_vision_encode_official, node_class
from .attention import (CORE, SAGE, AttentionCounts, by_path, fused_forward_gen, lse_kernels, refusals,
                        seed_frame_attention_bias)
from .pose_cache import reusing_pose_cache

BLOCKS = "diffusion_model.blocks"  # core's WanAnimate2Model blocks, whose self_attn.forward_gen fused_self_attention replaces
POSE_CACHE = "animate2_cache"  # where core's WanAnimate2Cache puts its PoseBranchCache in the transformer options


def continue_motion_frames(animate_cls):
    """The frames of continue_motion the core node keeps: its CONTINUE_MOTION_FRAMES, 1 when it has none."""
    return int(getattr(animate_cls, "CONTINUE_MOTION_FRAMES", 1))


class WanAnimate2Adapter(AnimateAdapter):
    ANIMATE_NODE = "WanAnimate2ToVideo"
    _reuse_cache = False  # the reuse_pose_cache widget, which prepare reads
    _pose_cache = None  # the reusing cache patch_model installed, freed by after_run

    def prepare(self, animate_cls, animate_inputs, reference_image, width, height, frames_per_chunk):
        check_pose_percents(animate_inputs["pose_start_percent"], animate_inputs["pose_end_percent"])
        self._log_scale = float(animate_inputs.pop("attn_log_scale", -1.3))
        self._fused = bool(animate_inputs.pop("fused_self_attention", False))
        self._reuse_cache = bool(animate_inputs.pop("reuse_pose_cache", False))
        self._counts = AttentionCounts()  # the calls the bias and the fused blocks ran, logged after every chunk
        self._clip_vision = animate_inputs.pop("clip_vision")
        self._width, self._height = width, height  # the size core resizes the pose frame to, which chunk_inputs encodes
        self.encode_reference_clip(self._clip_vision, animate_inputs, reference_image, width, height)
        # The node keeps the last CONTINUE_MOTION_FRAMES frames of continue_motion.
        # Read from the class so a core change is picked up.
        return continue_motion_frames(animate_cls)

    def patch_model(self, patched, animate_inputs):
        options = patched.model_options.setdefault("transformer_options", {})
        # the override another node installed earlier: it keeps every call the bias is not for, and
        # its attend_with_lse (BCNodes' Patch Sage Attention) runs the key groups
        inner = options.get("optimized_attention_override")
        if self._log_scale != 0.0:
            options["optimized_attention_override"] = seed_frame_attention_bias(self._log_scale, inner, self._counts)
            logging.info("[%s] attn_log_scale %.2f on the seed frame (official distilled config: -1.3).", self.node_name, self._log_scale)
        if self._fused:
            kernels = lse_kernels(inner)
            blocks = len(patched.get_model_object(BLOCKS))
            fused = {}
            for i in range(blocks):
                name = "{}.{}.self_attn".format(BLOCKS, i)
                original = patched.get_model_object(name + ".forward_gen")
                fused[name + ".forward_gen"] = fused_forward_gen(
                    patched.get_model_object(name), original, self._log_scale, kernels, self._counts)
            set_while_sampling(patched, fused)
            logging.info("[%s] fused self-attention on %d blocks: the gen keys and the pose frames as two calls, combined "
                         "by their LSE, in place of core's per-frame loop.", self.node_name, blocks)
        if self._reuse_cache:
            self._pose_cache = self._reusing_cache(patched, options)
        return patched

    def _reusing_cache(self, patched, options):
        """Core's PoseBranchCache in `options` swapped for one whose host buffers every chunk reuses, recycled at the
        end of each chunk's sampling (ON_CLEANUP, where core's node frees its cache); None, with a warning, when the
        model carries no core cache on the CPU."""
        import comfy.ldm.wan.model_animate2
        import comfy.patcher_extension

        cache = options.get(POSE_CACHE)
        if type(cache) is not comfy.ldm.wan.model_animate2.PoseBranchCache:
            logging.warning("[%s] reuse_pose_cache is on, but the model carries no WanAnimate2Cache (%s): there is no pose "
                            "cache to reuse. Add core's WanAnimate2Cache (device cpu) before the sampler, or turn "
                            "reuse_pose_cache off.", self.node_name, "none" if cache is None else type(cache).__name__)
            return None
        if cache.store_device.type != "cpu":
            logging.warning("[%s] reuse_pose_cache is on, but WanAnimate2Cache keeps the cache on %s: it never reaches host "
                            "memory, there is nothing to reuse. Set its device to cpu, or turn reuse_pose_cache off.",
                            self.node_name, cache.store_device)
            return None
        reusing = reusing_pose_cache(cache.store_device, cache.dtype)
        options[POSE_CACHE] = reusing
        patched.add_callback(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, lambda _patcher: reusing.recycle())
        logging.info("[%s] reuse_pose_cache: the pose cache (%s) is written to host buffers pinned once and reused by "
                     "every chunk, its copies off the compute stream.", self.node_name, cache.dtype)
        return reusing

    def after_run(self):
        if self._pose_cache is not None:
            self._pose_cache.free()
            self._pose_cache = None

    def after_chunk(self, index):
        counts, chunk = self._counts, index + 1
        biased = sum(counts.biased.values())
        logging.info("[%s] attn_log_scale %.2f applied to %d attention calls in chunk %d%s.", self.node_name, self._log_scale,
                     biased, chunk, " ({})".format(by_path(counts.biased)) if biased else "")
        if self._fused:
            logging.info("[%s] fused self-attention: %d block calls in chunk %d (%s).", self.node_name,
                         sum(counts.fused.values()), chunk, by_path(counts.fused))
        if counts.fused.get(CORE):
            logging.warning("[%s] fused self-attention: %d block calls in chunk %d ran core's per-frame loop, no kernel "
                            "took them (%s).", self.node_name, counts.fused[CORE], chunk, refusals(counts.refused))
        if counts.refused.get(SAGE):
            logging.warning("[%s] SageAttention did not take %d attention calls in chunk %d (%s); they ran the next path "
                            "(a biased call core's masked SDPA, a fused block flash, else core's loop).", self.node_name,
                            sum(counts.refused[SAGE].values()), chunk,
                            refusals({SAGE: counts.refused[SAGE]}))
        if self._log_scale != 0.0 and biased == 0:
            logging.warning("[%s] attn_log_scale %.2f matched no attention call in chunk %d: the seed-frame bias was not applied. "
                            "The model is not Wan Animate 2, core changed its attention shapes, or an attention patch "
                            "that installs itself on top during sampling (core's block-sparse attention does) took these calls; "
                            "set attn_log_scale to 0 to run without the bias.", self.node_name, self._log_scale, chunk)
        counts.reset()

    def chunk_inputs(self, index, offset, anchor, pose_video, animate_inputs):
        # the core node moves the offset back by the seed frame before it reads the pose video; official
        # CLIP-encodes that same first frame as the VAE gets it (pipelines/wan_animate_2_pipeline.py:
        # conditioning_pixel_values[0, :, 0]), here as core crops and resizes it
        seed = 0 if anchor is None else min(int(anchor.shape[0]), continue_motion_frames(node_class(self.ANIMATE_NODE)))
        first = min(max(0, offset - seed), int(pose_video.shape[0]) - 1)
        frame = core_frame(pose_video[first:first + 1], self._width, self._height, ANIMATE_RESIZE)
        return {"clip_vision_output_pose": clip_vision_encode_official(self._clip_vision, frame)}
