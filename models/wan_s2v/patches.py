"""The pack's per-model patches of a core WAN22_S2V model, in place on the patcher it is handed (a
sampler's one clone, or the model the S2V loader just loaded), never a change to core's classes: the
model's methods it replaces, set while the patcher samples (models/common/while_sampling.py, never
core's object patch of a method), an object patch (image_to_video) and a DIFFUSION_MODEL wrapper.

- I2V trunk: core's WAN22_S2V.__init__ skips WAN21.__init__ (comfy/model_base.py:1880), so the
  model has no `image_to_video`, which WAN21.concat_cond reads for a 36-channel trunk run without
  a start image. An object patch sets it, as WAN21 sets it for an I2V model (a bool, which core's
  restore deletes again: no reference cycle).
- The audio gate: core's AudioInjector_WAN.forward adds every injector's residual to every token at
  its `scale`, which core never passes (comfy/ldm/wan/model.py:1203, called at :1443). The gate a
  conditioning sets as the model cond GATE ([batch, latents, token rows, token columns]: the
  inject scale) is handed to core's own forward as that `scale`, one value per token, so the residual is added gated: x + residual * gate. The DIFFUSION_MODEL
  wrapper takes the gate off the model call and hands it, with the model, to the injector's
  replacement for the duration of the call (a per-thread slot: one model call per thread).
- The FramePack RoPE fix: core's FramePackMotioner puts the 4 compressed 4x motion tokens at
  temporal positions -19, -18, -17, -16 (rope_encode(4, ..., t_start=-19),
  comfy/ldm/wan/model.py:1283); the official Wan2.2 code spreads them over the 16 oldest motion
  latents they cover: -19, -14, -9, -4 (motioner.py, s2v_utils.py), which is
  rope_encode(16, ..., t_start=-19, steps_t=4) (libs/av_timing.FRAMEPACK_4X_ROPE). The 2x and 4x
  tokens' spatial positions: core spreads them as floats over the latent's token grid
  (linspace(0, n - 1, steps)), the official code truncates those to whole positions
  (rope_precompute: np.linspace(...).astype(int); CoInteract's alike). The replaced forward runs
  core's own forward with those calls rewritten: the 4x call's temporal arguments, and the 2x and 4x
  calls' rope read off the whole grid at the official positions. On by default; the pod harness's
  A/B switch framepack_rope gives `temporal` (core's spatial positions) or `core` (no fix).
- Bernini's context tokens and the timestep layout: core's S2V forward_orig ignores
  BerniniConditioning's context latents, whose rope core's _forward still adds (core fails on
  them), and lays its timesteps out in spans that give some video tokens timestep 0 at some sizes
  (in_context.core_misplaces). The replaced forward_orig runs core's own forward_orig; on a
  call with context latents, or one core's spans misplace, with the video's rope and a dit replace
  patch on every block that joins their tokens as core's WanModel joins them and gives every token
  its own timestep (in_context.ContextTokens), the call's tokens on this thread's slot while it
  runs. The replaced head runs core's head at those timesteps on such a call, core's own
  otherwise. The pod harness's A/B switch timestep_layout `core` keeps core's spans without
  context latents.
- The latents the patch embedding embeds beside the video: the same replacement first checks the
  reference latent and the context latents against the trunk's channels (in_context.check_embedded):
  an I2V trunk takes neither, and core's conv would fail on the reference with a channel mismatch.
- The official audio history: core's causal audio encoder reads a chunk's audio window as it is, so
  its audio latent i ends at bucket 4i of the window (comfy/ldm/wan/model.py:1369-1370); the
  official model (Wan2.2 model_s2v.py:683-694, CoInteract wan_video_dit_s2v.py:1135-1141) puts 73
  copies of the window's first bucket before it, the audio of the 73 motion frames, and drops the
  first 19 encoded latents, so latent i ends at bucket 4i + 3 and reads buckets 4i - 5 .. 4i + 3 of
  the window, the first bucket standing in for those before it. The replaced encoder forward does
  the same around core's own forward. On by default; the pod harness's A/B switch
  audio_prefix false keeps core's encoder.

Every patched function resolves the module it runs on at call time (from the model the wrapper or
core hands it), never at patch time: core may apply the patches to a reloaded copy of the model.
"""
import threading
from collections.abc import Callable

import numpy as np

from ...libs.av_timing import FRAMEPACK_4X_ROPE
from ..common.while_sampling import set_while_sampling
from .in_context import ContextTokens, check_embedded, core_misplaces

# the model cond the audio gate travels in: [batch, latents, token rows, token columns]
GATE = "bcv_audio_gate"
# the DIFFUSION_MODEL wrapper's key; a model that has it is patched
WRAPPER_KEY = "bcvideonodes_s2v"
INJECTOR_FORWARD = "diffusion_model.audio_injector.forward"
AUDIO_ENCODER_FORWARD = "diffusion_model.casual_audio_encoder.forward"
FRAMEPACK_FORWARD = "diffusion_model.frame_packer.forward"
CONTEXT_FORWARD = "diffusion_model.forward_orig"
HEAD_FORWARD = "diffusion_model.head.forward"
IMAGE_TO_VIDEO = "image_to_video"
# the official motion buffer: 73 frames, encoded to 19 latents (Wan2.2 speech2video.py motion_frames, model_s2v.py
# cal_audio_emb motion_frames=[73, 19]); the audio history puts the window's first bucket 73 times before it and
# drops the 19 latents they encode to
MOTION_FRAMES = 73
MOTION_LATENTS = 19
# core's own FramePack 4x call (comfy/ldm/wan/model.py:1283): rope_encode(4, ..., t_start=-19)
_CORE_4X = {"t": 4, "t_start": FRAMEPACK_4X_ROPE["t_start"]}

OFFICIAL = "official"
TEMPORAL = "temporal"
CORE = "core"

# the model call in progress on this thread: current = (the diffusion model, the per-token gate or None);
# context = its Bernini context tokens (in_context.ContextTokens) while core's forward_orig runs with them
_call = threading.local()


def token_gate(gate, x, patch_size):
    """The gate cond [batch, latents, token rows, token columns] as core's injector scale
    [batch, tokens, 1] for the latent `x` [batch, channels, latents, height, width] patchified by
    `patch_size` (core pads the latent up to whole patches first)."""
    grid = tuple(-(-size // patch) for size, patch in zip(x.shape[2:], patch_size))
    if tuple(gate.shape[1:]) != grid or gate.shape[0] != x.shape[0]:
        raise ValueError(f"The audio gate is {tuple(gate.shape)} but the model samples {x.shape[0]} x {grid} (latents x token "
                         "grid): the conditioning was made for another chunk length or size.")
    return gate.reshape(gate.shape[0], -1, 1).to(x.dtype)


def _gated_model_call(executor, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kwargs):
    """The DIFFUSION_MODEL wrapper: the gate off the call, onto this thread's slot while it runs."""
    gate = kwargs.pop(GATE, None)
    model = executor.class_obj
    outer = getattr(_call, "current", None)
    _call.current = (model, None if gate is None else token_gate(gate, x, model.patch_size))
    try:
        return executor(x, timestep, context, clip_fea, time_dim_concat, transformer_options, **kwargs)
    finally:
        _call.current = outer


def _current(part):
    """The model call in progress on this thread, for the replacement of `part`."""
    current = getattr(_call, "current", None)
    if current is None:
        raise RuntimeError(f"The S2V {part} ran outside the model's forward (something called forward_orig directly), where the "
                           "pack's S2V patches cannot reach it: sample through the model's own forward.")
    return current


def _gated_injector(x, block_id, audio_emb, audio_emb_global, seq_len, scale=1.0):
    """The audio injector's replacement: core's forward, the gate of the call in progress as its scale."""
    model, gate = _current("audio injector")
    injector = model.audio_injector
    return type(injector).forward(injector, x, block_id, audio_emb, audio_emb_global, seq_len, scale=scale if gate is None else gate)


def _prefixed_audio_encoder(features):
    """The audio encoder's replacement, the official audio history (model_s2v.py cal_audio_emb): the
    window `features` [batch, layers, dim, buckets] with its first bucket MOTION_FRAMES times before
    it, core's encoder on the joined window, the first MOTION_LATENTS latents (the prefix's) dropped
    from both outputs (core's forward_orig takes two: the global and the local embedding)."""
    import torch

    model, _ = _current("audio encoder")
    encoder = model.casual_audio_encoder
    joined = torch.cat([features[..., :1].expand(*features.shape[:-1], MOTION_FRAMES), features], dim=-1)
    return tuple(part[:, MOTION_LATENTS:] for part in type(encoder).forward(encoder, joined))


def _context_forward_orig(x, t, context, context_latents=None, **kwargs):
    """forward_orig's replacement (timestep_layout official): the reference and context latents
    checked against the trunk (in_context.check_embedded), then core's own forward_orig; with
    Bernini context latents, or where core's timestep spans misplace a video token, on the video's
    rope with the context tokens joined and every token at its own timestep (in_context.ContextTokens)."""
    return _forward_orig(x, t, context, context_latents, kwargs, official_layout=True)


def _core_layout_forward_orig(x, t, context, context_latents=None, **kwargs):
    """forward_orig's replacement for the pod arm timestep_layout core: as _context_forward_orig, but
    without context latents core's forward_orig at core's own timestep spans."""
    return _forward_orig(x, t, context, context_latents, kwargs, official_layout=False)


def _forward_orig(x, t, context, context_latents, kwargs, official_layout):
    model, _ = _current("forward_orig")
    reference = kwargs.get("reference_latent")
    check_embedded(model, reference, context_latents or ())
    if not context_latents and not (official_layout and t.ndim == 1
                                    and core_misplaces(model, x, reference, kwargs.get("reference_motion"))):
        return type(model).forward_orig(model, x, t, context, **kwargs)
    options = kwargs.get("transformer_options", {})
    tokens = ContextTokens(model, x, t, context_latents or (), kwargs["freqs"], options)
    kwargs["freqs"], kwargs["transformer_options"] = tokens.video_freqs, tokens.options(options)
    outer, _call.context = getattr(_call, "context", None), tokens
    try:
        return type(model).forward_orig(model, x, t, context, **kwargs)
    finally:
        _call.context = outer


def _context_head(x, e):
    """The head's replacement: core's head, at the joined sequence's timesteps on a call with context tokens."""
    model, _ = _current("head")
    tokens = getattr(_call, "context", None)
    head = model.head
    return type(head).forward(head, x, e if tokens is None else tokens.embedding)


def _official_positions(size, steps, patch):
    """The official whole positions of `steps` tokens over a latent side of `size` in patches of
    `patch`: rope_precompute's np.linspace(0, size // patch - 1, steps).astype(int) (Wan2.2
    s2v_utils.py; CoInteract wan_video_dit_s2v.py)."""
    return np.linspace(0, size // patch - 1, steps).astype(int).tolist()


class _FramePackRope:
    """The rope embedder FramePackMotioner.forward is handed: its 4x call's temporal positions
    rewritten to the official ones and, with `spatial`, its 2x and 4x calls' spatial positions (the
    calls given steps_h / steps_w) to the official whole ones: core's rope of the whole token grid,
    the official rows and columns picked. Every other call is the model's own."""

    def __init__(self, model, spatial):
        self._model, self._spatial = model, spatial
        self.temporal_placed = False  # the 4x tokens got the official temporal positions (rewritten, or core passes them)
        self.spatial_placed = 0  # the calls whose spatial positions were rewritten

    def __getattr__(self, name):
        return getattr(self._model, name)

    def rope_encode(self, t, h, w, t_start=0, steps_t=None, steps_h=None, steps_w=None, **kwargs):
        model = self._model
        if t == _CORE_4X["t"] and t_start == _CORE_4X["t_start"] and steps_t is None:
            t, steps_t = FRAMEPACK_4X_ROPE["t"], FRAMEPACK_4X_ROPE["steps_t"]
        if (t, t_start, steps_t) == (FRAMEPACK_4X_ROPE["t"], FRAMEPACK_4X_ROPE["t_start"], FRAMEPACK_4X_ROPE["steps_t"]):
            self.temporal_placed = True
        if not self._spatial or (steps_h is None and steps_w is None):
            return model.rope_encode(t, h, w, t_start=t_start, steps_t=steps_t, steps_h=steps_h, steps_w=steps_w, **kwargs)
        self.spatial_placed += 1
        _, patch_h, patch_w = model.patch_size
        rows, columns = (h + patch_h // 2) // patch_h, (w + patch_w // 2) // patch_w  # rope_encode's whole grid
        rows_at = range(rows) if steps_h is None else _official_positions(h, steps_h, patch_h)
        columns_at = range(columns) if steps_w is None else _official_positions(w, steps_w, patch_w)
        grid = model.rope_encode(t, h, w, t_start=t_start, steps_t=steps_t, **kwargs).unflatten(1, (-1, rows, columns))
        return grid[:, :, list(rows_at)][:, :, :, list(columns_at)].flatten(1, 3)


def _framepack(motion_latents, rope_embedder, add_last_motion, spatial):
    """Core's FramePackMotioner.forward with the official positions (_FramePackRope). Core calls the
    packer as frame_packer(reference_motion, self): `rope_embedder` is the model it belongs to."""
    packer = rope_embedder.frame_packer
    rope = _FramePackRope(rope_embedder, spatial)
    out = type(packer).forward(packer, motion_latents, rope, add_last_motion)
    if not rope.temporal_placed or (spatial and rope.spatial_placed != 2):
        raise RuntimeError("The FramePack RoPE fix: core's FramePackMotioner no longer encodes its motion tokens as the pack "
                           "expects (the 4x tokens as rope_encode(4, ..., t_start=-19), the 2x and 4x calls with steps_h and "
                           "steps_w). Update ComfyUI-BCVideoNodes.")
    return out


def _framepack_forward(motion_latents, rope_embedder, add_last_motion=2):
    """The frame packer's replacement (framepack_rope official): the official temporal and spatial positions."""
    return _framepack(motion_latents, rope_embedder, add_last_motion, spatial=True)


def _framepack_temporal_forward(motion_latents, rope_embedder, add_last_motion=2):
    """The frame packer's replacement for the pod arm framepack_rope temporal: the official temporal
    positions, core's fractional spatial ones."""
    return _framepack(motion_latents, rope_embedder, add_last_motion, spatial=False)


# the replacement of each switch value (the values are these keys); None: none (core's own).
# framepack_rope: the FramePack RoPE positions: official (temporal and spatial), the official temporal ones with
# core's spatial ones, core's (the last two: pod harness arms, nodes/ab.py)
_FRAMEPACK_PATCHES = {OFFICIAL: _framepack_forward, TEMPORAL: _framepack_temporal_forward, CORE: None}
# timestep_layout: the timesteps without context latents: every token its own where core's spans misplace one
# (official), or core's spans (a pod harness arm)
_FORWARD_PATCHES = {OFFICIAL: _context_forward_orig, CORE: _core_layout_forward_orig}


def _patch_of(name, value, patches):
    if value not in patches:
        raise ValueError(f"{name} must be one of {', '.join(patches)}, got {value!r}.")
    return patches[value]


def is_patched(patcher):
    """True when `patcher` carries the pack's S2V patches."""
    import comfy.patcher_extension

    return bool(patcher.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY))


def s2v_patched(patcher, framepack_rope=None, timestep_layout=None, audio_prefix=None):
    """`patcher` (a core WAN22_S2V model) patched in place and returned, with the pack's S2V patches:
    image_to_video on a trunk wider than 16 channels, the audio gate and Bernini's context tokens,
    once; the FramePack RoPE positions (_FRAMEPACK_PATCHES), the timestep layout (_FORWARD_PATCHES) and
    the official audio history (True; False: core's audio encoder as it is, a pod harness arm) as
    given, or None: the model's own choice when it is patched already, official when it is patched here
    first. In place, never on a clone of its own: a sampler hands it its one clone of the model it was
    handed (CLAUDE.md, Coding style), the S2V loader the model it has just loaded."""
    import comfy.model_base
    import comfy.patcher_extension

    if not isinstance(patcher.model, comfy.model_base.WAN22_S2V):
        raise ValueError(f"The model is {type(patcher.model).__name__}, not a Wan S2V model: load it with Wan S2V Model Loader "
                         "(a trunk and the S2V module, or a full S2V file).")
    replaced: dict[str, Callable | None] = {}  # set while the patcher samples, over what it carries; None takes one off (core's own)
    if not is_patched(patcher):
        if patcher.model.model_config.unet_config.get("in_dim", 16) > 16:
            patcher.add_object_patch(IMAGE_TO_VIDEO, True)
        patcher.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _gated_model_call)
        replaced = {INJECTOR_FORWARD: _gated_injector, HEAD_FORWARD: _context_head}
        framepack_rope, timestep_layout = framepack_rope or OFFICIAL, timestep_layout or OFFICIAL
        audio_prefix = True if audio_prefix is None else audio_prefix
    if framepack_rope is not None:
        replaced[FRAMEPACK_FORWARD] = _patch_of("framepack_rope", framepack_rope, _FRAMEPACK_PATCHES)
    if timestep_layout is not None:
        replaced[CONTEXT_FORWARD] = _patch_of("timestep_layout", timestep_layout, _FORWARD_PATCHES)
    if audio_prefix is not None:
        replaced[AUDIO_ENCODER_FORWARD] = _prefixed_audio_encoder if audio_prefix else None
    set_while_sampling(patcher, replaced)
    return patcher
