"""The pack's per-model patches of a core WAN22_S2V model: ModelPatcher object patches and a
DIFFUSION_MODEL wrapper on a clone, never a change to core's classes.

- I2V trunk: core's WAN22_S2V.__init__ skips WAN21.__init__ (comfy/model_base.py:1880), so the
  model has no `image_to_video`, which WAN21.concat_cond reads for a 36-channel trunk run without
  a start image. An object patch sets it, as WAN21 sets it for an I2V model.
- The audio gate: core's AudioInjector_WAN.forward adds every injector's residual to every token at
  its `scale`, which core never passes (comfy/ldm/wan/model.py:1203, called at :1443). The gate a
  conditioning sets as the model cond GATE ([batch, latents, token rows, token columns]: the
  speaker masks times the inject scale) is handed to core's own forward as that `scale`, one
  value per token, so the residual is added gated: x + residual * gate. The DIFFUSION_MODEL
  wrapper takes the gate off the model call and hands it, with the model, to the injector's
  object patch for the duration of the call (a per-thread slot: one model call per thread).
- The FramePack RoPE fix: core's FramePackMotioner puts the 4 compressed 4x motion tokens at
  temporal positions -19, -18, -17, -16 (rope_encode(4, ..., t_start=-19),
  comfy/ldm/wan/model.py:1283); the official Wan2.2 code spreads them over the 16 oldest motion
  latents they cover: -19, -14, -9, -4 (motioner.py, s2v_utils.py), which is
  rope_encode(16, ..., t_start=-19, steps_t=4) (libs/av_timing.FRAMEPACK_4X_ROPE). The object
  patch runs core's own forward with that one call rewritten.
- Bernini's context tokens: core's S2V forward_orig ignores BerniniConditioning's context latents,
  whose rope core's _forward still adds (core fails on them). The object patch on forward_orig runs
  core's own forward_orig; on a call that has them, with the video's rope and a dit replace patch
  on every block that joins their tokens as core's WanModel joins them (in_context.ContextTokens),
  their call's tokens on this thread's slot while it runs. The head's object patch runs core's head
  at the joined sequence's timesteps on such a call, core's own otherwise.
- The latents the patch embedding embeds beside the video: the same object patch first checks the
  reference latent and the context latents against the trunk's channels (in_context.check_embedded):
  an I2V trunk takes neither, and core's conv would fail on the reference with a channel mismatch.

Every patched function resolves the module it runs on at call time (from the model the wrapper or
core hands it), never at patch time: core may apply the patches to a reloaded copy of the model.
"""
import threading

from ...libs.av_timing import FRAMEPACK_4X_ROPE
from .in_context import ContextTokens, check_embedded

# the model cond the audio gate travels in: [batch, latents, token rows, token columns]
GATE = "bcv_audio_gate"
# the DIFFUSION_MODEL wrapper's key; a model that has it is patched
WRAPPER_KEY = "bcvideonodes_s2v"
INJECTOR_FORWARD = "diffusion_model.audio_injector.forward"
FRAMEPACK_FORWARD = "diffusion_model.frame_packer.forward"
CONTEXT_FORWARD = "diffusion_model.forward_orig"
HEAD_FORWARD = "diffusion_model.head.forward"
IMAGE_TO_VIDEO = "image_to_video"
# core's own FramePack 4x call (comfy/ldm/wan/model.py:1283): rope_encode(4, ..., t_start=-19)
_CORE_4X = {"t": 4, "t_start": FRAMEPACK_4X_ROPE["t_start"]}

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
    """The model call in progress on this thread, for the object patch of `part`."""
    current = getattr(_call, "current", None)
    if current is None:
        raise RuntimeError(f"The S2V {part} ran outside the model's forward (something called forward_orig directly), where the "
                           "pack's S2V patches cannot reach it: sample through the model's own forward.")
    return current


def _gated_injector(x, block_id, audio_emb, audio_emb_global, seq_len, scale=1.0):
    """The audio injector's object patch: core's forward, the gate of the call in progress as its scale."""
    model, gate = _current("audio injector")
    injector = model.audio_injector
    return type(injector).forward(injector, x, block_id, audio_emb, audio_emb_global, seq_len, scale=scale if gate is None else gate)


def _context_forward_orig(x, t, context, context_latents=None, **kwargs):
    """forward_orig's object patch: the reference and context latents checked against the trunk
    (in_context.check_embedded), then core's own forward_orig; with Bernini context latents, on the
    video's rope and with their tokens joined at the blocks (in_context.ContextTokens)."""
    model, _ = _current("forward_orig")
    check_embedded(model, kwargs.get("reference_latent"), context_latents or ())
    if not context_latents:
        return type(model).forward_orig(model, x, t, context, **kwargs)
    tokens = ContextTokens(model, x, t, context_latents, kwargs["freqs"])
    kwargs["freqs"], kwargs["transformer_options"] = tokens.video_freqs, tokens.options(kwargs.get("transformer_options", {}))
    outer, _call.context = getattr(_call, "context", None), tokens
    try:
        return type(model).forward_orig(model, x, t, context, **kwargs)
    finally:
        _call.context = outer


def _context_head(x, e):
    """The head's object patch: core's head, at the joined sequence's timesteps on a call with context tokens."""
    model, _ = _current("head")
    tokens = getattr(_call, "context", None)
    head = model.head
    return type(head).forward(head, x, e if tokens is None else tokens.embedding)


class _FramePack4xRope:
    """The rope embedder FramePackMotioner.forward is handed, with its 4x motion call rewritten to the
    official positions; every other call is the model's own."""

    def __init__(self, model):
        self._model = model
        self.placed = False  # the 4x tokens got the official positions (rewritten, or core already passes them)

    def __getattr__(self, name):
        return getattr(self._model, name)

    def rope_encode(self, t, h, w, t_start=0, steps_t=None, **kwargs):
        if t == _CORE_4X["t"] and t_start == _CORE_4X["t_start"] and steps_t is None:
            t, steps_t = FRAMEPACK_4X_ROPE["t"], FRAMEPACK_4X_ROPE["steps_t"]
        if (t, t_start, steps_t) == (FRAMEPACK_4X_ROPE["t"], FRAMEPACK_4X_ROPE["t_start"], FRAMEPACK_4X_ROPE["steps_t"]):
            self.placed = True
        return self._model.rope_encode(t, h, w, t_start=t_start, steps_t=steps_t, **kwargs)


def _framepack_forward(motion_latents, rope_embedder, add_last_motion=2):
    """The frame packer's object patch: core's forward with the official 4x positions. Core calls
    the packer as frame_packer(reference_motion, self): `rope_embedder` is the model it belongs to."""
    packer = rope_embedder.frame_packer
    rope = _FramePack4xRope(rope_embedder)
    out = type(packer).forward(packer, motion_latents, rope, add_last_motion)
    if not rope.placed:
        raise RuntimeError("framepack_rope_fix: core's FramePackMotioner no longer encodes its 4x motion tokens as "
                           "rope_encode(4, ..., t_start=-19); turn framepack_rope_fix off.")
    return out


def is_patched(patcher):
    """True when `patcher` carries the pack's S2V patches."""
    import comfy.patcher_extension

    return bool(patcher.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY))


def s2v_patched(patcher, framepack_rope_fix=None):
    """A clone of `patcher` (a core WAN22_S2V model) with the pack's S2V patches: image_to_video on a
    trunk wider than 16 channels, the audio gate and Bernini's context tokens, once; the FramePack
    RoPE fix on (True), off (False), or as the model has it (None)."""
    import comfy.model_base
    import comfy.patcher_extension

    if not isinstance(patcher.model, comfy.model_base.WAN22_S2V):
        raise ValueError(f"The model is {type(patcher.model).__name__}, not a Wan S2V model: load it with Wan S2V Model Loader "
                         "(a trunk and the S2V module, or a full S2V file).")
    patched = patcher.clone()
    if not is_patched(patched):
        if patched.model.model_config.unet_config.get("in_dim", 16) > 16:
            patched.add_object_patch(IMAGE_TO_VIDEO, True)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _gated_model_call)
        patched.add_object_patch(INJECTOR_FORWARD, _gated_injector)
        patched.add_object_patch(CONTEXT_FORWARD, _context_forward_orig)
        patched.add_object_patch(HEAD_FORWARD, _context_head)
    if framepack_rope_fix:
        patched.add_object_patch(FRAMEPACK_FORWARD, _framepack_forward)
    elif framepack_rope_fix is not None:
        patched.object_patches.pop(FRAMEPACK_FORWARD, None)
    return patched
