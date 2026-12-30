# Derived from OpenBMB/VoxCPM (2.0.3): src/voxcpm/model/voxcpm2.py (VoxCPM2Model.__init__, _inference and the retry
# loop of _generate_with_prompt_cache), Apache-2.0.
# Modified: on the TTS core's decoder blocks, KV cache and decode loop; every draw from the line's generator.
"""VoxCPM2's two language models and the loop that speaks a line with them.

`VoxCPM2` is model.safetensors: Local's modules (locdit.py) beside the two MiniCPM4 stacks on the core Decoder, the
text-semantic `base_lm` with its token embedding and the residual acoustic `residual_lm` (no RoPE in the release),
each with its own KV cache (`Speaker`).

A line (`speak`): its prompt (text.py) embedded, tokens at text positions and LocEnc of the latent patches at audio
positions, prefills both LMs; then each frame LocDiT diffuses the next patch from both LMs' last outputs and the
previous patch, the patch is kept, the stop head reads the base LM output that made it, and both LMs step on the
patch's embedding (decode.generate; the step returns the two outputs side by side, one tensor, so a CUDA graph can
replay it). The frame is a graphed call too (Speaker.frame: the LocDiT solve, LocEnc of the patch, the stop head), its
noise drawn eagerly from the line's generator and passed in, so the graph holds no generator and draws what the eager
frame draws. A line whose patches reach retry_badcase's ratio to its token count is spoken again, drawing on from the
same generator."""
import torch

from ...libs import log
from ..common.tts import decode
from ..common.tts.blocks import Decoder
from ..common.tts.kv_cache import KVCache
from .locdit import Local, minicpm4

# the positions each LM's cache holds when config.json has no max_length (VoxCPMConfig's default, the release's value)
CAPACITY = 8192
# model.safetensors keeps the token embedding inside base_lm, which here is the core Decoder alone
RENAMES = {"base_lm.embed_tokens.weight": "embed_tokens.weight"}


def rename(key: str) -> str:
    """The module's name for a model.safetensors key (weights.build's `rename`)."""
    return RENAMES.get(key, key)


class VoxCPM2(Local):
    """VoxCPM2's model.safetensors, built from config.json: Local's modules, `embed_tokens`, `base_lm`,
    `residual_lm`. Its layers come from the `operations` passed in (comfy.ops: int8 ConvRot blocks load as ComfyUI
    reads them)."""

    def __init__(self, config: dict, operations, dtype=None, device=None):
        super().__init__(config, operations, dtype=dtype, device=device)
        lm = config["lm_config"]
        self.hidden = lm["hidden_size"]
        self.capacity = config.get("max_length", CAPACITY)
        self.scale_emb = lm["scale_emb"] if lm.get("use_mup", True) else 1.0
        kw = dict(dtype=dtype, device=device)
        residual = minicpm4(lm, self.capacity, rope=not config.get("residual_lm_no_rope", False),
                            num_hidden_layers=config["residual_lm_num_layers"])
        self.embed_tokens = operations.Embedding(lm["vocab_size"], self.hidden, **kw)
        self.base_lm = Decoder(minicpm4(lm, self.capacity), operations, **kw)
        self.residual_lm = Decoder(residual, operations, **kw)


class Speaker:
    """A loaded VoxCPM2 `model` with the two LMs' caches on `device` in `dtype` (the compute dtype), its graphed step
    and its graphed frame. ComfyUI neither counts nor moves the caches: free() them when it evicts the model, restore()
    them when it loads it back."""

    def __init__(self, model: VoxCPM2, device, dtype):
        self.model, self.dtype = model, dtype
        self.base, self.residual = (KVCache(lm.config.layers, 1, lm.config.kv_heads, lm.config.head_dim,
                                            model.capacity, device, dtype)
                                    for lm in (model.base_lm, model.residual_lm))
        kw = dict(device=device, dtype=dtype)
        self.graphed = decode.GraphedStep(self.step, torch.empty(1, 1, model.hidden, **kw), model)
        # the (Euler steps, guidance) the frame runs at, set per line (prepare): the graph holds them as constants
        self.settings: tuple[int, float] | None = None
        patch = (model.patch_size, model.feat_dim)
        self.graphed_frame = decode.GraphedCall(self.frame, (torch.empty(1, 1, 2 * model.hidden, **kw),
                                                             torch.empty(1, *patch, **kw),
                                                             torch.empty(1, *reversed(patch), **kw)), model)

    def step(self, embeds, pos):
        """Both LMs one position on a patch's embedding [1, 1, hidden] (graph-safe): their outputs side by side
        [1, 1, 2 * hidden], the base LM's through the scalar quantiser."""
        m = self.model
        lm = m.fsq_layer(m.base_lm(embeds, pos, self.base))
        return torch.cat((lm, m.residual_lm(m.fuse(lm, embeds), pos, self.residual)), dim=-1)

    def frame(self, hidden, cond, noise):
        """One frame at `settings` from both LMs' last outputs `hidden` [1, 1, 2 * hidden] (step's), the previous patch
        `cond` [1, P, D] and the noise its flow starts from [1, D, P] (graph-safe): (the patch LocDiT solves [1, P, D],
        its LocEnc embedding, the LMs' next input [1, 1, hidden], the stop head on the base LM's output [1] (bool))."""
        if self.settings is None:
            raise RuntimeError("Speaker.frame runs after Speaker.prepare(steps, cfg)")
        m = self.model
        steps, cfg = self.settings
        lm, residual = hidden[:, 0].split(m.hidden, dim=-1)
        patch = m.solve(m.condition(lm, residual), cond, noise, steps, cfg)
        return patch, m.encode_patch(patch.unsqueeze(1)), m.stop(lm)

    def prepare(self, steps: int, cfg: float):
        """The frame set to `steps` Euler steps at guidance `cfg` for a line: its graph captured again when they
        change or when ComfyUI has moved a weight since the capture (as decode.generate does for the step)."""
        if self.settings != (steps, cfg) or not self.graphed_frame.valid():
            self.graphed_frame.reset()
        self.settings = (steps, cfg)

    def free(self):
        for cache in (self.base, self.residual):
            cache.free()
        self.graphed.reset()
        self.graphed_frame.reset()

    def restore(self):
        for cache in (self.base, self.residual):
            cache.restore()

    def nbytes(self):
        return self.base.nbytes() + self.residual.nbytes()


class Line:
    """One line on a Speaker (prepared for its Euler steps and guidance), as decode.generate runs it: the prompt's
    masks [1, T, 1] (int32, as upstream multiplies by them), its patch embeddings `feat_embed` [1, T, hidden], the patch
    LocDiT starts from `cond` [1, P, D] (the prompt's last), every noise drawn from `generator`."""

    def __init__(self, speaker, text_mask, audio_mask, feat_embed, cond, generator):
        self.speaker, self.text_mask, self.audio_mask, self.feat_embed = speaker, text_mask, audio_mask, feat_embed
        self.cond, self.generator = cond, generator

    def prefill(self, embeds):
        s, m = self.speaker, self.speaker.model
        s.base.reset()
        s.residual.reset()
        enc = m.base_lm(embeds, 0, s.base)
        enc = m.fsq_layer(enc) * self.audio_mask + enc * self.text_mask
        residual = m.residual_lm(m.fuse(enc, self.audio_mask * self.feat_embed), 0, s.residual)
        return torch.cat((enc[:, -1:], residual[:, -1:]), dim=-1)

    def step(self, embeds, pos):
        return self.speaker.step(embeds, pos)

    def frame(self, hidden, i):
        s = self.speaker
        noise = s.model.noise(hidden.shape[0], hidden.device, hidden.dtype, self.generator)
        patch, embeds, stop = s.graphed_frame(hidden, self.cond, noise)
        self.cond = patch  # a graph's output buffer: read (copied into its input) before the next replay
        return decode.Frame(patch[0], embeds, bool(stop[0]))


def speak(speaker: Speaker, prompt, steps: int, cfg: float, min_len: int, max_len: int, retry: bool, retries: int,
          ratio: float, generator: torch.Generator) -> torch.Tensor:
    """The patches [N, P, D] (compute dtype) VoxCPM2 generates for `prompt` (text.Prompt), after its context:
    at most min(int(target_tokens * ratio + 10), max_len), a stop taken past frame `min_len`; with `retry`, a line of
    target_tokens * ratio patches or more is spoken again, `retries` times in all, the last attempt kept."""
    m = speaker.model
    device = speaker.base.device
    text_mask, audio_mask = (mask[None, :, None].to(device) for mask in (prompt.text_mask, prompt.audio_mask))
    feats = prompt.feats[None].to(device, speaker.dtype)
    feat_embed = m.encode_patch(feats)
    embeds = text_mask * (m.embed_tokens(prompt.tokens[None].to(device)) * m.scale_emb) + audio_mask * feat_embed
    limit = min(int(prompt.target_tokens * ratio + 10), max_len)
    room = m.capacity - embeds.shape[1] + 1  # the frames the caches hold after the prompt (no step after the last)
    too_long = (f"VoxCPM2 holds {m.capacity} positions and this line runs past them (its prompt takes "
                f"{embeds.shape[1]}): use a shorter reference, line or max_len.")
    if room < 1:
        raise ValueError(too_long)
    speaker.prepare(steps, cfg)
    for attempt in range(1, (retries if retry else 1) + 1):
        line = Line(speaker, text_mask, audio_mask, feat_embed, feats[:, -1], generator)
        made = decode.generate(line, embeds, decode.Limits(min(limit, room), min_len + 1), speaker.graphed)
        if made.capped and room < limit:
            raise ValueError(too_long)
        if not retry or len(made.frames) < prompt.target_tokens * ratio:
            break
        log.warning(f"VoxCPM2: {len(made.frames)} patches for {prompt.target_tokens} text tokens reach "
                    f"retry_badcase_ratio_threshold {ratio}" + ("; speaking the line again" if attempt < retries else
                                                                "; keeping the last attempt"))
    return made.frames
