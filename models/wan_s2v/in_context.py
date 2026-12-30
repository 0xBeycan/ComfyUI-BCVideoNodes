"""Bernini's in-context tokens on core's Wan S2V forward: BerniniConditioning's context latents (a
source video, a reference video, reference images) joined to the S2V model's token sequence as core's
WanModel joins them for a non-S2V model (comfy/ldm/wan/model.py WanModel._forward and forward_orig):
each latent padded to whole patches, embedded by the model's own patch embedding, its rope block
with source_id 1, 2, ... in its stream order (Bernini's ids past 5 streams, below), the call's
timestep, no conditioning mask, left out of the output. Core's S2V forward_orig ignores them while
the inherited _forward still extends the rope for them, so core fails on them (the rope and the
tokens differ in length).

The S2V model runs core's own forward on them, through the extension points that forward offers.
Core's _forward pads the latents and hands their rope blocks over after the video's. The S2V patches
(patches.py) take both off core's S2V forward_orig and run it with the video's rope and, for that
call only, a dit replace patch on every block (`ContextTokens.block`): the first block's joins the
context tokens to the sequence core built ([video, reference, motion]) after its last token, their
rope blocks after core's; every block runs on the joined sequence, a block's own dit replace patch
(core's skip layer guidance, another pack's) inside ours. Core's audio injector reads the video
tokens alone (x[:, :seq_len]) and unpatchify the first ones, so the context tokens are left out of
the output. Core's forward keeps its own sequence until the first block returns, so that block holds
it beside the joined one: core's tokens once more (video, reference, motion), at the first block only.

The source ids: core gives context stream i the rope source id i + 1 (comfy/ldm/wan/model.py
WanModel._forward). Bernini was trained on ids 1 to 5 and spreads more streams over that range
(bytedance/Bernini wan_diffusion.py, interpolate_src_id and max_trained_src_id 5: ids
linspace(1, 5, n) when n > 5), so with more than 5 streams their rope blocks are encoded again at
those ids; up to 5 core's own blocks are kept.

The timesteps: core's S2V gives its reference and motion tokens timestep 0 and the video tokens the
call's, one timestep per span of tokens, spread by repeat_e (one span size for the whole sequence).
The context tokens take the call's timestep, as in core's in-context forward. Core's spans fit
neither the joined sequence nor, at some sizes, its own (they assume a reference at the video's size
and 1.5 frames of motion tokens), so the blocks and the head (an object patch, patches.py) get the
timesteps laid out for the joined sequence (`timestep_entries`), every token its own. Without
context latents the same route runs with none where core's own spans give a video token timestep 0
(`core_misplaces`: a chunk with motion frames at sizes not a multiple of 64, e.g. 12 to 17 latents
at 720 x 1280), as the official S2V and CoInteract models split the timesteps per token
(Wan2.2 model_s2v.py, CoInteract wan_video_dit_s2v.py); elsewhere core's forward runs as it is.

torch at module level; comfy.* inside the functions.
"""
import math

import torch

# the highest source id Bernini was trained on: more streams share ids spread over 1 to it
# (bytedance/Bernini wan_diffusion.py: max_trained_src_id 5, interpolate_src_id True)
MAX_TRAINED_SOURCE_ID = 5


def _divisors(number):
    """The divisors of `number` (> 0), largest first."""
    small = [d for d in range(1, math.isqrt(number) + 1) if number % d == 0]
    return sorted(set(small + [number // d for d in small]), reverse=True)


def timestep_entries(video, still, context):
    """How many timestep entries the sequence [video tokens, still tokens (S2V's reference and motion,
    timestep 0), context tokens] gets per part, (video, still, context), so that core's repeat_e
    (comfy/ldm/wan/model.py) gives every token its part's timestep: all of one span size, entry i the
    tokens [i * span, (i + 1) * span). Without still tokens one entry, which repeat_e broadcasts to
    every token. Else the span divides the video and the still tokens, and the context tokens, last,
    fill whole spans, or all but the last, which repeat_e cuts at the sequence's end: it does so when
    the entries' spans exceed the tokens by less than one entry and the span is above 2 (it repeats
    each entry tokens // entries + 1 times, then cuts). The largest such span: the fewest entries
    (span 1, the last divisor, always fits)."""
    if still == 0:
        return 1, 0, 0
    tokens = video + still + context
    for span in _divisors(math.gcd(video, still)):
        entries = (video + still) // span + -(-context // span)
        short = entries * span - tokens
        if short == 0 or (span > 2 and short < entries):
            return video // span, still // span, entries - (video + still) // span


def still_tokens(model, reference_latent=None, reference_motion=None):
    """How many tokens core's S2V forward_orig puts after the video's: the reference latent's (the
    patch embedding's, unpadded) and FramePack's motion tokens (each bucket's latents through its
    convolution, kernel = stride: the 1, 2 and 16 newest motion latents at 1x, 2x and 4x)."""
    tokens = 0
    if reference_latent is not None:
        tokens += math.prod(size // patch for size, patch in zip(reference_latent.shape[-3:], model.patch_size))
    if reference_motion is not None:
        packer = model.frame_packer
        height, width = reference_motion.shape[-2:]
        for frames, conv in zip(packer.zip_frame_buckets, (packer.proj, packer.proj_2x, packer.proj_4x)):
            tokens += frames // conv.stride[0] * (height // conv.stride[1]) * (width // conv.stride[2])
    return tokens


def core_misplaces(model, x, reference_latent=None, reference_motion=None):
    """True when core's S2V forward_orig gives some video token of the call on `x` (padded) a timestep
    entry of the reference or motion tokens (timestep 0) or the other way round. Core lays its
    timesteps out as one entry per latent and per reference latent, with motion frames each doubled
    and 3 more (comfy/ldm/wan/model.py WanModel_S2V.forward_orig), spread over all tokens by
    repeat_e in spans of ceil(tokens / entries); the video takes the first entries, so a video token
    is misplaced unless those spans cover exactly the video's tokens."""
    latents = x.shape[2] // model.patch_size[0]
    video = math.prod(x.shape[2:]) // math.prod(model.patch_size)
    references = 0 if reference_latent is None else reference_latent.shape[-3]
    per_latent = 2 if reference_motion is not None else 1
    entries = (latents + references) * per_latent + (3 if reference_motion is not None else 0)
    span = -(-(video + still_tokens(model, reference_latent, reference_motion)) // entries)
    return span * latents * per_latent != video


def check_embedded(model, reference_latent=None, context_latents=()):
    """Raises unless `model`'s patch embedding takes the channels of the latents it embeds beside the
    video: S2V's reference latent and Bernini's context latents, 16-channel VAE latents. An I2V
    (36-channel) trunk's patch embedding takes the video latent with its image concat, so it takes
    neither (core's S2V forward fails on its reference latent: the conv's channels differ)."""
    channels = model.patch_embedding.weight.shape[1]
    if reference_latent is not None and reference_latent.shape[1] != channels:
        raise ValueError(f"The reference latent has {reference_latent.shape[1]} channels and this trunk takes {channels} (an "
                         "I2V trunk takes 36): an I2V or IS2V trunk takes no reference image. Load a 16-channel trunk (a T2V "
                         "or Bernini-R expert with the S2V module, or a full S2V file); on this trunk Wan S2V Long Video Sampler "
                         "takes the image at 0 s on the Prompt Timeline as the start frame.")
    found = sorted({int(latent.shape[1]) for latent in context_latents} - {channels})
    if found:
        raise ValueError(f"BerniniConditioning's context latents have {', '.join(map(str, found))} channels and this trunk takes "
                         f"{channels} (an I2V trunk takes 36): Bernini's in-context tokens need a 16-channel trunk, a Bernini-R "
                         "(or T2V) expert with the S2V module, or a Bernini-R-S2V file.")


class ContextTokens:
    """The context tokens of one call of core's S2V forward_orig of `model` on the latent `x` (padded) at
    the timesteps `t`: `latents` padded to whole patches (none: the per-token timesteps alone), their
    rope blocks after the video's in `freqs`, as core's _forward hands them over (encoded again at
    Bernini's spread ids past MAX_TRAINED_SOURCE_ID streams, with the call's `transformer_options`).
    `video_freqs` is the rope core's forward runs with, `options` its transformer options,
    `embedding` the head's time embedding (once the blocks ran)."""

    def __init__(self, model, x, t, latents, freqs, transformer_options=None):
        if t.ndim != 1:
            raise ValueError(f"The S2V model was called with per-frame timesteps {tuple(t.shape)}; Bernini's context tokens take "
                             "the call's one timestep per batch row, as core's in-context forward gives them.")
        self.model, self.t, self.latents = model, t, latents
        self.video = math.prod(x.shape[2:]) // math.prod(model.patch_size)  # the video's tokens
        self.video_freqs, self.rope = freqs[:, :self.video], freqs[:, self.video:]
        if len(latents) > MAX_TRAINED_SOURCE_ID:
            ids = torch.linspace(1.0, float(MAX_TRAINED_SOURCE_ID), len(latents)).tolist()
            self.rope = torch.cat([model.rope_encode(*latent.shape[-3:], device=x.device, dtype=x.dtype,
                                                     transformer_options=transformer_options or {}, source_id=source_id)
                                   for latent, source_id in zip(latents, ids)], dim=1)
        self.inner = {}  # block index -> the dit replace patch the block had, or None
        self.freqs = self.modulation = self.embedding = None  # the joined sequence's rope, the blocks' and the head's timesteps

    def options(self, transformer_options):
        """A copy of `transformer_options` whose dit replace patch on every block is `block`."""
        replace = transformer_options.get("patches_replace", {})
        dit = dict(replace.get("dit", {}))
        for index in range(len(self.model.blocks)):
            self.inner[index] = dit.get(("double_block", index))
            dit[("double_block", index)] = self.block
        return {**transformer_options, "patches_replace": {**replace, "dit": dit}}

    def block(self, args, extra):
        """A block's dit replace patch: the block (or its own patch) on the joined sequence, joined at
        the first block."""
        index = args["transformer_options"]["block_index"]
        x = self._join(args["img"], args["pe"]) if index == 0 else args["img"]
        args = {**args, "img": x, "pe": self.freqs, "vec": self.modulation}
        inner = self.inner[index]
        return extra["original_block"](args) if inner is None else inner(args, extra)

    def _join(self, x, freqs):
        """Core's sequence `x` with the context tokens after it; the joined sequence's rope (theirs
        after core's `freqs`) and timesteps kept for every block and the head."""
        model = self.model
        tokens = [model.patch_embedding(latent.float().to(x.device)).to(x.dtype).flatten(2).transpose(1, 2)
                  for latent in self.latents]
        still = x.shape[1] - self.video
        if tokens:  # none: core's own sequence and rope, not copied
            x, freqs = torch.cat((x, *tokens), dim=1), torch.cat((freqs, self.rope), dim=1)
        del tokens
        self.freqs = freqs
        if self.freqs.shape[1] != x.shape[1]:
            raise RuntimeError(f"The rope has {self.freqs.shape[1]} positions for {x.shape[1]} tokens: core's WanModel._forward no "
                               "longer hands the context latents' rope over after the video's.")
        self._timesteps(still, x.shape[1] - self.video - still, x.dtype)
        return x

    def _timesteps(self, still, context, dtype):
        """The time embedding of the joined sequence (the head's) and its projection (the blocks'): the
        video's and the context's timestep t, the reference's and the motion's 0, laid out by
        timestep_entries."""
        from comfy.ldm.wan.model import sinusoidal_embedding_1d

        model, t = self.model, self.t
        video, zero, context = timestep_entries(self.video, still, context)
        batch = t.shape[0]
        steps = torch.cat((t[:, None].expand(batch, video), t.new_zeros(batch, zero), t[:, None].expand(batch, context)), dim=1)
        embedding = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, steps.flatten()).to(dtype=dtype))
        self.embedding = embedding.reshape(batch, -1, embedding.shape[-1])
        self.modulation = model.time_projection(self.embedding).unflatten(2, (6, model.dim))
