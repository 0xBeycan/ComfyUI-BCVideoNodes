"""The Wan Animate sampler's experimental extra_reference_images (models/wan_animate/experimental.py).
Unconnected, None or 0 images, the run is today's, nothing patched; with images they reach the chunks
extra_reference_start names (first_chunk: every chunk; second_chunk, the default: every chunk after a
plain chunk 1) before the main reference, and the patch is on the run's clone only while it samples.
extra_reference_strength below 1 scales their value vectors in every self-attention block, checked against core's
Wan Animate 2 reference strength; 1 is today's run.

The loop runs core's real nodes on the scripted models (tests/sampler_fakes.py); the patch functions
are checked on small tensors, after_patch_embedding against core's own AnimateWanModel method.
"""

import functools
import types
from typing import Any

import pytest
import torch

from names import Names, refs
from sampler_fakes import ANIMATE1, AnimateLike, Calls, IndexVAE, animate_like_model, pose_following, run, sampling, scripted_model

wa = Names("wa", {
    **refs("models.wan_animate.experimental", "offset_after_patch_embedding", "with_references"),
    **refs("models.wan_animate.adapter", "WanAnimateAdapter"),
    **refs("models.common.animate", "WHILE_SAMPLING", "HOOKS_WHILE_SAMPLING", "core_frame"),
})


def sample_wrappers(patcher):
    return patcher.wrappers.get("sampler_sample", {})


# --- empty: today's run, bit for bit ------------------------------------------------------------------

@pytest.mark.parametrize("empty", [None, torch.zeros(0, 64, 32, 3)], ids=["None", "0 images"])
def test_empty_extra_references_leave_the_run_bit_identical_and_patch_nothing(aligned, empty):
    plain = run(aligned, pose_frames=40, node=ANIMATE1, total_frames=40, frames_per_chunk=17, vae=IndexVAE())
    plain_calls = list(Calls.sampler)
    explicit = run(aligned, pose_frames=40, node=ANIMATE1, total_frames=40, frames_per_chunk=17, vae=IndexVAE(),
                   extra_reference_images=empty)
    assert torch.equal(plain[0], explicit[0]) and plain[1:] == explicit[1:]
    explicit_calls = Calls.sampler[len(plain_calls):]  # Calls keeps every run's calls of the test
    assert len(plain_calls) == len(explicit_calls) > 1
    for before, after in zip(plain_calls, explicit_calls):
        for name in ("positive", "negative"):
            for (t0, d0), (t1, d1) in zip(before[name], after[name]):
                assert torch.equal(t0, t1) and d0.keys() == d1.keys()
                for key in ("concat_latent_image", "concat_mask", "pose_video_latent"):
                    assert torch.equal(d0[key], d1[key])
                assert torch.equal(d0["clip_vision_output"].penultimate_hidden_states,
                                   d1["clip_vision_output"].penultimate_hidden_states)
        # no model patch: the clone samples with ModelSamplingSD3's object patch alone, no wrapper
        assert aligned.WHILE_SAMPLING not in sample_wrappers(after["model"])
        assert list(after["model"].object_patches) == ["model_sampling"]


# --- extra_reference_images: after_patch_embedding against core's ------------------------------------

def core_after_patch_embedding():
    """Core's AnimateWanModel.after_patch_embedding bound to a small stand-in of its model: a real
    pose patch embedding, a motion encoder that keeps 4 pixels of a face frame and a face encoder
    that adds the heads axis."""
    import comfy.ldm.wan.model_animate

    torch.manual_seed(0)
    model: Any = types.SimpleNamespace(
        pose_patch_embedding=torch.nn.Conv3d(16, 4, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        motion_encoder=types.SimpleNamespace(get_motion=lambda images: images.flatten(1)[:, :4]),
        face_encoder=lambda motion: motion.unsqueeze(2))
    return model, functools.partial(comfy.ldm.wan.model_animate.AnimateWanModel.after_patch_embedding, model)


def embedding_inputs(frames=6):
    x = torch.randn(1, 4, frames, 2, 3)  # [b, dim, T, h, w] after the patch embedding
    pose = torch.randn(1, 16, frames - 1, 4, 6)  # one latent frame fewer: the reference's has none
    face = torch.randn(1, 3, 4 * (frames - 1), 2, 2)
    return x, pose, face


def test_after_patch_embedding_moves_pose_and_face_past_the_extra_frames():
    model, core = core_after_patch_embedding()
    x, pose, face = embedding_inputs()
    extra = 2
    ours_x, ours_motion = wa.offset_after_patch_embedding(core, model, extra)(x.clone(), pose, face)
    embedded = model.pose_patch_embedding(pose)
    expected = x.clone()
    expected[:, :, 1 + extra:] += embedded[:, :, :x.shape[2] - 1 - extra]
    assert torch.allclose(ours_x, expected) and torch.equal(ours_x[:, :, :1 + extra], x[:, :, :1 + extra])
    _, core_motion = core(x.clone(), None, face)
    assert torch.all(ours_motion[:, :1 + extra] == 0)
    assert torch.equal(ours_motion, torch.cat((torch.zeros_like(core_motion[:, :extra]), core_motion), dim=1)[:, :x.shape[2]])


def test_with_references_puts_the_extra_latents_before_the_reference_as_known():
    latent = torch.randn(1, 16, 4, 2, 3)
    mask = torch.ones(1, 4, 4, 2, 3)
    mask[:, :, 0] = 0  # the reference's latent frame: known
    extra = torch.randn(1, 16, 2, 2, 3)
    handed: Any = {"concat_latent_image": latent, "concat_mask": mask, "other": 1}
    cond = [[torch.zeros(1, 1, 8), handed]]
    (entry,) = wa.with_references(cond, extra)
    values: Any = entry[1]
    assert torch.equal(values["concat_latent_image"], torch.cat((extra, latent), dim=2))
    assert torch.equal(values["concat_mask"][:, :, :2], torch.zeros(1, 4, 2, 2, 3))
    assert torch.equal(values["concat_mask"][:, :, 2:], mask) and values["other"] == 1
    assert handed["concat_latent_image"] is latent  # the input is not changed


# --- the patches on a run's clone ---------------------------------------------------------------------

def test_the_patch_holds_only_while_the_clone_samples():
    patcher = animate_like_model()
    diffusion = patcher.model.diffusion_model
    adapter = wa.WanAnimateAdapter("node", "fit")
    adapter._extra_latent = torch.zeros(1, 16, 2, 2, 2)  # two extra reference latent frames
    clone = patcher.clone()
    assert adapter.patch_model(clone, {}) is clone
    x, pose, face = embedding_inputs()
    patched = wa.offset_after_patch_embedding(diffusion.after_patch_embedding, diffusion, 2)(x.clone(), pose, None)[0]
    inside = sampling(clone, lambda: diffusion.after_patch_embedding(x.clone(), pose, None)[0])
    assert torch.equal(inside, patched)
    # taken off once it has sampled: the model shows its class's method again, the shared model has no wrapper
    assert "after_patch_embedding" not in vars(diffusion)
    # inside: the pose from latent frame 3 on; outside: core's, from latent frame 1 on
    outside = diffusion.after_patch_embedding(x.clone(), pose, None)[0]
    assert torch.equal(inside[:, :, :3], x[:, :, :3]) and not torch.equal(outside[:, :, 1], x[:, :, 1])
    assert patcher.wrappers == {} and wa.WHILE_SAMPLING in sample_wrappers(clone)


def test_without_extra_references_the_model_is_not_patched():
    clone = animate_like_model().clone()
    assert wa.WanAnimateAdapter("node", "fit").patch_model(clone, {}) is clone
    assert wa.WHILE_SAMPLING not in sample_wrappers(clone)


class EncodeCounting(IndexVAE):
    def __init__(self):
        self.encoded = []

    def encode(self, pixels):
        self.encoded.append(pixels)
        return super().encode(pixels)


@pytest.mark.parametrize("extra", [1, 2])
def test_first_chunk_puts_the_extra_references_in_every_chunk_and_the_output_stays_aligned(aligned, extra):
    # the scripted model follows the pose from latent frame 1 + extra, where the patched
    # after_patch_embedding puts it: with IndexVAE output frame i shows driving frame i
    model = animate_like_model(pose_frame=1 + extra)
    vae = EncodeCounting()
    images = torch.stack([torch.full((48, 40, 3), 100.0 + i) for i in range(extra)])  # another size: resized as the reference
    out, count, _ = run(aligned, pose_frames=40, node=ANIMATE1, total_frames=40, frames_per_chunk=17, vae=vae, model=model,
                        extra_reference_images=images, extra_reference_start="first_chunk")
    assert count == 40 and torch.equal(out[:, 0, 0, 0], torch.arange(40, dtype=out.dtype))
    # each image VAE-encoded on its own, once per run, at the generation size
    singles = [p for p in vae.encoded if p.shape[0] == 1 and float(p[0, 0, 0, 0]) >= 100.0]
    assert [float(p[0, 0, 0, 0]) for p in singles] == [100.0 + i for i in range(extra)]
    assert all(tuple(p.shape) == (1, 64, 32, 3) for p in singles)
    assert len(Calls.sampler) > 1
    for call in Calls.sampler:
        for name in ("positive", "negative"):
            values = call[name][0][1]
            latent, mask = values["concat_latent_image"], values["concat_mask"]
            # the extra frames first (IndexVAE puts a frame's value in channel 0), then the main reference
            assert [float(latent[0, 0, i, 0, 0]) for i in range(extra)] == [100.0 + i for i in range(extra)]
            assert torch.all(mask[:, :, :1 + extra] == 0)
        assert wa.WHILE_SAMPLING in sample_wrappers(call["model"])
    assert model.wrappers == {}  # the node's model is not patched, only the run's clone


def test_extra_references_keep_the_replacement_mask_rows_after_them(aligned):
    frames = 40
    character = torch.zeros(frames, 64, 32)
    character[:, 16:48, 8:24] = 1.0
    background = torch.rand(frames, 64, 32, 3, generator=torch.Generator().manual_seed(0))
    run(aligned, pose_frames=frames, node=ANIMATE1, total_frames=frames, frames_per_chunk=17,
        model=animate_like_model(pose_frame=2), extra_reference_images=torch.rand(1, 64, 32, 3), extra_reference_start="first_chunk",
        background_video=background, character_mask=character)
    baseline = list(Calls.sampler)
    run(aligned, pose_frames=frames, node=ANIMATE1, total_frames=frames, frames_per_chunk=17,
        background_video=background, character_mask=character)
    plain_calls = Calls.sampler[len(baseline):]  # Calls keeps every run's calls of the test
    assert len(baseline) == len(plain_calls) > 1
    for ours, plain in zip(baseline, plain_calls):
        mask, plain_mask = ours["positive"][0][1]["concat_mask"], plain["positive"][0][1]["concat_mask"]
        assert torch.all(mask[:, :, :2] == 0)
        assert torch.equal(mask[:, :, 2:], plain_mask[:, :, 1:])  # the rows the repair writes, one frame later


# --- extra_reference_start ----------------------------------------------------------------------------

MARK = 1000.0  # what a pass without the after_patch_embedding patch adds to the frames it generates


class Seeding(AnimateLike):
    """The scripted Wan Animate model that follows the pose from the first latent frame after the
    references, however many there are, and records (latent frames, patched) per call. A call
    without the patch (a plain chunk 1) generates the pose MARK higher, in the VAE's space (core
    hands the pose latents in the model's: comfy/model_base.py WAN22_Animate)."""

    def __init__(self):
        super().__init__(1)
        self.seen = []

    def forward(self, x, timestep, context=None, **kwargs):
        import comfy.latent_formats

        patched = "after_patch_embedding" in vars(self)  # set_while_sampling's instance attribute
        self.seen.append((int(x.shape[2]), patched))
        pose = kwargs.get("pose_latents")
        if pose is not None:
            self.pose_frame = int(x.shape[2]) - int(pose.shape[2])
            if not patched:
                latent_format = comfy.latent_formats.Wan21()
                kwargs = dict(kwargs, pose_latents=latent_format.process_in(latent_format.process_out(pose) + MARK))
        return pose_following(self, x, timestep, context, **kwargs)


def seeding_model():
    model = scripted_model(ANIMATE1)
    model.model.diffusion_model = Seeding()
    return model


def start_run(module, start=None, images=None, **overrides):
    """A 40-frame run of 17-frame chunks on the Seeding model; the calls it made are Calls'."""
    if start is not None:
        overrides["extra_reference_start"] = start
    if images is not None:
        overrides["extra_reference_images"] = images
    overrides.setdefault("total_frames", 40)
    overrides.setdefault("vae", IndexVAE())
    overrides.setdefault("model", seeding_model())
    Calls.animate, Calls.sampler = [], []
    out = run(module, pose_frames=40, node=ANIMATE1, frames_per_chunk=17, **overrides)
    # the core calls as recorded, the CLIP vision output (a new object every run) left out
    return out, [{k: v for k, v in call.items() if k != "clip"} for call in Calls.animate], list(Calls.sampler)


def assert_same_conditioning(ours, theirs):
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert a["seed"] == b["seed"] and torch.equal(a["sigmas"], b["sigmas"])
        for name in ("positive", "negative"):
            for (t0, d0), (t1, d1) in zip(a[name], b[name]):
                assert torch.equal(t0, t1) and d0.keys() == d1.keys()
                for key in ("concat_latent_image", "concat_mask", "pose_video_latent"):
                    assert torch.equal(d0[key], d1[key])


def one_image():
    return torch.full((1, 64, 32, 3), 100.0)


def patched_per_call(model, calls):
    """Whether each sampling call ran with the patch, from the Seeding model's record (the same steps per call)."""
    seen = model.model.diffusion_model.seen
    steps = len(seen) // calls
    return [{patched for _, patched in seen[i * steps:(i + 1) * steps]} for i in range(calls)]


def test_first_chunk_puts_the_extra_references_in_chunk_1_too(aligned):
    model = seeding_model()
    (out, count, _), _, sampled = start_run(aligned, "first_chunk", one_image(), model=model)
    assert count == 40 and len(sampled) > 1
    assert patched_per_call(model, len(sampled)) == [{True}] * len(sampled)
    for call in sampled:
        assert float(call["positive"][0][1]["concat_latent_image"][0, 0, 0, 0, 0]) == 100.0  # the extra reference first
    assert torch.equal(out[:, 0, 0, 0], torch.arange(40, dtype=out.dtype))


def test_second_chunk_is_the_default(aligned):
    (out, count, plan), animate, sampled = start_run(aligned, images=one_image())
    (out2, count2, plan2), animate2, sampled2 = start_run(aligned, "second_chunk", one_image())
    assert torch.equal(out, out2) and (count, plan) == (count2, plan2) and animate == animate2
    assert_same_conditioning(sampled, sampled2)


def test_an_unknown_start_is_an_error(aligned):
    with pytest.raises(ValueError, match="extra_reference_start"):
        start_run(aligned, "third_chunk", one_image())


@pytest.mark.parametrize("start", ["second_chunk", "first_chunk"])
def test_a_start_without_extra_references_is_ignored(aligned, start, caplog):
    caplog.set_level("INFO")
    (out, _, _), animate, sampled = start_run(aligned)
    (out2, _, _), animate2, sampled2 = start_run(aligned, start)
    assert torch.equal(out, out2) and animate == animate2
    assert_same_conditioning(sampled, sampled2)
    assert all(wa.WHILE_SAMPLING not in sample_wrappers(call["model"]) for call in sampled2)
    # logged once when it is not the default, which every run without extra references carries
    logged = sum("extra_reference_start {} ignored".format(start) in r.getMessage() for r in caplog.records)
    assert logged == (start != "second_chunk")


def test_second_chunk_runs_chunk_1_plain_and_the_later_chunks_as_first_chunk(aligned):
    (out, count, plan), animate, sampled = start_run(aligned, "first_chunk", one_image())
    (plain, _, _), _, plain_sampled = start_run(aligned)
    model = seeding_model()
    (out2, count2, plan2), animate2, sampled2 = start_run(aligned, "second_chunk", one_image(), model=model)
    assert (count2, plan2) == (count, plan) and animate2 == animate
    # chunk 1: the run without extra references, sampled without the patch
    assert_same_conditioning(sampled2[:1], plain_sampled[:1])
    assert torch.equal(out2[:17], plain[:17])
    assert patched_per_call(model, len(sampled2)) == [{False}] + [{True}] * (len(sampled2) - 1)
    # the later chunks: first_chunk's layout and pose, the extra reference first; the frame each carries
    # is the one its plain chunk 1 made, so the concat latent differs there only
    assert len(sampled2) == len(sampled) > 1
    for a, b in zip(sampled2[1:], sampled[1:]):
        assert a["seed"] == b["seed"]
        d0, d1 = a["positive"][0][1], b["positive"][0][1]
        assert torch.equal(d0["concat_mask"], d1["concat_mask"]) and torch.equal(d0["pose_video_latent"], d1["pose_video_latent"])
        assert d0["concat_latent_image"].shape == d1["concat_latent_image"].shape
        assert float(d0["concat_latent_image"][0, 0, 0, 0, 0]) == 100.0


# --- extra_reference_strength -------------------------------------------------------------------------

def strength_run(module, strength=None, start="first_chunk", images=None, **overrides):
    """start_run at 4 euler steps with one extra reference image (``images``), extra_reference_strength
    ``strength`` (None: unset); returns start_run's and the Seeding model's record."""
    if strength is not None:
        overrides["extra_reference_strength"] = strength
    model = seeding_model()
    out = start_run(module, start, one_image() if images is None else images, model=model, sampler_name="euler", steps=4,
                    **overrides)
    return (*out, model.model.diffusion_model.seen)


def test_strength_1_is_today_s_run_bit_for_bit_and_hooks_nothing(aligned):
    (out, count, plan), animate, sampled, seen = strength_run(aligned)
    (out2, count2, plan2), animate2, sampled2, seen2 = strength_run(aligned, 1.0)
    assert torch.equal(out, out2) and (count, plan) == (count2, plan2) and animate == animate2 and seen == seen2
    assert_same_conditioning(sampled, sampled2)
    assert all(wa.HOOKS_WHILE_SAMPLING not in sample_wrappers(call["model"]) for call in sampled2)


def test_strength_samples_every_step_once_with_the_extra_references_and_the_hooks(aligned):
    _, _, full, _ = strength_run(aligned)
    (_, count, _), animate, sampled, seen = strength_run(aligned, 0.5)
    assert count == 40 and len(sampled) == len(animate) == len(full) > 1  # one SamplerCustom call per chunk
    assert_same_conditioning(sampled, full)
    for call in sampled:
        assert len(call["sigmas"]) == 5
        assert {wa.WHILE_SAMPLING, wa.HOOKS_WHILE_SAMPLING} <= set(sample_wrappers(call["model"]))
    assert {patched for _, patched in seen} == {True}


def test_strength_with_second_chunk_leaves_chunk_1_plain(aligned):
    (plain, _, _), _, plain_sampled = start_run(aligned, model=seeding_model(), sampler_name="euler", steps=4)
    (out, _, _), animate, sampled, seen = strength_run(aligned, 0.5, start="second_chunk")
    assert len(sampled) == len(animate) and [patched for _, patched in seen[:4]] == [False] * 4
    assert_same_conditioning(sampled[:1], plain_sampled[:1])
    assert torch.equal(out[:17], plain[:17])


@pytest.mark.parametrize("strength", [-0.05, 1.05])
def test_a_strength_out_of_range_is_an_error(aligned, strength):
    with pytest.raises(ValueError, match="extra_reference_strength"):
        strength_run(aligned, strength)


def test_a_strength_without_extra_references_is_ignored(aligned, caplog):
    caplog.set_level("INFO")
    (out, _, _), animate, sampled = start_run(aligned)
    (out2, _, _), animate2, sampled2 = start_run(aligned, extra_reference_strength=0.5)
    assert torch.equal(out, out2) and animate == animate2 and len(sampled) == len(sampled2)
    assert_same_conditioning(sampled, sampled2)
    assert all(wa.HOOKS_WHILE_SAMPLING not in sample_wrappers(call["model"]) for call in sampled2)
    assert sum("extra_reference_strength 0.5 ignored" in r.getMessage() for r in caplog.records) == 1


class CrossValues(torch.nn.Module):
    """A cross-attention's value projection, under the name core's cross-attentions give it."""

    def __init__(self, dim):
        super().__init__()
        self.v = torch.nn.Linear(dim, dim)


class Block(torch.nn.Module):
    """A transformer block's attentions at a tiny size: core's Wan Animate 2 self-attention (a WanSelfAttention whose
    forward is core's Wan one, with forward_gen and its reference strength beside it) and a cross-attention's value
    projection, which the strength leaves alone."""

    def __init__(self, dim=8, heads=2):
        import comfy.ldm.wan.model_animate2
        import comfy.ops

        super().__init__()
        settings = {"operations": comfy.ops.disable_weight_init, "device": None, "dtype": None}
        self.self_attn = comfy.ldm.wan.model_animate2.WanAnimate2SelfAttention(dim, heads, operation_settings=settings)
        self.cross_attn = CrossValues(dim)
        with torch.no_grad():
            for weight in self.parameters():
                weight.normal_()


def test_strength_scales_the_extra_frames_values_in_every_block_as_core_scales_its_reference():
    torch.manual_seed(0)
    patcher = animate_like_model()
    diffusion = patcher.model.diffusion_model
    blocks = [Block() for _ in range(3)]
    diffusion.blocks = torch.nn.ModuleList(blocks)
    adapter = wa.WanAnimateAdapter("node", "fit")
    adapter._extra_latent = torch.zeros(1, 16, 2, 2, 2)  # two extra reference latent frames
    adapter._extra_strength = 0.5
    clone = patcher.clone()
    adapter.patch_model(clone, {})
    x, pose, _ = embedding_inputs()  # 6 latent frames of 2 x 3 tokens
    hw, extra = 6, 2
    tokens = torch.randn(1, 6 * hw, 8)
    identity = torch.eye(2).expand(1, 6 * hw, 1, 2, 2, 2)  # RoPE that rotates nothing: [1, s, 1, head_dim / 2, 2, 2]

    def inside():
        diffusion.after_patch_embedding(x.clone(), pose, None)  # the call that sets the frame's token count
        return [(block.self_attn.v(tokens), block.cross_attn.v(tokens), block.self_attn(tokens, identity))
                for block in blocks]

    hooked = sampling(clone, inside)
    for block, (values, cross, attended) in zip(blocks, hooked):
        plain = block.self_attn.v(tokens)
        assert torch.equal(values[:, :extra * hw], plain[:, :extra * hw] * 0.5)
        assert torch.equal(values[:, extra * hw:], plain[:, extra * hw:])  # the main reference and the video
        assert torch.equal(cross, block.cross_attn.v(tokens))
        # core's own reference strength over the same token slot gives the same attention
        core = block.self_attn.forward_gen(tokens, identity, None, None, 6, extra * hw, None, ref_strength=0.5)
        assert torch.allclose(attended, core, atol=1e-5)
        assert not block.self_attn.v._forward_hooks  # taken off once it has sampled
    assert patcher.wrappers == {} and wa.HOOKS_WHILE_SAMPLING in sample_wrappers(clone)
