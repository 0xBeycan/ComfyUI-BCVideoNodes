"""The S2V model package against core ComfyUI itself: a tiny Wan S2V model (core's WanModel_S2V, width
128, 2 blocks, random weights, tests/s2v_fakes.py) written as a full S2V file, a trunk and the S2V
module. The trunk with the module attached loads through core's own detection and loading exactly
as core loads the full file (with the trunk's key prefix and its quantisation metadata); the
patched model's forward equals core's where the patches change nothing, gates the audio
injector's residual per token, takes image_to_video on an I2V trunk, puts the FramePack 4x
motion tokens at the official temporal positions, and with Bernini's context latents equals core's
in-context forward applied to the S2V model (written out with one timestep per token), its
timestep layout checked through core's own repeat_e, a block's own dit replace patch run inside
the context tokens' one. Runs where ComfyUI is importable.
"""
import json

import pytest

torch = pytest.importorskip("torch")

from s2v_fakes import comfy_cpu, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402,F401

T, H, W = 3, 8, 8  # the latent the forward tests sample: latents, height, width (FramePack's 4x needs 8)


def float32_options():
    return dict(cpu_options(), dtype=torch.float32)


def core_load(path):
    import comfy.sd

    return comfy.sd.load_diffusion_model(path, model_options=float32_options(), disable_dynamic=True)


def ours(paths, module=True):
    return s2v.load_s2v_model(paths["trunk"] if module else paths["full"], paths["module"] if module else None,
                              float32_options(), disable_dynamic=True)


def weights(patcher):
    return patcher.model.diffusion_model.state_dict()


def same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


@pytest.fixture
def files(comfy_cpu, tmp_path):
    return write_files(str(tmp_path), tiny_s2v())


# --- the loader ------------------------------------------------------------------------------------

def test_the_module_is_core_s_s2v_only_tensors(files):
    """The module the fakes split off is the 165 tensors of drozbay's module: core's S2V-only submodules."""
    from safetensors.torch import load_file

    module = load_file(files["module"])
    assert len(module) == 165
    assert {key.split(".", 1)[0] for key in module} == set(s2v.S2V_MODULES)


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_trunk_and_module_load_as_core_loads_the_full_file(comfy_cpu, tmp_path, prefix):
    import comfy.model_base

    paths = write_files(str(tmp_path), tiny_s2v(), prefix=prefix)
    attached = ours(paths)
    assert isinstance(attached.model, comfy.model_base.WAN22_S2V)
    assert same_weights(weights(attached), weights(core_load(paths["full"])))


def test_a_full_s2v_file_loads_alone(files):
    assert same_weights(weights(ours(files, module=False)), weights(core_load(files["full"])))


def test_the_trunk_s_quantisation_metadata_is_kept(comfy_cpu, tmp_path):
    """A trunk with an fp8 layer (its _quantization_metadata in the file's header): attached, the
    layer is quantised exactly as core quantises it loading the trunk alone, and the module's layers
    are not."""
    state = tiny_s2v()
    layer = "blocks.0.ffn.0"
    scale = torch.tensor(0.01)
    fp8 = (state[layer + ".weight"] / scale).to(torch.float8_e4m3fn)
    metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {layer: {"format": "float8_e4m3fn"}}})}
    trunk_only = {key: value for key, value in state.items() if key.split(".", 1)[0] not in s2v.S2V_MODULES}
    paths = write_files(str(tmp_path), dict(state, **{layer + ".weight": fp8}), metadata=metadata,
                        extra_trunk={layer + ".weight": fp8, layer + ".weight_scale": scale})
    from safetensors.torch import save_file

    alone = str(tmp_path / "trunk_alone.safetensors")
    save_file(dict(trunk_only, **{layer + ".weight": fp8, layer + ".weight_scale": scale}), alone, metadata=metadata)

    attached = ours(paths).model.diffusion_model
    core_trunk = core_load(alone).model.diffusion_model
    assert attached.blocks[0].ffn[0].quant_format == core_trunk.blocks[0].ffn[0].quant_format == "float8_e4m3fn"
    assert torch.equal(attached.blocks[0].ffn[0].weight.dequantize(), core_trunk.blocks[0].ffn[0].weight.dequantize())
    assert getattr(attached.audio_injector.injector[0].q, "quant_format", None) is None
    assert getattr(attached.blocks[0].ffn[2], "quant_format", None) is None


def test_the_reload_is_the_loader_itself(files):
    patcher = ours(files)
    load, args = patcher.cached_patcher_init
    assert load is s2v.load_s2v_model and args[:2] == (files["trunk"], files["module"])
    assert same_weights(weights(load(*args, disable_dynamic=True)), weights(patcher))


def test_the_wrong_files_say_what_to_pick(files, tmp_path):
    from safetensors.torch import load_file, save_file

    with pytest.raises(ValueError, match="no S2V layers"):
        s2v.load_s2v_model(files["trunk"], None, float32_options(), disable_dynamic=True)
    with pytest.raises(ValueError, match="already holds the S2V layers"):
        s2v.load_s2v_model(files["full"], files["module"], float32_options(), disable_dynamic=True)
    with pytest.raises(ValueError, match="not the S2V module"):
        s2v.load_s2v_model(files["trunk"], files["trunk"], float32_options(), disable_dynamic=True)
    module = load_file(files["module"])
    narrow = str(tmp_path / "narrow.safetensors")
    save_file(dict(module, **{"trainable_cond_mask.weight": torch.zeros(3, 64)}), narrow)
    with pytest.raises(ValueError, match="64 wide and the trunk 128"):
        s2v.load_s2v_model(files["trunk"], narrow, float32_options(), disable_dynamic=True)
    other = str(tmp_path / "other.safetensors")
    save_file({"weight": torch.zeros(2)}, other)
    with pytest.raises(ValueError, match="not a Wan diffusion model"):
        s2v.load_s2v_model(other, files["module"], float32_options(), disable_dynamic=True)


def test_the_weight_dtype_options_are_core_s_unet_loader_s():
    assert s2v.WEIGHT_DTYPES == ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2")
    assert s2v.weight_dtype_options("default") == {}
    assert s2v.weight_dtype_options("fp8_e4m3fn_fast") == {"dtype": torch.float8_e4m3fn, "fp8_optimizations": True}
    with pytest.raises(ValueError, match="weight_dtype"):
        s2v.weight_dtype_options("fp4")


# --- the patches -----------------------------------------------------------------------------------

def inputs(seed=1):
    torch.manual_seed(seed)
    return {"x": torch.randn(1, 16, T, H, W), "t": torch.tensor([500.0]), "context": torch.randn(1, 8, 4096),
            "audio_embed": torch.randn(1, 25, 1024, 4 * T), "reference_motion": torch.randn(1, 16, 19, H, W)}


def forward(patcher, audio=True, motion=False, x=None, options=None, **conds):
    """The diffusion model's forward, as core's sampling calls it: the patcher's object patches
    applied and its wrappers in transformer_options, with `options`; `x` the latent (default:
    inputs()'s)."""
    given = inputs()
    if x is not None:
        given["x"] = x
    kwargs = dict(conds)
    if audio:
        kwargs["audio_embed"] = given["audio_embed"]
    if motion:
        kwargs["reference_motion"] = given["reference_motion"]
    patcher.patch_model(load_weights=False)
    try:
        with torch.no_grad():
            return patcher.model.diffusion_model(given["x"], given["t"], context=given["context"],
                                                 transformer_options={"wrappers": patcher.wrappers, **(options or {})}, **kwargs)
    finally:
        patcher.unpatch_model(unpatch_weights=False)


def test_without_a_gate_the_patched_model_is_core(files):
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope_fix=False)
    assert s2v.is_patched(patched) and not s2v.is_patched(core)
    assert torch.equal(forward(patched), forward(core))
    assert torch.equal(forward(patched, motion=True), forward(core, motion=True))


def test_a_gate_of_one_is_core_and_a_gate_of_zero_is_no_audio(files):
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope_fix=False)
    ones = torch.ones(1, T, H // 2, W // 2)
    assert torch.equal(forward(patched, **{s2v.GATE: ones}), forward(core))
    assert torch.equal(forward(patched, **{s2v.GATE: ones * 0}), forward(core, audio=False))
    assert not torch.equal(forward(core), forward(core, audio=False))


def test_the_gate_scales_each_token_s_residual(files):
    """At the injector: x + residual * gate, residual = core's own (scale 1) output minus x."""
    model = s2v.s2v_patched(ours(files)).model.diffusion_model
    injector = model.audio_injector
    torch.manual_seed(2)
    tokens = T * (H // 2) * (W // 2)
    x = torch.randn(1, tokens + 5, 128)  # 5 tokens past seq_len (reference / motion) the injector leaves alone
    audio_emb = torch.randn(1, T, 5, 128)
    audio_global = torch.randn(1, T, 1, 128)
    gate = torch.rand(1, T, H // 2, W // 2) * 2
    with torch.no_grad():
        residual = type(injector).forward(injector, x.clone(), 0, audio_emb, audio_global, tokens) - x
        s2v._call.current = (model, s2v.token_gate(gate, torch.zeros(1, 16, T, H, W), model.patch_size))
        try:
            gated = s2v._gated_injector(x.clone(), 0, audio_emb, audio_global, tokens)
        finally:
            s2v._call.current = None
    expected = x.clone()
    expected[:, :tokens] += residual[:, :tokens] * gate.reshape(1, tokens, 1)
    assert torch.allclose(gated, expected, atol=1e-6)
    assert torch.equal(gated[:, tokens:], x[:, tokens:])


def test_a_gate_for_another_chunk_is_refused():
    gate = torch.ones(1, T + 1, H // 2, W // 2)
    with pytest.raises(ValueError, match="another chunk length or size"):
        s2v.token_gate(gate, torch.zeros(1, 16, T, H, W), (1, 2, 2))
    # an odd latent size: core pads it up to whole patches, so the grid rounds up
    assert s2v.token_gate(torch.ones(2, T, 3, 4), torch.zeros(2, 16, T, 5, 7), (1, 2, 2)).shape == (2, T * 12, 1)


def test_the_injector_patch_needs_the_model_call():
    with pytest.raises(RuntimeError, match="outside the model's forward"):
        s2v._gated_injector(None, 0, None, None, 0)


def test_an_i2v_trunk_gets_image_to_video(comfy_cpu, tmp_path):
    """Core's WAN22_S2V has no image_to_video, which WAN21.concat_cond reads for a 36-channel trunk
    sampled without a start image; patched, it gets core's I2V answer: 20 zero channels."""
    paths = write_files(str(tmp_path), tiny_s2v(in_dim=36))
    plain = ours(paths)
    noise = torch.zeros(1, 16, T, H, W)
    with pytest.raises(AttributeError, match="image_to_video"):
        plain.model.concat_cond(noise=noise, device="cpu")
    patched = s2v.s2v_patched(plain)
    assert patched.object_patches[s2v.IMAGE_TO_VIDEO] is True
    patched.patch_model(load_weights=False)
    try:
        concat = patched.model.concat_cond(noise=noise, device="cpu")
    finally:
        patched.unpatch_model(unpatch_weights=False)
    assert concat.shape == (1, 20, T, H, W) and not concat.any()
    assert not hasattr(plain.model, "image_to_video")  # the object patch is undone


def test_a_t2v_trunk_keeps_core_s_concat(files):
    assert s2v.IMAGE_TO_VIDEO not in s2v.s2v_patched(ours(files)).object_patches


def rope_positions(patcher):
    """The temporal positions of every rope_encode call of the FramePack motion tokens, by call:
    the model's rope embedder recording the ids it is handed."""
    model = patcher.model.diffusion_model
    embedder = model.rope_embedder
    seen = []

    class Recording(torch.nn.Module):
        def forward(self, ids):
            seen.append(sorted(set(ids[0, :, 0].tolist())))
            return embedder(ids)

    model.rope_embedder = Recording()
    try:
        forward(patcher, motion=True)
    finally:
        model.rope_embedder = embedder
    return seen


def test_the_framepack_fix_puts_the_4x_tokens_at_the_official_positions(files):
    """Official Wan2.2 s2v_utils.py: f_sam = linspace(-f_o, -t_f - f_o + 1, seq_f) for the 4x bucket
    (f_o = 19 latents back, t_f = 16 latents, seq_f = 16 // 4 tokens), conjugated: -19, -14, -9, -4.
    Core places them at -19..-16; the 1x (-1) and 2x (-3) tokens are the same in both."""
    import numpy as np

    f_o, t_f, seq_f = -19, 16, 16 // 4
    official = sorted((-np.linspace(-f_o, (-t_f - f_o) + 1, seq_f).astype(int)).tolist())
    assert official == [-19, -14, -9, -4]
    plain = rope_positions(s2v.s2v_patched(ours(files), framepack_rope_fix=False))
    fixed = rope_positions(s2v.s2v_patched(ours(files), framepack_rope_fix=True))
    # the calls: the main tokens, then the motion tokens' 1x, 2x and 4x
    assert plain[1:] == [[-1.0], [-3.0], [-19.0, -18.0, -17.0, -16.0]]
    assert fixed[1:] == [[-1.0], [-3.0], [float(p) for p in official]]
    assert plain[0] == fixed[0] == [0.0, 1.0, 2.0]


def test_the_framepack_fix_is_a_toggle(files):
    core = core_load(files["full"])
    on = s2v.s2v_patched(ours(files), framepack_rope_fix=True)
    off = s2v.s2v_patched(on, framepack_rope_fix=False)
    kept = s2v.s2v_patched(on)
    assert s2v.FRAMEPACK_FORWARD in kept.object_patches and s2v.FRAMEPACK_FORWARD not in off.object_patches
    assert torch.equal(forward(off, motion=True), forward(core, motion=True))
    assert not torch.equal(forward(on, motion=True), forward(core, motion=True))
    assert torch.equal(forward(on), forward(core))  # no motion tokens: nothing to place


def test_the_framepack_fix_refuses_a_changed_core():
    class Packer:
        def forward(self, motion_latents, rope_embedder, add_last_motion=2):
            return rope_embedder.rope_encode(5, 2, 2, t_start=-20)

    class Model:
        frame_packer = Packer()

        def rope_encode(self, t, h, w, t_start=0, steps_t=None, **kwargs):
            return t

    with pytest.raises(RuntimeError, match="turn framepack_rope_fix off"):
        s2v._framepack_forward(None, Model())


def test_only_an_s2v_model_is_patched(comfy_cpu, tmp_path):
    from safetensors.torch import save_file

    import comfy.ops
    from comfy.ldm.wan.model import WanModel

    net = WanModel(model_type="t2v", dim=128, ffn_dim=256, num_heads=1, num_layers=2, operations=comfy.ops.disable_weight_init)
    path = str(tmp_path / "t2v.safetensors")
    save_file({key: torch.randn(value.shape) for key, value in net.state_dict().items()}, path)
    with pytest.raises(ValueError, match="not a Wan S2V model"):
        s2v.s2v_patched(core_load(path))


# --- Bernini's context tokens ----------------------------------------------------------------------

def repeat_e_values(entries, tokens):
    """The value core's repeat_e (as core's blocks apply it, broadcast) gives each of `tokens` tokens
    from the timestep entries `entries`."""
    from comfy.ldm.wan.model import repeat_e

    e = torch.tensor(entries, dtype=torch.float64)[None, :, None]
    return torch.broadcast_to(repeat_e(e, torch.zeros(1, tokens, 1)), (1, tokens, 1))[0, :, 0].tolist()


def layout_values(video, still, context):
    entries = s2v.timestep_entries(video, still, context)
    values = [1.0] * entries[0] + [0.0] * entries[1] + [1.0] * entries[2]
    return repeat_e_values(values, video + still + context)


@pytest.mark.parametrize("video, still, context", [
    (48, 40, 48),  # a source video at the video's size, reference and motion tokens: spans of 8, none cut
    (48, 40, 63),  # and an odd-sized reference image (15 tokens): the last span cut
    (48, 24, 15),
    (4, 2, 1),  # span 2 would need a cut, which core's repeat_e does not make below span 3: span 1
    (48, 0, 15),  # no reference or motion tokens: one timestep for every token
    (20 * 3520, 3520 + 5280, 20 * 3520 + 1590),  # 704 x 1280, 20 latents, a 480 x 848 reference image
])
def test_every_token_gets_its_part_s_timestep(comfy_cpu, video, still, context):
    """The video and context tokens the call's timestep (1 here), the reference and motion tokens 0,
    through core's own repeat_e."""
    assert layout_values(video, still, context) == [1.0] * video + [0.0] * still + [1.0] * context


def test_every_token_gets_its_part_s_timestep_at_random_sizes(comfy_cpu):
    import random

    rng = random.Random(0)
    for _ in range(300):
        video, still, context = rng.randint(1, 400), rng.randint(0, 200), rng.randint(1, 400)
        assert layout_values(video, still, context) == [1.0] * video + [0.0] * still + [1.0] * context, (video, still, context)


def test_the_spans_are_as_long_as_the_tokens_allow(comfy_cpu):
    # 704 x 1280, 20 latents, a reference and motion: the source video fills whole spans of 8800 tokens
    assert s2v.timestep_entries(20 * 3520, 3520 + 5280, 20 * 3520) == (8, 1, 8)
    assert s2v.timestep_entries(48, 0, 15) == (1, 0, 0)


def source_video(seed=4, frames=T, height=H, width=W):
    torch.manual_seed(seed)
    return torch.randn(1, 16, frames, height, width)


def in_context_reference(model, context_latents, audio=True, motion=False, reference_latent=None, control_video=None,
                         gate=None):
    """Core's in-context forward (comfy/ldm/wan/model.py WanModel._forward and forward_orig: each
    context latent padded to whole patches, embedded by the patch embedding, its tokens right after
    the video's, its rope block with source_id i + 1, the call's timestep) applied to core's S2V
    forward (WanModel_S2V.forward_orig), written out with one timestep per token: the video and
    context tokens t, the reference and motion tokens 0; the audio injector on the video tokens,
    its residual times `gate` per token; the video tokens unpatchified."""
    import comfy.ldm.common_dit
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    given = inputs()
    x, t = given["x"], given["t"]
    frames, height, width = x.shape[-3:]
    x = comfy.ldm.common_dit.pad_to_patch_size(x, model.patch_size)
    latents = [comfy.ldm.common_dit.pad_to_patch_size(latent, model.patch_size) for latent in context_latents]
    rope = [model.rope_encode(frames, height, width, device=x.device, dtype=x.dtype)]
    rope += [model.rope_encode(*latent.shape[-3:], device=x.device, dtype=x.dtype, source_id=i + 1) for i, latent in enumerate(latents)]
    with torch.no_grad():
        if audio:
            audio_global, audio_emb = model.casual_audio_encoder(given["audio_embed"][..., :x.shape[-3] * 4])
        video = model.patch_embedding(x)
        if control_video is not None:
            video = video + model.cond_encoder(control_video)
        grid = video.shape[2:]
        video = video.flatten(2).transpose(1, 2)
        seq_len = video.shape[1]
        mask = model.trainable_cond_mask.weight[:, None, None]
        parts = [video + mask[0]] + [model.patch_embedding(latent).flatten(2).transpose(1, 2) for latent in latents]
        steps = [float(t)] * sum(part.shape[1] for part in parts)
        if reference_latent is not None:
            ref = model.patch_embedding(reference_latent).flatten(2).transpose(1, 2)
            parts.append(ref + mask[1])
            rope.append(model.rope_encode(*reference_latent.shape[-3:], t_start=max(30, x.shape[2] + 9)))
            steps += [0.0] * ref.shape[1]
        if motion:
            packer = model.frame_packer
            motion_tokens, motion_rope = type(packer).forward(packer, given["reference_motion"], model)
            parts.append(motion_tokens + mask[2])
            rope.append(motion_rope)
            steps += [0.0] * motion_tokens.shape[1]
        tokens, freqs = torch.cat(parts, dim=1), torch.cat(rope, dim=1)
        e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, torch.tensor(steps)))[None]
        e0 = model.time_projection(e).unflatten(2, (6, model.dim))
        text = model.text_embedding(given["context"])
        scale = 1.0 if gate is None else s2v.token_gate(gate, x, model.patch_size)
        injector = model.audio_injector
        for i, block in enumerate(model.blocks):
            tokens = block(tokens, e=e0, freqs=freqs, context=text)
            if audio:
                tokens = type(injector).forward(injector, tokens, i, audio_emb, audio_global, seq_len, scale=scale)
        return model.unpatchify(model.head(tokens, e), grid)[:, :, :frames, :height, :width]


def test_core_s_s2v_fails_on_context_latents(files):
    """The cause: core's S2V forward ignores the context latents whose rope core's _forward adds."""
    with pytest.raises(RuntimeError, match="must match the size"):
        forward(core_load(files["full"]), context_latents=[source_video()])


@pytest.mark.parametrize("case", ["source video, reference, motion and pose", "odd-sized reference image and motion",
                                  "reference image alone", "reference latent of another size"])
def test_the_context_tokens_are_core_s_in_context_forward(files, case):
    """With BerniniConditioning's context latents the patched S2V model equals core's in-context
    forward applied to the S2V model, every token at its timestep (written out above), and the
    video tokens see the context: the output moves with it. A reference latent of another size than
    the video's: core's own spans (one per latent, as if the reference had the video's size) would
    give the last video tokens timestep 0, the blocks' and the head's alike."""
    torch.manual_seed(6)
    image = torch.randn(1, 16, 1, 6, 10)  # pads to 6 x 10: 15 tokens, no whole span of the video's
    conds, reference = {}, {}
    if case.startswith("source"):
        latents = [source_video()]
        conds = reference = {"reference_latent": torch.randn(1, 16, 1, H, W), "control_video": torch.randn(1, 16, T, H, W)}
        motion = True
    elif case.startswith("odd"):
        latents, motion = [source_video(), image], True
    elif case.endswith("another size"):
        latents, motion = [image], False
        conds = reference = {"reference_latent": torch.randn(1, 16, 2, H // 2, W // 2)}
    else:
        latents, motion = [image], False
    patched = s2v.s2v_patched(ours(files), framepack_rope_fix=False)
    core = core_load(files["full"]).model.diffusion_model
    got = forward(patched, motion=motion, context_latents=latents, **conds)
    expected = in_context_reference(core, latents, motion=motion, **reference)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(got, forward(patched, motion=motion, **conds), atol=1e-3)


def test_the_audio_gate_works_with_the_context_tokens(files):
    patched = s2v.s2v_patched(ours(files), framepack_rope_fix=False)
    core = core_load(files["full"]).model.diffusion_model
    latents = [source_video()]
    torch.manual_seed(7)
    gate = torch.rand(1, T, H // 2, W // 2) * 2
    got = forward(patched, motion=True, context_latents=latents, **{s2v.GATE: gate})
    torch.testing.assert_close(got, in_context_reference(core, latents, motion=True, gate=gate), rtol=1e-4, atol=1e-5)
    zero = forward(patched, motion=True, context_latents=latents, **{s2v.GATE: gate * 0})
    assert torch.equal(zero, forward(patched, audio=False, motion=True, context_latents=latents))
    assert not torch.allclose(got, zero, atol=1e-3)


def test_without_context_latents_the_patched_model_is_core(files):
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope_fix=False)
    assert patched.object_patches[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig
    assert patched.object_patches[s2v.HEAD_FORWARD] is s2v._context_head
    reference = {"reference_latent": torch.randn(1, 16, 1, H, W)}
    assert torch.equal(forward(patched, motion=True, **reference), forward(core, motion=True, **reference))
    assert torch.equal(forward(patched, context_latents=[]), forward(core))


def test_context_latents_need_a_16_channel_trunk(comfy_cpu, tmp_path):
    paths = write_files(str(tmp_path), tiny_s2v(in_dim=36))
    patched = s2v.s2v_patched(ours(paths))
    with pytest.raises(ValueError, match="need a 16-channel trunk"):
        forward(patched, context_latents=[source_video()])


def test_an_i2v_trunk_takes_no_reference_latent(comfy_cpu, tmp_path):
    """Core's S2V forward embeds the reference latent with the trunk's own patch embedding, which on an
    I2V trunk takes 36 channels (the video latent and its image concat): a 16-channel reference (the
    VAE's) fails in core's conv. The patched model refuses it first, saying what to do; without it the
    I2V trunk runs."""
    paths = write_files(str(tmp_path), tiny_s2v(in_dim=36))
    torch.manual_seed(8)
    x, reference = torch.randn(1, 36, T, H, W), torch.randn(1, 16, 1, H, W)
    with pytest.raises(RuntimeError, match="to have 36 channels"):
        forward(core_load(paths["full"]), x=x, reference_latent=reference)
    patched = s2v.s2v_patched(ours(paths))
    with pytest.raises(ValueError, match="takes no reference image"):
        forward(patched, x=x, reference_latent=reference)
    with pytest.raises(ValueError, match="takes no reference image"):
        forward(patched, x=x, reference_latent=reference, context_latents=[source_video()])
    assert forward(patched, x=x, motion=True).shape == (1, 16, T, H, W)


def test_a_block_s_own_dit_patch_runs_inside_the_context_tokens(files):
    """A dit replace patch the call brings (core's skip layer guidance, another pack's) runs inside the
    context tokens' patch, on the joined sequence and its rope; the call's options keep their own."""
    patched = s2v.s2v_patched(ours(files), framepack_rope_fix=False)
    latents = [source_video()]
    seen = []

    def passing(args, extra):
        seen.append((args["img"].shape[1], args["pe"].shape[1]))
        return extra["original_block"](args)

    options = {"patches_replace": {"dit": {("double_block", 1): passing}}}
    got = forward(patched, motion=True, context_latents=latents, options=options)
    joined = T * (H // 2) * (W // 2) * 2 + 24  # the video's and the source video's tokens, and 24 motion tokens
    assert seen == [(joined, joined)]
    assert options == {"patches_replace": {"dit": {("double_block", 1): passing}}}
    assert torch.equal(got, forward(patched, motion=True, context_latents=latents))


def test_the_context_tokens_take_one_timestep_per_batch_row(files):
    model = core_load(files["full"]).model.diffusion_model
    with pytest.raises(ValueError, match="per-frame timesteps"):
        s2v.ContextTokens(model, torch.zeros(1, 16, T, H, W), torch.zeros(1, T), [source_video()], None)


def test_the_forward_orig_and_head_patches_need_the_model_call():
    with pytest.raises(RuntimeError, match="outside the model's forward"):
        s2v._context_forward_orig(None, None, None, context_latents=[None])
    with pytest.raises(RuntimeError, match="outside the model's forward"):
        s2v._context_head(None, None)
