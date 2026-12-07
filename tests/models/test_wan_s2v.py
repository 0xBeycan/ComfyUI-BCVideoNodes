"""The S2V model package against core ComfyUI itself: a tiny Wan S2V model (core's WanModel_S2V, width
128, 2 blocks, random weights, tests/s2v_fakes.py) written as a full S2V file, a trunk and the S2V
module. The trunk with the module attached loads through core's own detection and loading exactly
as core loads the full file (with the trunk's key prefix and its quantisation metadata, and an int8
convrot module's: its recipe's layers core's quantized tensors, the output close to bf16's); the
patched model's forward equals core's where the patches change nothing, gates the audio
injector's residual per token, takes image_to_video on an I2V trunk, puts the FramePack 4x
motion tokens at the official temporal positions, runs the official audio history (the official
cal_audio_emb written out: latent i reads buckets 4i-5..4i+3 of its window, and a window
front-padded with 3 copies of its first bucket gives core's own output), and with Bernini's context
latents equals core's
in-context forward applied to the S2V model (written out with one timestep per token), its
timestep layout checked through core's own repeat_e, a block's own dit replace patch run inside
the context tokens' one. Runs where ComfyUI is importable.
"""
import json

import pytest

torch = pytest.importorskip("torch")

from cointeract_fakes import checkpoint, ci
from s2v_fakes import cpu_options, s2v, tiny_s2v, write_files
from while_sampling_fakes import sampling, while_sampling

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


# convert_to_quant's --wan filter on a trunk (docs/wan-audio.md): the block Linears only, 10 a block (the 400
# int8 convrot layers of a 40-block S2V file); its embeddings, time projection and head stay 16-bit
WAN_FILTER = r"norm|text_embedding|time_embedding|time_projection|head\.head"
# the S2V module's int8 convrot recipe (docs/wan-audio.md): no --wan filter (it keeps every S2V-module
# layer 16-bit), the audio injector's attention quantized, the rest of the module excluded
MODULE_EXCLUDE = r"casual_audio_encoder|cond_encoder|frame_packer|trainable_cond_mask|injector_adain_layers"


@pytest.mark.parametrize("int8_matmul", [False, True])
@pytest.mark.parametrize("trunk_int8", [False, True])
def test_an_int8_convrot_module_loads_quantized(comfy_cpu, tmp_path, monkeypatch, trunk_int8, int8_matmul):
    """The S2V module converted to int8 convrot by its recipe (the injector's q, k, v, o, rotation groups of
    256), attached to a bf16 trunk or to an int8 convrot one (--wan): it loads exactly as core loads the
    full file holding both, those layers hold core's quantized tensors and the module's other layers do
    not, and the model's output is close to the bf16 files' (the cosine is printed), with the quantized
    layers dequantized (a device without int8 compute: MPS) or through core's int8 matmul (CUDA's path)."""
    import json

    import comfy.model_management
    from comfy.quant_ops import QuantizedTensor

    monkeypatch.setattr(comfy.model_management, "supports_int8_compute", lambda device=None: int8_matmul)
    from quant_fakes import cosine, ctq_layers, int8_convrot
    from safetensors.torch import load_file, save_file

    state = {key: value.to(torch.bfloat16) for key, value in tiny_s2v(width=256).items()}
    paths = write_files(str(tmp_path), state)
    module, trunk = load_file(paths["module"]), load_file(paths["trunk"])
    module_layers = ctq_layers(module, MODULE_EXCLUDE)
    injectors = {key.split(".")[2] for key in module if key.startswith("audio_injector.injector.")}
    assert module_layers == sorted(f"audio_injector.injector.{i}.{p}" for i in injectors for p in "qkvo")
    trunk_layers = ctq_layers(trunk, WAN_FILTER)
    assert trunk_layers == sorted(f"blocks.{b}.{name}" for b in range(2) for name in (
        *(f"{attn}.{p}" for attn in ("self_attn", "cross_attn") for p in "qkvo"), "ffn.0", "ffn.2"))
    module, module_meta = int8_convrot(module, module_layers)
    trunk, trunk_meta = int8_convrot(trunk, trunk_layers) if trunk_int8 else (trunk, {})
    int8 = {name: str(tmp_path / f"{name}_int8_convrot.safetensors") for name in ("module", "trunk", "full")}
    save_file(module, int8["module"], metadata=module_meta)
    save_file(trunk, int8["trunk"], metadata=trunk_meta)
    layers = {**json.loads(trunk_meta.get("_quantization_metadata", '{"layers": {}}'))["layers"],
              **json.loads(module_meta["_quantization_metadata"])["layers"]}
    save_file({**trunk, **module}, int8["full"], metadata={"_quantization_metadata": json.dumps({"layers": layers})})

    attached = ours(int8)
    assert same_weights(weights(attached), weights(core_load(int8["full"])))
    model = attached.model.diffusion_model
    for layer in module_layers + (trunk_layers if trunk_int8 else []):
        weight = model.get_submodule(layer).weight
        assert isinstance(weight, QuantizedTensor) and weight._params.convrot and weight._params.convrot_groupsize == 256
        assert model.get_submodule(layer)._full_precision_mm is not int8_matmul
    for layer in ("audio_injector.injector_adain_layers.0.linear", "casual_audio_encoder.encoder.final_linear",
                  "text_embedding.0", *([] if trunk_int8 else trunk_layers)):
        assert not isinstance(model.get_submodule(layer).weight, QuantizedTensor), layer
    assert not isinstance(model.trainable_cond_mask.weight, QuantizedTensor)
    similarity = cosine(forward(ours(paths)), forward(attached))
    print(f"S2V int8 convrot module{' and trunk' if trunk_int8 else ''}, {'int8 matmul' if int8_matmul else 'dequantized'}: "
          f"cosine {similarity:.6f} to the bf16 files")
    assert similarity > 0.999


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

def inputs(seed=1, latents=T, height=H, width=W):
    torch.manual_seed(seed)
    return {"x": torch.randn(1, 16, latents, height, width), "t": torch.tensor([500.0]), "context": torch.randn(1, 8, 4096),
            "audio_embed": torch.randn(1, 25, 1024, 4 * latents), "reference_motion": torch.randn(1, 16, 19, height, width)}


def forward(patcher, audio=True, motion=False, x=None, options=None, given=None, **conds):
    """The diffusion model's forward, as core's sampling calls it: the patcher's object patches
    applied, inside its SAMPLER_SAMPLE wrappers (the methods it replaces set) and its wrappers in
    transformer_options, with `options`; `x` the latent (default: `given`'s, inputs() when None)."""
    given = inputs() if given is None else given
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
            return sampling(patcher, lambda: patcher.model.diffusion_model(
                given["x"], given["t"], context=given["context"],
                transformer_options={"wrappers": patcher.wrappers, **(options or {})}, **kwargs))
    finally:
        patcher.unpatch_model(unpatch_weights=False)


def test_without_a_gate_the_patched_model_is_core(files):
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
    assert s2v.is_patched(patched) and not s2v.is_patched(core)
    assert torch.equal(forward(patched), forward(core))
    assert torch.equal(forward(patched, motion=True), forward(core, motion=True))


def test_a_gate_of_one_is_core_and_a_gate_of_zero_is_no_audio(files):
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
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
    plain = rope_positions(s2v.s2v_patched(ours(files), framepack_rope="core"))
    fixed = rope_positions(s2v.s2v_patched(ours(files), framepack_rope="official"))
    # the calls: the main tokens, then the motion tokens' 1x, 2x and 4x
    assert plain[1:] == [[-1.0], [-3.0], [-19.0, -18.0, -17.0, -16.0]]
    assert fixed[1:] == [[-1.0], [-3.0], [float(p) for p in official]]
    assert plain[0] == fixed[0] == [0.0, 1.0, 2.0]


def test_the_framepack_fix_is_on_unless_a_pod_arm_turns_it_off(files):
    """A model patched first gets the official positions (the loader's, or a core-loaded model in a
    sampler); the pod arms set temporal or core; None keeps an already-patched model's choice."""
    core = core_load(files["full"])
    first = s2v.s2v_patched(core_load(files["full"]), audio_prefix=False)
    assert while_sampling.replacements(first)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward
    temporal = s2v.s2v_patched(first.clone(), framepack_rope="temporal")
    off = s2v.s2v_patched(first.clone(), framepack_rope="core")
    assert while_sampling.replacements(temporal)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_temporal_forward
    assert s2v.FRAMEPACK_FORWARD not in while_sampling.replacements(off)
    assert while_sampling.replacements(first)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward  # the model cloned from keeps its own
    assert s2v.FRAMEPACK_FORWARD not in while_sampling.replacements(s2v.s2v_patched(off.clone()))  # kept
    assert while_sampling.replacements(s2v.s2v_patched(temporal.clone()))[s2v.FRAMEPACK_FORWARD] is s2v._framepack_temporal_forward
    assert torch.equal(forward(off, motion=True), forward(core, motion=True))
    assert not torch.equal(forward(first, motion=True), forward(core, motion=True))
    assert torch.equal(forward(first), forward(core))  # no motion tokens (chunk 0): nothing to place
    with pytest.raises(ValueError, match="framepack_rope must be one of official, temporal, core"):
        s2v.s2v_patched(first.clone(), framepack_rope="on")


def test_the_framepack_fix_refuses_a_changed_core():
    class Packer:
        def forward(self, motion_latents, rope_embedder, add_last_motion=2):
            return rope_embedder.rope_encode(5, 2, 2, t_start=-20)

    class Model:
        frame_packer = Packer()

        def rope_encode(self, t, h, w, t_start=0, steps_t=None, **kwargs):
            return t

    with pytest.raises(RuntimeError, match="no longer encodes its motion tokens as the pack expects"):
        s2v._framepack_forward(None, Model())


# --- the official audio history ---------------------------------------------------------------------

def audio_window(buckets, seed=9):
    torch.manual_seed(seed)
    return torch.randn(1, 25, 1024, buckets)


def official_cal_audio_emb(encoder, audio_input, motion_frames=(73, 19)):
    """Wan2.2 model_s2v.py:683-694 (CoInteract wan_video_dit_s2v.py:1135-1141 the same), written out on
    core's encoder: the window's first bucket repeated motion_frames[0] times before it, the encoder
    run, the first motion_frames[1] latents of both outputs dropped."""
    audio_input = torch.cat([audio_input[..., 0:1].repeat(1, 1, 1, motion_frames[0]), audio_input], dim=-1)
    audio_emb_global, audio_emb = type(encoder).forward(encoder, audio_input)
    return audio_emb_global[:, motion_frames[1]:], audio_emb[:, motion_frames[1]:]


def prefixed(model, features):
    """The patched audio encoder on `features`, as the model call in progress."""
    s2v._call.current = (model, None)
    try:
        return s2v._prefixed_audio_encoder(features)
    finally:
        s2v._call.current = None


@pytest.mark.parametrize("buckets", [80, 81])
def test_the_audio_history_is_the_official_cal_audio_emb(files, buckets):
    """80 buckets (an S2V chunk of 20 latents) and 81 (CoInteract's window): 20 latents either way."""
    model = s2v.s2v_patched(ours(files)).model.diffusion_model
    window = audio_window(buckets)
    with torch.no_grad():
        got = prefixed(model, window)
        expected = official_cal_audio_emb(model.casual_audio_encoder, window)
    assert [part.shape[1] for part in got] == [20, 20]
    assert all(torch.equal(a, b) for a, b in zip(got, expected))
    assert s2v.MOTION_FRAMES == 73 and s2v.MOTION_LATENTS == 19


def read_buckets(encode, buckets):
    """For each output latent of `encode` on a window of `buckets` buckets, the buckets its two outputs
    depend on (non-zero gradient)."""
    window = audio_window(buckets).requires_grad_(True)
    out = encode(window)
    reads = []
    for latent in range(out[0].shape[1]):
        grad, = torch.autograd.grad(sum(part[:, latent].sum() for part in out), window, retain_graph=True)
        reads.append(grad.abs().sum(dim=(0, 1, 2)).nonzero().flatten().tolist())
    return reads


def test_audio_latent_i_reads_buckets_4i_minus_5_to_4i_plus_3(files):
    """The official history: latent i ends at bucket 4i + 3 of its window and reads 4i - 5 .. 4i + 3, the
    window's first bucket standing in for those before it. Core's encoder: latent i ends at 4i."""
    model = s2v.s2v_patched(ours(files)).model.diffusion_model
    encoder = model.casual_audio_encoder
    official = read_buckets(lambda window: prefixed(model, window), 80)
    core = read_buckets(lambda window: type(encoder).forward(encoder, window), 80)
    assert len(official) == len(core) == 20
    assert official == [list(range(max(0, 4 * i - 5), 4 * i + 4)) for i in range(20)]
    assert core == [list(range(max(0, 4 * i - 8), 4 * i + 1)) for i in range(20)]


def test_a_window_front_padded_with_its_first_bucket_three_times_is_core_s(files):
    """The S2V first chunk: its window starts 3 buckets before bucket 0, bucket 0 in their place
    (pipelines/audio_video.py): the patched model's output is core's on the unpadded window, to float32
    rounding (the longer window can sum in another order on the CPU)."""
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope="core")
    audio = inputs()["audio_embed"]
    padded = torch.cat([audio[..., :1].repeat(1, 1, 1, 3), audio], dim=-1)  # core cuts it to 4 x T
    assert torch.allclose(forward(patched, audio=False, audio_embed=padded), forward(core), rtol=0, atol=1e-5)
    assert not torch.allclose(forward(patched), forward(core), rtol=0, atol=1e-5)


def test_the_audio_history_is_on_unless_a_pod_arm_turns_it_off(files):
    """A model patched first gets the official audio history; the pod arm audio_prefix False takes it off;
    None keeps an already-patched model's choice."""
    core = core_load(files["full"])
    on = s2v.s2v_patched(ours(files), framepack_rope="core")
    off = s2v.s2v_patched(on.clone(), audio_prefix=False)
    assert while_sampling.replacements(on)[s2v.AUDIO_ENCODER_FORWARD] is s2v._prefixed_audio_encoder
    assert s2v.AUDIO_ENCODER_FORWARD not in while_sampling.replacements(off)
    assert s2v.AUDIO_ENCODER_FORWARD in while_sampling.replacements(on)  # the model cloned from keeps its own
    assert s2v.AUDIO_ENCODER_FORWARD not in while_sampling.replacements(s2v.s2v_patched(off.clone()))  # kept
    assert s2v.AUDIO_ENCODER_FORWARD in while_sampling.replacements(s2v.s2v_patched(off.clone(), audio_prefix=True))
    assert s2v.AUDIO_ENCODER_FORWARD in while_sampling.replacements(s2v.s2v_patched(on.clone()))
    assert torch.equal(forward(off), forward(core))
    assert torch.equal(forward(on, audio=False), forward(core, audio=False))  # no audio: nothing to prefix


def test_the_audio_encoder_patch_needs_the_model_call():
    with pytest.raises(RuntimeError, match="outside the model's forward"):
        s2v._prefixed_audio_encoder(None)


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
                         gate=None, given=None, source_ids=None):
    """Core's in-context forward (comfy/ldm/wan/model.py WanModel._forward and forward_orig: each
    context latent padded to whole patches, embedded by the patch embedding, its tokens right after
    the video's, its rope block with source_id i + 1 (or `source_ids`), the call's timestep) applied
    to core's S2V forward (WanModel_S2V.forward_orig), written out with one timestep per token, as the
    official S2V model splits them (Wan2.2 model_s2v.py): the video and context tokens t, the
    reference and motion tokens 0; the audio injector on the video tokens, its residual times `gate`
    per token; the video tokens unpatchified. `given`: the call's inputs (default inputs())."""
    import comfy.ldm.common_dit
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    given = inputs() if given is None else given
    source_ids = [i + 1 for i in range(len(context_latents))] if source_ids is None else source_ids
    x, t = given["x"], given["t"]
    frames, height, width = x.shape[-3:]
    x = comfy.ldm.common_dit.pad_to_patch_size(x, model.patch_size)
    latents = [comfy.ldm.common_dit.pad_to_patch_size(latent, model.patch_size) for latent in context_latents]
    rope = [model.rope_encode(frames, height, width, device=x.device, dtype=x.dtype)]
    rope += [model.rope_encode(*latent.shape[-3:], device=x.device, dtype=x.dtype, source_id=source_id)
             for latent, source_id in zip(latents, source_ids)]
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
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
    core = core_load(files["full"]).model.diffusion_model
    got = forward(patched, motion=motion, context_latents=latents, **conds)
    expected = in_context_reference(core, latents, motion=motion, **reference)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(got, forward(patched, motion=motion, **conds), atol=1e-3)


def test_the_audio_gate_works_with_the_context_tokens(files):
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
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
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
    assert while_sampling.replacements(patched)[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig
    assert while_sampling.replacements(patched)[s2v.HEAD_FORWARD] is s2v._context_head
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
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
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


# --- the timestep layout without context latents ---------------------------------------------------

def core_counts(model, height, width, references, motion):
    """Core's own token counts (its patch embedding and FramePackMotioner on zeros): the video's per
    latent (padded to whole patches) and the reference and motion tokens' (the reference unpadded)."""
    import comfy.ldm.common_dit

    with torch.no_grad():
        frame = comfy.ldm.common_dit.pad_to_patch_size(torch.zeros(1, 16, 1, height, width), model.patch_size)
        per_latent = model.patch_embedding(frame).flatten(2).shape[-1]
        still = model.patch_embedding(torch.zeros(1, 16, references, height, width)).flatten(2).shape[-1] if references else 0
        if motion:
            still += type(model.frame_packer).forward(model.frame_packer, torch.zeros(1, 16, 19, height, width), model)[0].shape[1]
    return per_latent, still


def core_spans_misplace(latents, per_latent, still, references, motion):
    """Brute force: core's own t layout (forward_orig: an entry per latent and per reference latent,
    with motion each doubled and 3 zeros more) spread by core's repeat_e over the tokens: whether
    some video token gets a zero entry or some reference / motion token the video's."""
    video = latents * per_latent
    entries = [1.0] * latents + [0.0] * references
    if motion:
        entries = [value for value in entries for _ in range(2)] + [0.0] * 3
    got = repeat_e_values(entries, video + still)
    return got[:video] != [1.0] * video or got[video:] != [0.0] * still


def meta(*shape):
    return torch.empty(*shape, device="meta")


# the latents whose chunks with motion core's spans misplace (rd2 pass-2 timestep_layout_check: S2V 1
# reference latent, CoInteract 2), per size (width, height); chunks without motion never
MISPLACED = {(1280, 720): {1: range(1, 18), 2: range(1, 17)}, (720, 1280): {1: range(1, 18), 2: range(1, 17)},
             (832, 480): {1: range(1, 11), 2: range(1, 10)}, (960, 544): {1: range(1, 13), 2: range(1, 12)},
             (704, 1280): {1: range(0), 2: range(0)}}


@pytest.mark.parametrize("size", list(MISPLACED))
def test_the_gate_is_core_s_own_layout(files, size):
    """core_misplaces (the integer gate) equals a brute-force count of core's layout for 1 to 21
    latents, S2V's 1 and CoInteract's 2 reference latents, with and without motion; misplaced exactly
    at the latents the R&D pass measured, and never without motion."""
    model = core_load(files["full"]).model.diffusion_model
    width, height = size
    lh, lw = height // 8, width // 8
    for references in (1, 2):
        for motion in (True, False):
            found = [latents for latents in range(1, 22)
                     if s2v.core_misplaces(model, meta(1, 16, latents, lh, lw), meta(1, 16, references, lh, lw),
                                           meta(1, 16, 19, lh, lw) if motion else None)]
            per_latent, still = core_counts(model, lh, lw, references, motion)
            assert still == s2v.still_tokens(model, meta(1, 16, references, lh, lw), meta(1, 16, 19, lh, lw) if motion else None)
            brute = [latents for latents in range(1, 22) if core_spans_misplace(latents, per_latent, still, references, motion)]
            assert found == brute, (size, references, motion)
            assert found == (list(MISPLACED[size][references]) if motion else []), (size, references, motion)


@pytest.mark.parametrize("latents", [1, 2])
@pytest.mark.parametrize("references", [1, 2])
@pytest.mark.parametrize("motion", [True, False])
def test_core_s_misplaced_timesteps_are_fixed(files, latents, references, motion):
    """A misaligned latent (20 x 20: FramePack gives 141 motion tokens, the official 150): the patched
    model equals the forward written out with one timestep per token (the official split), core
    differs where its spans misplace a video token; the pod arm timestep_layout core is core."""
    given = inputs(latents=latents, height=20, width=20)
    torch.manual_seed(9)
    reference = {"reference_latent": torch.randn(1, 16, references, 20, 20)}
    core = core_load(files["full"])
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
    arm = s2v.s2v_patched(patched.clone(), timestep_layout="core")
    got = forward(patched, motion=motion, given=given, **reference)
    expected = in_context_reference(core.model.diffusion_model, [], motion=motion, given=given, **reference)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)
    model = core.model.diffusion_model
    misplaced = s2v.core_misplaces(model, given["x"], reference["reference_latent"], given["reference_motion"] if motion else None)
    assert misplaced == (motion and (latents, references) != (2, 2))
    core_out = forward(core, motion=motion, given=given, **reference)
    assert torch.equal(forward(arm, motion=motion, given=given, **reference), core_out)
    if misplaced:
        assert not torch.allclose(core_out, expected, atol=1e-3)
    else:  # core's own forward ran
        assert torch.equal(got, core_out)


def test_the_cointeract_moe_runs_on_the_fixed_layout(files, monkeypatch):
    """CoInteract's checkpoint on the model (its MoE on every block's FFN while it samples), then the S2V
    patches: at a misplacing size the per-token route runs the MoE in every block."""
    state = tiny_s2v()
    lora, moe = ci.split(checkpoint(state))
    patched = s2v.s2v_patched(ci.cointeract_patched(ours(files), lora, moe), framepack_rope="core")
    calls = []
    counted = {}
    for index in range(2):
        inner = while_sampling.model_object(patched, ci.FFN_FORWARD.format(index))
        counted[ci.FFN_FORWARD.format(index)] = lambda x, inner=inner: calls.append(x.shape[1]) or inner(x)
    while_sampling.set_while_sampling(patched, counted)
    given = inputs(latents=1, height=20, width=20)
    reference = torch.randn(1, 16, 2, 20, 20)
    model = patched.model.diffusion_model
    assert s2v.core_misplaces(model, given["x"], reference, given["reference_motion"])
    tokens = []
    real = s2v.ContextTokens.__init__

    def recording(self, *args, **kwargs):
        tokens.append(len(args[3]))
        real(self, *args, **kwargs)

    monkeypatch.setattr(s2v.ContextTokens, "__init__", recording)
    forward(patched, motion=True, given=given, reference_latent=reference)
    assert tokens == [0]  # the route, without context latents
    assert calls == [100 + 200 + 141] * 2  # every block's FFN on the whole sequence (video, references, motion)


# --- the FramePack positions -----------------------------------------------------------------------

def official_motion_rope(model, height, width, spatial=True):
    """The motion tokens' rope as the official FramePackMotioner builds it (Wan2.2 motioner.py grids
    and s2v_utils.rope_precompute, written out): per bucket (1x, 2x, 4x) the temporal positions
    linspace(-f_o, -t_f - f_o + 1, seq_f).astype(int) conjugated (-1; -3; -19, -14, -9, -4) and the
    spatial ones linspace(0, t_h - 1, seq_h).astype(int) with t_h = height // 2 (core's float
    linspace without the truncation when not `spatial`); rope_params' complex frequencies, the head
    dim split as the model's rope embedder splits it. [tokens, head_dim / 2] complex128."""
    import numpy as np

    d = model.dim // model.num_heads
    sizes = [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)]
    freqs = [torch.outer(torch.arange(1024, dtype=torch.float64), 1.0 / torch.pow(10000, torch.arange(0, n, 2).to(torch.float64) / n))
             for n in sizes]
    out = []
    for f_o, t_f, seq_f, cut in ((-1, 1, 1, 2), (-3, 2, 1, 4), (-19, 16, 4, 8)):
        f_sam = np.linspace(-f_o, (-t_f - f_o) + 1, seq_f).astype(int)
        seq_h, seq_w = height // cut, width // cut
        rows = np.linspace(0, height // 2 - 1, seq_h)
        columns = np.linspace(0, width // 2 - 1, seq_w)
        if spatial or cut == 2:
            rows, columns = rows.astype(int), columns.astype(int)
        for f in f_sam:
            for row in rows:
                for column in columns:
                    angles = torch.cat([-float(f) * freqs[0][1], float(row) * freqs[1][1], float(column) * freqs[2][1]])
                    out.append(torch.polar(torch.ones_like(angles), angles))
    return torch.stack(out)


def as_complex(rope):
    """Core's rope [1, tokens, 1, head_dim / 2, 2, 2] ([[cos, -sin], [sin, cos]]) as cos + i sin."""
    return torch.complex(rope[0, :, 0, :, 0, 0].double(), rope[0, :, 0, :, 1, 0].double())


@pytest.mark.parametrize("size", [(832, 480), (704, 1280), (720, 1280)])
def test_the_framepack_rope_is_the_official_one(files, size):
    """The motion tokens' rope at the official grids, written out from rope_precompute: the official
    positions (temporal and whole spatial ones), the pod arm temporal (core's fractional spatial
    positions), and core's (neither), which differs from it where the spatial positions are fractional."""
    model = core_load(files["full"]).model.diffusion_model
    width, height = size
    motion = torch.zeros(1, 16, 19, height // 8, width // 8)
    with torch.no_grad():
        _, official = s2v._framepack_forward(motion, model)
        _, temporal = s2v._framepack_temporal_forward(motion, model)
        _, core = type(model.frame_packer).forward(model.frame_packer, motion, model)
    lh, lw = height // 8, width // 8
    torch.testing.assert_close(as_complex(official), official_motion_rope(model, lh, lw), rtol=0, atol=1e-5)
    torch.testing.assert_close(as_complex(temporal), official_motion_rope(model, lh, lw, spatial=False), rtol=0, atol=1e-5)
    assert official.shape == temporal.shape == core.shape and not torch.allclose(core, temporal, atol=1e-3)
    assert not torch.allclose(official, temporal, atol=1e-3)


def test_the_patches_go_on_the_given_clone_in_place(files):
    """A sampler hands its one clone of the model (ModelSamplingSD3's): the S2V patches and Bernini's APG go
    on it in place, never on a clone of it (CLAUDE.md, Coding style); the handed model stays as it is."""
    handed = core_load(files["full"])
    run = handed.clone()
    assert s2v.s2v_patched(run) is run and s2v.is_patched(run) and not s2v.is_patched(handed)
    assert s2v.guided(run, s2v.V2V_APG) is run and "sampler_cfg_function" in run.model_options
    assert "sampler_cfg_function" not in handed.model_options and run.parent is handed


def test_a_core_loaded_model_gets_the_official_patches(files):
    """A model core's Load Diffusion Model loaded (the S2V sampler, the CoInteract sampler) is patched
    by the sampler: the FramePack fix and the timestep layout, official."""
    patched = s2v.s2v_patched(core_load(files["full"]))
    assert while_sampling.replacements(patched)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward
    assert while_sampling.replacements(patched)[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig
    arm = s2v.s2v_patched(patched.clone(), timestep_layout="core")
    assert while_sampling.replacements(arm)[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig
    assert while_sampling.replacements(patched)[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig  # the model cloned from keeps its own
    assert while_sampling.replacements(s2v.s2v_patched(arm.clone()))[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig  # kept
    with pytest.raises(ValueError, match="timestep_layout must be one of official, core"):
        s2v.s2v_patched(patched.clone(), timestep_layout="per_token")


# --- Bernini's source ids --------------------------------------------------------------------------

def images(count, seed=11):
    torch.manual_seed(seed)
    return [torch.randn(1, 16, 1, 4, 6) for _ in range(count)]


@pytest.mark.parametrize("count", [6, 7, 8, 9, 10])
def test_more_than_five_streams_share_bernini_s_trained_ids(files, count):
    """Past 5 context streams the rope source ids are Bernini's: linspace(1, 5, n) (wan_diffusion.py,
    max_trained_src_id 5), recorded through the model's rope_encode after core's own 1..n; the output
    equals the in-context forward written out at those ids."""
    patched = s2v.s2v_patched(ours(files), framepack_rope="core", audio_prefix=False)
    latents = images(count)
    model = patched.model.diffusion_model
    seen = []
    real = type(model).rope_encode

    def recording(*args, source_id=0, **kwargs):
        seen.append(source_id)
        return real(model, *args, source_id=source_id, **kwargs)

    model.rope_encode = recording
    try:
        got = forward(patched, context_latents=latents)
    finally:
        del model.rope_encode
    official = torch.linspace(1.0, 5.0, count).tolist()
    assert seen == [0] + list(range(1, count + 1)) + official
    expected = in_context_reference(core_load(files["full"]).model.diffusion_model, latents, source_ids=official)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("count", [1, 5])
def test_up_to_five_streams_keep_core_s_rope(files, count):
    model = core_load(files["full"]).model.diffusion_model
    x = torch.zeros(1, 16, T, H, W)
    latents = images(count)
    freqs = torch.cat([model.rope_encode(T, H, W)] + [model.rope_encode(*latent.shape[-3:], source_id=i + 1)
                                                      for i, latent in enumerate(latents)], dim=1)
    tokens = s2v.ContextTokens(model, x, torch.tensor([500.0]), latents, freqs)
    assert torch.equal(tokens.rope, freqs[:, T * (H // 2) * (W // 2):])


# --- Bernini's APG ---------------------------------------------------------------------------------

def bernini_v2v_apg(x0_cond, x0_uncond, scale, eta, norm_threshold):
    """Bernini's v2v_apg on the x0 predictions, written out from bytedance/Bernini wan_diffusion.py
    (_normalize_diff with a momentum buffer of momentum 0, normalized_guidance)."""
    import torch.nn.functional as F

    diff = x0_cond - x0_uncond  # momentum 0: the buffer's running average is the diff itself
    if norm_threshold > 0:
        ones = torch.ones_like(diff)
        diff_norm = diff.norm(p=2, dim=[-1, -2, -4], keepdim=True)
        diff = diff * torch.minimum(ones, norm_threshold / diff_norm)
    v0, v1 = diff.double(), x0_cond.double()
    v1 = F.normalize(v1, dim=[-1, -2, -4])  # ty: ignore[invalid-argument-type]  normalize annotates dim int, but its docstring takes "int or tuple of ints" and its body passes dim to Tensor.norm, which reduces over the list
    v0_parallel = (v0 * v1).sum(dim=[-1, -2, -4], keepdim=True) * v1
    v0_orthogonal = v0 - v0_parallel
    return x0_uncond + scale * (v0_orthogonal.to(diff.dtype) + eta * v0_parallel.to(diff.dtype))


class Patcher:
    """The ModelPatcher call guidance makes: set_model_sampler_cfg_function."""

    def __init__(self):
        self.model_options = {}

    def set_model_sampler_cfg_function(self, function, disable_cfg1_optimization=False):
        self.model_options["sampler_cfg_function"] = function
        self.model_options["disable_cfg1_optimization"] = disable_cfg1_optimization


@pytest.mark.parametrize("threshold", [50.0, 2.0, 0.0])
def test_v2v_apg_is_bernini_s(threshold):
    """On random [B, C, T, H, W] predictions, at each expert's scale: core's CFG gets input - x0 back,
    x0 Bernini's APG, normalised per frame (core's APG node's per-channel norm is another result)."""
    torch.manual_seed(12)
    x = torch.randn(2, 16, 5, 6, 10)
    cond, uncond = x + torch.randn_like(x) * 3, x + torch.randn_like(x) * 3
    patched = s2v.guided(Patcher(), s2v.V2V_APG, 0.5, threshold)
    function = patched.model_options["sampler_cfg_function"]
    assert patched.model_options["disable_cfg1_optimization"] is True
    for scale in (4.0, 3.2, 1.0):  # Bernini-R's high and low expert (omega_txt 4.0, x0.8), and 1
        args = {"cond_denoised": cond, "uncond_denoised": uncond, "cond_scale": scale, "input": x}
        expected = bernini_v2v_apg(cond, uncond, scale, 0.5, threshold)
        torch.testing.assert_close(x - function(args), expected, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(expected, uncond + scale * (cond - uncond), atol=1e-3)
    per_channel = torch.nn.functional.normalize(cond.double(), dim=[-1, -2, -3])
    assert not torch.allclose(per_channel, torch.nn.functional.normalize(cond.double(), dim=[-1, -2, -4]))


def test_v2v_is_core_s_cfg():
    plain = Patcher()
    assert s2v.guided(plain, s2v.V2V) is plain and not plain.model_options
    assert (s2v.APG_ETA, s2v.APG_NORM_THRESHOLD) == (0.5, 50.0)  # Bernini's cli.py defaults
    with pytest.raises(ValueError, match="bernini_guidance must be one of v2v, v2v_apg"):
        s2v.guided(plain, "rv2v")
