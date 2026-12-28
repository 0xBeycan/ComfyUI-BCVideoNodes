"""models/common/tts/lora.py and EngineModel.load(loras) (models/common/engine.py): a LoRA file's layers mapped onto a
tiny Qwen3-TTS talker's (tests/qwen3_tts_fakes.py, the real architecture), a tiny bf16 layer computed in float32 and a
tiny int8 ConvRot layer, run through core's real ModelPatcher and load_models_gpu on the CPU. A Linear with a LoRA
against PEFT's LoRA Linear written out (its own output plus strength x alpha / rank x up(down(x)), computed in float32
on the input cast to float32, cast back to the output's dtype): bit for bit, its weight untouched; in float32 compute
on bf16 weights, close to the exact output where core's merged weight is not; an int8 ConvRot weight never quantized
again; strength 0, and switching back to the model as loaded, give its output bit for bit; a captured step is captured
again once a LoRA set is put on or taken off. A LoRA on a convolution is merged by core's patches. The formats (PEFT
with its adapter_config.json, kohya / ComfyUI's, VoxCPM's with its lora_config.json) and the errors.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_lora.py
"""
import json
import math

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import qwen3_tts_fakes
from names import Names, Ref, refs

lo = Names("tts_lora", {
    **refs("models.common.tts.lora", "Lora", "read", "names", "resolve", "patches", "INJECTION"),
    **refs("models.common.engine", "EngineModel"),
    **refs("models.common.tts.decode", "GraphedStep"),
    **refs("models.common.operations", "speech_operations"),
    "build": Ref("models.common.tts.weights", "build"),
    "QWEN3_PREFIXES": Ref("models.qwen3_tts.engine", "LORA_PREFIXES"),
})

RANK = 4
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
               "mlp.up_proj", "mlp.down_proj")


@pytest.fixture
def cpu_models(monkeypatch):
    """Core's model management with the CPU as its compute and offload device (the real ModelPatcher and
    load_models_gpu); every model it loaded is unloaded after the test."""
    from comfy import model_management as mm

    cpu = torch.device("cpu")
    monkeypatch.setattr(mm, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(mm, "unet_offload_device", lambda: cpu)
    yield mm
    mm.free_memory(1e30, cpu)


@pytest.fixture(autouse=True)
def inference():
    with torch.inference_mode():
        yield


def talker(dtype=torch.bfloat16):
    """A tiny 0.6B-Base talker (two decoder layers, a two-layer code predictor as wide) in `dtype`."""
    return qwen3_tts_fakes.talker("0.6B-Base").to(dtype)


def engine_model(module):
    """An EngineModel holding `module` as Qwen3-TTS's engine holds its talker."""
    return lo.EngineModel("tiny talker", None, {"talker": module}, lora_prefixes=lo.QWEN3_PREFIXES)


def factors(module, names, seed=0, rank=RANK):
    """{name: (up [out, rank], down [rank, in])} random float32 for the Linear `names` of `module` (dotted paths)."""
    generator = torch.Generator().manual_seed(seed)
    out = {}
    for name in names:
        weight = module.get_submodule(name).weight
        out[name] = (torch.randn(weight.shape[0], rank, generator=generator) * 0.5,
                     torch.randn(rank, weight.shape[1], generator=generator) * 0.5)
    return out


def peft_state(made, root="base_model.model."):
    """`made` (factors()) as PEFT saves them: lora_A the down factor, lora_B the up factor, names below `root`."""
    state = {}
    for name, (up, down) in made.items():
        state[f"{root}{name}.lora_A.weight"] = down
        state[f"{root}{name}.lora_B.weight"] = up
    return state


def write(path, state, config=None, config_name="adapter_config.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))
    if config is not None:
        (path.parent / config_name).write_text(json.dumps(config))
    return str(path)


def peft(module, x, *branches):
    """PEFT's LoRA Linear (peft.tuners.lora.layer.Linear.forward) on the Linear `module` for the input `x`: its own
    output (forward(), which runs no hook), then each (scale, up, down) added as result + lora_B(lora_A(x)) x scaling
    on the input cast to the factors' float32, the result cast back to the output's dtype."""
    result = module.forward(x)
    dtype, x = result.dtype, x.float()
    for scale, up, down in branches:
        result = result + F.linear(F.linear(x, down.float()), up.float()) * scale
    return result.to(dtype)


def attached(module):
    """Whether a LoRA set's branches are on the module `module`: its forward hooks, the buffers and the flag they put
    there (lora.Branches)."""
    return bool(module._forward_hooks or any(name.startswith(lo.INJECTION) for name, _ in module.named_buffers())
                or "comfy_force_forward" in module.__dict__)


def decoder_names(module):
    return [f"model.layers.{i}.{p}" for i in range(len(module.model.layers)) for p in PROJECTIONS]


def inputs(module, name, seed=7):
    return torch.randn(1, 3, module.get_submodule(name).in_features,
                       generator=torch.Generator().manual_seed(seed)).bfloat16()


def test_a_peft_lora_on_the_talker_decoder_runs_as_peft_runs_it_and_leaves_the_weights_as_loaded(tmp_path, cpu_models):
    """Shaped like hcfk/qwen3-tts-turkish: PEFT on talker.model (its decoder) of every projection, lora_alpha / r from
    its adapter_config.json; the code predictor's decoder, whose layers have the same names below it, untouched."""
    module = talker()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    names = decoder_names(module)
    predictor = [f"code_predictor.{name}" for name in names]
    plain = {name: module.get_submodule(name)(inputs(module, name)) for name in names + predictor}
    made = factors(module, names)
    relative = {name.removeprefix("model."): pair for name, pair in made.items()}  # PEFT wrapped talker.model
    path = write(tmp_path / "turkish" / "adapter_model.safetensors", peft_state(relative),
                 {"lora_alpha": 8, "r": RANK, "peft_type": "LORA"})
    loaded = engine_model(module)
    loaded.load([lo.Lora("turkish/adapter_model.safetensors", path, 0.75)])
    assert all(torch.equal(module.state_dict()[k], v) for k, v in before.items())  # every weight as loaded
    for name, (up, down) in made.items():
        layer, x = module.get_submodule(name), inputs(module, name)
        out = layer(x)
        assert torch.equal(out, peft(layer, x, (0.75 * 8 / RANK, up, down))) and not torch.equal(out, plain[name]), name
    for name in predictor:
        assert not attached(module.get_submodule(name)), name
    loaded.load()  # the model as loaded again: ComfyUI takes the set's branches off
    for name in names + predictor:
        layer = module.get_submodule(name)
        assert not attached(layer) and torch.equal(layer(inputs(module, name)), plain[name]), name
    assert all(torch.equal(module.state_dict()[k], v) for k, v in before.items())


def test_two_loras_chain_at_their_strengths_in_their_order(tmp_path, cpu_models):
    module = talker()
    name = "model.layers.1.mlp.up_proj"
    (up1, down1), = factors(module, [name], seed=1).values()
    (up2, down2), = factors(module, [name], seed=2).values()
    first = write(tmp_path / "a" / "a.safetensors", {f"talker.{name}.lora_up.weight": up1,
                                                     f"talker.{name}.lora_down.weight": down1,
                                                     f"talker.{name}.alpha": torch.tensor(2.0)})
    second = write(tmp_path / "b" / "b.safetensors", {f"talker.{name}.lora_up.weight": up2,
                                                      f"talker.{name}.lora_down.weight": down2})
    loaded = engine_model(module)  # kept, as the engines' cache keeps it: a collected clone takes its branches off
    loaded.load([lo.Lora("a.safetensors", first, 1.0), lo.Lora("b.safetensors", second, -0.5)])
    layer, x = module.get_submodule(name), inputs(module, name)
    assert torch.equal(layer(x), peft(layer, x, (1.0 * 2.0 / RANK, up1, down1), (-0.5 * 1.0, up2, down2)))


def test_a_lora_at_strength_zero_leaves_the_model_as_loaded(tmp_path, cpu_models):
    module = talker()
    name = "model.layers.0.self_attn.v_proj"
    layer, x = module.get_submodule(name), inputs(module, name)
    plain = layer(x)
    (up, down), = factors(module, [name]).values()
    path = write(tmp_path / "z" / "lora.safetensors", keyed(name, up, down, "comfy"))
    loaded = engine_model(module)
    loaded.load([lo.Lora("lora.safetensors", path, 0.0)])
    assert not attached(layer) and torch.equal(layer(x), plain)


def test_a_model_keeps_the_patchers_of_its_most_recent_lora_sets_only(tmp_path, cpu_models):
    """Each strength is a LoRA set of its own: a strength tried again and again keeps LORA_SETS clones. A dropped
    clone's branches come off with it, also when it is the one loaded."""
    module = talker()
    name = "model.layers.0.self_attn.v_proj"
    layer, x = module.get_submodule(name), inputs(module, name)
    plain = layer(x)
    (up, down), = factors(module, [name]).values()
    path = write(tmp_path / "s" / "lora.safetensors", keyed(name, up, down, "comfy"))
    loaded = engine_model(module)
    for strength in (0.2, 0.4, 0.6, 0.8, 1.0):
        loaded.load([lo.Lora("lora.safetensors", path, strength)])
        assert torch.equal(layer(x), peft(layer, x, (strength, up, down)))
    assert [loras[0].strength for loras in loaded._patched] == [0.4, 0.6, 0.8, 1.0]
    loaded.load([lo.Lora("lora.safetensors", path, 0.4)])  # the oldest kept set, loaded
    loaded.load([lo.Lora("lora.safetensors", path, 0.2)])  # made again: the loaded 0.4 set goes
    assert [loras[0].strength for loras in loaded._patched] == [0.6, 0.8, 1.0, 0.2]
    assert len(layer._forward_hooks) == 1 and torch.equal(layer(x), peft(layer, x, (0.2, up, down)))
    loaded.load()
    assert not attached(layer) and torch.equal(layer(x), plain)


class _Net(torch.nn.Module):
    def __init__(self, operations, width=256):
        super().__init__()
        self.proj = operations.Linear(width, width, bias=False)


def test_bf16_weights_computed_in_float32_keep_the_loras_change_that_a_merged_weight_loses(tmp_path, cpu_models,
                                                                                         monkeypatch):
    """A bf16 file computed in float32 (core's manual cast), a LoRA whose change is as small next to the weight as
    hcfk's (rms 0.15%): with its branch the output is the exact one, the base weight plus the change, to float32's
    rounding; core's merged weight (float16, its LoRA dtype on a GPU of compute capability 8 or newer, rounded to bf16)
    keeps only part of the change, and its error is a large share of it."""
    generator = torch.Generator().manual_seed(3)
    width = 256
    weight = (torch.randn(width, width, generator=generator) / math.sqrt(width)).bfloat16()
    up = torch.randn(width, RANK, generator=generator)
    down = torch.randn(RANK, width, generator=generator) / math.sqrt(width)
    scale = 8 / RANK
    up *= 0.0015 * weight.float().norm() / (scale * up @ down).norm()
    operations = lo.speech_operations({"proj.weight": weight}, torch.float32, torch.device("cpu"))
    net = lo.build(lambda: _Net(operations), {"proj.weight": weight})
    path = write(tmp_path / "f" / "lora.safetensors", {"net.proj.lora_up.weight": up, "net.proj.lora_down.weight": down,
                                                       "net.proj.alpha": torch.tensor(8.0)})
    x = torch.randn(64, width, generator=generator)
    change = (scale * x.double() @ (up @ down).double().T)
    exact = x.double() @ weight.double().T + change
    loaded = lo.EngineModel("tiny bf16", None, {"net": net})
    loaded.load([lo.Lora("lora.safetensors", path, 1.0)])
    unmerged = (net.proj(x).double() - exact).norm() / change.norm()
    loaded.load()
    plain = net.proj(x)
    monkeypatch.setattr(cpu_models, "lora_compute_dtype", lambda device: torch.float16)
    merged_patcher = loaded.patcher.clone()
    state = loaded.weights.state_dict()
    merged_patcher.add_patches(lo.patches(path, list(state), {}, {k: tuple(v.shape) for k, v in state.items()}), 1.0)
    cpu_models.load_models_gpu([merged_patcher], force_full_load=True)
    merged = (net.proj(x).double() - exact).norm() / change.norm()
    assert unmerged < 1e-3 and merged > 0.3, (unmerged, merged)
    loaded.load()
    assert torch.equal(net.proj.weight, weight) and torch.equal(net.proj(x), plain)


def keyed(name, up, down, fmt):
    """The LoRA tensors of the talker layer `name` (below talker.) in the format `fmt`."""
    if fmt == "peft_whole_model":  # PEFT on the whole Qwen3TTS model: released names below base_model.model.
        return {f"base_model.model.talker.{name}.lora_A.weight": down, f"base_model.model.talker.{name}.lora_B.weight": up}
    if fmt == "comfy":  # core's own: the weight's name in the patcher, alpha beside the factors
        return {f"talker.{name}.lora_down.weight": down, f"talker.{name}.lora_up.weight": up,
                f"talker.{name}.alpha": torch.tensor(float(RANK))}
    if fmt == "kohya":  # kohya's: every dot of the name an underscore, after lora_unet_
        flat = f"lora_unet_talker_{name.replace('.', '_')}"
        return {f"{flat}.lora_down.weight": down, f"{flat}.lora_up.weight": up, f"{flat}.alpha": torch.tensor(4.0)}
    if fmt == "voxcpm":  # VoxCPM's LoRALinear: bare lora_A / lora_B parameters
        return {f"talker.{name}.lora_A": down, f"talker.{name}.lora_B": up}
    raise AssertionError(fmt)


@pytest.mark.parametrize("fmt", ["peft_whole_model", "comfy", "kohya", "voxcpm"])
@pytest.mark.parametrize("name", ["model.layers.0.self_attn.q_proj", "code_predictor.model.layers.1.mlp.down_proj"])
def test_every_format_names_the_same_layer(tmp_path, fmt, name):
    module = talker(torch.float32)
    (up, down), = factors(module, [name]).values()
    path = write(tmp_path / fmt / "lora.safetensors", keyed(name, up, down, fmt),
                 {"lora_config": {"r": RANK, "alpha": float(RANK)}} if fmt == "voxcpm" else None, "lora_config.json")
    state = {f"talker.{k}": v for k, v in module.state_dict().items()}
    patches = lo.patches(path, list(state), lo.QWEN3_PREFIXES, {k: tuple(v.shape) for k, v in state.items()})
    assert list(patches) == [f"talker.{name}.weight"]
    up_read, down_read, alpha = patches[f"talker.{name}.weight"].weights[:3]
    assert torch.equal(up_read, up) and torch.equal(down_read, down)
    assert (1.0 if alpha is None else alpha / RANK) == 1.0  # the scale core reads: 1 in each


def test_peft_alpha_patterns_and_rslora_set_each_layers_scale(tmp_path):
    module = talker(torch.float32)
    names = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj"]
    made = factors(module, names)
    config = {"lora_alpha": 8, "r": RANK, "alpha_pattern": {"mlp.up_proj": 2}, "use_rslora": True}
    path = write(tmp_path / "p" / "adapter_model.safetensors", peft_state(made, "base_model.model.talker."), config)
    state, modules = lo.read(path)
    assert set(modules) == {f"talker.{name}" for name in names}  # PEFT's root gone
    # rsLoRA scales alpha / sqrt(r): core's alpha / rank reads alpha x sqrt(r)
    assert state["talker.model.layers.0.self_attn.q_proj.alpha"].item() == pytest.approx(8 * math.sqrt(RANK))
    assert state["talker.model.layers.0.mlp.up_proj.alpha"].item() == pytest.approx(2 * math.sqrt(RANK))


def test_a_lora_with_no_alpha_anywhere_is_scaled_one_and_says_so(tmp_path, caplog):
    module = talker(torch.float32)
    path = write(tmp_path / "bare" / "lora.safetensors", peft_state(factors(module, ["model.layers.0.mlp.up_proj"]),
                                                                    "base_model.model.talker."))
    with caplog.at_level("WARNING"):
        state, _ = lo.read(path)
    assert not any(key.endswith(".alpha") for key in state)
    assert "gives no alpha" in caplog.text and "scaled 1" in caplog.text


def test_a_part_of_the_model_is_the_shortest_one_every_layer_matches_under():
    names = lo.names(["talker.model.layers.0.mlp.up_proj.weight", "talker.model.layers.5.mlp.up_proj.weight",
                      "talker.code_predictor.model.layers.0.mlp.up_proj.weight", "speaker.fc.weight"],
                     lo.QWEN3_PREFIXES)
    assert names["speaker_encoder.fc"] == names["speaker.fc"] == "speaker.fc.weight"  # released and own names
    # layer 0 alone is in both decoders: the talker's, the shorter part
    assert lo.resolve({"layers.0.mlp.up_proj"}, names) == {"layers.0.mlp.up_proj": "talker.model.layers.0.mlp.up_proj"
                                                                                   ".weight"}
    assert lo.resolve({"code_predictor.model.layers.0.mlp.up_proj"}, names) == {
        "code_predictor.model.layers.0.mlp.up_proj": "talker.code_predictor.model.layers.0.mlp.up_proj.weight"}
    with pytest.raises(ValueError, match=r"layers layers\.7\.mlp\.up_proj are no layers of this model"):
        lo.resolve({"layers.0.mlp.up_proj", "layers.7.mlp.up_proj"}, names)


def test_among_parts_with_the_same_layer_names_the_one_the_factors_fit_then_the_language_models():
    """The codec decoder's pre-transformer names its layers as the talker's decoder does (layers.N.mlp.up_proj, at
    the same depth): the factors' shapes pick, and where both fit, the engine's first module (its prefixes' order)."""
    names = lo.names(["talker.model.layers.0.mlp.up_proj.weight", "codec.pre_transformer.layers.0.mlp.up_proj.weight"],
                     lo.QWEN3_PREFIXES)
    order = tuple(lo.QWEN3_PREFIXES)
    talker, codec = "talker.model.layers.0.mlp.up_proj.weight", "codec.pre_transformer.layers.0.mlp.up_proj.weight"
    assert lo.resolve({"layers.0.mlp.up_proj"}, names, lambda m, key: True, order) == {"layers.0.mlp.up_proj": talker}
    assert lo.resolve({"layers.0.mlp.up_proj"}, names, lambda m, key: key == codec, order) == {
        "layers.0.mlp.up_proj": codec}
    # no part fits: the first that names them all, for the caller to name the misfit
    assert lo.resolve({"layers.0.mlp.up_proj"}, names, lambda m, key: False, order) == {"layers.0.mlp.up_proj": talker}


def test_a_file_that_is_no_lora_or_fits_no_layer_raises_naming_it(tmp_path):
    module = talker(torch.float32)
    state = {f"talker.{k}": v for k, v in module.state_dict().items()}
    keys, shapes = list(state), {k: tuple(v.shape) for k, v in state.items()}
    full = write(tmp_path / "full" / "model.safetensors", {"talker.model.norm.weight": torch.ones(32)})
    with pytest.raises(ValueError, match=r"model\.safetensors holds tensors no LoRA format names \(talker\.model"):
        lo.patches(full, keys, lo.QWEN3_PREFIXES, shapes)
    other = write(tmp_path / "other" / "lora.safetensors", {"vae.encoder.q.lora_A": torch.zeros(RANK, 8),
                                                            "vae.encoder.q.lora_B": torch.zeros(8, RANK)})
    with pytest.raises(ValueError, match=r"vae\.encoder\.q are no layers of this model: is it a LoRA of this engine"):
        lo.patches(other, keys, lo.QWEN3_PREFIXES, shapes)
    name = "model.layers.0.self_attn.q_proj"  # factors of the 1.7B talker's width
    wide = write(tmp_path / "wide" / "lora.safetensors", keyed(name, torch.zeros(64, RANK), torch.zeros(RANK, 64),
                                                               "comfy"))
    with pytest.raises(ValueError, match=r"up \(64, 4\), down \(4, 64\), which do not patch the model's talker\.model"
                                         r"\.layers\.0\.self_attn\.q_proj\.weight \(32, 32\)"):
        lo.patches(wide, keys, lo.QWEN3_PREFIXES, shapes)


class _Int8Net(torch.nn.Module):
    def __init__(self, operations):
        super().__init__()
        self.proj = operations.Linear(32, 48, bias=False)


def test_an_int8_convrot_weight_runs_its_branch_beside_it_and_is_never_quantized_again(tmp_path, cpu_models):
    """core's mixed-precision Linear: its int8 kernel's output plus the branch, the weight's codes and row scales as
    loaded throughout (core's merge would dequantize it, add the change and quantize it again)."""
    from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(48, 32, generator=generator) / math.sqrt(32)
    qdata, params = TensorWiseINT8Layout.quantize(weight, per_channel=True, convrot=True, convrot_groupsize=16)
    conf = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "orig_dtype": "bfloat16", "convrot": True,
                                         "convrot_groupsize": 16, "per_row": True}).encode()), dtype=torch.uint8)
    state = {"proj.weight": qdata, "proj.weight_scale": params.scale, "proj.comfy_quant": conf}
    operations = lo.speech_operations(state, torch.bfloat16, torch.device("cpu"))
    net = lo.build(lambda: _Int8Net(operations), dict(state))
    assert isinstance(net.proj.weight, QuantizedTensor)
    loaded_as = [t.clone() for t in TensorWiseINT8Layout.get_plain_tensors(net.proj.weight)]

    def as_loaded():
        weight = net.proj.weight
        return isinstance(weight, QuantizedTensor) and all(
            torch.equal(t, before) for t, before in zip(TensorWiseINT8Layout.get_plain_tensors(weight), loaded_as))

    x = torch.randn(2, 3, 32, generator=generator).bfloat16()
    plain = net.proj(x)
    up = torch.randn(48, RANK, generator=generator) * 0.05
    down = torch.randn(RANK, 32, generator=generator) * 0.05
    path = write(tmp_path / "q" / "lora.safetensors", {"net.proj.lora_up.weight": up, "net.proj.lora_down.weight": down})
    loaded = lo.EngineModel("tiny int8", None, {"net": net})
    loaded.load([lo.Lora("lora.safetensors", path, 1.0)])
    assert as_loaded()
    out = net.proj(x)
    assert torch.equal(out, peft(net.proj, x, (1.0, up, down))) and not torch.equal(out, plain)
    loaded.load()
    assert as_loaded() and not attached(net.proj) and torch.equal(net.proj(x), plain)


class _ConvNet(torch.nn.Module):
    def __init__(self, operations):
        super().__init__()
        self.conv = operations.Conv1d(8, 12, 3)
        self.proj = operations.Linear(12, 6, bias=False)


def test_a_lora_on_a_convolution_is_merged_by_cores_patches_and_says_so(tmp_path, cpu_models, caplog):
    import comfy.ops

    generator = torch.Generator().manual_seed(5)
    net = _ConvNet(comfy.ops.disable_weight_init)
    for p in net.parameters():
        p.data = torch.randn(p.shape, generator=generator)
    conv = net.conv.weight.clone()
    conv_up, conv_down = torch.randn(12, RANK, 1, generator=generator), torch.randn(RANK, 8, 3, generator=generator)
    up, down = torch.randn(6, RANK, generator=generator), torch.randn(RANK, 12, generator=generator)
    path = write(tmp_path / "c" / "lora.safetensors", {
        "net.conv.lora_up.weight": conv_up, "net.conv.lora_down.weight": conv_down, "net.proj.lora_up.weight": up,
        "net.proj.lora_down.weight": down})
    loaded = lo.EngineModel("tiny conv", None, {"net": net})
    with caplog.at_level("WARNING"):
        loaded.load([lo.Lora("lora.safetensors", path, 0.5)])
    assert "1 of its layers (net.conv.weight) are no plain LoRA on a Linear" in caplog.text
    want = conv + 0.5 * (conv_up.flatten(1) @ conv_down.flatten(1)).reshape(conv.shape)  # float32: core's merge, exact
    assert torch.allclose(net.conv.weight, want, rtol=0, atol=1e-6) and not attached(net.conv)
    x = torch.randn(4, 12, generator=generator)
    assert torch.equal(net.proj(x), peft(net.proj, x, (0.5, up, down)))
    loaded.load()
    assert torch.equal(net.conv.weight, conv) and not attached(net.proj)


def test_a_captured_step_is_captured_again_once_a_lora_set_is_put_on_or_taken_off(tmp_path, cpu_models):
    """The branches' factors are buffers of their Linear while attached: a graph captured without them, or with
    another set's, is no longer valid; the same set put back on for the next line keeps it valid. The capture runs
    the step through the branch (the warm-up's eager run stands for it here)."""
    module = talker()
    name = "model.layers.0.self_attn.q_proj"
    layer = module.get_submodule(name)
    captured = []

    def capture(run):
        captured.append(1)
        return (lambda: None), torch.empty(0)

    graph = lo.GraphedStep(lambda embeds, pos: layer(embeds), torch.zeros(1, 1, layer.in_features,
                                                                           dtype=torch.bfloat16),
                           module.model, warm_up=lambda run: run(), capture=capture)
    x, pos = inputs(module, name)[:, :1], torch.zeros(1, dtype=torch.long)
    loaded = engine_model(module)
    loaded.load()
    graph(x, pos)
    assert graph.valid() and captured == [1]
    (up, down), = factors(module, [name]).values()
    path = write(tmp_path / "g" / "lora.safetensors", keyed(name, up, down, "comfy"))
    lora = [lo.Lora("lora.safetensors", path, 1.0)]
    loaded.load(lora)
    assert not graph.valid()  # decode.generate captures again
    graph.reset()
    assert torch.equal(graph(x, pos), peft(layer, x, (1.0, up, down))) and captured == [1, 1]
    loaded.load(lora)  # the next line of the voice: ComfyUI takes the branches off and puts the same ones back
    assert graph.valid()
    loaded.load()
    assert not graph.valid()  # the model as loaded: the graph read the branch
    graph.reset()
    graph(x, pos)
    loaded.load([lo.Lora("lora.safetensors", path, 0.5)])
    assert not graph.valid()
