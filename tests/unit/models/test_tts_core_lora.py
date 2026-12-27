"""models/common/tts/lora.py and EngineModel.load(loras) (models/common/engine.py): a LoRA file's layers mapped onto a
tiny Qwen3-TTS talker's (tests/qwen3_tts_fakes.py, the real architecture) and a tiny int8 ConvRot layer, patched
through core's real ModelPatcher and load_models_gpu on the CPU. The patched weight against the merged-weight
reference written out (W + strength x alpha / rank x up @ down, computed in float32 as core's LoRA dtype on the CPU,
rounded to the weight's dtype): bit for bit; an int8 ConvRot weight within its own int8 rounding; switching back to
the weights as loaded restores their bytes; a captured step is captured again after a patch. The formats (PEFT with
its adapter_config.json, kohya / ComfyUI's, VoxCPM's with its lora_config.json) and the errors.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_lora.py
"""
import json
import math

import pytest
import torch
from safetensors.torch import save_file

import qwen3_tts_fakes
from names import Names, Ref, refs

lo = Names("tts_lora", {
    **refs("models.common.tts.lora", "Lora", "read", "names", "resolve", "patches"),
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


def merged(weight, *patches):
    """The merged-weight reference of core's patch on `weight`: each (strength, scale, up, down) added in float32 (core's
    LoRA dtype on the CPU) as core adds it, then rounded once to the weight's dtype."""
    out = weight.float()
    for strength, scale, up, down in patches:
        out += ((strength * scale) * torch.mm(up.float(), down.float())).type(out.dtype)
    return out.to(weight.dtype)


def decoder_names(module):
    return [f"model.layers.{i}.{p}" for i in range(len(module.model.layers)) for p in PROJECTIONS]


def test_a_peft_lora_on_the_talker_decoder_patches_it_as_the_merged_weights_and_unpatches_to_its_bytes(
        tmp_path, cpu_models):
    """Shaped like hcfk/qwen3-tts-turkish: PEFT on talker.model (its decoder) of every projection, lora_alpha / r from
    its adapter_config.json; the code predictor's decoder, whose layers have the same names below it, untouched."""
    module = talker()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    made = factors(module, decoder_names(module))
    relative = {name.removeprefix("model."): pair for name, pair in made.items()}  # PEFT wrapped talker.model
    path = write(tmp_path / "turkish" / "adapter_model.safetensors", peft_state(relative),
                 {"lora_alpha": 8, "r": RANK, "peft_type": "LORA"})
    loaded = engine_model(module)
    loaded.load([lo.Lora("turkish/adapter_model.safetensors", path, 0.75)])
    for name, (up, down) in made.items():
        key = f"{name}.weight"
        assert torch.equal(module.state_dict()[key], merged(before[key], (0.75, 8 / RANK, up, down))), key
    for key, tensor in module.state_dict().items():
        if not any(key == f"{name}.weight" for name in made):
            assert torch.equal(tensor, before[key]), key  # the code predictor, the norms, the heads
    loaded.load()  # the weights as loaded again: ComfyUI unpatches the LoRA set's
    assert all(torch.equal(module.state_dict()[k], v) for k, v in before.items())


def test_two_loras_chain_at_their_strengths_on_one_rounding(tmp_path, cpu_models):
    module = talker()
    name = "model.layers.1.mlp.up_proj"
    weight = module.get_submodule(name).weight.clone()
    (up1, down1), = factors(module, [name], seed=1).values()
    (up2, down2), = factors(module, [name], seed=2).values()
    first = write(tmp_path / "a" / "a.safetensors", {f"talker.{name}.lora_up.weight": up1,
                                                     f"talker.{name}.lora_down.weight": down1,
                                                     f"talker.{name}.alpha": torch.tensor(2.0)})
    second = write(tmp_path / "b" / "b.safetensors", {f"talker.{name}.lora_up.weight": up2,
                                                      f"talker.{name}.lora_down.weight": down2})
    engine_model(module).load([lo.Lora("a.safetensors", first, 1.0), lo.Lora("b.safetensors", second, -0.5)])
    want = merged(weight, (1.0, 2.0 / RANK, up1, down1), (-0.5, 1.0, up2, down2))
    assert torch.equal(module.get_submodule(name).weight, want)


def test_a_model_keeps_the_patchers_of_its_most_recent_lora_sets_only(tmp_path, cpu_models):
    """Each strength is a LoRA set of its own: a strength tried again and again keeps LORA_SETS clones; a dropped
    clone's patched weights pass to the base patcher, which restores them when the weights as loaded run again."""
    module = talker()
    name = "model.layers.0.self_attn.v_proj"
    before = module.get_submodule(name).weight.clone()
    (up, down), = factors(module, [name]).values()
    path = write(tmp_path / "s" / "lora.safetensors", keyed(name, up, down, "comfy"))
    loaded = engine_model(module)
    for strength in (0.2, 0.4, 0.6, 0.8, 1.0):
        loaded.load([lo.Lora("lora.safetensors", path, strength)])
        assert torch.equal(module.get_submodule(name).weight, merged(before, (strength, 1.0, up, down)))
    assert [loras[0].strength for loras in loaded._patched] == [0.4, 0.6, 0.8, 1.0]
    loaded.load([lo.Lora("lora.safetensors", path, 0.2)])  # made again; the oldest kept one (0.4) goes
    assert torch.equal(module.get_submodule(name).weight, merged(before, (0.2, 1.0, up, down)))
    loaded.load()
    assert torch.equal(module.get_submodule(name).weight, before)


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


def test_an_int8_convrot_weight_is_patched_within_its_own_rounding_and_unpatched_to_its_bytes(tmp_path, cpu_models):
    """core's mixed-precision Linear: dequantized, patched in float32, quantized again (its row scales recalculated,
    stochastic rounding): each row of the result within its int8 step of the merged reference, in the rotated basis
    and so in the weight's (the Hadamard rotation is orthogonal)."""
    from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(48, 32, generator=generator) / math.sqrt(32)
    qdata, params = TensorWiseINT8Layout.quantize(weight, per_channel=True, convrot=True, convrot_groupsize=16)
    conf = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "orig_dtype": "bfloat16", "convrot": True,
                                         "convrot_groupsize": 16, "per_row": True}).encode()), dtype=torch.uint8)
    state = {"proj.weight": qdata, "proj.weight_scale": params.scale, "proj.comfy_quant": conf}
    operations = lo.speech_operations(state, torch.bfloat16, torch.device("cpu"))
    net = lo.build(lambda: _Int8Net(operations), dict(state))
    original = net.proj.weight
    assert isinstance(original, QuantizedTensor)
    source = original.dequantize().float()
    before = TensorWiseINT8Layout.get_plain_tensors(original)[0].clone()
    up = torch.randn(48, RANK, generator=generator) * 0.05
    down = torch.randn(RANK, 32, generator=generator) * 0.05
    path = write(tmp_path / "q" / "lora.safetensors", {"net.proj.lora_up.weight": up, "net.proj.lora_down.weight": down})
    loaded = lo.EngineModel("tiny int8", None, {"net": net})
    loaded.load([lo.Lora("lora.safetensors", path, 1.0)])
    patched = net.proj.weight
    assert isinstance(patched, QuantizedTensor)  # still int8 ConvRot, on core's int8 path
    codes, scale = TensorWiseINT8Layout.get_plain_tensors(patched)
    error = (patched.dequantize().float() - (source + torch.mm(up, down))).norm(dim=1)
    assert bool((error <= scale.float().reshape(-1) * math.sqrt(32)).all()) and not torch.equal(codes, before)
    loaded.load()
    assert torch.equal(TensorWiseINT8Layout.get_plain_tensors(net.proj.weight)[0], before)


def test_a_captured_step_is_captured_again_once_a_lora_patched_its_weights(tmp_path, cpu_models):
    module = talker()
    captured = []

    def capture(run):
        captured.append(1)
        return (lambda: None), torch.empty(0)

    graph = lo.GraphedStep(lambda embeds, pos: embeds, torch.zeros(1, 1, 32, dtype=torch.bfloat16), module.model,
                           warm_up=lambda run: run(), capture=capture)
    loaded = engine_model(module)
    loaded.load()
    graph(torch.zeros(1, 1, 32, dtype=torch.bfloat16), torch.zeros(1, dtype=torch.long))
    assert graph.valid() and captured == [1]
    name = "model.layers.0.self_attn.q_proj"
    (up, down), = factors(module, [name]).values()
    path = write(tmp_path / "g" / "lora.safetensors", keyed(name, up, down, "comfy"))
    loaded.load([lo.Lora("lora.safetensors", path, 1.0)])
    assert not graph.valid()  # the patched weight is a new tensor: decode.generate captures again
    loaded.load()
    assert graph.valid()  # the weights as loaded are back, at the addresses the graph read
