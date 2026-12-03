"""The CoInteract model package against core ComfyUI itself, on the tiny Wan S2V model of tests/s2v_fakes.py
(core's WanModel_S2V, width 128, 2 blocks) and a synthetic checkpoint in the official layout
(tests/cointeract_fakes.py): each variant its own file, downloaded into models/cointeract on first use
(the download mocked); the keys renamed to core's, the HOI branch left out, a foreign file refused; the LoRA lands on core's weights as W + strength x B @ A through core's own loader and patches;
the MoE's forward is the official formula written out here, on the target video's tokens only, off at
and above timestep 900, alike for every row of a batch (cond and uncond); a model that is not Wan S2V,
or a checkpoint of another width, is refused.
"""
import types

import pytest

torch = pytest.importorskip("torch")

from cointeract_fakes import checkpoint, ci, has_moe  # noqa: E402
from s2v_fakes import comfy_cpu, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402,F401
from while_sampling_fakes import sampling, while_sampling  # noqa: E402

T, H, W = 3, 8, 8  # the latent the forward tests sample: latents, height, width (FramePack's 4x needs 8)
SEQ = T * (H // 2) * (W // 2)  # its target tokens
CPU = torch.device("cpu")


@pytest.fixture
def state():
    return tiny_s2v()


@pytest.fixture
def model(comfy_cpu, tmp_path, state):
    paths = write_files(str(tmp_path), state)
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


@pytest.fixture
def ckpt(state):
    return checkpoint(state)


def inputs(batch=1, seed=1):
    torch.manual_seed(seed)
    return {"x": torch.randn(1, 16, T, H, W).expand(batch, -1, -1, -1, -1).contiguous(), "context": torch.randn(batch, 8, 4096),
            "audio_embed": torch.randn(1, 25, 1024, 4 * T).expand(batch, -1, -1, -1).contiguous(),
            "reference_latent": torch.randn(1, 16, 2, H, W).expand(batch, -1, -1, -1, -1).contiguous(),
            "reference_motion": torch.randn(1, 16, 19, H, W).expand(batch, -1, -1, -1, -1).contiguous()}


def forward(patcher, timesteps=(500.0,), given=None):
    """The diffusion model's forward with the patcher's weights patched (the LoRA), its object patches
    applied, inside its SAMPLER_SAMPLE wrappers (the methods it replaces set) and its wrappers in
    transformer_options, as core's sampling runs it: the target, a 2-frame reference and the motion in
    the sequence."""
    given = given or inputs(len(timesteps))
    patcher.patch_model(device_to=CPU)
    try:
        with torch.no_grad():
            return sampling(patcher, lambda: patcher.model.diffusion_model(
                given["x"], torch.tensor(timesteps), context=given["context"],
                transformer_options={"wrappers": patcher.wrappers}, audio_embed=given["audio_embed"],
                reference_latent=given["reference_latent"], reference_motion=given["reference_motion"]))
    finally:
        patcher.unpatch_model(device_to=CPU)


def official_moe(tensors, x):
    """The official MoEFFN's expert contribution (moe_ffn.py), written out on the checkpoint's tensors:
    softmax(router(x)) = [w_base, w_hand, w_face]; w_hand * hand_expert(x) + w_face * face_expert(x)."""
    linear, t = torch.nn.functional.linear, tensors
    hidden = torch.nn.functional.silu(linear(x, t["router.0.weight"], t["router.0.bias"]))
    hidden = torch.nn.functional.layer_norm(hidden, hidden.shape[-1:], t["router.2.weight"], t["router.2.bias"])
    _, hand, face = torch.softmax(linear(hidden, t["router.3.weight"], t["router.3.bias"]), dim=-1).chunk(3, dim=-1)

    def expert(name):
        inner = torch.nn.functional.gelu(linear(x, t[f"{name}.fc1.weight"], t[f"{name}.fc1.bias"]), approximate="tanh")
        return linear(inner, t[f"{name}.fc2.weight"], t[f"{name}.fc2.bias"])

    return hand * expert("hand_expert") + face * expert("face_expert")


# --- the checkpoint ----------------------------------------------------------------------------------

@pytest.mark.parametrize("variant, filename", [("standard", "checkpoint.safetensors"), ("pose", "checkpoint_pose.safetensors")])
def test_each_variant_is_its_own_file_downloaded_into_models_cointeract_once(tmp_path, monkeypatch, variant, filename):
    import folder_paths

    fetched = []

    def download(url, path):
        fetched.append((url, path))
        open(path, "wb").close()

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, ci.FOLDER, ([], set()))
    monkeypatch.setattr(ci.download, "download", download)
    path = str(tmp_path / "cointeract" / filename)
    assert ci.VARIANTS[variant] == filename
    assert ci.checkpoint_path(variant) == path
    assert ci.checkpoint_path(variant) == path  # there now: not fetched again
    # georgexin/cointeract's files, as beycanai/video-models holds them, in its cointeract/
    assert fetched == [(f"https://huggingface.co/beycanai/video-models/resolve/main/cointeract/{filename}", path)]


def test_the_keys_are_renamed_to_core_s_and_the_hoi_branch_is_left_out(ckpt):
    lora, moe = ci.split(ckpt)
    assert "diffusion_model.blocks.0.ffn.0.lora_A.default.weight" in lora
    assert "diffusion_model.blocks.1.ffn.2.lora_B.default.weight" in lora
    assert "diffusion_model.blocks.0.self_attn.q.lora_B.default.weight" in lora
    assert "diffusion_model.audio_injector.injector.11.o.lora_A.default.weight" in lora
    assert not any("ffn_base" in key or "depth" in key for key in lora)
    assert len(lora) == sum(1 for key in ckpt if ".lora_" in key)
    assert sorted(moe) == [0, 1] and set(moe[0]) == set(ci.MOE_KEYS)
    assert moe[1]["router.3.weight"] is ckpt["blocks.1.ffn.router.3.weight"]  # no copy
    assert ci.lora_key("blocks.3.ffn.ffn_base.2") == "diffusion_model.blocks.3.ffn.2"


def test_a_prefixed_file_reads_the_same(state, ckpt):
    lora, moe = ci.split(ckpt)
    prefixed_lora, prefixed_moe = ci.split(checkpoint(state, prefix="diffusion_model."))
    assert prefixed_lora.keys() == lora.keys() and prefixed_moe.keys() == moe.keys()


def test_a_foreign_or_broken_file_is_refused(ckpt):
    with pytest.raises(ValueError, match="Not a CoInteract checkpoint"):
        ci.split(dict(ckpt, **{"blocks.0.ffn.0.weight": torch.zeros(1)}))
    half = dict(ckpt)
    del half["blocks.0.self_attn.q.lora_B.default.weight"]
    with pytest.raises(ValueError, match="half a LoRA"):
        ci.split(half)
    no_expert = dict(ckpt)
    del no_expert["blocks.1.ffn.face_expert.fc2.bias"]
    with pytest.raises(ValueError, match="MoE of block 1 lacks"):
        ci.split(no_expert)
    with pytest.raises(ValueError, match="holds no LoRA"):
        ci.split({key: value for key, value in ckpt.items() if ".lora_" not in key})


def test_the_file_is_read_as_safetensors(ckpt, tmp_path):
    from safetensors.torch import save_file

    path = str(tmp_path / "cointeract.safetensors")
    save_file(ckpt, path)
    lora, moe = ci.load(path)
    assert lora.keys() == ci.split(ckpt)[0].keys() and torch.equal(moe[0]["router.0.weight"], ckpt["blocks.0.ffn.router.0.weight"])


# --- the LoRA -----------------------------------------------------------------------------------------

def test_the_lora_lands_on_core_s_weights(model, ckpt):
    lora, moe = ci.split(ckpt)
    patched = ci.cointeract_patched(model.clone(), lora, moe, lora_strength=0.5)
    before = {key: value.clone() for key, value in model.model.diffusion_model.state_dict().items()}
    modules = [key[:-len(".lora_A.default.weight")] for key in ckpt if key.endswith(".lora_A.default.weight")]
    patched.patch_model(device_to=CPU)
    try:
        after = patched.model.diffusion_model.state_dict()
        for module in modules:
            target = module.replace("ffn.ffn_base.", "ffn.") + ".weight"
            delta = ckpt[f"{module}.lora_B.default.weight"] @ ckpt[f"{module}.lora_A.default.weight"]
            assert torch.allclose(after[target], before[target] + 0.5 * delta, atol=1e-6), target
        assert torch.equal(after["head.head.weight"], before["head.head.weight"])
    finally:
        patched.unpatch_model(device_to=CPU)
    restored = model.model.diffusion_model.state_dict()
    assert all(torch.equal(restored[key], before[key]) for key in before)


# --- the MoE ------------------------------------------------------------------------------------------

def test_at_and_above_timestep_900_the_experts_are_off(model, ckpt):
    lora, moe = ci.split(ckpt)
    lora_only = ci.cointeract_patched(model.clone(), lora, moe, routing_sigma=0)
    full = ci.cointeract_patched(model.clone(), lora, moe)
    assert not has_moe(lora_only) and has_moe(full)
    assert torch.equal(forward(full, (900.0,)), forward(lora_only, (900.0,)))
    assert not torch.equal(forward(full, (899.0,)), forward(lora_only, (899.0,)))


def test_below_it_the_ffn_adds_the_official_moe_on_the_target_tokens_only(model, ckpt):
    lora, moe = ci.split(ckpt)
    full = ci.cointeract_patched(model.clone(), lora, moe)
    reference = ci.cointeract_patched(model.clone(), lora, moe, routing_sigma=0)
    for index, block in enumerate(model.model.diffusion_model.blocks):
        def written_out(x, ffn=block.ffn, tensors=moe[index]):
            out = type(ffn).forward(ffn, x)
            out[:, :SEQ] = out[:, :SEQ] + official_moe(tensors, x[:, :SEQ])
            return out

        reference.add_object_patch(f"diffusion_model.blocks.{index}.ffn.forward", written_out)
    ours, theirs = forward(full), forward(reference)
    assert torch.allclose(ours, theirs, atol=1e-6, rtol=0)
    assert not torch.allclose(ours, forward(ci.cointeract_patched(model.clone(), lora, moe, routing_sigma=0)), atol=1e-4)


def test_every_row_routes_alike_and_by_its_own_timestep(model, ckpt):
    """cond and uncond in one batch (another context each) route as each alone; a row at 950 takes no
    experts beside one at 500."""
    lora, moe = ci.split(ckpt)
    full = ci.cointeract_patched(model.clone(), lora, moe)
    lora_only = ci.cointeract_patched(model.clone(), lora, moe, routing_sigma=0)
    pair = inputs(2)
    batched = forward(full, (500.0, 500.0), pair)
    for row in range(2):
        alone = {key: value[row:row + 1] for key, value in pair.items()}
        assert torch.allclose(batched[row:row + 1], forward(full, (500.0,), alone), atol=1e-5)
    mixed = forward(full, (500.0, 950.0), pair)
    assert torch.allclose(mixed[:1], forward(full, (500.0,), {k: v[:1] for k, v in pair.items()}), atol=1e-5)
    assert torch.allclose(mixed[1:], forward(lora_only, (950.0,), {k: v[1:] for k, v in pair.items()}), atol=1e-5)


def test_the_routing_of_a_call():
    assert ci.routing(torch.tensor([950.0, 999.0]), 0.9, torch.float32) is None
    assert ci.routing(torch.tensor([0.0, 899.9]), 0.9, torch.float32) == 1.0
    assert torch.equal(ci.routing(torch.tensor([500.0, 900.0]), 0.9, torch.float16),
                       torch.tensor([1.0, 0.0], dtype=torch.float16).reshape(2, 1, 1))
    per_token = torch.tensor([[500.0, 0.0, 0.0], [950.0, 0.0, 0.0]])  # the target's timestep first
    assert torch.equal(ci.routing(per_token, 0.9, torch.float32), torch.tensor([1.0, 0.0]).reshape(2, 1, 1))
    assert ci.target_tokens(torch.zeros(1, 16, 3, 9, 8), (1, 2, 2)) == 3 * 5 * 4  # padded up to whole patches


def test_the_moe_is_counted_in_the_model_size(model, ckpt):
    lora, moe = ci.split(ckpt)
    moe_bytes = sum(tensor.numel() * tensor.element_size() for block in moe.values() for tensor in block.values())
    assert ci.cointeract_patched(model.clone(), lora, moe).model_size() == model.model_size() + moe_bytes
    assert ci.cointeract_patched(model.clone(), lora, moe, routing_sigma=0).model_size() == model.model_size()


def test_the_checkpoint_goes_on_the_given_clone_in_place(model, ckpt):
    """The sampler hands its one clone of the model (ModelSamplingSD3's): CoInteract goes on it in place,
    never on a clone of it (CLAUDE.md, Coding style); the handed model keeps no patch."""
    lora, moe = ci.split(ckpt)
    run = model.clone()
    assert ci.cointeract_patched(run, lora, moe) is run and has_moe(run) and run.patches and run.parent is model
    assert not has_moe(model) and not model.patches and not model.object_patches and not while_sampling.replacements(model)


def test_the_ffn_patch_needs_the_model_call():
    ci._call.current = None
    with pytest.raises(RuntimeError, match="outside the model's forward"):
        ci._moe_ffn(0)(torch.zeros(1, 4, 128))


def test_wrong_models_and_checkpoints_are_refused(model, ckpt, state):
    lora, moe = ci.split(ckpt)
    with pytest.raises(ValueError, match="not a Wan S2V model"):
        ci.cointeract_patched(types.SimpleNamespace(model=object()), lora, moe)
    def narrowed(name, tensor):  # the MoE of a 64-wide model: its model-width axes cut to 64
        if name in ("router.0.weight",) or name.endswith("fc1.weight"):
            return tensor[:, :64]
        return tensor[:64] if name.endswith(("fc2.weight", "fc2.bias")) else tensor

    narrow = {block: {name: narrowed(name, tensor) for name, tensor in tensors.items()} for block, tensors in moe.items()}
    with pytest.raises(ValueError, match="64 wide and the model 128"):
        ci.cointeract_patched(model.clone(), lora, narrow)
    with pytest.raises(ValueError, match="MoE of 1 blocks and the model has 2"):
        ci.cointeract_patched(model.clone(), lora, {0: moe[0]})
    wrong = dict(lora, **{"diffusion_model.blocks.0.ffn.0.lora_B.default.weight": torch.zeros(7, 4)})
    with pytest.raises(ValueError, match="fits Wan 2.2 S2V 14B"):
        ci.cointeract_patched(model.clone(), wrong, moe)
    extra = dict(lora, **{"diffusion_model.blocks.9.self_attn.q.lora_A.default.weight": torch.zeros(4, 128),
                          "diffusion_model.blocks.9.self_attn.q.lora_B.default.weight": torch.zeros(128, 4)})
    with pytest.raises(ValueError, match="have no weight in this model"):
        ci.cointeract_patched(model.clone(), extra, moe)


def test_the_audio_encoder_is_downloaded_once_and_built_as_core_builds_it(tmp_path, monkeypatch):
    import comfy.audio_encoders.audio_encoders
    import comfy.utils
    import folder_paths

    fetched, built = [], []

    def download(url, path):
        fetched.append((url, path))
        open(path, "wb").close()

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, ci.audio_encoder.FOLDER, ([], set()))
    monkeypatch.setattr(ci.download, "download", download)
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path, safe_load=False: {"read": path, "safe": safe_load})
    encoder = types.SimpleNamespace(model=torch.nn.Linear(4, 2, bias=False))
    monkeypatch.setattr(comfy.audio_encoders.audio_encoders, "load_audio_encoder_from_sd",
                        lambda sd: built.append(sd) or encoder)
    monkeypatch.setitem(ci.audio_encoder._loaded, "encoder", None)
    path = str(tmp_path / "audio_encoders" / "wav2vec2_large_xlsr53_zh_cn_fp16.safetensors")
    assert ci.load_audio_encoder() is encoder and ci.load_audio_encoder() is encoder  # built once, kept
    # the fp16 conversion of jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn, as beycanai/video-models holds it
    assert fetched == [("https://huggingface.co/beycanai/video-models/resolve/main/audio_encoders/"
                        "wav2vec2_large_xlsr53_zh_cn_fp16.safetensors", path)]
    assert built == [{"read": path, "safe": True}]  # core's Load Audio Encoder: a safe load, then from_sd
    # the full clear drops it with its bytes; the next use builds it again from the file already there
    assert ci.audio_encoder.unload() == {"wav2vec2_large_xlsr53_zh_cn_fp16.safetensors": 32}
    assert ci.audio_encoder.unload() == {}
    assert ci.load_audio_encoder() is encoder and len(fetched) == 1 and len(built) == 2
    ci.audio_encoder.unload()


def test_a_file_core_cannot_read_as_an_audio_encoder_says_what_to_do(tmp_path, monkeypatch):
    import comfy.audio_encoders.audio_encoders
    import comfy.utils
    import folder_paths

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, ci.audio_encoder.FOLDER, ([], set()))
    (tmp_path / "audio_encoders").mkdir()
    (tmp_path / "audio_encoders" / ci.audio_encoder.FILE).write_bytes(b"")
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path, safe_load=False: {})
    monkeypatch.setattr(comfy.audio_encoders.audio_encoders, "load_audio_encoder_from_sd", lambda sd: None)
    monkeypatch.setitem(ci.audio_encoder._loaded, "encoder", None)
    with pytest.raises(RuntimeError, match="delete it to download it again"):
        ci.load_audio_encoder()
