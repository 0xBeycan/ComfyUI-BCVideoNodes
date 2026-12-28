"""RVC's model files as safetensors: each one read the new way gives what its old pickle gave, on tiny random models
written in both layouts (a voice, a pretrained_v2 base, RMVPE, ContentVec); RVC Train's voice file read back by RVC
Convert's reader; the .pth voices users bring read with torch.load(weights_only=True), and refused when they need more.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_rvc_safetensors.py
"""
import json
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from names import Names, refs
from voice_fakes import tiny_config

# R1's names (the integration moves these rows into voice_fakes' `voice` table)
rvc = Names("rvc", {
    **refs("models.rvc.loader", "read_voice", "write_voice", "build_synthesizer", "load_voice", "load_rmvpe",
           "voice_files", "VOICE_ENTRIES"),
    **refs("models.rvc.hubert", "load_hubert", "extract_features", "WEIGHTS"),
    **refs("models.rvc.loader", "RMVPE_FILE"),
    **refs("models.rvc.loader", "voice_metadata"),
    **refs("models.rvc.synthesizer", "SYNTHESIZERS"),
    **refs("models.rvc.training", "voice_checkpoint", "build_generator", "load_generator_weights"),
    **refs("models.rvc.rmvpe", "E2E", "MelSpectrogram"),
    **refs("models.common.tts.weights", "read"),
})


def tiny_voice(epoch=3):
    """A tiny v2 pitch-guided 40k voice's checkpoint, as RVC Train saves it (training.voice_checkpoint)."""
    config = tiny_config("40k")
    return rvc.voice_checkpoint(rvc.build_generator(config, 40000).state_dict(), config, "40k", epoch)


def synthesized(net):
    """The synthesizer's output on fixed features and pitch, its noise seeded."""
    frames = 9
    torch.manual_seed(0)
    phone, pitch = torch.randn(1, frames, 768), torch.randint(1, 255, (1, frames))
    with torch.no_grad():
        return net.float().infer(phone, torch.tensor([frames]), pitch, torch.rand(1, frames) * 200 + 80,
                                 torch.tensor([0]))[0]


def built_as_before(checkpoint):
    """The synthesizer as the loader built it before safetensors: made with its own weights, then loaded."""
    version, f0, _, speakers = rvc.voice_metadata(checkpoint)
    config = list(checkpoint["config"])
    config[-3] = speakers
    net = rvc.SYNTHESIZERS[(version, int(f0))](*config)
    del net.enc_q
    net.load_state_dict({k: v for k, v in checkpoint["weight"].items() if not k.startswith("enc_q.")}, strict=True)
    return net.eval()


def test_a_safetensors_voice_reads_as_its_pth(tmp_path):
    # the same voice written as RVC WebUI's .pth and as RVC Train's .safetensors: the same entries and tensors, the
    # same synthesizer, which synthesizes what the loader's synthesizer did before; the file holds the weights as
    # tensors and every other entry as JSON under its own name
    checkpoint = tiny_voice()
    pth, sft = str(tmp_path / "v.pth"), str(tmp_path / "v.safetensors")
    torch.save(checkpoint, pth)
    rvc.write_voice(checkpoint, sft)
    assert sorted(os.listdir(tmp_path)) == ["v.pth", "v.safetensors"]  # written beside, then moved in
    with safe_open(sft, "pt") as f:
        assert f.metadata() == {key: json.dumps(checkpoint[key]) for key in rvc.VOICE_ENTRIES}
        assert set(f.keys()) == set(checkpoint["weight"])
    old, new = rvc.read_voice(pth), rvc.read_voice(sft)
    assert {k: v for k, v in new.items() if k != "weight"} == {k: v for k, v in old.items() if k != "weight"}
    assert new["config"] == checkpoint["config"] and new["info"] == "3epoch" and new["sr"] == "40k"
    assert new["weight"].keys() == old["weight"].keys()
    assert all(torch.equal(new["weight"][k], v) and new["weight"][k].dtype == v.dtype for k, v in old["weight"].items())
    built_old, built_new = rvc.build_synthesizer(old), rvc.build_synthesizer(new)
    assert built_new.state_dict().keys() == built_old.state_dict().keys()
    assert all(torch.equal(built_new.state_dict()[k], v) for k, v in built_old.state_dict().items())
    assert torch.equal(synthesized(built_new), synthesized(built_old))
    assert torch.equal(synthesized(built_new), synthesized(built_as_before(old)))


def test_rvc_trains_voice_loads_in_rvc_convert(tmp_path):
    # RVC Train writes the voice, RVC Convert's loader reads it: the same voice as the .pth gave
    checkpoint = tiny_voice(epoch=7)
    rvc.write_voice(checkpoint, str(tmp_path / "v.safetensors"))
    torch.save(checkpoint, tmp_path / "v.pth")
    new, old = rvc.load_voice(str(tmp_path / "v.safetensors")), rvc.load_voice(str(tmp_path / "v.pth"))
    assert (new.version, new.f0, new.sample_rate, new.speakers) == (old.version, old.f0, old.sample_rate, old.speakers) \
        == ("v2", True, 40000, 3)
    assert new.dtype == old.dtype == torch.float32  # the CPU's precision
    assert all(torch.equal(new.net.state_dict()[k], v) for k, v in old.net.state_dict().items())


class Pickled:
    """An object weights-only unpickling refuses: unpickling it would import and run this module's code."""


def test_a_pth_that_needs_pickled_objects_is_refused(tmp_path):
    checkpoint = tiny_voice()
    path = tmp_path / "v.pth"
    torch.save({**checkpoint, "extra": Pickled()}, path)
    with pytest.raises(ValueError, match=r"v\.pth is refused: it holds pickled Python objects besides tensors and "
                                         r"plain values.*torch\.load\(weights_only=True\)"):
        rvc.read_voice(str(path))


def test_a_pretrained_base_or_a_safetensors_without_config_is_no_voice(tmp_path):
    path = str(tmp_path / "f0G40k.safetensors")
    save_file({"emb_g.weight": torch.zeros(109, 4)}, path)
    with pytest.raises(ValueError, match="not an RVC voice model"):
        rvc.read_voice(path)


def test_voice_files_lists_both_formats(comfy_folders):
    folder = comfy_folders / "models" / "rvc"
    (folder / "b").mkdir(parents=True)
    for name in ("a.pth", "b/b.safetensors", "b/added_b.index", "c.ckpt"):
        (folder / name).write_bytes(b"x")
    assert sorted(rvc.voice_files()) == ["a.pth", "b/b.safetensors"]


def test_a_pretrained_base_reads_as_its_pth(tmp_path):
    # f0G<rate>.pth holds the generator under "model", the only entry the pack reads; its safetensors copy holds those
    # tensors, unchanged
    config = tiny_config("40k")
    state = rvc.build_generator(config, 40000).state_dict()
    pth, sft = str(tmp_path / "f0G40k.pth"), str(tmp_path / "f0G40k.safetensors")
    torch.save({"model": state}, pth)
    save_file(state, sft)
    old = torch.load(pth, map_location="cpu", weights_only=True)["model"]
    new = rvc.read(sft)[0]
    assert new.keys() == old.keys() and all(torch.equal(new[k], v) for k, v in old.items())
    nets = []
    for weights in (old, new):
        net = rvc.build_generator(config, 40000)
        rvc.load_generator_weights(net, weights)
        nets.append(net.state_dict())
    assert all(torch.equal(nets[1][k], v) for k, v in nets[0].items())


def test_rmvpe_reads_from_safetensors_as_from_its_pt(comfy_folders):
    # rmvpe.pt is E2E(4, 1, (2, 2))'s state dict; rmvpe_fp16.safetensors the same tensors, built on the meta device
    # with them assigned: the same network and the same pitch (its GRU running on the assigned weights)
    state = rvc.E2E(4, 1, (2, 2)).state_dict()
    pt = str(comfy_folders / "rmvpe.pt")
    torch.save(state, pt)
    folder = comfy_folders / "models" / "rvc_base"
    folder.mkdir(parents=True)
    save_file(state, str(folder / rvc.RMVPE_FILE))
    old = rvc.E2E(4, 1, (2, 2))
    old.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True), strict=True)
    old.eval()
    new, mel, _ = rvc.load_rmvpe()
    assert new.state_dict().keys() == old.state_dict().keys()
    assert all(torch.equal(new.state_dict()[k], v) for k, v in old.state_dict().items())
    audio = torch.randn(1, 31 * 160, generator=torch.Generator().manual_seed(0))  # 32 frames, the U-Net's multiple
    with torch.no_grad():
        salience = new(mel(audio))
        assert salience.shape == (1, 32, 360) and torch.equal(salience, old(rvc.MelSpectrogram()(audio)))


def contentvec(folder):
    """A tiny random ContentVec (transformers' HubertModel with final_proj) saved in `folder` by save_pretrained, and
    the class that reads such a folder."""
    import transformers

    class Saved(transformers.HubertModel):
        def __init__(self, config):
            super().__init__(config)
            self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)

    config = transformers.HubertConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                                       intermediate_size=64, classifier_proj_size=8, conv_dim=(16,) * 7,
                                       num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
    Saved(config).save_pretrained(folder)
    return Saved


def test_contentvec_reads_from_safetensors_as_from_pytorch_model_bin(tmp_path):
    # hubert_base/pytorch_model.bin, its weight-norm in the old weight_g / weight_v names, and its safetensors copy
    # (model_fp16.safetensors, the pack's name), the same tensors under the same names (metadata format "pt"):
    # transformers reads both into the same model; load_hubert reads only the safetensors one, never the .bin
    old_dir, new_dir = tmp_path / "bin", tmp_path / "safetensors"
    Saved = contentvec(str(old_dir))
    contentvec(str(new_dir))
    state = {key.replace("parametrizations.weight.original0", "weight_g")
                .replace("parametrizations.weight.original1", "weight_v"): tensor.contiguous()
             for key, tensor in Saved.from_pretrained(str(old_dir)).state_dict().items()}
    assert "encoder.pos_conv_embed.conv.weight_g" in state
    os.remove(old_dir / "model.safetensors")
    torch.save(state, old_dir / "pytorch_model.bin")
    os.remove(new_dir / "model.safetensors")
    save_file(state, str(new_dir / rvc.WEIGHTS), metadata={"format": "pt"})
    with pytest.raises(OSError):
        rvc.load_hubert(str(old_dir), torch.float32)
    old = Saved.from_pretrained(str(old_dir), local_files_only=True, dtype=torch.float32).eval()
    new = rvc.load_hubert(str(new_dir), torch.float32)
    assert new.state_dict().keys() == old.state_dict().keys()
    assert all(torch.equal(new.state_dict()[k], v) for k, v in old.state_dict().items())
    audio = torch.randn(1, 16000, generator=torch.Generator().manual_seed(0))
    for version in ("v1", "v2"):
        assert torch.equal(rvc.extract_features(new, audio, version), rvc.extract_features(old, audio, version))
