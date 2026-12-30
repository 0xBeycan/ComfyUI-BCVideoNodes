"""scripts/convert_video_models.py: a pickle's tensors written as safetensors unchanged, a wrapped checkpoint
unwrapped as ComfyUI reads it with its other top-level entries in the metadata, and every FILES output a
safetensors file."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.utils")

from bcvideonodes.scripts import convert_video_models


def test_tensors_are_written_unchanged(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file

    generator = torch.Generator().manual_seed(0)
    tensors = {"a.weight": torch.randn(3, 4, generator=generator), "b.ids": torch.arange(5),
               "c.half": torch.randn(2, generator=generator).half()}
    src, dst = str(tmp_path / "plain.pth"), str(tmp_path / "out" / "plain_fp32.safetensors")
    torch.save(tensors, src)
    summary = convert_video_models.convert(src, dst)
    out = load_file(dst)
    assert summary["tensors"] == 3 and summary["metadata"] == []
    assert all(out[k].dtype == v.dtype and torch.equal(out[k], v) for k, v in tensors.items())
    with safe_open(dst, "pt") as f:
        assert f.metadata() == {"format": "pt"}


def test_a_wrapped_checkpoint_keeps_its_other_entries_as_metadata(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file

    state_dict = {"decoder.0.weight": torch.ones(2, 2)}
    kwargs = {"kwargs": {"latent_dim": 128, "encoder_rates": [2, 3], "continuous": True}}
    src, dst = str(tmp_path / "vae.pth"), str(tmp_path / "vae_fp32.safetensors")
    torch.save({"state_dict": state_dict, "metadata": kwargs}, src)
    assert convert_video_models.convert(src, dst)["metadata"] == ["metadata"]
    assert set(load_file(dst)) == {"decoder.0.weight"}
    with safe_open(dst, "pt") as f:
        assert json.loads(f.metadata()["metadata"]) == kwargs


def test_every_output_is_safetensors():
    assert all(dst.endswith(".safetensors") and not src.endswith(".safetensors")
               for src, dst in convert_video_models.FILES.items())
