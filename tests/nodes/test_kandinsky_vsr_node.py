"""Kandinsky Video Upscale's surface (nodes/kandinsky_vsr.py): its inputs in order with their defaults and
choices, the default model files offered before they are downloaded, and its one call of the pipeline.

    PYTHONPATH=/path/to/ComfyUI python -m pytest tests/nodes/test_kandinsky_vsr_node.py
"""
import pytest

folder_paths = pytest.importorskip("folder_paths")

from kandinsky_vsr_fakes import kvsr  # noqa: E402
from names import spec  # noqa: E402

KEY = "BCVKandinskyVideoUpscale"


@pytest.fixture
def empty_folders(monkeypatch):
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: [])


def test_the_inputs_in_order_with_their_defaults(empty_folders):
    required = spec(KEY)["required"]
    assert list(required) == ["images", "model", "vae", "scale", "seed", "tiles_batch_size", "overlap",
                              "target_resolution", "use_nabla", "chunk_frames", "chunk_overlap", "decode_segment",
                              "attention"]
    assert required["images"][0] == "IMAGE"
    assert required["model"][0] == [kvsr.DEFAULT_DIT] and required["model"][1]["default"] == kvsr.DEFAULT_DIT
    assert required["vae"][0] == [kvsr.DEFAULT_VAE] and required["vae"][1]["default"] == kvsr.DEFAULT_VAE
    assert kvsr.DEFAULT_DIT == "kandinsky6_vsr_2.0_int8_convrot.safetensors"
    assert kvsr.DEFAULT_VAE == "kandinsky6_vsr_kvae_bf16.safetensors"
    assert required["scale"][0] == ["2x", "2.25x", "4x"] and required["scale"][1]["default"] == "2.25x"
    assert required["seed"][1]["default"] == 42 and required["seed"][1]["max"] == 0xffffffffffffffff
    assert (required["tiles_batch_size"][1]["default"], required["tiles_batch_size"][1]["min"],
            required["tiles_batch_size"][1]["max"]) == (1, 1, 16)
    assert required["overlap"][1]["default"] == 0.2
    assert required["target_resolution"][0] == ["none", "hd", "fullhd", "2k"]
    assert required["target_resolution"][1]["default"] == "none"
    assert required["use_nabla"] == ("BOOLEAN", required["use_nabla"][1]) and required["use_nabla"][1]["default"] is False
    assert (required["chunk_frames"][1]["default"], required["chunk_frames"][1]["max"]) == (361, 361)
    assert required["chunk_overlap"][1]["default"] == kvsr.CHUNK_OVERLAP == 8
    assert required["decode_segment"][0] == ["auto", "1", "2", "4"] and required["decode_segment"][1]["default"] == "auto"
    assert required["attention"][0] == ["comfyui", "sage"] and required["attention"][1]["default"] == "comfyui"
    assert all(options[1].get("tooltip") for options in required.values())


def test_the_model_choices_list_the_folders_files(monkeypatch):
    monkeypatch.setattr(folder_paths, "get_filename_list",
                        lambda folder: {"diffusion_models": ["wan.safetensors"], "vae": ["wan_vae.safetensors"]}[folder])
    required = spec(KEY)["required"]
    assert required["model"][0] == sorted(["wan.safetensors", kvsr.DEFAULT_DIT])
    assert required["vae"][0] == sorted(["wan_vae.safetensors", kvsr.DEFAULT_VAE])


def test_the_node_hands_its_widgets_to_the_pipeline(monkeypatch):
    from bcvideonodes.pipelines import kandinsky_vsr

    seen = []
    monkeypatch.setattr(kandinsky_vsr, "upscale", lambda *args: seen.append(args) or "frames")
    node = kvsr.BCVKandinskyVideoUpscale()
    out = node.upscale("images", "m", "v", "4x", 7, 2, 0.3, "hd", True, 121, 8, "2", "sage")
    assert out == ("frames",)
    assert seen == [("images", "m", "v", "4x", 7, 2, 0.3, "hd", True, 121, 8, "2", "sage")]
