"""The S2V nodes' surface: Wan S2V Model Loader (its module dropdown, the module downloaded into
models/diffusion_models/wan_2.2/s2v on first use, the download mocked, and the patched model it returns from the
tiny S2V model of tests/s2v_fakes.py loaded through core), Bernini Config (core Bernini
Conditioning's own inputs, its reference image slots by core's names, its BCV_BERNINI), and the keys
this revision removed. Wan S2V Long Video Sampler is tests/unit/pipelines/test_s2v_long_video.py. Runs
where ComfyUI is importable.
"""
import os

import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True
folder_paths = pytest.importorskip("folder_paths")

from names import nodes, spec
from s2v_fakes import s2v, tiny_s2v, write_files
from while_sampling_fakes import while_sampling

REMOVED = ("BCVWanAudioConditioning", "BCVWanSegmentPlanner", "BCVHuMoConditioning")


def test_the_removed_nodes_are_gone():
    for key in REMOVED:
        assert key not in nodes.NODE_CLASS_MAPPINGS
    assert not any(hasattr(s2v.wan_audio, key) for key in REMOVED)


@pytest.fixture
def model_folders(tmp_path, monkeypatch):
    """ComfyUI's models directory in tmp_path, diffusion_models mapped to its unet folder only (core's
    first path), so models/diffusion_models is the folder model_path registers and downloads into."""
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    extensions = folder_paths.folder_names_and_paths["diffusion_models"][1]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "diffusion_models", ([str(tmp_path / "models" / "unet")], extensions))
    folder_paths.filename_list_cache.pop("diffusion_models", None)
    yield tmp_path / "models"
    folder_paths.filename_list_cache.pop("diffusion_models", None)


# the modules' paths in the diffusion_models folders, as ComfyUI lists them and as beycanai/video-models holds them
BF16 = "wan_2.2/s2v/wan22_s2v_module_bf16.safetensors"
INT8 = "wan_2.2/s2v/wan22_s2v_module_int8_convrot.safetensors"


def test_the_loader_s_widgets(model_folders):
    """s2v_module: none, the two modules of beycanai/video-models (bf16 and int8 convrot, listed before they are
    there, by their path in wan_2.2/s2v/, so a downloaded one is listed once), then each other conversion of it in the
    diffusion_models folders (a file with s2v_module in its name), read from there."""
    required = spec("BCVWanS2VModelLoader")["required"]
    assert list(required) == ["model_name", "s2v_module", "weight_dtype"]  # the FramePack RoPE fix: always on (a pod A/B switch)
    assert s2v.MODULE_FILES == (BF16, INT8)
    assert required["s2v_module"][0] == ["none", BF16, INT8] and required["s2v_module"][1]["default"] == "none"
    folder = model_folders / "unet"
    (folder / "wan_2.2" / "s2v").mkdir(parents=True)
    for name in (INT8, BF16, "wan22_s2v_module_fp8.safetensors", "wan2.2_t2v_high_noise_14B_int8_convrot.safetensors"):
        (folder / name).write_bytes(b"")
    folder_paths.filename_list_cache.pop("diffusion_models", None)
    choices = spec("BCVWanS2VModelLoader")["required"]["s2v_module"][0]
    assert choices == ["none", BF16, INT8, "wan22_s2v_module_fp8.safetensors"]
    assert s2v.module_file_path(choices[3]) == str(folder / choices[3])
    for name in (BF16, INT8):  # the download's own lookup (models/unet maps to it)
        assert s2v.module_file_path(name) == str(folder / name)


@pytest.mark.parametrize("filename", [BF16, INT8])
def test_the_module_is_downloaded_once_into_diffusion_models(model_folders, monkeypatch, tmp_path, filename):
    """First use: one download of the module picked from beycanai/video-models' diffusion_models/wan_2.2/s2v/ into
    models/diffusion_models/wan_2.2/s2v/ (created; through a .part file, download's own); then the file found there,
    no network. A module already at that path in a path mapped to diffusion_models (core's models/unet) is used as
    it is."""
    paths = write_files(str(tmp_path), tiny_s2v())
    fetched = []

    def fake_download(url, path):
        fetched.append((url, path))
        with open(paths["module"], "rb") as source, open(path, "wb") as out:
            out.write(source.read())

    monkeypatch.setattr(s2v, "download", fake_download)
    target = str(model_folders / s2v.MODULE_FOLDER / filename)
    assert s2v.module_file_path(filename) == target
    url = f"https://huggingface.co/beycanai/video-models/resolve/main/diffusion_models/{filename}"
    assert fetched == [(url, target)] and os.path.exists(target)
    assert s2v.module_file_path(filename) == target and len(fetched) == 1
    os.remove(target)
    mapped = model_folders / "unet" / filename
    mapped.parent.mkdir(parents=True)
    mapped.write_bytes(b"")
    assert s2v.module_file_path(filename) == str(mapped) and len(fetched) == 1


def test_the_loader_returns_the_patched_s2v_model(model_folders, monkeypatch, tmp_path):
    paths = write_files(str(tmp_path), tiny_s2v())
    names = {"trunk.safetensors": paths["trunk"], "full.safetensors": paths["full"]}
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: sorted(names))
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda folder, name: names[name])
    fetched = []

    def fake_download(url, path):
        fetched.append(url)
        with open(paths["module"], "rb") as source, open(path, "wb") as out:
            out.write(source.read())

    monkeypatch.setattr(s2v, "download", fake_download)
    import comfy.model_management

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    loader = nodes.BCVWanS2VModelLoader()
    (model,) = loader.load("trunk.safetensors", BF16, "default")
    (full,) = loader.load("full.safetensors", "none", "default")
    for patched in (model, full):  # the official FramePack positions and timestep layout
        assert s2v.is_patched(patched) and while_sampling.replacements(patched)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward
        assert while_sampling.replacements(patched)[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig
    assert len(fetched) == 1


def test_bernini_config_holds_core_s_own_bernini_inputs():
    inputs = spec("BCVBerniniConfig")
    assert list(inputs["required"]) == ["source_video", "ref_max_size"]
    assert list(inputs["optional"]) == ["reference_video", *(f"reference_image_{index}" for index in range(8))]
    assert s2v.REFERENCE_IMAGES == tuple(f"reference_image_{index}" for index in range(8))
    assert inputs["required"]["ref_max_size"][1]["default"] == 848  # core's
    assert all("untested" in node.DESCRIPTION for node in (nodes.BCVBerniniConfig, nodes.BCVWanS2VLongVideoSampler))
    assert nodes.BCVBerniniConfig.RETURN_TYPES == (s2v.BERNINI_TYPE,) == ("BCV_BERNINI",) and nodes.BCVBerniniConfig.RETURN_NAMES == ("bernini",)
    source, video, first, last = torch.rand(9, 8, 8, 3), torch.rand(5, 8, 8, 3), torch.rand(1, 8, 8, 3), torch.rand(2, 8, 8, 3)
    (config,) = nodes.BCVBerniniConfig().config(source, 512, reference_video=video, reference_image_7=last, reference_image_0=first)
    assert list(config) == list(s2v.Bernini.__annotations__)
    assert config["source_video"] is source and config["reference_video"] is video and config["ref_max_size"] == 512
    assert list(config["reference_images"]) == ["reference_image_0", "reference_image_7"]  # core's slot order
    assert config["reference_images"]["reference_image_7"] is last
