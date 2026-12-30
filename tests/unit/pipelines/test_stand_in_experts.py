"""Stand-In on the Wan T2V Sampler's two experts (pipelines/stand_in.patched_experts) on the toy Wan trunk:
the reference encoded once by the VAE and brought into each expert's latent space (process_in, as the
official VAE encode returns it normalized), each expert patched with its own official file (HIGH on the
high expert, LOW on the low one) from models/stand_in, downloaded from the official repository on first
use (the download mocked), the originals left as they are, one reference only, a T2V trunk only."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.ldm.wan.model")

from stand_in_fakes import lora_blocks, same_blocks, stand_in, state_dict, tiny_wan
from while_sampling_fakes import while_sampling


class FakeVAE:
    """Encodes [B, H, W, 3] to a [1, 16, 1, H/8, W/8] latent, recording what it got."""

    def __init__(self):
        self.seen = []

    def encode(self, pixels):
        self.seen.append(pixels)
        generator = torch.Generator().manual_seed(7)
        return torch.randn(1, 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8, generator=generator)


# docs/guide/models.md: BowenXue/Stand-In's fp32 checkpoints, one per Wan 2.2 T2V A14B expert, as beycanai/video-models
# holds them, in its stand_in/
MIRROR = "https://huggingface.co/beycanai/video-models/resolve/main/stand_in/"


def test_the_weights_come_from_the_mirror_into_their_own_folder():
    assert stand_in.FOLDER == "stand_in"
    assert (stand_in.HIGH, stand_in.LOW) == ("Stand-In_wan2.2_T2V_A14B_high_fp32.safetensors",
                                            "Stand-In_wan2.2_T2V_A14B_low_fp32.safetensors")


def test_each_expert_runs_stand_in_with_its_own_file(stand_in_files):
    import comfy.latent_formats

    vae, high, low = FakeVAE(), tiny_wan(seed=0), tiny_wan(seed=3)
    reference = torch.rand(1, 32, 48, 4)  # an RGBA image: only RGB is encoded
    runs = high.clone(), low.clone()  # the sampler's one clones (ModelSamplingSD3's): patched in place
    patched = stand_in.patched_experts(*runs, vae, {"reference": reference, "strength": 0.7})
    assert patched[0] is runs[0] and patched[1] is runs[1]
    assert stand_in_files["calls"] == [(stand_in.FOLDER, stand_in.HIGH, MIRROR + stand_in.HIGH),
                                       (stand_in.FOLDER, stand_in.LOW, MIRROR + stand_in.LOW)]
    assert len(vae.seen) == 1 and vae.seen[0].shape == (1, 32, 48, 3)  # encoded once, for both experts
    latent = comfy.latent_formats.Wan21().process_in(FakeVAE().encode(reference[:, :, :, :3]))
    for expert, original, filename in zip(patched, (high, low), (stand_in.HIGH, stand_in.LOW)):
        state = expert.get_wrappers("diffusion_model", stand_in.KEY)[0].__self__
        assert torch.equal(state.latent, latent) and state.strength == 0.7
        assert same_blocks(state.blocks, stand_in_files[filename])
        assert all(f"diffusion_model.blocks.{i}.self_attn.forward" in while_sampling.replacements(expert) for i in range(2))
        assert expert.parent is original and not original.get_wrappers("diffusion_model", stand_in.KEY)


def test_one_reference_only(stand_in_files):
    with pytest.raises(ValueError, match="one reference image; 2"):
        stand_in.patched_experts(tiny_wan(), tiny_wan(), FakeVAE(), {"reference": torch.rand(2, 32, 32, 3), "strength": 1.0})


def test_an_i2v_expert_is_refused(stand_in_files):
    with pytest.raises(ValueError, match="T2V"):
        stand_in.patched_experts(tiny_wan(in_dim=36), tiny_wan(in_dim=36), FakeVAE(),
                                 {"reference": torch.rand(1, 32, 32, 3), "strength": 1.0})


def test_a_missing_file_is_downloaded_once_into_models_stand_in(tmp_path, monkeypatch):
    # the real model_path on an empty models folder; only the network is mocked (it writes the file)
    import os

    import folder_paths
    import safetensors.torch

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, stand_in.FOLDER, ([], set()))
    blocks = {stand_in.HIGH: lora_blocks(seed=1), stand_in.LOW: lora_blocks(seed=2)}
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        safetensors.torch.save_file(state_dict(blocks[os.path.basename(path)]), path)

    monkeypatch.setattr(stand_in, "download", download)
    identity = {"reference": torch.rand(1, 32, 32, 3), "strength": 1.0}
    patched = stand_in.patched_experts(tiny_wan(), tiny_wan(), FakeVAE(), identity)
    folder = tmp_path / "stand_in"
    assert fetched == [(MIRROR + name, str(folder / name)) for name in (stand_in.HIGH, stand_in.LOW)]
    for expert, name in zip(patched, (stand_in.HIGH, stand_in.LOW)):
        assert same_blocks(expert.get_wrappers("diffusion_model", stand_in.KEY)[0].__self__.blocks, blocks[name])
    fetched.clear()
    stand_in.patched_experts(tiny_wan(), tiny_wan(), FakeVAE(), identity)
    assert fetched == []  # found where the first run put them
