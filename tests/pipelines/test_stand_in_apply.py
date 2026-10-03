"""Stand-In Apply's flow on the toy Wan trunk: the reference encoded by the VAE as one frame and brought
into the model's latent space (process_in, as the official VAE encode returns it normalized), the
weights read from the file the node names, one reference only; and the node's surface."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.ldm.wan.model")
folder_paths = pytest.importorskip("folder_paths")

from stand_in_fakes import lora_blocks, stand_in, state_dict, tiny_wan  # noqa: E402


class FakeVAE:
    """Encodes [B, H, W, 3] to a [1, 16, 1, H/8, W/8] latent, recording what it got."""

    def __init__(self):
        self.seen = []

    def encode(self, pixels):
        self.seen.append(pixels)
        generator = torch.Generator().manual_seed(7)
        return torch.randn(1, 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8, generator=generator)


@pytest.fixture
def weights_file(tmp_path):
    import safetensors.torch

    path = tmp_path / "stand_in_high.safetensors"
    safetensors.torch.save_file(state_dict(lora_blocks(), "diffusion_model."), str(path))
    return str(path)


def test_the_reference_is_encoded_into_the_models_latent_space(weights_file):
    import comfy.latent_formats

    vae, patcher = FakeVAE(), tiny_wan()
    reference = torch.rand(1, 32, 48, 4)  # an RGBA image: only RGB is encoded
    patched = stand_in.stand_in(patcher, vae, reference, weights_file, 0.7)
    state = patched.get_wrappers("diffusion_model", stand_in.KEY)[0].__self__
    assert vae.seen[0].shape == (1, 32, 48, 3)
    expected = comfy.latent_formats.Wan21().process_in(FakeVAE().encode(reference[:, :, :, :3]))
    assert torch.equal(state.latent, expected)
    assert state.strength == 0.7 and len(state.blocks) == 2


def test_one_reference_only(weights_file):
    with pytest.raises(ValueError, match="one reference image; 2"):
        stand_in.stand_in(tiny_wan(), FakeVAE(), torch.rand(2, 32, 32, 3), weights_file, 1.0)


def test_the_node_reads_the_weights_from_the_loras_folder(monkeypatch, weights_file):
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: ["stand_in_high.safetensors"]
                        if folder == "loras" else [])
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda folder, name: weights_file)
    node = stand_in.BCVStandInApply()
    spec = node.INPUT_TYPES()["required"]
    assert spec["weights"][0] == ["stand_in_high.safetensors"]
    assert spec["strength"][1]["default"] == 1.0
    (patched,) = node.apply(tiny_wan(), FakeVAE(), torch.rand(1, 32, 32, 3), "stand_in_high.safetensors", 1.0)
    assert patched.get_wrappers("diffusion_model", stand_in.KEY)
    assert all(f"diffusion_model.blocks.{i}.self_attn.forward" in patched.object_patches for i in range(2))
