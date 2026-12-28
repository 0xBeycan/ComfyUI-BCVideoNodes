"""models/mel_roformer: the vendored Mel-Band-RoFormer without einops. The reshapes are checked end to end
(a unit mask gives the input back through the STFT, band split, mask averaging and inverse STFT),
the attention against the einops formulation of the original with rotary-embedding-torch's rotation
written out, and the parameter names against the original's. The loader refuses a file that is not
safetensors."""
import sys

import pytest

from names import Names, Ref
from voice_fakes import voice

torch = pytest.importorskip("torch")

# a row for tests/voice_fakes.py's `voice` table
roformer = Names("roformer", {"build": Ref("models.mel_roformer.loader", "_build")})


def tiny(stereo=True, num_bands=60):
    return voice.MelBandRoformer(dim=16, depth=1, stereo=stereo, num_stems=1, time_transformer_depth=1,
                                 freq_transformer_depth=1, num_bands=num_bands, dim_head=8, heads=2,
                                 attn_dropout=0, ff_dropout=0, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
                                 stft_win_length=2048, mask_estimator_depth=2).eval()


class UnitMask(torch.nn.Module):
    """Every band's mask 1 + 0j."""

    def forward(self, x):
        b, t = x.shape[:2]
        masks = torch.zeros(b, t, self.width)
        masks[..., 0::2] = 1
        return masks


@pytest.mark.parametrize("stereo", [True, False])
def test_unit_mask_gives_the_input_back(stereo):
    model = tiny(stereo)
    unit = UnitMask()
    unit.width = 2 * model.freq_indices.numel()
    model.mask_estimators = torch.nn.ModuleList([unit])
    t = torch.arange(44100 + 123) / 44100
    channels = 2 if stereo else 1
    audio = torch.stack([torch.sin(2 * torch.pi * f * t) * 0.3 for f in (220.0, 330.0)][:channels]).unsqueeze(0)
    with torch.no_grad():
        out = model(audio)
    assert out.shape == audio.shape  # the input's length (istft length)
    torch.testing.assert_close(out[..., 2048:-2048], audio[..., 2048:-2048], atol=2e-3, rtol=0)


def test_band_layout():
    model = tiny()
    freqs = 1025
    covered = model.freqs_per_band.any(dim=0)
    assert bool(covered.all()) and model.freqs_per_band.shape == (60, freqs)
    # stereo: frequency f of channel s is row 2 f + s
    mono_indices = torch.arange(freqs).expand(60, freqs)[model.freqs_per_band]
    assert torch.equal(model.freq_indices[0::2], mono_indices * 2) and torch.equal(model.freq_indices[1::2], mono_indices * 2 + 1)
    assert len(model.band_split.to_features) == 60


def test_parameter_names_are_the_originals():
    keys = set(tiny().state_dict())
    for key in ("layers.0.0.layers.0.0.rotary_embed.freqs", "layers.0.1.layers.0.0.rotary_embed.freqs",
                "layers.0.0.layers.0.0.norm.gamma", "layers.0.0.layers.0.0.to_qkv.weight",
                "layers.0.0.layers.0.0.to_gates.weight", "layers.0.0.layers.0.0.to_out.0.weight",
                "layers.0.0.layers.0.1.net.0.gamma", "layers.0.0.layers.0.1.net.1.weight",
                "layers.0.0.layers.0.1.net.4.weight", "layers.0.0.norm.gamma", "band_split.to_features.0.0.gamma",
                "band_split.to_features.0.1.weight", "mask_estimators.0.to_freqs.0.0.0.weight",
                "mask_estimators.0.to_freqs.0.0.2.weight", "mask_estimators.0.to_freqs.0.0.4.weight"):
        assert key in keys, key
    assert not any(k.startswith("freq_indices") or k.endswith("num_bands_per_freq") for k in keys)


def test_attention_is_the_einops_original():
    from einops import rearrange

    torch.manual_seed(0)
    rotary = voice.RotaryEmbedding(8)
    attention = voice.Attention(dim=16, heads=2, dim_head=8, rotary_embed=rotary).eval()
    x = torch.randn(3, 11, 16)

    def rotate(t):  # rotary-embedding-torch: freqs repeated per pair, rotate_half on interleaved pairs
        freqs = torch.arange(t.shape[-2]).float()[:, None] * rotary.freqs[None, :]
        freqs = freqs.repeat_interleave(2, dim=-1)
        pairs = rearrange(t, "... (d r) -> ... d r", r=2)
        x1, x2 = pairs.unbind(dim=-1)
        rotated = rearrange(torch.stack((-x2, x1), dim=-1), "... d r -> ... (d r)")
        return t * freqs.cos() + rotated * freqs.sin()

    normed = attention.norm(x)
    q, k, v = rearrange(attention.to_qkv(normed), "b n (qkv h d) -> qkv b h n d", qkv=3, h=2)
    q, k = rotate(q), rotate(k)
    sim = torch.einsum("b h i d, b h j d -> b h i j", q, k) * 8 ** -0.5
    out = torch.einsum("b h i j, b h j d -> b h i d", sim.softmax(dim=-1), v)
    out = out * rearrange(attention.to_gates(normed), "b n h -> b h n 1").sigmoid()
    expected = attention.to_out(rearrange(out, "b h n d -> b n (h d)"))
    with torch.no_grad():
        torch.testing.assert_close(attention(x), expected, atol=1e-5, rtol=1e-5)


def test_rotary_default_frequencies():
    freqs = voice.RotaryEmbedding(8).freqs
    assert freqs.tolist() == pytest.approx([1.0, 10000 ** -0.25, 10000 ** -0.5, 10000 ** -0.75])
    assert not freqs.requires_grad


def test_kim_config_is_zfturbos_yaml():
    # configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml
    assert voice.KIM_CONFIG == dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
                                    freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8, attn_dropout=0.0,
                                    ff_dropout=0.0, dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048,
                                    stft_hop_length=441, stft_win_length=2048, stft_normalized=False,
                                    mask_estimator_depth=2)
    assert voice.roformer_rate == 44100 and voice.CHUNK_SIZE == 352800 == 800 * 441


def test_the_loader_builds_from_safetensors_and_leaves_the_global_generator_as_it_found_it(tmp_path, monkeypatch,
                                                                                            keeps_global_rng):
    """The loader builds the model (its default init drawing, its band tables made in __init__), loads the file's
    tensors and leaves torch's global generator as it was; a tiny config stands in for Kim's."""
    from safetensors.torch import save_file

    loader = sys.modules[roformer.build.__module__]
    config = dict(dim=16, depth=1, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
                  num_bands=60, dim_head=8, heads=2, attn_dropout=0, ff_dropout=0, sample_rate=44100, stft_n_fft=2048,
                  stft_hop_length=441, stft_win_length=2048, mask_estimator_depth=2)
    monkeypatch.setattr(loader, "KIM_CONFIG", config)
    state = {key: value.contiguous() for key, value in tiny().state_dict().items()}
    path = str(tmp_path / "MelBandRoformer.safetensors")
    save_file(state, path)
    built, patcher = keeps_global_rng(lambda: roformer.build(path))
    assert not built.training and patcher.model is built
    assert all(torch.equal(built.state_dict()[key], value) for key, value in state.items())


@pytest.mark.parametrize("name", ["MelBandRoformer.ckpt", "MelBandRoformer.pth"])
def test_the_loader_refuses_a_file_that_is_not_safetensors(tmp_path, name):
    with pytest.raises(ValueError, match=f"{name} is not a safetensors file"):
        roformer.build(str(tmp_path / name))
