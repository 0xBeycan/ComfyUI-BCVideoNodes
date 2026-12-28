"""models/demucs: the vendored HTDemucs and demucs' apply on tiny random-weight models. The bag runs a stem from the
models whose weight for it is not 0, and gets the numbers the whole bag gets (the original's bag sum written out
here), its shifts drawn from a seeded generator; the chunks and shifts hand every sample back where it was; the
official files' arguments build the published layout; the loader builds from a safetensors file and its metadata,
and refuses any other file. The network itself against the demucs package: outside this suite (the package is not
installed here), reported with the change."""
import json
import random
from fractions import Fraction

import pytest

from names import Names, Ref, Seam

torch = pytest.importorskip("torch")

# rows for tests/voice_fakes.py's `voice` table
demucs = Names("demucs", {
    "HTDemucs": Ref("models.demucs.net", "HTDemucs"),
    "apply_model": Seam(Ref("models.demucs.apply", "apply_model")),
    "apply_bag": Ref("models.demucs.apply", "apply_bag"),
    **{name: Ref("models.demucs.loader", name) for name in ("MODELS", "WEIGHTS", "SOURCES", "needed", "model_config")},
    "build": Ref("models.demucs.loader", "_build"),
})

CPU = torch.device("cpu")
SOURCES = ["drums", "bass", "other", "vocals"]
# adefossez/HTDemucs-ft, 04573f0d.safetensors: its metadata, as demucs' hf.py wrote it
OFFICIAL = {"klass": "demucs.htdemucs.HTDemucs", "args": "[]", "kwargs": (
    '{"sources": ["drums", "bass", "other", "vocals"], "audio_channels": 2, "samplerate": 44100, "segment": '
    '{"_type": "fraction", "numerator": 39, "denominator": 5}, "channels": 48, "channels_time": null, "growth": 2, '
    '"nfft": 4096, "wiener_iters": 0, "end_iters": 0, "wiener_residual": false, "cac": true, "depth": 4, "rewrite": '
    'true, "multi_freqs": [], "multi_freqs_depth": 3, "freq_emb": 0.2, "emb_scale": 10, "emb_smooth": true, '
    '"kernel_size": 8, "stride": 4, "time_stride": 2, "context": 1, "context_enc": 0, "norm_starts": 4, '
    '"norm_groups": 4, "dconv_mode": 3, "dconv_depth": 2, "dconv_comp": 8, "dconv_init": 0.001, "bottom_channels": '
    '512, "t_layers": 5, "t_hidden_scale": 4.0, "t_heads": 8, "t_dropout": 0.02, "t_layer_scale": true, "t_gelu": '
    'true, "t_emb": "sin", "t_max_positions": 10000, "t_max_period": 10000.0, "t_weight_pos_embed": 1.0, '
    '"t_cape_mean_normalize": true, "t_cape_augment": true, "t_cape_glob_loc_scale": [5000.0, 1.0, 1.4], '
    '"t_sin_random_shift": 0, "t_norm_in": true, "t_norm_in_group": false, "t_group_norm": false, "t_norm_first": '
    'true, "t_norm_out": true, "t_weight_decay": 0.05, "t_lr": null, "t_sparse_self_attn": false, '
    '"t_sparse_cross_attn": false, "t_mask_type": "diag", "t_mask_random_seed": 42, "t_sparse_attn_window": 400, '
    '"t_global_window": 100, "t_sparsity": 0.95, "t_auto_sparsity": false, "t_cross_first": false, "rescale": 0.1}')}
# htdemucs_ft's layout at a tiny width and rate
TINY = dict(sources=SOURCES, audio_channels=2, samplerate=8000, segment=Fraction(39, 40), channels=4, growth=2,
            nfft=4096, depth=4, dconv_mode=3, dconv_comp=2, bottom_channels=16, t_layers=5, t_hidden_scale=2.0,
            t_heads=2, t_dropout=0.02)
SEGMENT = 7800  # TINY's segment in samples


def tiny(seed, **changes):
    """A tiny HTDemucs, every parameter drawn from `seed` (its own init leaves the residual scales at 0)."""
    model = demucs.HTDemucs(**{**TINY, **changes}).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)
    return model


def test_htdemucs_ft_bag_is_its_yaml():
    # htdemucs_ft.yaml (adefossez/HTDemucs-ft): each source from one model; the sources as its metadata orders them
    assert demucs.MODELS == ("f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d")
    assert demucs.WEIGHTS == ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    assert demucs.SOURCES == tuple(SOURCES)
    assert demucs.needed("vocals") == [3] and demucs.needed("drums") == [0]
    with pytest.raises(ValueError, match="no stem 'piano'"):
        demucs.needed("piano")


ONE_HOT = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
# drums from models 0 and 2, bass 0 and 1, other 1 and 2, vocals from all four
DENSE = ((1.0, 0.5, 0.0, 1.0), (0.0, 0.5, 1.0, 1.0), (1.0, 0.0, 1.0, 0.25), (0.0, 0.0, 0.0, 1.0))


@pytest.mark.parametrize("weights", [ONE_HOT, DENSE])
def test_a_stem_from_its_models_alone_is_the_whole_bags(weights):
    models = [tiny(seed) for seed in range(4)]
    mix = torch.randn(1, 2, 2 * SEGMENT + 123, generator=torch.Generator().manual_seed(9)) * 0.3
    # the original's bag (demucs/apply.py): every model run on its own random shift, drawn in turn (here from the
    # seeded generator), each source weighted, summed and divided by its weights' sum
    drawn = random.Random(7)
    outs = [demucs.apply_model(model, mix, [drawn.randint(0, 4000)], 0.25, CPU) for model in models]
    estimates, totals = torch.zeros_like(outs[0]), [0.0] * 4
    for out, row in zip(outs, weights):
        for k, weight in enumerate(row):
            out[:, k] *= weight
            totals[k] += weight
        estimates += out
    for k in range(4):
        estimates[:, k] /= totals[k]
    for k, stem in enumerate(SOURCES):
        alone = [model if row[k] else None for model, row in zip(models, weights)]  # a None model is never run
        assert torch.equal(demucs.apply_bag(alone, weights, stem, mix, 1, 0.25, CPU, 7), estimates[:, k]), stem


class Identity(torch.nn.Module):
    """A model as apply runs it, every source its input; records the lengths it is given."""

    samplerate, segment, sources = 1000, Fraction(1, 2), SOURCES

    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, x):
        self.lengths.append(x.shape[-1])
        return x[:, None].expand(-1, len(self.sources), -1, -1)


def test_the_shifts_come_from_the_seed_not_the_global_random(monkeypatch):
    # demucs draws each model's shifts from Python's unseeded random, so its stems change from run to run; the bag
    # draws them from random.Random(seed), every model in turn, a skipped one too: with two shifts each, the vocals
    # model gets the 7th and 8th of the seed's draws, whatever the global random state
    seen = []

    def apply_model(model, mix, offsets, overlap, device):
        seen.append(offsets)
        return torch.zeros(1, len(SOURCES), 2, mix.shape[-1])

    monkeypatch.setattr(demucs, "apply_model", apply_model)
    models = [None, None, None, Identity()]  # Identity at 1000 Hz: shifts of up to 500 samples
    mix = torch.zeros(1, 2, 100)
    for global_seed in (1, 2):
        random.seed(global_seed)
        demucs.apply_bag(models, ONE_HOT, "vocals", mix, 2, 0.25, CPU, 0)
    drawn = random.Random(0)
    expected = [drawn.randint(0, 500) for _ in range(8)][6:]
    assert seen == [expected, expected] and expected == [132, 494]
    demucs.apply_bag(models, ONE_HOT, "vocals", mix, 2, 0.25, CPU, 1)
    assert seen[-1] != expected  # another seed, other shifts


@pytest.mark.parametrize("length", [100, 500, 1733])
def test_chunks_and_shifts_hand_every_sample_back(length):
    model = Identity()
    mix = torch.randn(2, 2, length)
    out = demucs.apply_model(model, mix, [0, 137, 500], 0.25, CPU)
    assert out.shape == (2, 4, 2, length)
    for source in range(4):
        torch.testing.assert_close(out[:, source], mix)
    assert set(model.lengths) == {500}  # every window is the model's segment


def test_a_short_input_is_zero_padded_to_the_segment():
    model = tiny(0)
    x = torch.randn(1, 2, 5000, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = model(x)
        padded = model(torch.nn.functional.pad(x, (0, SEGMENT - 5000)))
    assert out.shape == (1, 4, 2, 5000)
    assert torch.equal(out, padded[..., :5000])


@pytest.mark.parametrize("changes, error", [
    (dict(wiener_iters=1, end_iters=1), "wiener_iters=1 is not supported"),
    (dict(multi_freqs=[0.5]), "multi-band"),
    (dict(t_emb="cape"), "t_emb='cape' is not supported"),
    (dict(t_sparse_self_attn=True), "t_sparse_self_attn=True is not supported"),
])
def test_unsupported_options_are_refused(changes, error):
    with pytest.raises(ValueError, match=error):
        demucs.HTDemucs(**{**TINY, **changes})


def test_an_unknown_argument_is_refused():
    with pytest.raises(TypeError, match="unknown argument 'lstm'"):
        demucs.HTDemucs(**TINY, lstm=True)


def test_the_official_metadata_builds_the_published_layout():
    config = demucs.model_config(OFFICIAL, "04573f0d.safetensors")
    assert config["segment"] == Fraction(39, 5) and config["bottom_channels"] == 512
    with torch.device("meta"):
        state = demucs.HTDemucs(**config).state_dict()
    # 04573f0d.safetensors' header: 533 tensors; a few of their shapes
    assert len(state) == 533
    shapes = {"encoder.0.conv.weight": (48, 4, 8, 1), "encoder.3.dconv.layers.1.6.scale": (384,),
              "tencoder.3.rewrite.weight": (768, 384, 1), "decoder.3.conv_tr.weight": (48, 16, 8, 1),
              "tdecoder.0.conv_tr.weight": (384, 192, 8), "freq_emb.embedding.weight": (512, 48),
              "channel_upsampler.weight": (512, 384, 1),
              "crosstransformer.layers.0.self_attn.in_proj_weight": (1536, 512),
              "crosstransformer.layers_t.1.cross_attn.in_proj_weight": (1536, 512),
              "crosstransformer.layers.4.norm_out.weight": (512,), "crosstransformer.layers.0.linear1.weight": (2048, 512)}
    assert {key: tuple(state[key].shape) for key in shapes} == shapes
    assert sum(key.startswith("crosstransformer.") for key in state) == 172


def test_a_file_of_another_class_is_refused():
    with pytest.raises(ValueError, match="expected an official HTDemucs safetensors file"):
        demucs.model_config({**OFFICIAL, "klass": "demucs.hdemucs.HDemucs"}, "x.safetensors")
    with pytest.raises(ValueError, match="found None"):
        demucs.model_config(None, "x.safetensors")


def test_the_loader_builds_from_safetensors_and_refuses_other_files(tmp_path, keeps_global_rng):
    from safetensors.torch import save_file

    model = tiny(3)
    state = {key: value.half().contiguous() for key, value in model.state_dict().items()}  # stored in fp16, as demucs'
    kwargs = {**TINY, "segment": {"_type": "fraction", "numerator": 39, "denominator": 40}}
    path = str(tmp_path / "04573f0d.safetensors")
    save_file(state, path, metadata={"klass": "demucs.htdemucs.HTDemucs", "args": "[]", "kwargs": json.dumps(kwargs)})
    built, patcher = keeps_global_rng(lambda: demucs.build(path))  # its init's draws not left in the generator
    assert not built.training and patcher.model is built and built.segment == Fraction(39, 40)
    assert all(value.dtype == torch.float32 for value in built.state_dict().values())
    assert all(torch.equal(built.state_dict()[key], value.float()) for key, value in state.items())
    for name in ("04573f0d-f3cf25b2.th", "MelBandRoformer.ckpt"):
        with pytest.raises(ValueError, match=f"{name}: expected a .safetensors file"):
            demucs.build(str(tmp_path / name))
