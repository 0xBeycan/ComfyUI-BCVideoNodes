"""Seed-VC's S2M modules (models/common/tts/s2m.py) and IndexTTS-2.5's S2M step on them (models/indextts2/s2m.py) against
their upstream code (tests/s2m_reference.py, and the S2M steps of index-tts d9e41aa infer_v2_5.py written out here), on
tiny random weights loaded from the upstream modules' own state dicts as s2mel.pth's `net` holds them; the released
config builds s2mel.pth's tensors.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_indextts2_s2m.py
"""
import importlib.util
from pathlib import Path

import comfy.ops
import torch
from torch import nn

from names import Names, Ref
from s2m_reference import RefDiT, RefInterpolateRegulator, randomize, ref_solve_euler

ix = Names("indextts2_s2m", {"s2m": Ref("models.common.tts.s2m"), "indextts2": Ref("models.indextts2.s2m")})

OPS = comfy.ops.disable_weight_init
S2MEL = {"DiT": {"hidden_dim": 32, "num_heads": 2, "depth": 5, "in_channels": 6, "content_dim": 24,
                 "content_codebook_size": 16, "class_dropout_prob": 0.1, "style_condition": True,
                 "final_layer_type": "wavenet", "is_causal": False, "long_skip_connection": True,
                 "uvit_skip_connection": True, "time_as_token": False, "style_as_token": False},
         # the final layer takes the DiT's time embedding: upstream's WaveNet width is the DiT's
         "wavenet": {"hidden_dim": 32, "num_layers": 3, "kernel_size": 5, "dilation_rate": 2, "style_condition": True},
         "style_encoder": {"dim": 8},
         "length_regulator": {"channels": 24, "in_channels": 12, "content_codebook_size": 20, "sampling_ratios": [1, 1]}}


def upstream(seed):
    """s2mel.pth's `net` as the upstream modules hold it: cfm (its estimator), length_regulator, gpt_layer."""
    lr = S2MEL["length_regulator"]
    dit = randomize(RefDiT(S2MEL), seed)
    regulator = randomize(RefInterpolateRegulator(lr["channels"], lr["sampling_ratios"], lr["in_channels"],
                                                  lr["content_codebook_size"]), seed + 1)
    gpt_layer = nn.Sequential(nn.Linear(10, 4), nn.Linear(4, 3), nn.Linear(3, 12))
    state = ({f"cfm.estimator.{k}": v for k, v in dit.state_dict().items()}
             | {f"length_regulator.{k}": v for k, v in regulator.state_dict().items()}
             | {f"gpt_layer.{k}": v for k, v in gpt_layer.state_dict().items()})
    return dit, regulator, state


def test_estimator_is_seed_vcs_dit_on_s2mels_tensors():
    dit, _, state = upstream(1)
    ours = ix.s2m.build(state, S2MEL, OPS)
    generator = torch.Generator().manual_seed(2)
    frames = 21
    x, prompt_x = torch.randn(2, 6, frames, generator=generator), torch.randn(2, 6, frames, generator=generator)
    style, mu = torch.randn(2, 8, generator=generator), torch.randn(2, frames, 24, generator=generator)
    t = torch.tensor([0.3, 0.3])
    with torch.no_grad():
        expected = dit(x, prompt_x, torch.LongTensor([frames]), t, style, mu)
        assert torch.equal(ours.estimator(x, prompt_x, t, style, mu), expected)


def test_the_weights_stored_as_the_solves_autocast_rounds_them_give_the_float32_files_output():
    """scripts/slim_models.py's Seed-VC file under float16 autocast: the float32 file's velocity, bit for bit (the
    rotary table follows the norm, which stays float32, not the Linears)."""
    path = Path(__file__).parents[3] / "scripts" / "slim_models.py"
    spec = importlib.util.spec_from_file_location("slim_models_s2m", path)
    assert spec is not None and spec.loader is not None
    slim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slim)
    (entry,) = [entry for entry in slim.ENTRIES if "DiT_seed" in entry.target]
    _, _, state = upstream(1)
    stored, _, done = slim.recipe(entry, state, {})
    generator = torch.Generator().manual_seed(2)
    x, prompt_x = torch.randn(2, 6, 21, generator=generator), torch.randn(2, 6, 21, generator=generator)
    style, mu = torch.randn(2, 8, generator=generator), torch.randn(2, 21, 24, generator=generator)
    outputs = []
    for weights in (state, stored):
        model = ix.s2m.build(weights, S2MEL, OPS)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
            outputs.append(model.estimator(x, prompt_x, torch.tensor([0.3, 0.3]), style, mu))
        # every Linear and convolution of the estimator is in the file as the autocast rounds it, nothing else is
        dtypes = {module.weight.dtype for module in model.estimator.modules() if isinstance(module, (nn.Linear, nn.Conv1d))}
        assert dtypes == {torch.float16 if weights is stored else torch.float32}
        assert model.estimator.transformer.norm.norm.weight.dtype == torch.float32
        assert {p.dtype for p in model.length_regulator.parameters()} == {torch.float32}
    assert done["cast"] and torch.equal(*outputs)


def test_length_regulator_is_interpolate_regulator():
    _, regulator, state = upstream(3)
    ours = ix.s2m.build(state, S2MEL, OPS)
    features = torch.randn(1, 10, 12, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        assert torch.equal(ours.length_regulator(features, 17), regulator(features, torch.LongTensor([17])))


def test_generate_is_infer_v2_5s_s2m_steps():
    """The line's features regulated to int(n * 1.72) frames after the prompt condition, the CFM solve (25 steps, rate
    0.7) from the same noise after the reference mel, the reference's frames cut."""
    dit, regulator, state = upstream(5)
    ours = ix.s2m.build(state, S2MEL, OPS)
    generator = torch.Generator().manual_seed(6)
    features, reference = torch.randn(1, 8, 12, generator=generator), torch.randn(1, 9, 12, generator=generator)
    prompt_mel, style = torch.randn(1, 6, 11, generator=generator), torch.randn(1, 8, generator=generator)
    with torch.no_grad():
        prompt = regulator(reference, torch.LongTensor([prompt_mel.size(2)]))
        cond = regulator(features, torch.LongTensor([int(features.shape[1] * 1.72 * 1.0)]))
        cat_condition = torch.cat([prompt, cond], dim=1)
        z = torch.randn([1, 6, cat_condition.size(1)], generator=torch.Generator().manual_seed(7))
        expected = ref_solve_euler(dit, z, torch.LongTensor([cat_condition.size(1)]), prompt_mel, cat_condition, style,
                                   25, 0.7)[:, :, prompt_mel.size(-1):]
        mel = ix.indextts2.generate(ours, features, ours.length_regulator(reference, prompt_mel.shape[-1]), prompt_mel,
                              style, torch.Generator().manual_seed(7))
    assert mel.shape == (1, 6, int(8 * 1.72))
    assert torch.equal(mel, expected)


def test_the_released_config_builds_s2mels_tensors():
    """config.yaml's s2mel builds s2mel.pth's `net` (252 tensors, 101535568 elements from its header, after the unused
    ones and with weight-norm pairs counted as one weight)."""
    config = {"DiT": {"hidden_dim": 512, "num_heads": 8, "depth": 13, "in_channels": 80, "content_dim": 512},
              "wavenet": {"hidden_dim": 512, "num_layers": 8, "kernel_size": 5, "dilation_rate": 1},
              "style_encoder": {"dim": 192},
              "length_regulator": {"channels": 512, "in_channels": 1024, "sampling_ratios": [1, 1, 1, 1]}}
    with torch.device("meta"):
        state = ix.s2m.S2M(config, OPS).state_dict()
    assert (len(state), sum(t.numel() for t in state.values())) == (252, 101535568)
