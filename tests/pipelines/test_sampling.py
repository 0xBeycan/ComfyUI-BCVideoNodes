"""The sampling stack the Wan samplers share (pipelines/sampling.py): the two-expert split against
core KSamplerAdvanced's step slicing, written out."""
import pytest

from wan_fakes import FakeSamplerCustom, core, wan  # noqa: F401  (core is a fixture)

torch = pytest.importorskip("torch")

# the lightx2v 4-step schedule: ModelSamplingSD3 shift 5, simple, 4 steps
SIGMAS = torch.tensor([1.0, 0.9375, 0.8333, 0.625, 0.0])


def ksampler_advanced_sigmas(sigmas, start_step, last_step):
    """The sigmas a core KSamplerAdvanced run samples with (comfy/samplers.py KSampler.sample): cut
    after last_step, then from start_step; return_with_leftover_noise keeps the last one."""
    if last_step is not None and last_step < len(sigmas) - 1:
        sigmas = sigmas[:last_step + 1]
    if start_step is not None and start_step < len(sigmas) - 1:
        sigmas = sigmas[start_step:]
    return sigmas


def run(split, low="low"):
    sampler = wan._StepLogger(object(), "[Test]")
    latent = {"samples": torch.zeros(1, 16, 2, 2, 2)}
    out = wan.sample_experts("high", low, split, SIGMAS, sampler, 7, 1.0, "pos", "neg", latent, "chunk 1/1")
    return out, sampler


@pytest.mark.parametrize("split", [1, 2, 3])
def test_two_experts_sample_as_a_ksampler_advanced_pair(core, split):
    out, _ = run(split)
    high, low = core.of("SamplerCustom")
    # high: steps 0 .. split with the noise added, its leftover noise returned
    assert high["model"] == "high" and high["add_noise"] is True and high["noise_seed"] == 7
    assert torch.equal(high["sigmas"], ksampler_advanced_sigmas(SIGMAS, 0, split))
    # low: steps split .. end on the high pass's output, no noise added, the same seed
    assert low["model"] == "low" and low["add_noise"] is False and low["noise_seed"] == 7
    assert torch.equal(low["sigmas"], ksampler_advanced_sigmas(SIGMAS, split, 10000))
    assert torch.equal(low["latent_image"]["samples"], torch.ones(1, 16, 2, 2, 2))
    assert torch.equal(out["samples"], torch.full((1, 16, 2, 2, 2), 2.0))


def test_lightx2v_split_puts_the_official_boundary_between_the_experts(core):
    # Wan 2.2 I2V samples with the high expert while the timestep is at or above 0.900
    # (wan/image2video.py): split 2 of the 4-step schedule is that boundary
    run(2)
    high, low = core.of("SamplerCustom")
    assert all(float(s) >= 0.9 for s in high["sigmas"][:-1]) and all(float(s) < 0.9 for s in low["sigmas"][:-1])


@pytest.mark.parametrize("split, low, model", [(0, "low", "low"), (4, "low", "high"), (9, "low", "high"), (2, None, "high")])
def test_one_expert_samples_every_step(core, split, low, model):
    _, sampler = run(split, low)
    (only,) = core.of("SamplerCustom")
    assert only["model"] == model and only["add_noise"] is True and torch.equal(only["sigmas"], SIGMAS)
    assert sampler.label == "chunk 1/1"


def test_each_pass_is_logged_with_its_expert(core):
    labels = []

    def labelled(**kwargs):
        labels.append(kwargs["sampler"].label)
        return FakeSamplerCustom.run(**kwargs)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", labelled)
    run(2)
    assert labels == ["chunk 1/1 high", "chunk 1/1 low"]
