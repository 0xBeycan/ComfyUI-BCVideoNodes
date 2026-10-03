"""The S2V chunk loop and its node: every plan chunk conditioned at its place (its audio window, its
motion the last 19 latents of the latents sampled before it), sampled by the shared sampling
stack (one dense model, or a high and a low expert split at split_step), written into one clip
latent and decoded once; the models get the pack's S2V patches; a start image on a 16-channel
trunk is refused; unlinked frames are not decoded. Core's sampling nodes are stubbed (tests/wan_fakes.py
`core`: the stand-in SamplerCustom adds its seed to the latent, so each chunk's latents carry it);
the model is the tiny S2V model of tests/s2v_fakes.py loaded through core.
"""
import pytest

torch = pytest.importorskip("torch")

from av_fakes import av  # noqa: E402
from names import nodes, spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, comfy_cpu, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402,F401
from wan_fakes import core  # noqa: E402,F401

SIZE = 64


def clock():
    return av.make_clock(16.0, 2, 30.0)


def speech(seconds=8.0):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, 1, round(seconds * 16000)) - 0.5, "sample_rate": 16000}


def cond():
    return [[torch.zeros(1, 4, 8), {}]]


@pytest.fixture
def stubs(core):
    """The core nodes the loop calls: ModelSamplingSD3 (the model as it is), BasicScheduler (steps + 1
    sigmas), SamplerCustom (the latent plus its seed), VAEDecode (frames of the latent's frame count,
    each the latent's mean)."""
    core.mappings["ModelSamplingSD3"] = core.node("ModelSamplingSD3", lambda model, shift: (model,))
    core.mappings["BasicScheduler"] = core.node("BasicScheduler", lambda model, scheduler, steps, denoise: (torch.linspace(1, 0, steps + 1),))

    def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        out = dict(latent_image, samples=latent_image["samples"] + noise_seed)
        return out, dict(out)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", sample)

    def decode(vae, samples):
        latent = samples["samples"]
        return (torch.full((4 * latent.shape[2] - 3, latent.shape[3] * 8, latent.shape[4] * 8, 3), float(latent.mean())),)

    core.mappings["VAEDecode"] = core.node("VAEDecode", decode)
    return core


@pytest.fixture
def model(comfy_cpu, tmp_path):
    paths = write_files(str(tmp_path), tiny_s2v())
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


def clip(plan, **kwargs):
    return s2v.prepare(plan, kwargs.pop("config", s2v.S2VConditioningConfig()), TimeEncoder(), speech(), None, FrameVAE(), SIZE,
                       SIZE, **kwargs)


def run(model, plan, low=None, split=10, seed=100, seed_mode="increment", decode=True, **kwargs):
    return s2v.generate("Test", model, low, split, cond(), cond(), FrameVAE(), clip(plan, **kwargs), 8.0, "euler", "simple", 4,
                        1.0, 6.0, seed, seed_mode, None, decode)


def test_every_chunk_at_its_place_and_one_decode(stubs, model):
    plan = av.av_plan(clock(), [20, 12, 20])
    images, latent = run(model, plan)
    sampled = stubs.of("SamplerCustom")
    assert len(sampled) == 3
    whole = clip(plan)["buckets"]
    for index, (call, chunk) in enumerate(zip(sampled, plan["chunks"])):
        start, count = chunk["start_latent"], chunk["latent_count"]
        values = call["positive"][0][1]
        assert torch.equal(values["audio_embed"], whole[..., 4 * start:4 * (start + count)])
        assert call["latent_image"]["samples"].shape == (1, 16, count, 8, 8) and call["noise_seed"] == 100 + index
        assert torch.equal(latent["samples"][:, :, start:start + count], torch.full((1, 16, count, 8, 8), 100.0 + index))
        if index == 0:
            assert "reference_motion" not in values
        else:  # the last 19 latents sampled before it
            assert torch.equal(values["reference_motion"], latent["samples"][:, :, start - 19:start])
    decoded = stubs.of("VAEDecode")
    assert len(decoded) == 1 and decoded[0]["samples"]["samples"] is latent["samples"]
    assert latent["samples"].shape == (1, 16, 52, 8, 8) and images.shape == (plan["total_frames"], SIZE, SIZE, 3)


def test_fixed_seeds_and_the_two_experts(stubs, model):
    plan = av.av_plan(clock(), [5, 5])
    low = model.clone()
    run(model, plan, low=low, split=2, seed_mode="fixed")
    sampled = stubs.of("SamplerCustom")
    assert [call["noise_seed"] for call in sampled] == [100] * 4
    assert [call["add_noise"] for call in sampled] == [True, False, True, False]
    assert [len(call["sigmas"]) for call in sampled] == [3, 3, 3, 3]  # steps 0-2 high, 2-4 low
    highs, lows = sampled[0]["model"], sampled[1]["model"]
    assert highs is not lows and s2v.is_patched(highs) and s2v.is_patched(lows)


def test_the_models_get_the_s2v_patches(stubs, model):
    assert not s2v.is_patched(model)
    run(model, av.av_plan(clock(), [5]))
    assert s2v.is_patched(stubs.of("ModelSamplingSD3")[0]["model"])


def test_a_start_image_needs_an_i2v_trunk(stubs, model):
    with pytest.raises(ValueError, match="16-channel trunk"):
        run(model, av.av_plan(clock(), [5]), start_image=torch.rand(1, SIZE, SIZE, 3))


def test_unlinked_frames_are_not_decoded(stubs, model):
    images, latent = run(model, av.av_plan(clock(), [5]), decode=False)
    assert not stubs.of("VAEDecode") and images.shape == (0, SIZE, SIZE, 3) and latent["samples"].shape[2] == 5


def test_the_sampler_node(stubs, model, monkeypatch):
    required = spec("BCVWanS2VLongVideoSampler")["required"]
    assert [name for name in required][:5] == ["model", "positive", "negative", "vae", "plan"]
    defaults = {name: required[name][1]["default"] for name in ("shift", "sampler_name", "scheduler", "steps", "split_step", "cfg", "seed_mode")}
    assert defaults == {"shift": 8.0, "sampler_name": "uni_pc", "scheduler": "simple", "steps": 20, "split_step": 10, "cfg": 6.0,
                        "seed_mode": "increment"}
    conditioning = [name for name in s2v.S2VConditioningConfig.__dataclass_fields__]
    assert all(name in required for name in conditioning)
    assert list(spec("BCVWanS2VLongVideoSampler")["optional"])[0] == "model_low"
    plan = av.av_plan(clock(), [5, 5])
    widgets = {name: required[name][1]["default"] for name in conditioning}
    node = nodes.BCVWanS2VLongVideoSampler()
    args = dict(model=model, positive=cond(), negative=cond(), vae=FrameVAE(), plan=plan, audio_encoder=TimeEncoder(), width=SIZE,
                height=SIZE, shift=8.0, sampler_name="euler", scheduler="simple", steps=4, split_step=2, denoise=1.0, cfg=1.0, seed=7,
                seed_mode="increment", audio=speech(), **widgets)
    images, latent = node.generate(**args)
    assert images.shape == (plan["total_frames"], SIZE, SIZE, 3) and latent["samples"].shape[2] == 10
    prompt = {"9": {"class_type": "BCVWanS2VLongVideoSampler", "inputs": {"bcv_linked_heavy": ""}}}
    dropped, kept = node.generate(prompt_graph=prompt, unique_id="9", **args)
    assert dropped.shape == (0, SIZE, SIZE, 3) and torch.equal(kept["samples"], latent["samples"])
    assert len(stubs.of("VAEDecode")) == 1  # the unlinked run decoded nothing
