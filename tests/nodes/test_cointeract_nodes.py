"""The CoInteract nodes' surface: their widgets and defaults (the official presets: euler / simple, 40
steps, cfg 7, shift 7; CoInteract Config's routing at sigma 0.9, the product at 1 / 1.25, 20 latents per
chunk, the +3 audio phase), what each hands its pipeline, and the inputs they refuse. CoInteract Long
Video Sampler, with and without CoInteract Config, against the chain of the nodes it replaces
(CoInteract Apply -> Product Pad Image -> the sampler as it ran): the same core calls with the same
tensors, on the tiny S2V model of tests/s2v_fakes.py, a synthetic checkpoint per variant (its file
mocked), core's sampling nodes stubbed. Runs where ComfyUI is importable.
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from cointeract_fakes import checkpoint, ci, has_moe, s2v_model, stubs  # noqa: E402,F401
from names import nodes, spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, comfy_cpu, tiny_s2v  # noqa: E402,F401
from wan_fakes import core  # noqa: E402,F401

SIZE = 64
CONFIG = ["lora_strength", "routing_sigma", "product_scale", "chunk_latents", "audio_offset_frames"]
SAMPLER = ["model", "checkpoint", "positive", "negative", "vae", "audio_encoder", "clock", "person_image", "width", "height",
           "shift", "sampler_name", "scheduler", "steps", "denoise", "cfg", "seed", "seed_mode"]
SAMPLER_OPTIONAL = ["positive_2", "positive_3", "product_image", "speech", "audio", "pose_video", "config", "sigmas_override"]


def clock():
    return av.make_clock(25.0, 1, 30.0, av.RESAMPLE)


def speech(seconds=1.0):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, 2, round(seconds * 48000)) - 0.5, "sample_rate": 48000}


def cond(tag=0.0):
    return [[torch.full((1, 4, 8), tag), {}]]


def defaults(node_id, names):
    required = spec(node_id)["required"]
    return {name: required[name][1]["default"] for name in names}


def test_the_config_node_shows_every_setting_at_its_official_default():
    node = nodes.NODE_CLASS_MAPPINGS["BCVCoInteractConfig"]
    assert list(spec("BCVCoInteractConfig")["required"]) == CONFIG and "optional" not in spec("BCVCoInteractConfig")
    assert defaults("BCVCoInteractConfig", CONFIG) == {"lora_strength": 1.0, "routing_sigma": 0.9, "product_scale": 0.8,
                                                       "chunk_latents": 20, "audio_offset_frames": 3}
    assert node.RETURN_TYPES == (ci.COINTERACT_CONFIG_TYPE,) == ("BCV_COINTERACT_CONFIG",) and node.RETURN_NAMES == ("config",)
    (config,) = ci.BCVCoInteractConfig().build(**defaults("BCVCoInteractConfig", CONFIG))
    assert config == ci.CoInteractConfig()
    (config,) = ci.BCVCoInteractConfig().build(**dict(defaults("BCVCoInteractConfig", CONFIG), chunk_latents=2))
    assert config == ci.CoInteractConfig(chunk_latents=2)


def test_the_sampler_node_surface():
    required = spec("BCVCoInteractLongVideoSampler")["required"]
    assert list(required) == SAMPLER and list(spec("BCVCoInteractLongVideoSampler")["optional"]) == SAMPLER_OPTIONAL
    assert required["checkpoint"][0] == ["standard", "pose"] and required["checkpoint"][1]["default"] == "standard"
    assert defaults("BCVCoInteractLongVideoSampler", SAMPLER[8:]) == {
        "width": 720, "height": 1280, "shift": 7.0, "sampler_name": "euler", "scheduler": "simple", "steps": 40, "denoise": 1.0,
        "cfg": 7.0, "seed": 0, "seed_mode": "increment"}
    assert spec("BCVCoInteractLongVideoSampler")["optional"]["config"][0] == "BCV_COINTERACT_CONFIG"
    assert spec("BCVCoInteractLongVideoSampler")["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}
    with pytest.raises(ValueError, match="positive_3 is connected without positive_2"):
        ci.BCVCoInteractLongVideoSampler().generate(None, "standard", cond(), cond(), None, None, clock(), None, SIZE, SIZE, 7.0,
                                                    "euler", "simple", 40, 1.0, 7.0, 0, "increment", positive_3=cond(),
                                                    audio=speech())
    # the pod harness's switches (hidden PROMPT / UNIQUE_ID): read from the node's own entry, its switches only
    assert spec("BCVCoInteractLongVideoSampler")["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}
    prompt = {"4": {"class_type": "BCVCoInteractLongVideoSampler", "inputs": {"bcv_ab": {"mapping": "exact"}}}}
    with pytest.raises(ValueError, match="Unknown A/B switch 'mapping'.*framepack_rope.*timestep_layout"):
        ci.BCVCoInteractLongVideoSampler().generate(None, "standard", cond(), cond(), None, None, clock(), None, SIZE, SIZE, 7.0,
                                                    "euler", "simple", 40, 1.0, 7.0, 0, "increment", audio=speech(),
                                                    prompt_graph=prompt, unique_id="4")


# --- the sampler against the chain it replaces ------------------------------------------------------------

def same(a, b):
    """True when a and b, nested lists, tuples and dicts of tensors and plain values, are equal."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def weight_patches(patcher):
    """A model's weight patches: {key: [(strength, the adapter's weights, strength_model, offset)]}."""
    return {key: [(patch[0], patch[1].weights, patch[2], patch[3]) for patch in patches] for key, patches in patcher.patches.items()}


def routes_at(patcher, sigma):
    """Whether the CoInteract MoE of `patcher` routes a model call at `sigma` to its experts: its
    DIFFUSION_MODEL wrapper run on a stand-in executor that reads the routing the FFN patches would."""
    import types

    import comfy.patcher_extension

    seen = []

    class Executor:
        class_obj = types.SimpleNamespace(patch_size=(1, 2, 2))

        def __call__(self, *args, **kwargs):
            seen.append(ci._call.current[2])

    (wrapper,) = patcher.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, ci.KEY)
    wrapper(Executor(), torch.zeros(1, 16, 1, 2, 2), torch.tensor([sigma * ci.TIMESTEPS]), None)
    return seen == [1.0]


def run_sampler(stubs, run):
    """What `run` returns and the core calls and the stand-ins' records it made: (images, calls, vae,
    encoder)."""
    vae, encoder = FrameVAE(), TimeEncoder(feature_rate=25)
    stubs.calls.clear()
    images = run(vae, encoder)
    return images, list(stubs.calls), vae, encoder


CUSTOM = ci.CoInteractConfig(lora_strength=0.5, routing_sigma=0.5, product_scale=0.6, chunk_latents=2, audio_offset_frames=0)


@pytest.mark.parametrize("config, variant", [(None, "standard"), (CUSTOM, "pose")])
def test_the_sampler_equals_the_apply_pad_sampler_chain(stubs, s2v_model, tmp_path, monkeypatch, config, variant):
    from safetensors.torch import save_file

    files = {}
    for seed, name in enumerate(ci.VARIANTS):
        files[name] = str(tmp_path / f"{name}.safetensors")
        save_file(checkpoint(tiny_s2v(), seed=seed), files[name])
    monkeypatch.setattr(ci, "checkpoint_path", files.__getitem__)
    settings = config or ci.CoInteractConfig()
    generator = torch.Generator().manual_seed(5)
    person = torch.rand(1, 40, 80, 3, generator=generator)
    product = torch.rand(2, 30, 50, 3, generator=generator)
    pose = torch.rand(30, SIZE, SIZE, 3, generator=generator)
    audio = speech()
    positives = [cond(1.0), cond(2.0)]
    sampling = (7.0, "euler", "simple", 4, 1.0, 7.0, 3, "increment")

    def sampler(vae, encoder):
        (images,) = ci.BCVCoInteractLongVideoSampler().generate(
            s2v_model, variant, positives[0], cond(), vae, encoder, clock(), person, SIZE, SIZE, *sampling,
            positive_2=positives[1], product_image=product, audio=audio, pose_video=pose, config=config)
        return images

    def removed_chain(vae, encoder):
        # CoInteract Apply: the variant's file from its folder, at lora_strength and routing_sigma
        lora, moe = ci.load(files[variant])
        applied = ci.cointeract_patched(s2v_model, lora, moe, settings.lora_strength, settings.routing_sigma)
        # Product Pad Image: the product padded to the video size at scale
        padded = ci.product_pad(product, SIZE, SIZE, settings.product_scale)
        # the sampler (max_chunks 0): the product stretched to the video size (as it is), after the person
        chunks, frames = ci.chunk_plan(audio, clock(), settings.chunk_latents)
        clip = ci.prepare(clock(), settings, encoder, audio, vae, SIZE, SIZE, person, chunks, None, pose)
        clip["reference"] = torch.cat([clip["person"], vae.encode(ci.stretched(padded, SIZE, SIZE))], dim=2)
        return ci.generate("BCVCoInteractLongVideoSampler", applied, positives, cond(), vae, clip, frames, *sampling)

    new = run_sampler(stubs, sampler)
    old = run_sampler(stubs, removed_chain)
    assert same(new[0], old[0]) and new[0].shape[0] == av.frames_to_cover(1.0, clock())
    assert same(new[2].encoded, old[2].encoded) and same(new[3].waveforms, old[3].waveforms)
    assert [name for name, _ in new[1]] == [name for name, _ in old[1]]
    for (name, called), (_, expected) in zip(new[1], old[1]):
        model, model_old = called.pop("model", None), expected.pop("model", None)
        if name == "ModelSamplingSD3":  # the later calls get the stub's shifted model
            assert same(weight_patches(model), weight_patches(model_old))
            assert model.object_patches.keys() == model_old.object_patches.keys() and has_moe(model)
            assert {patch[0] for patches in model.patches.values() for patch in patches} == {settings.lora_strength}
            assert routes_at(model, 0.6) == (0.6 < settings.routing_sigma) and routes_at(model, 0.1)
        if "vae" in called:  # each run's own stand-in
            assert called.pop("vae") is new[2] and expected.pop("vae") is old[2]
        if "sampler" in called:  # a step logger per run, around the same sampler
            sampler, sampler_old = called.pop("sampler"), expected.pop("sampler")
            assert same(sampler._sampler, sampler_old._sampler) and sampler._log_prefix == sampler_old._log_prefix
        assert same(called, expected), name
    sampled = [called for name, called in new[1] if name == "SamplerCustom"]
    assert len(sampled) == -(-av.frames_to_cover(1.0, clock()) // (4 * settings.chunk_latents))


def test_without_a_config_the_sampler_runs_on_the_config_s_defaults(monkeypatch):
    """The pipeline receives CoInteractConfig() itself when nothing is connected, a connected one as it is."""
    seen = []

    def patched(model, variant, config):
        seen.append(config)
        raise StopIteration

    monkeypatch.setattr(ci, "patched_model", patched)
    for config in (None, CUSTOM):
        with pytest.raises(StopIteration):
            ci.BCVCoInteractLongVideoSampler().generate(None, "standard", cond(), cond(), None, None, clock(), None, SIZE, SIZE,
                                                        7.0, "euler", "simple", 40, 1.0, 7.0, 0, "increment", audio=speech(),
                                                        config=config)
    assert seen == [ci.CoInteractConfig(), CUSTOM]

