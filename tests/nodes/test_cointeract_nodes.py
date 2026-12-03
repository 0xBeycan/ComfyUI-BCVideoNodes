"""The CoInteract nodes' surface: their widgets and defaults (the official presets: euler / simple, 40
steps, cfg 7, shift 7, the last chunk full; CoInteract Config's routing at sigma 0.9, the product at
1 / 1.25, 20 latents per chunk, the 0 audio phase of the official audio history), what each hands its
pipeline (the pose checkpoint exactly when a pose video is connected; the pod's experiments from the
node's bcv_ab switches), and the inputs they refuse. CoInteract Long Video Sampler, with and without
CoInteract Config, against its pipeline's steps called by hand (the checkpoint applied, the product
padded, the chunks prepared and generated): the same core calls with the same tensors, on the tiny S2V
model of tests/s2v_fakes.py, a synthetic checkpoint per variant (its file mocked), core's sampling nodes
stubbed. Runs where ComfyUI is importable.
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from cointeract_fakes import checkpoint, ci, has_moe, s2v_model, stubs  # noqa: E402,F401
from names import nodes, spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, comfy_cpu, s2v, tiny_s2v  # noqa: E402,F401
from wan_fakes import core, wan  # noqa: E402,F401
from while_sampling_fakes import while_sampling  # noqa: E402

SIZE = 64
CONFIG = ["lora_strength", "routing_sigma", "product_scale", "chunk_latents", "audio_offset_frames"]
SAMPLER = ["model", "positive", "negative", "vae", "clock", "speech", "person_image", "width", "height",
           "duration", "shift", "sampler_name", "scheduler", "steps", "denoise", "cfg", "seed", "seed_mode", "last_chunk"]
SAMPLER_OPTIONAL = ["product_image", "pose_video", "config", "sigmas_override"]


def clock():
    return av.make_clock(25.0, 1, 30.0, av.RESAMPLE)


def speech(seconds=1.0):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, 2, round(seconds * 48000)) - 0.5, "sample_rate": 48000}


def talk(seconds=1.0):
    """A BCV_SPEECH of one line over all of it."""
    return {"audio": speech(seconds), "lines": [{"line_id": 0, "speaker": "A", "lang": "en", "text": "", "start_s": 0.0,
                                                 "end_s": seconds}]}


def cond(tag=0.0):
    return [[torch.full((1, 4, 8), tag), {}]]


def defaults(node_id, names):
    required = spec(node_id)["required"]
    return {name: required[name][1]["default"] for name in names}


def test_the_config_node_shows_every_setting_at_its_official_default():
    node = nodes.NODE_CLASS_MAPPINGS["BCVCoInteractConfig"]
    assert list(spec("BCVCoInteractConfig")["required"]) == CONFIG and "optional" not in spec("BCVCoInteractConfig")
    assert defaults("BCVCoInteractConfig", CONFIG) == {"lora_strength": 1.0, "routing_sigma": 0.9, "product_scale": 0.8,
                                                       "chunk_latents": 20, "audio_offset_frames": 0}
    assert node.RETURN_TYPES == (ci.COINTERACT_CONFIG_TYPE,) == ("BCV_COINTERACT_CONFIG",) and node.RETURN_NAMES == ("config",)
    (config,) = ci.BCVCoInteractConfig().build(**defaults("BCVCoInteractConfig", CONFIG))
    assert config == ci.CoInteractConfig()
    (config,) = ci.BCVCoInteractConfig().build(**dict(defaults("BCVCoInteractConfig", CONFIG), chunk_latents=2))
    assert config == ci.CoInteractConfig(chunk_latents=2)


def test_the_sampler_node_surface():
    required = spec("BCVCoInteractLongVideoSampler")["required"]
    assert list(required) == SAMPLER and list(spec("BCVCoInteractLongVideoSampler")["optional"]) == SAMPLER_OPTIONAL
    assert defaults("BCVCoInteractLongVideoSampler", SAMPLER[7:]) == {
        "width": 720, "height": 1280, "duration": -1.0, "shift": 7.0, "sampler_name": "euler", "scheduler": "simple", "steps": 40, "denoise": 1.0,
        "cfg": 7.0, "seed": 0, "seed_mode": "increment", "last_chunk": "full"}
    assert required["last_chunk"][0] == ["fit", "full", "min29"]
    assert spec("BCVCoInteractLongVideoSampler")["optional"]["config"][0] == "BCV_COINTERACT_CONFIG"
    assert required["speech"][0] == "BCV_SPEECH"  # one audio input: the speech
    # no AUDIO_ENCODER input: the official code loads only the zh-cn encoder, so the sampler loads it itself
    assert "AUDIO_ENCODER" not in [spec_[0] for spec_ in required.values()]
    cls = ci.BCVCoInteractLongVideoSampler
    assert cls.RETURN_NAMES == ("images", "frame_count", "chunk_plan") and cls.RETURN_TYPES == ("IMAGE", "INT", "STRING")
    assert cls.HEAVY_OUTPUTS == ("images",)
    # the pod harness's switches (hidden PROMPT / UNIQUE_ID): read from the node's own entry, its switches only
    assert spec("BCVCoInteractLongVideoSampler")["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}
    prompt = {"4": {"class_type": "BCVCoInteractLongVideoSampler", "inputs": {"bcv_ab": {"mapping": "exact"}}}}
    with pytest.raises(ValueError, match="Unknown A/B switch 'mapping'.*audio_window_stride.*framepack_rope.*timestep_layout"):
        ci.BCVCoInteractLongVideoSampler().generate(None, cond(), cond(), None, clock(), talk(), None, SIZE, SIZE, -1.0, 7.0,
                                                    "euler", "simple", 40, 1.0, 7.0, 0, "increment", "full",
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
def test_the_sampler_equals_its_pipeline_steps(stubs, s2v_model, tmp_path, monkeypatch, config, variant):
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
    pose = torch.rand(30, SIZE, SIZE, 3, generator=generator) if variant == "pose" else None
    audio = speech()
    sampling = (7.0, "euler", "simple", 4, 1.0, 7.0, 3, "increment")
    outputs = []

    def sampler(vae, encoder):
        monkeypatch.setattr(ci, "load_audio_encoder", lambda: encoder)  # the sampler's own encoder
        outputs.append(ci.BCVCoInteractLongVideoSampler().generate(
            s2v_model, cond(1.0), cond(), vae, clock(), {"audio": audio, "lines": []}, person, SIZE, SIZE, -1.0, *sampling,
            "full", product_image=product, pose_video=pose, config=config))
        return outputs[-1][0]

    def removed_chain(vae, encoder):
        # the checkpoint: the variant's file from its folder, at lora_strength and routing_sigma
        lora, moe = ci.load(files[variant])
        applied = ci.cointeract_patched(s2v_model.clone(), lora, moe, settings.lora_strength, settings.routing_sigma)
        # the product padded to the video size at scale, then stretched to the video size (as it is), after the person
        padded = ci.product_pad(product, SIZE, SIZE, settings.product_scale)
        latents, frames = ci.chunk_plan(1.0, clock(), settings.chunk_latents)
        clip = ci.prepare(clock(), settings, encoder, audio, vae, SIZE, SIZE, person, latents, None, pose)
        clip["reference"] = torch.cat([clip["person"], vae.encode(ci.stretched(padded, SIZE, SIZE))], dim=2)
        return ci.generate("BCVCoInteractLongVideoSampler", applied, cond(1.0), cond(), vae, clip, frames, *sampling)

    new = run_sampler(stubs, sampler)
    old = run_sampler(stubs, removed_chain)
    assert same(new[0], old[0]) and new[0].shape[0] == av.frames_to_cover(1.0, clock())
    assert same(new[2].encoded, old[2].encoded) and same(new[3].waveforms, old[3].waveforms)
    assert [name for name, _ in new[1]] == [name for name, _ in old[1]]
    for (name, called), (_, expected) in zip(new[1], old[1]):
        model, model_old = called.pop("model", None), expected.pop("model", None)
        if name == "ModelSamplingSD3":  # the node shifts the model it was handed; the checkpoint goes on that clone
            assert model is s2v_model and model_old is not s2v_model
        if name == "SamplerCustom":  # the run's one clone of the handed model, with the checkpoint on it
            assert model.parent is s2v_model and model.stub_shift == sampling[0]  # the node's shift
            assert same(weight_patches(model), weight_patches(model_old))
            assert model.object_patches.keys() == model_old.object_patches.keys() and has_moe(model)
            assert while_sampling.replacements(model).keys() == while_sampling.replacements(model_old).keys()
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
    # frame_count: the frames that cover the speech (1 s saved at 30 fps: 26 at 25); chunk_plan: the chunks in latents,
    # the frames they keep (4 x latents)
    (_, frame_count, chunk_plan), = outputs
    assert frame_count == 26 == new[0].shape[0]
    assert chunk_plan == {20: "20 latents -> 80 produced -> 26 frames (last_chunk full)",
                          2: "2 + 2 + 2 + 2 latents -> 32 produced -> 26 frames (last_chunk full)"}[settings.chunk_latents]


def stopped_at_the_checkpoint(monkeypatch, **inputs):
    """What the sampler hands the pipeline's generate, which puts the checkpoint on its model clone
    (patched_model): (config, pose: the prepared clip has a pose video), run up to it."""
    seen = []

    def prepare(clock, config, audio_encoder, audio, vae, width, height, person_image, latents, product_image=None,
                pose_video=None, **switches):
        return {"pose_video": pose_video}

    def generate(node_name, model, positive, negative, vae, clip, frames, *sampling, **switches):
        seen.append((sampling[-1], clip["pose_video"] is not None))  # the last positional: config
        raise StopIteration

    monkeypatch.setattr(ci, "check_model", lambda model: None)
    monkeypatch.setattr(ci, "prepare", prepare)
    monkeypatch.setattr(ci, "generate", generate)
    monkeypatch.setattr(ci, "load_audio_encoder", lambda: None)
    with pytest.raises(StopIteration):
        ci.BCVCoInteractLongVideoSampler().generate(None, cond(), cond(), None, clock(), talk(), None, SIZE, SIZE, -1.0, 7.0,
                                                    "euler", "simple", 40, 1.0, 7.0, 0, "increment", "full", **inputs)
    return seen[0]


def test_without_a_config_the_sampler_runs_on_the_config_s_defaults(monkeypatch):
    """The pipeline receives CoInteractConfig() itself when nothing is connected, a connected one as it is."""
    assert stopped_at_the_checkpoint(monkeypatch)[0] == ci.CoInteractConfig()
    assert stopped_at_the_checkpoint(monkeypatch, config=CUSTOM)[0] == CUSTOM


def test_a_connected_pose_video_picks_the_pose_checkpoint(monkeypatch):
    assert stopped_at_the_checkpoint(monkeypatch)[1] is False
    assert stopped_at_the_checkpoint(monkeypatch, pose_video=torch.zeros(4, SIZE, SIZE, 3))[1] is True


def test_the_node_s_experiments_are_its_bcv_ab_switches(stubs, s2v_model, tmp_path, monkeypatch):
    """The pod harness flips them in the node's own prompt entry: the windows 4 x chunk_latents apart, core's
    encoder (no audio history patch), one padded encode; an unknown switch raises naming the allowed ones."""
    from safetensors.torch import save_file

    path = str(tmp_path / "standard.safetensors")
    save_file(checkpoint(tiny_s2v()), path)
    monkeypatch.setattr(ci, "checkpoint_path", lambda variant: path)
    encoder = TimeEncoder(feature_rate=25)
    monkeypatch.setattr(ci, "load_audio_encoder", lambda: encoder)

    def generate(switches, config=CUSTOM):
        prompt = {"5": {"class_type": "BCVCoInteractLongVideoSampler", "inputs": {nodes.AB_KEY: switches}}}
        return ci.BCVCoInteractLongVideoSampler().generate(
            s2v_model, cond(), cond(), FrameVAE(), clock(), talk(1.0), torch.rand(1, SIZE, SIZE, 3), SIZE, SIZE, -1.0, 7.0,
            "euler", "simple", 4, 1.0, 7.0, 0, "increment", "full", config=config, prompt_graph=prompt, unique_id="5")

    generate({"audio_window_stride": "chunk", "audio_prefix": False, "padded_encode": True})
    windows = [call["positive"][0][1]["audio_embed"][0, 0, 0].round().long().tolist() for call in stubs.of("SamplerCustom")]
    assert [window[0] for window in windows] == [8 * index for index in range(len(windows))] and len(windows) > 1
    assert len(encoder.waveforms) == 1
    assert all(s2v.AUDIO_ENCODER_FORWARD not in while_sampling.replacements(call["model"]) for call in stubs.of("SamplerCustom"))
    with pytest.raises(ValueError, match="Unknown A/B switch 'stride'.*audio_window_stride"):
        generate({"stride": 8})



def test_unlinked_frames_are_dropped_at_return(stubs, s2v_model, tmp_path, monkeypatch):
    """frame_count and chunk_plan linked, images not (the link stamp lists none): the same run, the frames
    come back empty at return."""
    from safetensors.torch import save_file

    path = str(tmp_path / "standard.safetensors")
    save_file(checkpoint(tiny_s2v()), path)
    monkeypatch.setattr(ci, "checkpoint_path", lambda variant: path)
    monkeypatch.setattr(ci, "load_audio_encoder", lambda: TimeEncoder(feature_rate=25))

    def generate(**hidden):
        person = torch.rand(1, SIZE, SIZE, 3, generator=torch.Generator().manual_seed(1))
        return ci.BCVCoInteractLongVideoSampler().generate(
            s2v_model, cond(), cond(), FrameVAE(), clock(), talk(1.0), person, SIZE, SIZE, -1.0, 7.0,
            "euler", "simple", 4, 1.0, 7.0, 0, "increment", "full", config=CUSTOM, **hidden)

    images, *rest = generate()
    dropped, *kept = generate(prompt_graph={"5": {"inputs": {wan.STAMP: ""}}}, unique_id="5")
    assert kept == rest and dropped.shape == (0, *images.shape[1:]) and dropped.dtype == images.dtype


@pytest.mark.parametrize("duration, frames, encoded", [(-1.0, 26, 16000), (2.0, 51, 16000), (0.5, 13, 8000)])
def test_duration_sets_the_clip_s_length(stubs, s2v_model, tmp_path, monkeypatch, duration, frames, encoded):
    """A 1 s speech (48 kHz) at 25 fps saved at 30: -1 is its whole length, 26 frames; 2 s runs on past it (51
    frames, the buckets past it real silence: the speech encoded as it is, 16000 samples at 16 kHz, then its
    silence-padded copy); 0.5 s cuts it there (13 frames; the S2V copy of the cut speech, 8000 samples)."""
    from safetensors.torch import save_file

    path = str(tmp_path / "standard.safetensors")
    save_file(checkpoint(tiny_s2v()), path)
    monkeypatch.setattr(ci, "checkpoint_path", lambda variant: path)
    encoder = TimeEncoder(feature_rate=25)
    monkeypatch.setattr(ci, "load_audio_encoder", lambda: encoder)
    images, frame_count, chunk_plan = ci.BCVCoInteractLongVideoSampler().generate(
        s2v_model, cond(), cond(), FrameVAE(), clock(), talk(1.0), torch.rand(1, SIZE, SIZE, 3), SIZE, SIZE, duration,
        7.0, "euler", "simple", 4, 1.0, 7.0, 0, "increment", "full", config=CUSTOM)
    assert frame_count == frames == images.shape[0] and chunk_plan.endswith(f"-> {frames} frames (last_chunk full)")
    assert encoder.waveforms[0].shape[-1] == encoded
    with pytest.raises(ValueError, match="duration must be -1"):
        ci.BCVCoInteractLongVideoSampler().generate(
            s2v_model, cond(), cond(), FrameVAE(), clock(), talk(1.0), torch.rand(1, SIZE, SIZE, 3), SIZE, SIZE, 0.0,
            7.0, "euler", "simple", 4, 1.0, 7.0, 0, "increment", "full", config=CUSTOM)
