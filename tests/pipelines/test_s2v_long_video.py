"""The S2V chunk loop and its node: every plan chunk conditioned at its place (its audio window, its
motion the last 19 latents of the latents sampled before it), sampled by the shared sampling
stack (one dense model, or a high and a low expert split at split_step), written into one clip
latent, cut to the speech's latents and decoded once; the models get the pack's S2V patches; a
start image on a 16-channel trunk is refused; unlinked frames are not decoded. The node plans the
chunks itself (its plan output is the planner's), and with Bernini Config connected hands core's
Bernini Conditioning (stubbed here) the sampler's size and the plan's frames, each chunk then
reading its window of the source video. Core's sampling nodes are stubbed (tests/wan_fakes.py
`core`: the stand-in SamplerCustom adds its seed to the latent, so each chunk's latents carry it);
the model is the tiny S2V model of tests/s2v_fakes.py loaded through core.
"""
import pytest

torch = pytest.importorskip("torch")

from av_fakes import av  # noqa: E402
from names import nodes, spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, comfy_cpu, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402,F401
from sampler_fakes import EXTENDED  # noqa: E402
from wan_fakes import core, wan  # noqa: E402,F401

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
                       SIZE, tail_padding="last_frame", **kwargs)


def run(model, plan, low=None, split=10, seed=100, seed_mode="increment", decode=True, keep=None, **kwargs):
    keep = plan["total_latents"] if keep is None else keep
    return s2v.generate("Test", model, low, split, cond(), cond(), FrameVAE(), clip(plan, **kwargs), keep, 8.0, "euler", "simple",
                        4, 1.0, 6.0, -1.0, seed, seed_mode, None, decode)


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


@pytest.mark.parametrize("in_dim, split", [(16, 2), (36, 1)])
def test_split_minus_1_is_the_trunk_s_official_boundary(stubs, model, in_dim, split):
    """A 16-channel trunk (T2V, Bernini-R): 0.875; a 36-channel one (I2V): 0.900. 0.89 lies between. A
    dense model has no split."""
    model.model.model_config.unet_config["in_dim"] = in_dim
    plan = av.av_plan(clock(), [5])
    sigmas = torch.tensor([1.0, 0.89, 0.5, 0.0])
    s2v.generate("Test", model, model.clone(), -1, cond(), cond(), FrameVAE(), clip(plan), 5, 3.0, "euler", "simple", 3, 1.0,
                 4.5, 3.0, 100, "increment", sigmas)
    assert [(len(call["sigmas"]) - 1, call["cfg"]) for call in stubs.of("SamplerCustom")] == [(split, 4.5), (3 - split, 3.0)]
    stubs.calls.clear()
    s2v.generate("Test", model, None, -1, cond(), cond(), FrameVAE(), clip(plan), 5, 3.0, "euler", "simple", 3, 1.0, 4.5,
                 3.0, 100, "increment", sigmas)
    (dense,) = stubs.of("SamplerCustom")
    assert len(dense["sigmas"]) == 4 and dense["cfg"] == 4.5


def test_the_models_get_the_s2v_patches(stubs, model):
    assert not s2v.is_patched(model)
    run(model, av.av_plan(clock(), [5]))
    assert s2v.is_patched(stubs.of("ModelSamplingSD3")[0]["model"])


def test_the_models_get_the_switches_patches(stubs, model):
    """The A/B switches reach the S2V patches: official by default (the FramePack fix, the per-token
    timestep layout), the pod arms as given, on both experts; Bernini's APG on the shifted experts."""
    low = model.clone()
    run(model, av.av_plan(clock(), [5]), low=low, split=2)
    for called in stubs.of("ModelSamplingSD3"):
        assert called["model"].object_patches[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward
        assert called["model"].object_patches[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig
    assert all("sampler_cfg_function" not in call["model"].model_options for call in stubs.of("SamplerCustom"))
    before = len(stubs.of("ModelSamplingSD3"))
    s2v.generate("Test", model, low, 2, cond(), cond(), FrameVAE(), clip(av.av_plan(clock(), [5])), 5, 8.0, "euler", "simple", 4,
                 1.0, 6.0, -1.0, 100, "increment", framepack_rope="temporal", timestep_layout="core", bernini_guidance="v2v_apg",
                 apg_eta=0.25, apg_norm_threshold=10.0)
    for called in stubs.of("ModelSamplingSD3")[before:]:
        assert called["model"].object_patches[s2v.FRAMEPACK_FORWARD] is s2v._framepack_temporal_forward
        assert called["model"].object_patches[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig
    guided = stubs.of("SamplerCustom")[-2:]  # the chunk's high and low pass
    assert guided[0]["model"] is not guided[1]["model"]
    for call in guided:
        options = call["model"].model_options
        assert options["disable_cfg1_optimization"] is True
        torch.manual_seed(3)
        x, cond_x0, uncond_x0 = torch.randn(3, 1, 16, 2, 4, 4)
        args = {"input": x, "cond_denoised": cond_x0, "uncond_denoised": uncond_x0, "cond_scale": 4.0}
        assert torch.equal(options["sampler_cfg_function"](args), x - s2v.apg(cond_x0, uncond_x0, 4.0, 0.25, 10.0))


def test_a_start_image_needs_an_i2v_trunk(stubs, model):
    with pytest.raises(ValueError, match="16-channel trunk"):
        run(model, av.av_plan(clock(), [5]), start_image=torch.rand(1, SIZE, SIZE, 3))


def test_unlinked_frames_are_not_decoded(stubs, model):
    images, latent = run(model, av.av_plan(clock(), [5]), decode=False)
    assert not stubs.of("VAEDecode") and images.shape == (0, SIZE, SIZE, 3) and latent["samples"].shape[2] == 5


def test_the_latents_past_the_speech_are_sampled_then_cut(stubs, model):
    """A last chunk run past the speech (last_chunk full or min29): every latent of the plan sampled,
    the latent output and the one decode only the speech's."""
    images, latent = run(model, av.av_plan(clock(), [5, 5]), keep=7)
    assert [call["latent_image"]["samples"].shape[2] for call in stubs.of("SamplerCustom")] == [5, 5]
    assert latent["samples"].shape == (1, 16, 7, 8, 8) and latent["samples"].is_contiguous()
    assert torch.equal(latent["samples"][:, :, 5:], torch.full((1, 16, 2, 8, 8), 101.0))
    (decoded,) = stubs.of("VAEDecode")
    assert decoded["samples"]["samples"] is latent["samples"] and images.shape == (25, SIZE, SIZE, 3)


REQUIRED = ["model", "positive", "negative", "vae", "clock", "audio_encoder", "width", "height", "audio_offset_frames",
            "inject_scale", "crossfade_frames", "start_from_ref", "max_chunk_latents", "min_chunk_latents", "shift", "sampler_name",
            "scheduler", "steps", "split_step", "denoise", "cfg", "cfg_low", "seed", "seed_mode", "last_chunk", "tail_padding"]
OPTIONAL = ["model_low", "speech", "audio", "ref_image", "start_image", "control_video", "speaker_mask_1", "speaker_mask_2",
            "bernini", "sigmas_override"]


def talk(seconds=6.0):
    """A BCV_SPEECH of one line over all of it."""
    return {"audio": speech(seconds), "lines": [{"line_id": 0, "speaker": "A", "lang": "en", "text": "", "start_s": 0.0,
                                                 "end_s": seconds}]}


def node_args(model, **overrides):
    required = spec("BCVWanS2VLongVideoSampler")["required"]
    widgets = {name: required[name][1]["default"] for name in s2v.S2VConditioningConfig.__dataclass_fields__}
    args = dict(model=model, positive=cond(), negative=cond(), vae=FrameVAE(), clock=clock(), audio_encoder=TimeEncoder(),
                width=SIZE, height=SIZE, max_chunk_latents=5, min_chunk_latents=3, shift=8.0, sampler_name="euler",
                scheduler="simple", steps=4, split_step=2, denoise=1.0, cfg=1.0, cfg_low=-1.0, seed=7, seed_mode="increment",
                last_chunk="fit", tail_padding="last_frame", speech=talk(), **widgets)
    args.update(overrides)
    return args


def test_the_sampler_node_s_widgets():
    required = spec("BCVWanS2VLongVideoSampler")["required"]
    assert list(required) == REQUIRED and list(spec("BCVWanS2VLongVideoSampler")["optional"]) == OPTIONAL
    defaults = {name: required[name][1]["default"] for name in ("width", "height", "max_chunk_latents", "min_chunk_latents",
                                                                 "shift", "sampler_name", "scheduler", "steps", "split_step",
                                                                 "cfg", "cfg_low", "seed_mode", "last_chunk", "tail_padding")}
    # the official dense Wan S2V-14B: wan_s2v_14B.py sample_shift 3, sample_steps 40, sample_guide_scale 4.5, the
    # FlowUniPC solver (generate.py); split_step and cfg_low at "the official boundary" and "the same as cfg"
    assert defaults == {"width": 720, "height": 1280, "max_chunk_latents": 20, "min_chunk_latents": 12, "shift": 3.0,
                        "sampler_name": "wan_unipc", "scheduler": "wan_flow", "steps": 40, "split_step": -1, "cfg": 4.5,
                        "cfg_low": -1.0, "seed_mode": "increment", "last_chunk": "fit", "tail_padding": "last_frame"}
    # the default schedule is the official set_timesteps(40, shift=3) (tests/libs/test_sigmas.py writes it out)
    sigmas, sampler = wan.sampling_stack(None, defaults["shift"], defaults["sampler_name"], defaults["scheduler"],
                                         defaults["steps"], required["denoise"][1]["default"], None, "[Test]")
    assert torch.equal(sigmas, wan.wan_flow_sigmas(40, 3.0)) and sampler.keeps_state
    assert required["last_chunk"][0] == ["fit", "full", "min29"] and required["tail_padding"][0] == ["last_frame", "ping_pong"]
    assert required["clock"][0] == av.CLOCK_TYPE and spec("BCVWanS2VLongVideoSampler")["optional"]["bernini"][0] == "BCV_BERNINI"
    assert nodes.BCVWanS2VLongVideoSampler.RETURN_NAMES == ("images", "latent", "plan")
    assert nodes.BCVWanS2VLongVideoSampler.RETURN_TYPES[2] == av.AV_PLAN_TYPE


def test_the_sampler_node_plans_samples_and_cuts(stubs, model):
    """6 s saved at 30 fps: 91 frames at 15 fps, 24 latents (93 frames), in chunks of at most 5 (one line,
    no pause): the plan output is the planner's; full runs the last chunk 5 latents (25 sampled) and
    the output is still the speech's 24."""
    node = nodes.BCVWanS2VLongVideoSampler()
    images, latent, plan = node.generate(**node_args(model))
    assert plan == s2v.plan_segments(talk()["audio"], talk()["lines"], clock(), 5, 3, "fit")
    assert [chunk["latent_count"] for chunk in plan["chunks"]] == [5, 5, 5, 5, 4]
    assert plan["total_latents"] == 24 == s2v.speech_latents(talk()["audio"], clock())
    assert images.shape == (93, SIZE, SIZE, 3) and latent["samples"].shape[2] == 24
    full_images, full_latent, full_plan = node.generate(**node_args(model, last_chunk="full"))
    assert [chunk["latent_count"] for chunk in full_plan["chunks"]][-1] == 5 and full_plan["total_latents"] == 25
    assert full_images.shape == images.shape and full_latent["samples"].shape == latent["samples"].shape
    prompt = {"9": {"class_type": "BCVWanS2VLongVideoSampler", "inputs": {"bcv_linked_heavy": ""}}}
    decodes = len(stubs.of("VAEDecode"))
    dropped, kept, kept_plan = node.generate(prompt_graph=prompt, unique_id="9", **node_args(model))
    assert dropped.shape == (0, SIZE, SIZE, 3) and torch.equal(kept["samples"], latent["samples"]) and kept_plan == plan
    assert len(stubs.of("VAEDecode")) == decodes  # the unlinked run decoded nothing


def ab_prompt(**switches):
    """The API prompt entry of node 9 with the pod harness's A/B switches."""
    return {"9": {"class_type": "BCVWanS2VLongVideoSampler", "inputs": {"bcv_ab": switches}}}


def test_the_sampler_node_takes_the_pod_switches(stubs, model):
    """No widget for the experiments: the harness's bcv_ab reaches the audio mapping and the patches;
    the defaults are the official behaviour (exact mapping, the FramePack fix, per-token timesteps, v2v)."""
    assert s2v.AB_DEFAULTS == {"mapping": "exact", "framepack_rope": "official", "timestep_layout": "official",
                               "bernini_guidance": "v2v", "apg_eta": 0.5, "apg_norm_threshold": 50.0, "solver_carry": True}
    node = nodes.BCVWanS2VLongVideoSampler()
    node.generate(prompt_graph=ab_prompt(mapping="compressed", framepack_rope="core", timestep_layout="core"), unique_id="9",
                  **node_args(model))
    patched = stubs.of("ModelSamplingSD3")[0]["model"]
    assert s2v.FRAMEPACK_FORWARD not in patched.object_patches
    assert patched.object_patches[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig
    plan = s2v.plan_segments(talk()["audio"], talk()["lines"], clock(), 5, 3, "fit")
    compressed = s2v.prepare(plan, s2v.S2VConditioningConfig(), TimeEncoder(), talk()["audio"], talk()["lines"], FrameVAE(), SIZE,
                             SIZE, tail_padding="last_frame", mapping=s2v.COMPRESSED)["buckets"]
    exact = s2v.prepare(plan, s2v.S2VConditioningConfig(), TimeEncoder(), talk()["audio"], talk()["lines"], FrameVAE(), SIZE,
                        SIZE, tail_padding="last_frame")["buckets"]
    first = stubs.of("SamplerCustom")[0]["positive"][0][1]["audio_embed"]
    assert torch.equal(first, compressed[..., :20]) and not torch.equal(first, exact[..., :20])
    with pytest.raises(ValueError, match="Unknown A/B switch 'mapping_mode'"):
        node.generate(prompt_graph=ab_prompt(mapping_mode="exact"), unique_id="9", **node_args(model))
    with pytest.raises(ValueError, match="connect Bernini Config"):
        node.generate(prompt_graph=ab_prompt(bernini_guidance="v2v_apg"), unique_id="9", **node_args(model))


def test_a_plain_audio_is_one_speaker_without_pauses(stubs, model):
    images, latent, plan = nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, speech=None, audio=speech(6.0)))
    assert [chunk["latent_count"] for chunk in plan["chunks"]] == [5, 5, 5, 5, 4]


def test_the_pose_is_extended_as_tail_padding_says(stubs, model):
    """A pose of 30 frames under a plan of 93 (24 latents): the chunks past it read it extended, the
    last frame held or played back from its end (the official indices, tests/sampler_fakes.py); each
    chunk reads its own window."""
    pose = (torch.arange(30, dtype=torch.float32) / 1000)[:, None, None, None].expand(-1, SIZE, SIZE, 3)
    for padding, indices in EXTENDED.items():
        before = len(stubs.of("SamplerCustom"))
        _, _, plan = nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, control_video=pose, tail_padding=padding))
        sampled = stubs.of("SamplerCustom")[before:]
        extended = indices(30, plan["total_frames"])  # the frame of the pose each of the plan's frames shows
        starts = [chunk["start_latent"] for chunk in plan["chunks"]]
        assert len(sampled) == len(starts) == 5
        for call, start in zip(sampled, starts):
            # FrameVAE: the chunk's pose latent q holds its frame 4q, the plan's frame 4 (start + q)
            got = (call["positive"][0][1]["control_video"][0, 0, :, 0, 0] * 1000).round().long().tolist()
            assert got == [extended[4 * (start + q)] for q in range(len(got))], padding


def test_bernini_config_wires_the_redub_into_the_sampler(stubs, model):
    """Bernini Config's inputs reach core's Bernini Conditioning (stubbed: it records them and puts the
    source's latent, a latent per frame group, as the context latents) at the sampler's width and height
    and the plan's frames, the source extended past its end as tail_padding says; every chunk then
    reads its window of the source's latents, a reference image's latent whole."""
    source = (torch.arange(40, dtype=torch.float32) / 1000)[:, None, None, None].expand(-1, SIZE, SIZE, 3)
    image = torch.rand(1, 32, 48, 3)
    made = []

    def bernini(positive, negative, vae, width, height, length, batch_size, source_video=None, reference_video=None,
                reference_images=None, ref_max_size=848):
        context = [vae.encode(source_video[:length])] + [vae.encode(img) for img in (reference_images or {}).values()]
        made.append(context)
        return ([[t, dict(o, context_latents=context)] for t, o in positive],
                [[t, dict(o, context_latents=context)] for t, o in negative], {"samples": None})

    stubs.mappings["BerniniConditioning"] = stubs.node("BerniniConditioning", bernini)
    (config,) = nodes.BCVBerniniConfig().config(source, 512, reference_image_3=image)
    assert config == {"source_video": source, "reference_video": None, "reference_images": {"reference_image_3": image},
                      "ref_max_size": 512}
    nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, bernini=config, tail_padding="ping_pong"))
    (call,) = stubs.of("BerniniConditioning")
    assert (call["width"], call["height"], call["length"], call["batch_size"], call["ref_max_size"]) == (SIZE, SIZE, 93, 1, 512)
    frames = (call["source_video"][:, 0, 0, 0] * 1000).round().long().tolist()
    assert frames == EXTENDED["ping_pong"](40, 93) and call["reference_images"] == {"reference_image_3": image}
    assert "reference_video" not in call
    (source_latent, image_latent), = made  # the source: 24 latents, one per plan latent
    assert source_latent.shape[2] == 24
    sampled = stubs.of("SamplerCustom")
    assert len(sampled) == 5
    for call, start in zip(sampled, (0, 5, 10, 15, 20)):
        count = call["latent_image"]["samples"].shape[2]
        for conditioning in (call["positive"], call["negative"]):
            window, whole = conditioning[0][1]["context_latents"]
            assert torch.equal(window, source_latent[:, :, start:start + count]) and whole is image_latent
        assert "sampler_cfg_function" not in call["model"].model_options  # v2v: core's CFG
    # the pod arm bernini_guidance v2v_apg: Bernini's APG on the sampled model
    nodes.BCVWanS2VLongVideoSampler().generate(prompt_graph=ab_prompt(bernini_guidance="v2v_apg"), unique_id="9",
                                               **node_args(model, bernini=config))
    assert all("sampler_cfg_function" in call["model"].model_options for call in stubs.of("SamplerCustom")[5:])


def test_without_bernini_core_s_node_is_not_called(stubs, model):
    stubs.mappings["BerniniConditioning"] = stubs.node("BerniniConditioning", lambda **kwargs: pytest.fail("called"))
    nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model))
    assert not stubs.of("BerniniConditioning") and all("context_latents" not in call["positive"][0][1]
                                                        for call in stubs.of("SamplerCustom"))
