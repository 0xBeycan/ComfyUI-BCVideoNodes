"""The S2V chunk loop and its node: every plan chunk conditioned at its place (its audio window, its
motion), sampled by the shared sampling stack (one dense model, or a high and a low expert split at
split_step); the official continuation (default): chunk 0 decoded behind the reference (its first 4
frames dropped), behind the motion latents of reference_only off (76 dropped) or alone, chunk r >= 1
continuing from the last 73 frames generated (the official rolling buffer) encoded, which are both its
motion latents and its decode prefix, its last 4L frames kept, the frames written into one output:
frame d at the place a one-pass decode puts it; the last chunk decoded only over the clip's latents;
checked on core's own Wan VAE network too. The latent continuation (the pod's experiment): the last 19
latents sampled as the motion, one decode of the clip's latents behind chunk 0's prefix. The models
get the pack's S2V patches with the clip's audio history. The node plans the chunks itself (its av_plan
output is the planner's, its frame_count and chunk_plan the plan's; with `images` unlinked the plan is
all it makes: nothing sampled, encoded or decoded), gives the Prompt Timeline's keyframe at 0 s (required)
the role its trunk takes (an I2V trunk's start frame, a 16-channel trunk's reference), ends a chunk on each
other keyframe on an I2V trunk (refused on a 16-channel one), reads its pod experiments from its
bcv_ab switches (nodes/ab.py), and with Bernini Config connected hands core's Bernini Conditioning
(stubbed here) the sampler's size and the plan's frames, each chunk then reading its window of the
source video. Core's sampling nodes are stubbed (tests/wan_fakes.py `core`: the stand-in SamplerCustom
adds its seed and the latent's index / 100, so each chunk's latents carry both; the stand-in VAEDecode
gives a latent's value to the frames it decodes to); the model is the tiny S2V model of
tests/s2v_fakes.py loaded through core.
"""
import logging
import types

import pytest

torch = pytest.importorskip("torch")

from av_fakes import av  # noqa: E402
from names import nodes, spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, TinyWanVAE, comfy_cpu, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402,F401
from sampler_fakes import EXTENDED  # noqa: E402
from timeline_fakes import chunk_bounds, note, server, timeline, timeline_calls  # noqa: E402,F401  (fixtures)
from wan_fakes import core, wan  # noqa: E402,F401
from while_sampling_fakes import while_sampling  # noqa: E402

SIZE = 64


def clock():
    return av.make_clock(16.0, 2, 30.0)


def speech(seconds=8.0):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, 1, round(seconds * 16000)) - 0.5, "sample_rate": 16000}


def cond():
    return [[torch.zeros(1, 4, 8), {}]]


def decoded_frames(latent):
    """What a Wan VAE decode of `latent` shows, by latent: frame 0 latent 0's value, frames 4g-3..4g latent g's."""
    values = latent[0, 0, :, 0, 0]
    per_frame = torch.cat([values[:1], values[1:].repeat_interleave(4)])
    return per_frame.reshape(-1, 1, 1, 1).expand(-1, latent.shape[3] * 8, latent.shape[4] * 8, 3).clone()


@pytest.fixture
def stubs(core):
    """The core nodes the loop calls: ModelSamplingSD3 (wan_fakes': a clone, as core's), BasicScheduler
    (steps + 1 sigmas), SamplerCustom (the latent plus its seed plus the latent's index / 100), VAEDecode
    (decoded_frames)."""
    core.mappings["BasicScheduler"] = core.node("BasicScheduler", lambda model, scheduler, steps, denoise: (torch.linspace(1, 0, steps + 1),))

    def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        samples = latent_image["samples"] + noise_seed + torch.arange(latent_image["samples"].shape[2]).reshape(1, 1, -1, 1, 1) / 100
        out = dict(latent_image, samples=samples)
        return out, dict(out)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", sample)
    core.mappings["VAEDecode"] = core.node("VAEDecode", lambda vae, samples: (decoded_frames(samples["samples"]),))
    return core


@pytest.fixture
def model(comfy_cpu, tmp_path):
    paths = write_files(str(tmp_path), tiny_s2v())
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


def clip(plan, vae=None, size=SIZE, **kwargs):
    """The prepared clip on a 16-channel trunk with a grey reference image, unless `kwargs` say otherwise."""
    return s2v.prepare(plan, kwargs.pop("config", s2v.S2VConditioningConfig()), TimeEncoder(), speech(), vae or FrameVAE(),
                       size, size, kwargs.pop("channels", 16),
                       kwargs.pop("reference_image", torch.full((1, size, size, 3), 0.25)), **kwargs)


def run(model, plan, low=None, split=10, seed=100, seed_mode="increment", keep=None, vae=None, continuation="official",
        prepared=None, positive=None, frames=None, **kwargs):
    if frames is None:  # the frames `keep` latents show
        frames = av.frame_count(plan["total_latents"] if keep is None else keep)
    vae = vae or FrameVAE()
    prepared = prepared or clip(plan, vae, **kwargs)
    return s2v.generate("Test", model, low, split, positive or cond(), cond(), vae, prepared, frames, 8.0, "euler", "simple", 4,
                        1.0, 6.0, -1.0,
                        seed, seed_mode, None, continuation=continuation)


def chunk_latents(index, count):
    """What the stand-in sampler makes of chunk `index` (seed 100 + index): latent q is 100 + index + q / 100."""
    return (100.0 + index + torch.arange(count) / 100).reshape(1, 1, -1, 1, 1).expand(1, 16, count, 8, 8)


def clip_latents(plan, keep=None):
    """Every chunk's latents as the stand-in sampler makes them (run's seeds), joined along time, the first `keep`."""
    joined = torch.cat([chunk_latents(index, chunk["latent_count"]) for index, chunk in enumerate(plan["chunks"])], dim=2)
    return joined[:, :, :keep]


def test_each_chunk_continues_from_the_last_73_frames_as_the_official_loop(stubs, model):
    """Chunks of 20, 12, 20 latents: each at its place (its audio window), chunk 0 decoded behind the
    reference latent; chunk r >= 1 continues from the last 73 frames generated, encoded (FrameVAE's latent
    q holds frame 4q's mean), which are also its decode prefix; its last 4L frames kept. The frames land
    where a one-pass decode of the sampled latents puts them (frame d driven by bucket d), in one output."""
    plan = av.av_plan(clock(), [20, 12, 20])
    vae = FrameVAE()
    prepared = clip(plan, vae)
    images = run(model, plan, vae=vae, prepared=prepared)
    sampled = stubs.of("SamplerCustom")
    decoded = [call["samples"]["samples"] for call in stubs.of("VAEDecode")]
    buffers = list(vae.encoded)  # the reference, then the motion buffer of each later chunk
    assert len(sampled) == len(decoded) == 3 and len(buffers) == 3
    for index, (call, chunk) in enumerate(zip(sampled, plan["chunks"])):
        start, count = chunk["start_latent"], chunk["latent_count"]
        values = call["positive"][0][1]
        assert torch.equal(values["audio_embed"], prepared["buckets"][..., 4 * start:4 * (start + count)])
        assert call["latent_image"]["samples"].shape == (1, 16, count, 8, 8) and call["noise_seed"] == 100 + index
        if index == 0:
            assert "reference_motion" not in values
            assert torch.equal(decoded[0], torch.cat([prepared["reference"], chunk_latents(0, count)], dim=2))
        else:
            motion = values["reference_motion"]
            buffer = buffers[index]
            assert motion.shape[2] == 19 and torch.equal(buffer, images[chunk["start_frame"] - 73:chunk["start_frame"]])
            assert torch.equal(motion, vae.encode(buffer)) and torch.equal(decoded[index][:, :, :19], motion)
            assert torch.equal(decoded[index][:, :, 19:], chunk_latents(index, count))
    assert images.shape == (plan["total_frames"], SIZE, SIZE, 3)
    assert images._base is None and torch.equal(images, decoded_frames(clip_latents(plan)))


@pytest.mark.parametrize("case, prefix_latents", [("reference", 1), ("starts_from_reference", 19), ("i2v", 0)])
def test_chunk_0_is_decoded_as_the_official_loop_decodes_it(stubs, model, case, prefix_latents):
    """Chunk 0 (5 latents, 17 frames): behind the reference latent (21 frames decoded, the first 4
    dropped), behind the motion latents of reference_only off (93 decoded, 76 dropped) or alone (an I2V
    trunk's start image, no reference: 17 decoded)."""
    plan = av.av_plan(clock(), [5])
    kwargs = {"channels": s2v.I2V_CHANNELS} if case == "i2v" else {}
    if case == "starts_from_reference":
        kwargs["config"] = s2v.S2VConditioningConfig(reference_only=False)
    prepared = clip(plan, **kwargs)
    images = run(model, plan, prepared=prepared)
    (decode,) = [call["samples"]["samples"] for call in stubs.of("VAEDecode")]
    assert decode.shape[2] == prefix_latents + 5 and images.shape[0] == 17
    if prefix_latents:
        prefix = prepared["motion"] if case == "starts_from_reference" else prepared["reference"]
        assert torch.equal(decode[:, :, :prefix_latents], prefix)
        assert decoded_frames(decode).shape[0] - 17 == {1: 4, 19: 76}[prefix_latents]
    assert torch.equal(images, decoded_frames(chunk_latents(0, 5)))


@pytest.mark.parametrize("reference_only", [True, False])
def test_the_official_decode_on_core_s_wan_vae(stubs, model, reference_only):
    """Core's own Wan VAE network (tests/s2v_fakes.py TinyWanVAE) and a sampler making random latents:
    chunk 0 (5 latents) is decode(cat([reference, latent]))[4:] (reference_only off: decode(cat([the start
    buffer encoded, latent]))[76:]), 17 frames; chunk 1 (3 latents) moves on the official buffer after it
    (55 grey frames, then chunk 0's 17, or with reference_only off the image in buffer frames 50-55), encoded,
    and is decode(cat([that motion, latent]))'s last 12 frames: 29 frames in all, as a one-pass decode
    gives (the latent continuation's count)."""
    made = []

    def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        made.append(torch.randn(latent_image["samples"].shape, generator=torch.Generator().manual_seed(noise_seed)))
        return dict(latent_image, samples=made[-1]), None

    vae = TinyWanVAE()
    stubs.mappings["SamplerCustom"] = stubs.node("SamplerCustom", sample)
    stubs.mappings["VAEDecode"] = stubs.node("VAEDecode", lambda vae, samples: (vae.decode(samples["samples"]),))
    torch.manual_seed(3)
    reference = torch.rand(1, 16, 16, 3)
    plan = av.av_plan(clock(), [5, 3])
    prepared = clip(plan, vae, 16, reference_image=reference, config=s2v.S2VConditioningConfig(reference_only=reference_only))
    images = run(model, plan, vae=vae, prepared=prepared)
    first, second = made
    start = torch.full((73, 16, 16, 3), 0.5)
    if not reference_only:
        start[-6:] = reference
        assert torch.equal(prepared["motion"], vae.encode(start))
        chunk_0 = vae.decode(torch.cat([prepared["motion"], first], dim=2))[76:]
    else:
        assert torch.equal(prepared["reference"], vae.encode(reference))
        chunk_0 = vae.decode(torch.cat([prepared["reference"], first], dim=2))[4:]
    assert chunk_0.shape[0] == 17 and torch.equal(images[:17], chunk_0)
    motion = vae.encode(torch.cat([start[17:], chunk_0]))
    assert torch.equal(stubs.of("SamplerCustom")[1]["positive"][0][1]["reference_motion"], motion)
    assert torch.equal(images[17:], vae.decode(torch.cat([motion, second], dim=2))[-12:])
    assert images.shape[0] == 29 == run(model, plan, vae=vae, prepared=prepared, continuation="latent").shape[0]


def test_the_latent_continuation_experiment(stubs, model):
    """continuation latent: chunk r's motion is the last 19 latents sampled before it (core's Extend), the
    latents decoded once at the end behind chunk 0's prefix (the reference: the first 4 frames dropped)."""
    plan = av.av_plan(clock(), [20, 12, 20])
    prepared = clip(plan)
    images = run(model, plan, prepared=prepared, continuation="latent")
    sampled = stubs.of("SamplerCustom")
    latents = clip_latents(plan)
    for index, (call, chunk) in enumerate(zip(sampled, plan["chunks"])):
        start = chunk["start_latent"]
        if index:
            assert torch.equal(call["positive"][0][1]["reference_motion"], latents[:, :, start - 19:start])
    (decoded,) = [call["samples"]["samples"] for call in stubs.of("VAEDecode")]
    assert torch.equal(decoded, torch.cat([prepared["reference"], latents], dim=2))
    assert torch.equal(images, decoded_frames(latents)) and images.shape[0] == plan["total_frames"]
    with pytest.raises(ValueError, match="continuation must be one of official, latent"):
        run(model, plan, continuation="pixel")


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
    s2v.generate("Test", model, model.clone(), -1, cond(), cond(), FrameVAE(), clip(plan), 17, 3.0, "euler", "simple", 3, 1.0,
                 4.5, 3.0, 100, "increment", sigmas)
    assert [(len(call["sigmas"]) - 1, call["cfg"]) for call in stubs.of("SamplerCustom")] == [(split, 4.5), (3 - split, 3.0)]
    stubs.calls.clear()
    s2v.generate("Test", model, None, -1, cond(), cond(), FrameVAE(), clip(plan), 17, 3.0, "euler", "simple", 3, 1.0, 4.5,
                 3.0, 100, "increment", sigmas)
    (dense,) = stubs.of("SamplerCustom")
    assert len(dense["sigmas"]) == 4 and dense["cfg"] == 4.5


@pytest.mark.parametrize("audio_prefix", [True, False])
def test_the_models_get_the_s2v_patches_with_the_clip_s_audio_history(stubs, model, audio_prefix):
    """The S2V patches go on ModelSamplingSD3's clone of the handed model, the run's one clone, which is
    the model sampled; the handed model stays unpatched."""
    assert not s2v.is_patched(model)
    run(model, av.av_plan(clock(), [5]), audio_prefix=audio_prefix)
    assert stubs.of("ModelSamplingSD3")[0]["model"] is model
    sampled = stubs.of("SamplerCustom")[0]["model"]
    assert sampled.parent is model and not s2v.is_patched(model)
    assert s2v.is_patched(sampled) and (s2v.AUDIO_ENCODER_FORWARD in while_sampling.replacements(sampled)) == audio_prefix


def test_the_models_get_the_switches_patches(stubs, model):
    """The A/B switches reach the S2V patches: official by default (the FramePack fix, the per-token
    timestep layout), the pod arms as given, on both experts; Bernini's APG on the shifted experts."""
    low = model.clone()
    run(model, av.av_plan(clock(), [5]), low=low, split=2)
    sampled = stubs.of("SamplerCustom")  # the chunk's high and low pass, each on its expert's one clone
    assert [call["model"].parent for call in sampled] == [model, low]
    assert not s2v.is_patched(model) and not s2v.is_patched(low)
    for called in sampled:
        assert while_sampling.replacements(called["model"])[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward
        assert while_sampling.replacements(called["model"])[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig
    assert all("sampler_cfg_function" not in call["model"].model_options for call in sampled)
    before = len(sampled)
    # the same handed models, still unpatched
    s2v.generate("Test", model, low, 2, cond(), cond(), FrameVAE(), clip(av.av_plan(clock(), [5])), 17, 8.0, "euler", "simple", 4,
                 1.0, 6.0, -1.0, 100, "increment", framepack_rope="temporal", timestep_layout="core", bernini_guidance="v2v_apg",
                 apg_eta=0.25, apg_norm_threshold=10.0)
    assert [call["model"] for call in stubs.of("ModelSamplingSD3")[-2:]] == [model, low]
    for called in stubs.of("SamplerCustom")[before:]:
        assert while_sampling.replacements(called["model"])[s2v.FRAMEPACK_FORWARD] is s2v._framepack_temporal_forward
        assert while_sampling.replacements(called["model"])[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig
    assert all("sampler_cfg_function" not in handed.model_options for handed in (model, low))
    guided = stubs.of("SamplerCustom")[-2:]  # the chunk's high and low pass
    assert guided[0]["model"] is not guided[1]["model"]
    for call in guided:
        options = call["model"].model_options
        assert options["disable_cfg1_optimization"] is True
        torch.manual_seed(3)
        x, cond_x0, uncond_x0 = torch.randn(3, 1, 16, 2, 4, 4)
        args = {"input": x, "cond_denoised": cond_x0, "uncond_denoised": uncond_x0, "cond_scale": 4.0}
        assert torch.equal(options["sampler_cfg_function"](args), x - s2v.apg(cond_x0, uncond_x0, 4.0, 0.25, 10.0))


def test_the_latents_past_the_speech_are_sampled_then_cut(stubs, model):
    """A last chunk run past the speech (last_chunk full or min29): every latent of the plan sampled, the
    last chunk decoded only over the clip's latents (19 motion latents and 2 of its 5): 25 frames; the
    latent continuation decodes the speech's 7 latents. An I2V trunk: chunk 0 has no reference to decode behind."""
    plan = av.av_plan(clock(), [5, 5])
    images = run(model, plan, keep=7, channels=s2v.I2V_CHANNELS)
    assert [call["latent_image"]["samples"].shape[2] for call in stubs.of("SamplerCustom")] == [5, 5]
    assert [call["samples"]["samples"].shape[2] for call in stubs.of("VAEDecode")] == [5, 21]
    assert images.shape == (25, SIZE, SIZE, 3) and torch.equal(images, decoded_frames(clip_latents(plan, 7)))
    stubs.calls.clear()
    images = run(model, plan, keep=7, continuation="latent", channels=s2v.I2V_CHANNELS)
    assert [call["latent_image"]["samples"].shape[2] for call in stubs.of("SamplerCustom")] == [5, 5]
    (decoded,) = [call["samples"]["samples"] for call in stubs.of("VAEDecode")]
    assert decoded.shape[2] == 7 and torch.equal(decoded, clip_latents(plan, 7))  # no reference: decoded alone
    assert images.shape == (25, SIZE, SIZE, 3) and torch.equal(images, decoded_frames(clip_latents(plan, 7)))


REQUIRED = ["model", "positive", "negative", "vae", "clock", "audio_encoder", "speech", "keyframes", "width", "height", "duration",
            "audio_offset_frames", "inject_scale", "reference_only", "max_chunk_latents", "min_chunk_latents", "shift",
            "sampler_name", "scheduler", "steps", "split_step", "denoise", "cfg", "cfg_low", "seed", "seed_mode", "last_chunk"]
OPTIONAL = ["model_low", "pose_video", "bernini", "sigmas_override"]


def talk(seconds=6.0):
    """A BCV_SPEECH of one line over all of it."""
    return {"audio": speech(seconds), "lines": [{"line_id": 0, "speaker": "A", "lang": "en", "text": "", "start_s": 0.0,
                                                 "end_s": seconds}]}


def keyframes(*keys, start=None):
    """The Prompt Timeline's keyframes on the 15 fps clock: the reference image `start` at 0 s (grey by default),
    then `keys`, (frame, image) each."""
    return {"fps": 15.0, "keys": [(0, torch.full((1, SIZE, SIZE, 3), 0.25) if start is None else start), *keys]}


def node_args(model, **overrides):
    required = spec("BCVWanS2VLongVideoSampler")["required"]
    widgets = {name: required[name][1]["default"] for name in s2v.S2VConditioningConfig.__dataclass_fields__}
    args = dict(model=model, positive=cond(), negative=cond(), vae=FrameVAE(), clock=clock(), audio_encoder=TimeEncoder(),
                width=SIZE, height=SIZE, max_chunk_latents=5, min_chunk_latents=3, shift=8.0, sampler_name="euler",
                scheduler="simple", steps=4, split_step=2, denoise=1.0, cfg=1.0, cfg_low=-1.0, seed=7, seed_mode="increment",
                last_chunk="fit", speech=talk(), keyframes=keyframes(), duration=-1.0, **widgets)
    args.update(overrides)
    return args


def test_the_sampler_node_s_widgets():
    required = spec("BCVWanS2VLongVideoSampler")["required"]
    assert list(required) == REQUIRED and list(spec("BCVWanS2VLongVideoSampler")["optional"]) == OPTIONAL
    defaults = {name: required[name][1]["default"] for name in ("width", "height", "max_chunk_latents", "min_chunk_latents",
                                                                 "shift", "sampler_name", "scheduler", "steps", "split_step",
                                                                 "cfg", "cfg_low", "seed_mode", "last_chunk")}
    # the official dense Wan S2V-14B: wan_s2v_14B.py sample_shift 3, sample_steps 40, sample_guide_scale 4.5, the
    # FlowUniPC solver (generate.py); split_step and cfg_low at "the official boundary" and "the same as cfg"
    assert defaults == {"width": 720, "height": 1280, "max_chunk_latents": 20, "min_chunk_latents": 12, "shift": 3.0,
                        "sampler_name": "wan_unipc", "scheduler": "wan_flow", "steps": 40, "split_step": -1, "cfg": 4.5,
                        "cfg_low": -1.0, "seed_mode": "increment", "last_chunk": "fit"}
    # the default schedule is the official set_timesteps(40, shift=3) (tests/libs/test_sigmas.py writes it out)
    sigmas, sampler = wan.sampling_stack(None, defaults["shift"], defaults["sampler_name"], defaults["scheduler"],
                                         defaults["steps"], required["denoise"][1]["default"], None, "[Test]")
    assert torch.equal(sigmas, wan.wan_flow_sigmas(40, 3.0)) and sampler.keeps_state
    assert required["last_chunk"][0] == ["fit", "full", "min29"]
    assert spec("BCVWanS2VLongVideoSampler")["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}
    assert required["clock"][0] == av.CLOCK_TYPE and spec("BCVWanS2VLongVideoSampler")["optional"]["bernini"][0] == "BCV_BERNINI"
    assert required["keyframes"][0] == "BCV_KEYFRAMES" and required["reference_only"][1]["default"] is True
    assert required["speech"][0] == "BCV_SPEECH"  # one audio input: the speech with its lines' timing
    assert nodes.BCVWanS2VLongVideoSampler.RETURN_NAMES == ("images", "frame_count", "chunk_plan", "av_plan")
    assert nodes.BCVWanS2VLongVideoSampler.RETURN_TYPES == ("IMAGE", "INT", "STRING", av.AV_PLAN_TYPE)


def test_the_sampler_node_plans_samples_and_cuts(stubs, model):
    """6 s saved at 30 fps: 91 frames at 15 fps, 24 latents (93 frames), in chunks of at most 5 (one line,
    no pause): the av_plan output is the planner's, frame_count the output's frames, chunk_plan the plan
    in latents; the output is the duration's 91 frames; full runs the last chunk 5 latents (97 frames
    sampled) and the output is still the 91."""
    node = nodes.BCVWanS2VLongVideoSampler()
    images, frame_count, chunk_plan, plan = node.generate(**node_args(model))
    assert plan == s2v.plan_segments(6.0, talk()["lines"], clock(), 5, 3, "fit")
    assert [chunk["latent_count"] for chunk in plan["chunks"]] == [5, 5, 5, 5, 4]
    assert plan["total_latents"] == 24 == s2v.clip_latents(6.0, clock())
    assert images.shape == (91, SIZE, SIZE, 3) and frame_count == 91 == av.frames_to_cover(6.0, clock())
    assert chunk_plan == "5 + 5 + 5 + 5 + 4 latents -> 93 produced -> 91 frames (last_chunk fit)"
    full_images, full_count, full_chunk_plan, full_plan = node.generate(**node_args(model, last_chunk="full"))
    assert [chunk["latent_count"] for chunk in full_plan["chunks"]][-1] == 5 and full_plan["total_latents"] == 25
    assert full_count == 91 and torch.equal(full_images, images)
    assert full_chunk_plan == "5 + 5 + 5 + 5 + 5 latents -> 97 produced -> 91 frames (last_chunk full)"


def test_with_images_unlinked_the_node_makes_the_plan_only(stubs, model, caplog):
    """The plan is made before any sampling: with `images` not linked (the link stamp lists none) nothing else
    is made (no audio encode, no VAE encode, no sampling, no decode), `images` comes back as 0 frames of the
    full output's dtype and size, the other outputs as the full run's, and the console says so."""
    node = nodes.BCVWanS2VLongVideoSampler()
    images, *rest = node.generate(**node_args(model))
    stubs.calls.clear()
    vae, encoder = FrameVAE(), TimeEncoder()
    prompt = {"9": {"class_type": "BCVWanS2VLongVideoSampler", "inputs": {"bcv_linked_heavy": ""}}}
    with caplog.at_level(logging.INFO):
        dropped, *kept = node.generate(prompt_graph=prompt, unique_id="9",
                                       **node_args(model, vae=vae, audio_encoder=encoder,
                                                   keyframes=keyframes(start=torch.rand(1, SIZE, SIZE, 3))))
    assert kept == rest and stubs.calls == [] and vae.encoded == [] and encoder.waveforms == []
    assert dropped.shape == (0, *images.shape[1:]) and dropped.dtype == images.dtype
    assert "images is not linked: the plan only (5 chunks, 93 frames), nothing is sampled" in caplog.text


def ab_prompt(**switches):
    """The API prompt entry of node 9 with the pod harness's A/B switches."""
    return {"9": {"class_type": "BCVWanS2VLongVideoSampler", "inputs": {"bcv_ab": switches}}}


def test_the_sampler_node_takes_the_pod_switches(stubs, model):
    """No widget for the experiments: the harness's bcv_ab reaches the audio mapping and the patches;
    the defaults are the official behaviour (exact mapping, the FramePack fix, per-token timesteps, v2v)."""
    assert s2v.AB_DEFAULTS == {"mapping": "exact", "audio_prefix": True, "padded_encode": False, "pose_tail": "black",
                               "resize_kernel": "official", "continuation": "official", "framepack_rope": "official", "timestep_layout": "official",
                               "bernini_guidance": "v2v", "apg_eta": 0.5, "apg_norm_threshold": 50.0, "solver_carry": True}
    node = nodes.BCVWanS2VLongVideoSampler()
    node.generate(prompt_graph=ab_prompt(mapping="compressed", framepack_rope="core", timestep_layout="core"), unique_id="9",
                  **node_args(model))
    patched = stubs.of("SamplerCustom")[0]["model"]
    assert s2v.FRAMEPACK_FORWARD not in while_sampling.replacements(patched)
    assert while_sampling.replacements(patched)[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig
    plan = s2v.plan_segments(6.0, talk()["lines"], clock(), 5, 3, "fit")
    reference = keyframes()["keys"][0][1]
    compressed = s2v.prepare(plan, s2v.S2VConditioningConfig(), TimeEncoder(), talk()["audio"], FrameVAE(), SIZE, SIZE, 16,
                             reference, mapping=s2v.COMPRESSED)["buckets"]
    exact = s2v.prepare(plan, s2v.S2VConditioningConfig(), TimeEncoder(), talk()["audio"], FrameVAE(), SIZE, SIZE, 16,
                        reference)["buckets"]
    first = stubs.of("SamplerCustom")[0]["positive"][0][1]["audio_embed"]
    assert torch.equal(first, compressed[..., :20]) and not torch.equal(first, exact[..., :20])
    with pytest.raises(ValueError, match="Unknown A/B switch 'mapping_mode'"):
        node.generate(prompt_graph=ab_prompt(mapping_mode="exact"), unique_id="9", **node_args(model))
    with pytest.raises(ValueError, match="connect Bernini Config"):
        node.generate(prompt_graph=ab_prompt(bernini_guidance="v2v_apg"), unique_id="9", **node_args(model))


@pytest.mark.parametrize("in_dim", [16, 36])
def test_the_trunk_gives_the_reference_image_its_role(stubs, model, in_dim):
    """The keyframe at 0 s on a 36-channel trunk (I2V with the module, IS2V): the first chunk's start frame, core's
    I2V concat, no reference latent; on a 16-channel trunk the reference latent of every chunk, no concat. Experts
    of two different trunks are refused."""
    model.model.model_config.unet_config["in_dim"] = in_dim
    nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, keyframes=keyframes(start=torch.rand(1, SIZE, SIZE, 3))))
    first = stubs.of("SamplerCustom")[0]["positive"][0][1]
    assert ("concat_latent_image" in first) == (in_dim == 36) and ("reference_latents" in first) == (in_dim == 16)
    other = types.SimpleNamespace(model=types.SimpleNamespace(model_config=types.SimpleNamespace(unet_config={"in_dim": 52 - in_dim})))
    with pytest.raises(ValueError, match="model and model_low are different trunks"):
        nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, model_low=other))


def test_an_i2v_trunk_ends_a_chunk_on_each_keyframe(stubs, model):
    """6 s at 15 fps (91 frames, 24 latents, chunks of at most 5, one line: no pause), keyframes after the reference
    image on 40 (latent 10) and 92 (latent 23, the clip's end): the plan ends a chunk on each (5 + 4 + 2 up to latent
    10, 5 + 5 + 3 to 23), each lock's chunk conditioned on core's FLF of its keyframe; a 16-channel trunk refuses them,
    and no keyframe at 0 s is no reference image."""
    model.model.model_config.unet_config["in_dim"] = 36
    first, second = (torch.rand(1, SIZE, SIZE, 3, generator=torch.Generator().manual_seed(seed)) for seed in (1, 2))
    keys = keyframes((40, first), (92, second))
    _, frame_count, chunk_plan, plan = nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, keyframes=keys))
    assert [chunk["latent_count"] for chunk in plan["chunks"]] == [5, 4, 2, 5, 5, 3] and frame_count == 91
    assert chunk_plan == "5 + 4 + 2 + 5 + 5 + 3 latents -> 93 produced -> 91 frames (keyframes at frames 40, 92, ending on the last keyframe)"
    firsts = [call["positive"][0][1] for call in stubs.of("SamplerCustom") if call["add_noise"]]
    locked = [index for index, values in enumerate(firsts) if "concat_mask" in values]
    assert locked == [0, 2, 5]
    # chunk 0: the reference image, the start frame's rows known; chunk 2 (2 latents, 5 concat frames): the keyframe's
    # row known; chunk 5 (3 latents): the keyframe over the clip's last frame and the 2 past it (frames 90-92)
    assert torch.equal(firsts[0]["concat_mask"], wan.concat_mask(5, 1, 0, SIZE // 8, SIZE // 8))
    assert torch.equal(firsts[2]["concat_mask"], wan.concat_mask(2, 0, 1, SIZE // 8, SIZE // 8))
    assert torch.equal(firsts[5]["concat_mask"], wan.concat_mask(3, 0, 3, SIZE // 8, SIZE // 8))
    model.model.model_config.unet_config["in_dim"] = 16
    with pytest.raises(ValueError, match="dense S2V has no first/last-frame mask: keyframes after 0 s need an I2V trunk"):
        nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, keyframes=keys))
    with pytest.raises(ValueError, match="No reference image: place the reference image at 0 s on the Prompt Timeline"):
        nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, keyframes={"fps": 15.0, "keys": [(40, first)]}))


@pytest.mark.parametrize("pose_tail", ["black", "last_frame"])
def test_the_pose_past_its_end_is_black_and_held_only_by_the_pod_switch(stubs, model, pose_tail):
    """A pose of 30 frames (frame f's value (f + 1) / 1000) under a plan of 93 (24 latents): past its end
    black frames, the official tail; its last frame held only by the bcv_ab switch pose_tail; each chunk
    reads its own window."""
    pose = ((torch.arange(30, dtype=torch.float32) + 1) / 1000)[:, None, None, None].expand(-1, SIZE, SIZE, 3)
    prompt = {} if pose_tail == "black" else {"prompt_graph": ab_prompt(pose_tail=pose_tail), "unique_id": "9"}
    *_, plan = nodes.BCVWanS2VLongVideoSampler().generate(**prompt, **node_args(model, pose_video=pose))
    sampled = stubs.of("SamplerCustom")
    starts = [chunk["start_latent"] for chunk in plan["chunks"]]
    assert len(sampled) == len(starts) == 5
    for call, start in zip(sampled, starts):
        # FrameVAE: the chunk's pose latent q holds its frame 4q, the plan's frame 4 (start + q)
        got = (call["positive"][0][1]["control_video"][0, 0, :, 0, 0] * 1000).round().long().tolist()
        assert got == [(min(4 * (start + q), 29) + 1) if pose_tail == "last_frame" or 4 * (start + q) < 30 else 0
                       for q in range(len(got))]


def test_the_node_s_experiments_are_its_bcv_ab_switches(stubs, model):
    """The pod harness flips them in the node's own prompt entry: the latent continuation (one decode), core's
    audio windows and encoder (no audio history patch), one padded encode, core's bilinear resize; an unknown
    switch or a wrong type raises naming the allowed ones."""
    node = nodes.BCVWanS2VLongVideoSampler()
    encoder = TimeEncoder()
    node.generate(prompt_graph=ab_prompt(continuation="latent", audio_prefix=False, padded_encode=True), unique_id="9",
                  **node_args(model, audio_encoder=encoder))
    assert len(stubs.of("VAEDecode")) == 1 and len(encoder.waveforms) == 1
    assert s2v.AUDIO_ENCODER_FORWARD not in while_sampling.replacements(stubs.of("SamplerCustom")[0]["model"])
    first = stubs.of("SamplerCustom")[1]["positive"][0][1]["audio_embed"][0, 0, 0].round().long().tolist()
    assert first[0] == av.bucket_source_index(20, 15)  # chunk 1's window from 4 x 5, core's
    ref = torch.rand(1, 112, 96, 3, generator=torch.Generator().manual_seed(2))
    for kernel, expected in (("official", wan.BILINEAR_AA), ("core_bilinear", wan.CORE_BILINEAR)):
        stubs.calls.clear()
        node.generate(prompt_graph=ab_prompt(resize_kernel=kernel), unique_id="9", **node_args(model, keyframes=keyframes(start=ref)))
        (reference,) = stubs.of("SamplerCustom")[0]["positive"][0][1]["reference_latents"]
        assert torch.equal(reference, FrameVAE().encode(wan.resized(ref, SIZE, SIZE, expected))), kernel
    with pytest.raises(ValueError, match="Unknown A/B switch 'mapping_x'.*audio_prefix.*continuation"):
        node.generate(prompt_graph=ab_prompt(mapping_x=True), unique_id="9", **node_args(model))
    with pytest.raises(ValueError, match="A/B switch audio_prefix takes a bool"):
        node.generate(prompt_graph=ab_prompt(audio_prefix="off"), unique_id="9", **node_args(model))


def test_bernini_config_wires_the_redub_into_the_sampler(stubs, model):
    """Bernini Config's inputs reach core's Bernini Conditioning (stubbed: it records them and puts the
    source's latent, a latent per frame group, as the context latents) at the sampler's width and height
    and the plan's frames, the source holding its last frame past its end; every chunk then reads its
    window of the source's latents, a reference image's latent whole."""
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
    nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, bernini=config))
    (call,) = stubs.of("BerniniConditioning")
    assert (call["width"], call["height"], call["length"], call["batch_size"], call["ref_max_size"]) == (SIZE, SIZE, 93, 1, 512)
    frames = (call["source_video"][:, 0, 0, 0] * 1000).round().long().tolist()
    assert frames == EXTENDED["last_frame"](40, 93) and call["reference_images"] == {"reference_image_3": image}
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


# --- the clip's frames and the Prompt Timeline -----------------------------------------------------------------

@pytest.mark.parametrize("continuation", ["official", "latent"])
def test_the_output_is_cut_to_the_clip_s_frames(stubs, model, continuation):
    """Two chunks of 5 latents show 37 frames; a clip of 35 (its duration's, not a whole latent's) is those
    frames' first 35, in both continuations; the last chunk decodes only the latents that show them."""
    plan = av.av_plan(clock(), [5, 5])
    whole = run(model, plan, continuation=continuation)
    stubs.calls.clear()
    images = run(model, plan, frames=35, continuation=continuation)
    assert whole.shape[0] == 37 and images.shape[0] == 35 and torch.equal(images, whole[:35])


def test_a_timeline_s_blocks_reach_both_experts_chunk_by_chunk(stubs, model, timeline_calls, server):
    """Chunks of 5 latents at global latents 0 and 5, on the 16 -> x2 -> 30 clock (15 fps). Blocks 0-1 s and
    1-2 s: frames 0, 15, 30, latents 0, 5, 8; chunk 1 sees them minus 5. Both experts (ModelSamplingSD3's
    clones, S2V-patched in place) carry one Prompt Relay; the seam sent is chunk 1's first frame, 17."""
    plan = av.av_plan(clock(), [5, 5])
    positive = [[torch.zeros(1, 4, 8), {timeline.NOTE: note((0.0, 1.0, [(1, 2)]), (1.0, 2.0, [(2, 3)]))}]]
    run(model, plan, low=model.clone(), split=2, positive=positive)
    assert len(timeline_calls) == 2 and timeline_calls[0][1] is timeline_calls[1][1]
    assert all(s2v.is_patched(patched) for patched, _ in timeline_calls)
    assert chunk_bounds(stubs) == [([(0, 5), (5, 8)], 2), ([(-5, 0), (0, 3)], 2)]
    assert all(call["model"].get_wrappers("diffusion_model", timeline.KEY) for call in stubs.of("SamplerCustom"))
    assert server.sent == [(timeline.CHUNKS_EVENT, {"node": "7", "seconds": [17 / 15]})]


@pytest.mark.parametrize("duration, frames, latents, encoded", [(-1.0, 91, 24, 96000), (8.0, 121, 31, 96000),
                                                                (3.0, 46, 13, 48000)])
def test_duration_sets_the_clip_s_length(stubs, model, duration, frames, latents, encoded):
    """A 6 s speech on the 15 fps clock: -1 is its whole length (91 frames, 24 latents); 8 s runs on past it
    (121 frames, 31 latents; the speech encoded as it is, the buckets past it from the silence-padded copy);
    3 s cuts it there (46 frames, 13 latents; the cut speech encoded, 48000 samples at 16 kHz). The plan,
    frame_count and chunk_plan follow the clip, not the speech."""
    encoder = TimeEncoder()
    images, frame_count, chunk_plan, plan = nodes.BCVWanS2VLongVideoSampler().generate(
        **node_args(model, duration=duration, audio_encoder=encoder))
    assert frame_count == frames == images.shape[0] == av.frames_to_cover(6.0 if duration < 0 else duration, clock())
    assert plan["total_latents"] == latents and chunk_plan.endswith(f"-> {frames} frames (last_chunk fit)")
    assert encoder.waveforms[0].shape[-1] == encoded  # the speech as it is, or cut; the buckets past it: the padded copy
    with pytest.raises(ValueError, match=r"duration must be -1 \(the speech's whole length\) or above 0 seconds"):
        nodes.BCVWanS2VLongVideoSampler().generate(**node_args(model, duration=-0.5))
