"""The S2V nodes' surface: their widgets and defaults (the conditioning widgets generated from
S2VConditioningConfig, the same on the S2V sampler), what each hands its pipeline, and the inputs
they refuse with a message. Wan S2V Model Loader loads the tiny S2V model of tests/s2v_fakes.py
through core and returns it patched; Wan Audio Conditioning runs the real conditioning on the
stand-in encoder and VAE; Wan Segment Planner is the planner. Runs where ComfyUI is importable.
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True
folder_paths = pytest.importorskip("folder_paths")

from av_fakes import av  # noqa: E402
from names import nodes, spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, s2v, tiny_s2v, write_files  # noqa: E402
from wan_fakes import core  # noqa: E402,F401

CONDITIONING_WIDGETS = ["mapping", "audio_offset_frames", "inject_scale", "crossfade_frames", "start_from_ref"]


def clock():
    return av.make_clock(16.0, 2, 30.0)


def speech(seconds=6.0):
    torch.manual_seed(0)
    audio = {"waveform": torch.rand(1, 1, round(seconds * 24000)) - 0.5, "sample_rate": 24000}
    return {"audio": audio, "lines": [{"line_id": 0, "speaker": "A", "lang": "en", "text": "", "start_s": 0.0, "end_s": seconds}]}


def cond():
    return [[torch.zeros(1, 4, 8), {}]]


def conditioning_defaults():
    required = spec("BCVWanAudioConditioning")["required"]
    return {name: required[name][1]["default"] for name in CONDITIONING_WIDGETS}


def test_the_conditioning_widgets():
    required = spec("BCVWanAudioConditioning")["required"]
    assert list(required) == ["positive", "negative", "vae", "clock", "audio_encoder", "width", "height", *CONDITIONING_WIDGETS,
                              "length", "chunk_index"]
    assert conditioning_defaults() == {"mapping": "exact", "audio_offset_frames": 0, "inject_scale": 1.0, "crossfade_frames": 4,
                                       "start_from_ref": False}
    assert required["mapping"][0] == list(s2v.MAPPINGS) == ["exact", "compressed"]
    assert (required["width"][1]["default"], required["height"][1]["default"], required["length"][1]["default"]) == (704, 1280, 77)
    assert required["clock"][0] == av.CLOCK_TYPE
    optional = spec("BCVWanAudioConditioning")["optional"]
    assert list(optional) == ["speech", "audio", "ref_image", "start_image", "control_video", "speaker_mask_1", "speaker_mask_2",
                              "plan", "video_latent"]
    assert optional["speech"][0] == av.SPEECH_TYPE and optional["plan"][0] == av.AV_PLAN_TYPE
    for inputs in (required, optional):
        assert all(options[1].get("tooltip") for name, options in inputs.items() if name not in ("positive", "negative", "vae"))


def test_the_planner_widgets():
    required = spec("BCVWanSegmentPlanner")["required"]
    assert list(required) == ["speech", "clock", "max_chunk_latents", "min_chunk_latents"]
    assert (required["max_chunk_latents"][1]["default"], required["min_chunk_latents"][1]["default"]) == (20, 12)


def condition(**overrides):
    values = dict(positive=cond(), negative=cond(), vae=FrameVAE(), audio_encoder=TimeEncoder(), clock=clock(), width=64,
                  height=64, length=77, chunk_index=0, speech=speech(), **conditioning_defaults())
    values.update(overrides)
    return nodes.BCVWanAudioConditioning().condition(**values)


def test_one_chunk_without_a_plan(core):
    positive, negative, latent = condition(length=21)
    assert latent["samples"].shape == (1, 16, 6, 8, 8)
    assert positive[0][1]["audio_embed"].shape[-1] == 24 and not negative[0][1]["audio_embed"].any()


def test_a_planned_chunk_at_its_place(core):
    the_plan = av.av_plan(clock(), [5, 4])
    first = condition(plan=the_plan)
    second = condition(plan=the_plan, chunk_index=1, video_latent={"samples": torch.zeros(1, 16, 5, 8, 8)})
    whole = s2v.audio_buckets(TimeEncoder(), speech()["audio"], clock(), "exact", 0, the_plan["total_buckets"])
    assert torch.equal(first[0][0][1]["audio_embed"], whole[..., :20])
    assert torch.equal(second[0][0][1]["audio_embed"], whole[..., 20:36])
    assert second[2]["samples"].shape[2] == 4


def test_the_conditioning_refuses_what_it_cannot_use(core):
    with pytest.raises(ValueError, match="Connect the speech once"):
        condition(speech=None)
    with pytest.raises(ValueError, match="Connect the speech once"):
        condition(audio=speech()["audio"])
    with pytest.raises(ValueError, match="outside the plan"):
        condition(chunk_index=1)
    with pytest.raises(ValueError, match="another clock"):
        condition(plan=av.av_plan(av.make_clock(16.0, 1, 16.0), [5]))
    with pytest.raises(ValueError, match="without speaker_mask_1"):
        condition(speaker_mask_2=torch.ones(1, 64, 64))
    with pytest.raises(ValueError, match="retime interpolate"):
        condition(clock=av.make_clock(25.0, 2, 30.0, "resample"), mapping="compressed")


def test_the_planner_node_is_the_planner():
    talk = speech(12.0)
    assert nodes.BCVWanSegmentPlanner().plan(talk, clock(), 20, 12) == (s2v.plan_segments(talk, clock(), 20, 12),)


def test_the_loader_returns_the_patched_s2v_model(monkeypatch, tmp_path):
    paths = write_files(str(tmp_path), tiny_s2v())
    names = {"trunk.safetensors": paths["trunk"], "module.safetensors": paths["module"], "full.safetensors": paths["full"]}
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: sorted(names))
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda folder, name: names[name])
    required = spec("BCVWanS2VModelLoader")["required"]
    assert list(required) == ["model_name", "s2v_module", "weight_dtype", "framepack_rope_fix"]
    assert required["s2v_module"][0][0] == "none" and required["s2v_module"][1]["default"] == "none"
    assert required["framepack_rope_fix"][1]["default"] is True
    loader = nodes.BCVWanS2VModelLoader()
    import comfy.model_management

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    (model,) = loader.load("trunk.safetensors", "module.safetensors", "default", True)
    assert s2v.is_patched(model) and s2v.FRAMEPACK_FORWARD in model.object_patches
    (full,) = loader.load("full.safetensors", "none", "default", False)
    assert s2v.is_patched(full) and s2v.FRAMEPACK_FORWARD not in full.object_patches
