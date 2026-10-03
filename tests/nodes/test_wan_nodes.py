"""The Wan video path's nodes (nodes/wan.py, nodes/interpolation.py, nodes/color.py): their widgets
reach the pipelines in order, the Long Video Sampler's default preset is lightx2v's 4-step schedule
on core's own ModelSamplingSD3 and BasicScheduler, its decode is skipped when images is not
linked, and Segment Color Match takes its segments from an AV plan or fixed lengths."""
import types

import pytest

from wan_fakes import PixelVAE, core, wan  # noqa: F401  (core is a fixture)

torch = pytest.importorskip("torch")
model_advanced = pytest.importorskip("comfy_extras.nodes_model_advanced")
custom_sampler = pytest.importorskip("comfy_extras.nodes_custom_sampler")

WIDTH, HEIGHT = 32, 24


def defaults(cls):
    spec = cls.INPUT_TYPES()
    return {name: options[1]["default"] for section in ("required", "optional") for name, options in spec[section].items()
            if len(options) > 1 and "default" in options[1]}


class Patcher:
    """What core's ModelSamplingSD3 and BasicScheduler read of a model patcher."""

    def __init__(self):
        self.objects = {"model_sampling": types.SimpleNamespace()}
        self.model = types.SimpleNamespace(model_config=None)

    def clone(self):
        clone = Patcher()
        clone.objects = dict(self.objects)
        return clone

    def get_model_object(self, name):
        return self.objects[name]

    def add_object_patch(self, name, value):
        self.objects[name] = value


def test_the_default_preset_is_lightx2v_on_core_s_own_schedule(core):
    core.mappings.update(ModelSamplingSD3=model_advanced.ModelSamplingSD3, BasicScheduler=custom_sampler.BasicScheduler,
                         KSamplerSelect=custom_sampler.KSamplerSelect)
    values = defaults(wan.BCVWanLongVideoSampler)
    preset = {key: values[key] for key in ("shift", "scheduler", "steps", "split_step", "sampler_name", "cfg")}
    assert preset == {"shift": 5.0, "scheduler": "simple", "steps": 4, "split_step": 2, "sampler_name": "euler", "cfg": 1.0}
    shifted = wan.call_node("ModelSamplingSD3", model=Patcher(), shift=values["shift"])[0]
    sigmas, _ = wan.sampling_stack(shifted, values["shift"], values["sampler_name"], values["scheduler"], values["steps"],
                                   1.0, None, "[Test]")
    # timesteps 1000, 750, 500, 250 under shift 5: sigma = 5t / (1 + 4t)
    assert sigmas.tolist() == pytest.approx([1.0, 0.9375, 2.5 / 3, 0.625, 0.0], abs=1e-6)
    # split 2: the high expert samples while sigma >= 0.9 (Wan 2.2 I2V's boundary)
    assert float(sigmas[values["split_step"] - 1]) >= 0.9 > float(sigmas[values["split_step"]])


def run_sampler(stamp=None, **overrides):
    node = wan.BCVWanLongVideoSampler()
    kwargs = dict(high_model="high", low_model="low", positive=[["pos", {}]], negative=[["neg", {}]], vae=PixelVAE(),
                  width=WIDTH, height=HEIGHT, frames_per_chunk=17, chunks=2, total_frames=0, motion_latents=1, shift=5.0,
                  sampler_name="euler", scheduler="simple", steps=4, split_step=2, cfg=1.0, seed=3, seed_mode="increment",
                  start_image=torch.rand(1, HEIGHT, WIDTH, 3))
    kwargs.update(overrides)
    if stamp is not None:
        kwargs.update(prompt_graph={"9": {"inputs": {wan.STAMP: stamp}}}, unique_id="9")
    return node.generate(**kwargs)


@pytest.mark.parametrize("stamp, decoded", [(None, True), ("images", True), ("", False)])
def test_the_sampler_decodes_only_for_a_linked_images(core, stamp, decoded):
    images, latent = run_sampler(stamp)
    assert latent["samples"].shape == (1, 16, 5 + 3, 3, 4)
    assert len(core.of("VAEDecode")) == int(decoded)
    assert images.shape == ((17 + 12) if decoded else 0, HEIGHT, WIDTH, 3)


def test_the_sampler_hands_its_widgets_on(core):
    run_sampler(total_frames=20, seed_mode="fixed", split_step=1, shift=3.0)
    calls = core.of("SamplerCustom")
    assert len(calls) == 4 and {call["noise_seed"] for call in calls} == {3}
    assert {call["model"][2] for call in calls} == {3.0}
    assert [len(call["sigmas"]) for call in calls[:2]] == [2, 4]


def test_the_conditioning_nodes_hand_their_widgets_on():
    vae = PixelVAE()
    start, end = torch.rand(2, HEIGHT, WIDTH, 3), torch.rand(1, HEIGHT, WIDTH, 3)
    out = wan.BCVWanImageToVideo().condition([["p", {}]], [["n", {}]], vae, WIDTH, HEIGHT, 9, 2, start_images=start,
                                             end_images=end, clip_vision_output="cv")
    expected = wan.image_to_video([["p", {}]], [["n", {}]], PixelVAE(), WIDTH, HEIGHT, 9, 2, start, end, None, "cv")
    assert torch.equal(out[0][0][1]["concat_mask"], expected[0][0][1]["concat_mask"])
    assert out[2]["samples"].shape == (2, 16, 3, 3, 4) and out[0][0][1]["clip_vision_output"] == "cv"
    anchor, previous = torch.randn(1, 16, 1, 3, 4), torch.randn(1, 16, 5, 3, 4)
    svi = wan.BCVWanSVIProConditioning().condition([["p", {}]], [["n", {}]], {"samples": anchor}, 17, 2,
                                                  prev_samples={"samples": previous})
    concat = svi[0][0][1]["concat_latent_image"]
    assert torch.equal(concat[:, :, :1], anchor) and torch.equal(concat[:, :, 1:3], previous[:, :, -2:])


# --- frame retiming ------------------------------------------------------------------------------------------------

def test_the_frame_nodes_retime_on_the_clock(core):
    core.mappings["FrameInterpolate"] = core.node(
        "FrameInterpolate", lambda interp_model, images, multiplier: (images.repeat_interleave(multiplier, 0)[:(images.shape[0] - 1) * multiplier + 1],))
    images = torch.rand(5, 8, 8, 3)
    (out,) = wan.BCVFrameInterpolate().interpolate("model", images, wan.make_clock(16.0, 3, 30.0))
    assert out.shape[0] == 13 and core.of("FrameInterpolate")[0]["multiplier"] == 3
    with pytest.raises(ValueError, match="Frame Interpolate"):
        wan.BCVFrameResample().resample("model", images, wan.make_clock(16.0, 2, 30.0))


# --- segment colour match ------------------------------------------------------------------------------------------

def tinted(count, seed, tint):
    base = 0.3 + 0.4 * torch.rand(count, 8, 6, 3, generator=torch.Generator().manual_seed(seed))
    return (base * torch.tensor(tint)).clamp(0, 1)


def test_segment_color_match_from_an_av_plan():
    plan = wan.av_plan(wan.make_clock(16.0, 2, 30.0), [5, 3])  # frames 0-16, 17-28
    assert wan.plan_segments(plan, 29) == [(0, 17), (17, 12)]
    assert wan.plan_segments(plan, 20) == [(0, 17), (17, 3)]
    clip = torch.cat([tinted(17, 1, (1.0, 1.0, 1.0)), tinted(12, 2, (1.1, 1.0, 0.9))])
    reference = tinted(1, 3, (0.95, 1.0, 1.05))
    before = clip.clone()
    (out,) = wan.BCVSegmentColorMatch().match(clip, reference, "mkl", 1.0, 81, 76, av_plan=plan)
    assert torch.equal(clip, before)  # the input is not written
    goal = wan.moments(reference, lab=False)
    for start, count in ((0, 17), (17, 12)):
        assert torch.allclose(wan.moments(out[start:start + count], lab=False)[0], goal[0], atol=1e-4)
    with pytest.raises(ValueError, match="AV plan"):
        wan.plan_segments(plan, 30)


def test_segment_color_match_with_fixed_lengths():
    clip = torch.cat([tinted(5, 4, (1.0, 1.0, 1.0)), tinted(4, 5, (1.1, 1.0, 0.9)), tinted(2, 6, (0.9, 1.0, 1.1))])
    reference = tinted(2, 7, (1.0, 0.95, 1.0))
    (out,) = wan.BCVSegmentColorMatch().match(clip, reference, "reinhard", 1.0, 5, 4)
    goal = wan.moments(reference, lab=True)[0]
    for start, count in ((0, 5), (5, 4), (9, 2)):
        assert torch.allclose(wan.moments(out[start:start + count], lab=True)[0], goal, atol=0.05)
    (untouched,) = wan.BCVSegmentColorMatch().match(clip, reference, "reinhard", 0.0, 5, 4)
    assert torch.allclose(untouched, clip, atol=1e-6)
