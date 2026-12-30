"""The Wan video path's nodes (nodes/wan.py, nodes/interpolation.py, nodes/color.py): the two Wan
samplers' surfaces, the AV samplers' shared widgets one spec each, their widgets reach the pipelines, their default preset is lightx2v's 4-step
schedule on core's own ModelSamplingSD3 and BasicScheduler, the T2V sampler's images are decoded only when
linked, the I2V sampler outputs its frames, their count and its chunk plan (its frames dropped at return when
unlinked) and its pod harness saves its latent for a resumed run (core's Load Latent into continue_from), the
nodes they replace are gone, and Segment Color Match takes its segments from an AV plan or fixed lengths."""
import types

import pytest

from wan_fakes import PixelVAE, load_latent, wan

torch = pytest.importorskip("torch")
folder_paths = pytest.importorskip("folder_paths")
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


T2V_INPUTS = ["high_model", "low_model", "positive", "negative", "vae", "clock", "width", "height", "duration", "shift",
              "sampler_name", "scheduler", "steps", "denoise", "split_step", "cfg", "cfg_low", "seed"]
I2V_INPUTS = ["high_model", "low_model", "positive", "negative", "vae", "clock", "width", "height", "duration", "keyframes",
              "conditioning", "frames_per_chunk", "continue_motion", "shift", "sampler_name", "scheduler", "steps",
              "denoise", "split_step", "cfg", "cfg_low", "seed", "seed_mode", "last_chunk"]


def test_the_samplers_surfaces():
    t2v, i2v = wan.BCVWanT2VSampler.INPUT_TYPES(), wan.BCVWanI2VLongVideoSampler.INPUT_TYPES()
    assert list(t2v["required"]) == T2V_INPUTS and list(t2v["optional"]) == ["stand_in", "sigmas_override"]
    assert list(i2v["required"]) == I2V_INPUTS
    # every image on the time axis comes from the Prompt Timeline's keyframes, a required link
    assert list(i2v["optional"]) == ["continue_from", "sigmas_override", "color_anchor_strength"]
    assert i2v["required"]["keyframes"][0] == wan.KEYFRAMES_TYPE == "BCV_KEYFRAMES"
    assert t2v["required"]["clock"][0] == i2v["required"]["clock"][0] == wan.CLOCK_TYPE
    assert t2v["optional"]["stand_in"][0] == wan.STAND_IN_TYPE == "BCV_STAND_IN" and i2v["optional"]["continue_from"][0] == "LATENT"
    assert t2v["required"]["duration"][1]["default"] == 5.0 and i2v["required"]["duration"][1]["default"] == 15.0
    assert i2v["required"]["conditioning"] == (list(wan.CONDITIONINGS), i2v["required"]["conditioning"][1])
    assert i2v["required"]["conditioning"][1]["default"] == wan.SVI_PRO == "svi_pro" and wan.STANDARD == "standard"
    # every chunk runs the full 81 frames as every official SVI and Wan I2V clip, and standard seeds a chunk with
    # one frame, the official Wan I2V mask
    # the long-video Animate samplers' trim is not one of this sampler's
    assert i2v["required"]["last_chunk"][0] == ["fit", "full", "min29"] and i2v["required"]["last_chunk"][1]["default"] == wan.FULL
    defaults = {name: options[1]["default"] for name, options in i2v["required"].items() if len(options) > 1 and "default" in options[1]}
    # one motion widget for both conditionings, 1 the official value of each (one SVI motion latent, one Wan I2V frame)
    motion = i2v["required"]["continue_motion"][1]
    assert defaults["frames_per_chunk"] == 81 and (motion["default"], motion["min"], motion["max"]) == (1, 1, 8)
    t2v_cls, i2v_cls = wan.BCVWanT2VSampler, wan.BCVWanI2VLongVideoSampler
    assert t2v_cls.RETURN_TYPES == ("IMAGE", "LATENT") and t2v_cls.RETURN_NAMES == ("images", "latent")
    assert t2v_cls.HEAVY_OUTPUTS == ("images",)
    # the long-video samplers' outputs: the frames, their count, the chunk plan as text; the frames dropped when unlinked
    assert i2v_cls.RETURN_TYPES == ("IMAGE", "INT", "STRING") and i2v_cls.RETURN_NAMES == ("images", "frame_count", "chunk_plan")
    assert i2v_cls.HEAVY_OUTPUTS == ("images",)
    assert t2v_cls.CATEGORY == i2v_cls.CATEGORY == wan.WAN


@pytest.mark.parametrize("cls", ["BCVWanT2VSampler", "BCVWanI2VLongVideoSampler"])
def test_the_default_preset_is_lightx2v_on_core_s_own_schedule(core, cls):
    core.mappings.update(ModelSamplingSD3=model_advanced.ModelSamplingSD3, BasicScheduler=custom_sampler.BasicScheduler,
                         KSamplerSelect=custom_sampler.KSamplerSelect)
    values = defaults(getattr(wan, cls))
    preset = {key: values[key] for key in ("shift", "scheduler", "steps", "split_step", "sampler_name", "cfg", "cfg_low",
                                           "denoise")}
    assert preset == {"shift": 5.0, "scheduler": "simple", "steps": 4, "split_step": -1, "sampler_name": "euler", "cfg": 1.0,
                      "cfg_low": -1.0, "denoise": 1.0}
    assert (values["width"], values["height"]) == (720, 1280)
    high, low, sigmas, _ = wan.experts(Patcher(), Patcher(), values["shift"], values["sampler_name"], values["scheduler"],
                                       values["steps"], values["denoise"], None, "[Test]")
    # timesteps 1000, 750, 500, 250 under shift 5: sigma = 5t / (1 + 4t)
    assert sigmas.tolist() == pytest.approx([1.0, 0.9375, 2.5 / 3, 0.625, 0.0], abs=1e-6)
    # split_step -1 at the preset: 2 at either official boundary (T2V and SVI 2.0 Pro 0.875, I2V 0.900), as before
    for boundary in (0.875, 0.9):
        assert wan.expert_split(values["split_step"], sigmas, boundary, "[Test]") == 2


def clock():
    return wan.make_clock(16.0, 1, 16.0)


def start_keys(image=None):
    """The Prompt Timeline's keyframes of a start image at 0 s (random by default)."""
    return {"fps": 16.0, "keys": [(0, torch.rand(1, HEIGHT, WIDTH, 3) if image is None else image)]}


def run_i2v(**overrides):
    node = wan.BCVWanI2VLongVideoSampler()
    kwargs = dict(high_model="high", low_model="low", positive=[["pos", {}]], negative=[["neg", {}]], vae=PixelVAE(),
                  clock=clock(), width=WIDTH, height=HEIGHT, duration=29 / 16, conditioning="svi_pro", frames_per_chunk=17,
                  continue_motion=1, shift=5.0, sampler_name="euler", scheduler="simple",
                  steps=4, denoise=1.0, split_step=2, cfg=1.0, cfg_low=-1.0, seed=3, seed_mode="increment", last_chunk="fit",
                  keyframes=start_keys())
    kwargs.update(overrides)
    return node.generate(**kwargs)


def run_t2v(stamp=None, **overrides):
    node = wan.BCVWanT2VSampler()
    kwargs = dict(high_model="high", low_model="low", positive=[["pos", {}]], negative=[["neg", {}]], vae=PixelVAE(),
                  clock=clock(), width=WIDTH, height=HEIGHT, duration=1.0, shift=5.0, sampler_name="euler",
                  scheduler="simple", steps=4, denoise=1.0, split_step=2, cfg=1.0, cfg_low=-1.0, seed=3)
    kwargs.update(overrides)
    if stamp is not None:
        kwargs.update(prompt_graph={"9": {"inputs": {wan.STAMP: stamp}}}, unique_id="9")
    return node.generate(**kwargs)


@pytest.mark.parametrize("conditioning, plan", [
    ("svi_pro", "17 + 17 -> 29 produced -> 29 frames (svi_pro, from the start image, overlap 5, last_chunk fit)"),
    ("standard", "17 + 13 -> 29 produced -> 29 frames (standard, from the start image, overlap 1, last_chunk fit)")])
def test_the_i2v_sampler_outputs_its_frames_their_count_and_its_chunk_plan(core, conditioning, plan):
    images, frame_count, chunk_plan = run_i2v(conditioning=conditioning)
    assert len(core.of("VAEDecode")) == 2 and images.shape == (17 + 12, HEIGHT, WIDTH, 3) and frame_count == 29
    assert chunk_plan == plan


def test_the_i2v_sampler_drops_its_unlinked_frames(core):
    """frame_count and chunk_plan linked, images not (the link stamp lists none): the run is the same, the
    frames come back empty at return."""
    images, *rest = run_i2v()
    dropped, *kept = run_i2v(prompt_graph={"9": {"inputs": {wan.STAMP: ""}}}, unique_id="9")
    assert kept == rest and dropped.shape == (0, *images.shape[1:]) and dropped.dtype == images.dtype


@pytest.mark.parametrize("conditioning, continue_motion", [("svi_pro", 2), ("standard", 3)])
def test_the_i2v_sampler_maps_continue_motion_by_conditioning(core, conditioning, continue_motion):
    # an overlap of 9 frames either way (svi_pro 1 + 4 x 2, standard 4 x (3 - 1) + 1): 26 frames are 17, then 8 more,
    # then the last frame in a 13-frame chunk (fit: 1 + 9 snapped up to 4k + 1)
    images, *_ = run_i2v(conditioning=conditioning, continue_motion=continue_motion, duration=26 / 16)
    firsts = [call for call in core.of("SamplerCustom") if call["add_noise"]]
    assert [wan.frame_count(call["latent_image"]["samples"].shape[2]) for call in firsts] == [17, 17, 13]
    assert images.shape[0] == 26


def test_the_i2v_sampler_reads_its_pod_experiments_off_its_prompt_entry(core):
    # bcv_ab in the node's own entry: svi_decode once decodes the whole latent in one pass
    ab = {"bcv_ab": {"svi_decode": "once"}}
    run_i2v(prompt_graph={"9": {"inputs": ab}}, unique_id="9")
    assert len(core.of("VAEDecode")) == 1
    assert wan.i2v_ab_defaults == {"solver_carry": True, "resize_kernel": "official", "svi_decode": "per_chunk",
                                   "continue_anchor": "reencoded", "end_lock": "in_sequence", "end_lock_experts": "both",
                                   "keyframe_anchor": "start_image", "seam_blend": "cut", "resume_from_chunk": 0,
                                   "save_latent": ""}
    with pytest.raises(ValueError, match="Unknown A/B switch 'decode'"):
        run_i2v(prompt_graph={"9": {"inputs": {"bcv_ab": {"decode": "once"}}}}, unique_id="9")
    with pytest.raises(ValueError, match="svi_decode must be one of per_chunk, once"):
        run_i2v(prompt_graph={"9": {"inputs": {"bcv_ab": {"svi_decode": "twice"}}}}, unique_id="9")


def test_the_pod_harness_resumes_an_i2v_run_from_its_saved_latent(core, tmp_path, monkeypatch):
    """The harness's route for resume_from_chunk, all through the node's bcv_ab: the earlier run saves its latent
    (save_latent) into ComfyUI's output folder, core's Load Latent reads it back ("latents/<name>.latent [output]")
    into the next run's continue_from, and that run samples only from chunk 1 on: its frames are the full run's
    from chunk 1's first new frame on."""
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))

    def bcv_ab(**switches):
        return {"prompt_graph": {"9": {"inputs": {"bcv_ab": switches}}}, "unique_id": "9"}

    image = torch.rand(1, HEIGHT, WIDTH, 3, generator=torch.Generator().manual_seed(1))  # both runs' start image
    full, *_ = run_i2v(keyframes=start_keys(image), **bcv_ab(save_latent="earlier"))
    assert (tmp_path / "latents" / "earlier.latent").is_file()
    latent = load_latent("latents/earlier.latent [output]")
    assert latent["samples"].shape == (1, 16, 5 + 3, 3, 4)
    core.calls.clear()
    resumed, *_ = run_i2v(keyframes=start_keys(image), continue_from=latent, **bcv_ab(resume_from_chunk=1))
    assert [call["noise_seed"] for call in core.of("SamplerCustom")] == [4, 4]  # chunk 1 only: its high and low pass
    assert torch.equal(resumed, full[17:])


@pytest.mark.parametrize("stamp, decoded", [(None, True), ("images", True), ("", False)])
def test_the_t2v_sampler_decodes_only_for_a_linked_images(core, stamp, decoded):
    images, latent = run_t2v(stamp)
    assert latent["samples"].shape == (1, 16, 5, 3, 4)
    assert len(core.of("VAEDecode")) == int(decoded)
    assert images.shape == (16 if decoded else 0, HEIGHT, WIDTH, 3)


def test_the_samplers_hand_their_widgets_on(core):
    run_i2v(duration=20 / 16, seed_mode="fixed", split_step=1, shift=3.0, denoise=0.5)
    calls = core.of("SamplerCustom")
    assert len(calls) == 4 and {call["noise_seed"] for call in calls} == {3}
    assert {call["model"][2] for call in calls} == {3.0}
    assert [len(call["sigmas"]) for call in calls[:2]] == [2, 4]
    assert core.of("BasicScheduler")[0]["denoise"] == 0.5
    latent = {"samples": torch.zeros(1, 16, 5, 3, 4)}
    before = len(core.of("VAEDecode"))
    images, *_ = run_i2v(keyframes={"fps": 16.0, "keys": []}, continue_from=latent, duration=21 / 16, conditioning="standard")
    # the clip decoded first (its frames open the video), then 4 new frames
    assert torch.equal(core.of("VAEDecode")[before]["samples"]["samples"], latent["samples"]) and images.shape[0] == 21
    _, t2v = run_t2v(seed=9, split_step=0, sigmas_override=torch.tensor([1.0, 0.5, 0.0]))
    (low,) = core.of("SamplerCustom")[-1:]
    assert low["model"][1] == "low" and low["noise_seed"] == 9 and low["sigmas"].tolist() == [1.0, 0.5, 0.0]


@pytest.mark.parametrize("run", [run_t2v, run_i2v])
def test_the_samplers_take_solver_carry_from_the_pod_harness_only(core, run):
    labels = []

    def labelled(**kwargs):
        labels.append(kwargs["sampler"].label)
        return (kwargs["latent_image"], kwargs["latent_image"])

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", labelled)
    run(sampler_name="wan_unipc", duration=1.0)
    carried = list(labels)
    labels.clear()
    run(sampler_name="wan_unipc", duration=1.0, prompt_graph={"9": {"inputs": {"bcv_ab": {"solver_carry": False}}}},
        unique_id="9")
    assert [label for label in carried if label.endswith("low")] and not [label for label in carried if "restarted" in label]
    assert [label.replace(" (solver restarted)", "") for label in labels] == carried
    assert all(label.endswith("low (solver restarted)") for label in labels if " low" in label)


def test_the_av_samplers_share_one_spec_per_shared_widget(core):
    """A widget the samplers share is one spec, the same object on each (the same name, meaning, default and
    tooltip): seed (of the first chunk), denoise, sigmas_override (one model, or two), and the S2V samplers' size."""
    from names import nodes

    s2v = {"width": wan.S2V_WIDTH, "height": wan.S2V_HEIGHT}
    shared = {
        wan.BCVWanT2VSampler: {"denoise": wan.DENOISE, "sigmas_override": wan.SIGMAS_OVERRIDE_MODELS},
        wan.BCVWanI2VLongVideoSampler: {"seed": wan.CHUNK_SEED, "denoise": wan.DENOISE,
                                        "sigmas_override": wan.SIGMAS_OVERRIDE_MODELS},
        nodes.BCVWanS2VLongVideoSampler: {"seed": wan.CHUNK_SEED, "denoise": wan.DENOISE,
                                          "sigmas_override": wan.SIGMAS_OVERRIDE_MODELS, **s2v},
        nodes.BCVCoInteractLongVideoSampler: {"seed": wan.CHUNK_SEED, "denoise": wan.DENOISE,
                                              "sigmas_override": wan.SIGMAS_OVERRIDE, **s2v},
    }
    for cls, widgets in shared.items():
        spec = cls.INPUT_TYPES()
        inputs = {**spec["required"], **spec["optional"]}
        assert {name: inputs[name] is widget for name, widget in widgets.items()} == dict.fromkeys(widgets, True), cls


REMOVED = {"BCVWanImageToVideo": "Wan Image To Video", "BCVWanSVIProConditioning": "Wan SVI Pro Conditioning",
           "BCVWanLongVideoSampler": "Wan Long Video Sampler", "BCVStandInApply": "Stand-In Apply"}


def test_the_removed_nodes_are_gone_from_the_registration_and_the_docs():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[3]
    assert not set(REMOVED) & set(wan.NODE_CLASS_MAPPINGS)
    assert not set(REMOVED.values()) & set(wan.NODE_DISPLAY_NAME_MAPPINGS.values())
    for path in [root / "README.md", root / "AGENTS.md", *sorted((root / "docs").glob("**/*.md"))]:
        text = path.read_text()
        assert not [key for key in REMOVED if key in text], path.name
    for name in ("README.md", "AGENTS.md", "docs/guide/wan.md", "docs/guide/stand-in.md", "docs/guide/models.md",
                 "docs/guide/unused-outputs.md", "docs/guide/video-nodes.md", "docs/process/conventions.md"):
        text = " ".join((root / name).read_text().split())  # a name wrapped over two lines too
        assert not [title for title in REMOVED.values() if title in text], name


# --- frame retiming ------------------------------------------------------------------------------------------------

def test_the_frame_nodes_retime_on_the_clock(core):
    core.mappings["FrameInterpolate"] = core.node(
        "FrameInterpolate", lambda interp_model, images, multiplier: (images.repeat_interleave(multiplier, 0)[:(images.shape[0] - 1) * multiplier + 1],))
    images = torch.rand(5, 8, 8, 3)
    rife = types.SimpleNamespace(model=None)  # not FILM: core's FrameInterpolate
    (out,) = wan.BCVFrameInterpolate().interpolate(rife, images, wan.make_clock(16.0, 3, 30.0))
    assert out.shape[0] == 13 and core.of("FrameInterpolate")[0]["multiplier"] == 3
    with pytest.raises(ValueError, match="Frame Interpolate"):
        wan.BCVFrameResample().resample(rife, images, wan.make_clock(16.0, 2, 30.0))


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
