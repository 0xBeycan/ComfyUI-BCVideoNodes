"""WanAnimate Preprocess's experimental face_crop through ComfyUI's executor, in this process (the comfy_runtime
fixture): the prompt validated and run by core's PromptExecutor under torch.inference_mode, as POST /prompt runs it,
so the node gets what ComfyUI hands it (inference tensors, an unchanged upstream output as the same object).

- off (the default): every other output as without it, face_reference holds 0 images, and no pose runs on
  reference_source, connected or not;
- on: face_reference is one close-up at the frames' size, the face box centred, reference_source's own pixels
  around it (the background kept), as pipelines.face.face_reference cuts it around the face Pose Detection finds;
- errors: on without reference_source (before any pose or track), and on a reference_source with no person;
- reuse: a later step's widget runs neither the face's pose nor the close-up again; face_crop_upscale cuts a new
  close-up from the kept face box and runs no pose and no track on the driving frames; pose_model and a new
  reference_source find the face again;
- the Wan Animate sampler with face_reference linked: off, its run is the run without the link; on, the close-up is
  one more reference latent frame in every chunk.

Fake models (pose_fakes' detector and pose model, the fake SAM 3.1 track, sampler_fakes' scripted Wan Animate
model), synthetic frames.
"""
import copy
import importlib

import numpy as np
import pytest
import torch

from _prompt import N, node_class
from names import Names, refs
from pose_fakes import FakeDetector, FakePose, loader
from sampler_fakes import ANIMATE1, Calls, FakeCLIPVision, FakeVAE, animate_like_model, conditioning
from test_nodes_wiring import same

wa = Names("wa", {
    **refs("pipelines.face", "face_reference"),
    **refs("nodes.face", "reference_face_box"),
    **refs("models.common.animate", "WHILE_SAMPLING", "HOOKS_WHILE_SAMPLING"),
})

PRE = "BCVWanAnimatePreprocess"
SOURCE = "BCVTestFaceSource"
MODELS = "BCVTestAnimateModels"
# the source: larger than the fake detector's person box (30..90 x 20..140)
SOURCE_W, SOURCE_H = 150, 200
# 4 driving frames of 120 x 160 (the generation size), red: the fake track (FakeSAM3) finds red above 0.5
BASE = {"1": N("EmptyImage", width=120, height=160, batch_size=4, color=0xE61A1A),
        "3": N(PRE, images=["1", 0], body_stick_width=-1, hand_stick_width=-1, draw_head=True, draw_threshold=0.5,
               face_padding=8, mode="prompt_pose", prompt="person", pose_model="ViTPose-H", grow=10, block_size=32),
        "4": N("PreviewAny", source=["3", 5])}
FACE_REUSED = "WanAnimate Preprocess: face close-up reused (inputs unchanged)"


class FaceSource:
    """reference_source as one prompt node: SOURCE_W x SOURCE_H, red the column (x / (SOURCE_W - 1)), green the row,
    blue `seed` / 10, so a pixel of the close-up tells where on the source it came from."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seed": ("INT", {"default": 0, "min": 0, "max": 9})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "testing"

    def load(self, seed):
        x = torch.linspace(0, 1, SOURCE_W).view(1, 1, -1).expand(1, SOURCE_H, -1)
        y = torch.linspace(0, 1, SOURCE_H).view(1, -1, 1).expand(1, -1, SOURCE_W)
        return (torch.stack((x, y, torch.full_like(x, seed / 10)), dim=-1).contiguous(),)


class Models:
    """The sampler's models and inputs as one prompt node: sampler_fakes' scripted Wan Animate model with core's
    after_patch_embedding (the extra reference's patch replaces it), conditioning, FakeVAE, FakeCLIPVision, a
    random reference and 17 pose frames of 64 x 32."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "VAE", "CLIP_VISION", "IMAGE", "IMAGE")
    FUNCTION = "load"
    CATEGORY = "testing"

    def load(self):
        pose = torch.arange(17, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 64, 32, 3).contiguous()
        reference = torch.rand(1, 64, 32, 3, generator=torch.Generator().manual_seed(5))
        return (animate_like_model(pose_frame=2), conditioning(1.0), conditioning(), FakeVAE(), FakeCLIPVision(),
                reference, pose)


@pytest.fixture
def runs(fake_models, monkeypatch):
    """The test nodes in ComfyUI's registry, and the runs: {"pose": the frame shape of each pose estimate (the
    driving frames' (4, 160, 120), reference_source's (1, 200, 150)), "track": FakeSAM3.calls}."""
    import nodes

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, SOURCE, FaceSource)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, MODELS, Models)
    shapes = []

    def recorded(detect, images):
        def call(*args, **kwargs):
            shapes.append(tuple(args[images].shape[:3]))
            return detect(*args, **kwargs)
        return call

    # ViTPose-H's estimate (pose.detect(detector, model, images, ...)) and Sapiens2's (sapiens2_pose.detect(images, ...))
    for module, images in (("pose", 2), ("sapiens2_pose", 0)):
        pipeline = importlib.import_module(f"bcvideonodes.pipelines.{module}")
        monkeypatch.setattr(pipeline, "detect", recorded(pipeline.detect, images))
    return {"pose": shapes, "track": fake_models.calls}


DRIVING, ON_SOURCE = (4, 160, 120), (1, SOURCE_H, SOURCE_W)


def counts(runs):
    """(pose estimates on the driving frames, on reference_source, tracks)."""
    return runs["pose"].count(DRIVING), runs["pose"].count(ON_SOURCE), len(runs["track"])


def run(runtime, ex, prompt, ok=True):
    ex, valid = runtime.run(copy.deepcopy(prompt), ex, {"client_id": "test"})
    assert valid[0], valid[1]
    errors = [m for m in ex.status_messages if m[0] == "execution_error"]
    assert ex.success == ok, errors
    return ex if ok else errors[0][1]["exception_message"]


def outputs(ex, node="3"):
    return [value[0] for value in ex.caches.outputs.get_local(node).outputs]


def face_crop(base=None, /, source=True, **inputs):
    """`base` (BASE by default) with reference_source linked to FaceSource (seed 0) when `source`, and WanAnimate
    Preprocess's `inputs` set."""
    prompt = copy.deepcopy(base or BASE)
    if source:
        prompt["5"] = N(SOURCE, seed=0)
        prompt["3"]["inputs"]["reference_source"] = ["5", 0]
    prompt["3"]["inputs"].update(inputs)
    return prompt


def expected_close_up(factor=2, pose_model="ViTPose-H"):
    """What face_crop on gives, the shared steps called directly: the face box of Pose Detection (its defaults) on
    the source, the close-up cut around it at the frames' size."""
    source = FaceSource().load(0)[0]
    return wa.face_reference(source, wa.reference_face_box(source, pose_model), 120, 160, factor)[0]


# --- off ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("prompt", [face_crop(source=False), face_crop(face_crop="off", face_crop_upscale=4)],
                         ids=["unconnected", "source connected"])
def test_off_leaves_every_output_as_before_and_runs_no_pose_on_the_source(comfy_runtime, runs, prompt):
    plain = outputs(run(comfy_runtime, comfy_runtime.executor(), BASE))
    off = outputs(run(comfy_runtime, comfy_runtime.executor(), prompt))
    names = node_class(PRE).RETURN_NAMES
    assert names[-1] == "face_reference" and len(off) == len(names)
    for name, a, b in zip(names[:-1], off, plain):
        assert same(a, b), name
    assert off[-1].shape == (0, 160, 120, 3)
    assert counts(runs)[1] == 0


# --- on -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("factor", [2, 3])
def test_on_is_a_close_up_at_the_generation_size_with_the_face_centred_and_its_background(comfy_runtime, runs, factor):
    plain = outputs(run(comfy_runtime, comfy_runtime.executor(), BASE))
    out = outputs(run(comfy_runtime, comfy_runtime.executor(), face_crop(face_crop="on", face_crop_upscale=factor)))
    close_up = out[-1]
    # one pose on the source, the driving frames' pose and track as without face_crop (counted before the direct
    # calls below)
    assert counts(runs) == (2, 1, 2)
    assert close_up.shape == (1, 160, 120, 3)
    for name, a, b in zip(node_class(PRE).RETURN_NAMES[:-1], out, plain):
        assert same(a, b), name
    assert torch.equal(close_up, expected_close_up(factor))
    # the face box's centre column on the source is the close-up's middle column (red is the source's column)
    x1, _, x2, _ = wa.reference_face_box(FaceSource().load(0)[0], "ViTPose-H")
    middle = float(close_up[0, :, 59:61, 0].mean()) * (SOURCE_W - 1)
    assert abs(middle - (x1 + x2) / 2) <= 1.5
    # reference_source's own pixels around the character, nothing painted black
    assert bool((close_up[0].sum(-1) > 0).all())


def test_on_without_reference_source_is_an_error_before_any_model_runs(comfy_runtime, runs):
    message = run(comfy_runtime, comfy_runtime.executor(), face_crop(source=False, face_crop="on"), ok=False)
    assert "face_crop is on but reference_source is not connected" in message
    assert counts(runs) == (0, 0, 0)


def test_on_a_source_without_a_person_is_an_error(comfy_runtime, runs, monkeypatch):
    class NoPersonOnTheSource(FakeDetector):
        def __call__(self, img, shape):
            height, width = shape[0]
            if (height, width) == (SOURCE_H, SOURCE_W):
                return [[{"bbox": np.array([0.0, 0.0, 1.0 * width, 1.0 * height, -1.0]), "track_id": -1}]]
            return super().__call__(img, shape)

    monkeypatch.setattr(loader, "load_pose_models",
                        lambda detector=True: (NoPersonOnTheSource() if detector else None, FakePose()))
    message = run(comfy_runtime, comfy_runtime.executor(), face_crop(face_crop="on"), ok=False)
    assert "Pose Detection found no person on reference_source" in message


# --- reuse ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
@pytest.mark.parametrize("change", [{"grow": 3}, {"block_size": 16}, {"body_stick_width": 3}, {"draw_head": False},
                                    {"face_padding": 16}, {"draw_threshold": 0.7}])
def test_a_later_step_s_widget_reuses_the_close_up(comfy_runtime, runs, caplog, kind, change):
    caplog.set_level("INFO")
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), face_crop(face_crop="on"))
    before = outputs(ex)[-1]
    poses = counts(runs)[:2]
    ex = run(comfy_runtime, ex, face_crop(face_crop="on", **change))
    assert counts(runs)[:2] == poses  # neither the driving frames' pose nor the source's
    assert FACE_REUSED in caplog.text
    assert outputs(ex)[-1] is before
    assert torch.equal(before, expected_close_up())


@pytest.mark.parametrize("kind", ["CLASSIC", "LRU"])
def test_face_crop_upscale_cuts_a_new_close_up_from_the_kept_face_box_alone(comfy_runtime, runs, kind):
    ex = run(comfy_runtime, comfy_runtime.executor(kind, lru=10 if kind == "LRU" else 0), face_crop(face_crop="on"))
    assert counts(runs) == (1, 1, 1)
    ex = run(comfy_runtime, ex, face_crop(face_crop="on", face_crop_upscale=3))
    assert counts(runs) == (1, 1, 1)  # no pose on the driving frames or the source, no track
    assert torch.equal(outputs(ex)[-1], expected_close_up(3))


def test_turning_face_crop_on_runs_no_pose_or_track_on_the_driving_frames_again(comfy_runtime, runs):
    ex = run(comfy_runtime, comfy_runtime.executor(), face_crop(face_crop="off"))
    ex = run(comfy_runtime, ex, face_crop(face_crop="on"))
    assert counts(runs) == (1, 1, 1)
    assert torch.equal(outputs(ex)[-1], expected_close_up())


@pytest.mark.parametrize("change, source_poses", [({"pose_model": "Sapiens2 0.4b bf16"}, 2), ("seed", 2)],
                         ids=["pose_model", "a new reference_source"])
def test_an_input_that_decides_the_face_box_finds_the_face_again(comfy_runtime, runs, monkeypatch, change, source_poses):
    from sapiens2_fakes import FakeSapiens2, sapiens2

    monkeypatch.setattr(sapiens2, "load_pose_estimator", lambda name: FakeSapiens2())
    ex = run(comfy_runtime, comfy_runtime.executor(), face_crop(face_crop="on"))
    prompt = face_crop(face_crop="on", **({} if change == "seed" else change))
    if change == "seed":
        prompt["5"]["inputs"]["seed"] = 1
    run(comfy_runtime, ex, prompt)
    assert counts(runs)[1] == source_poses


# --- the sampler with face_reference linked -------------------------------------------------------------------------

def with_sampler(prompt, linked=True):
    """`prompt` with the Wan Animate sampler on Models' outputs, its extra_reference_images WanAnimate Preprocess's
    face_reference when `linked` (extra_reference_start first_chunk: the run is one chunk), its frame_count into
    Preview Any."""
    prompt = copy.deepcopy(prompt)
    prompt["6"] = N(MODELS)
    prompt["7"] = N(ANIMATE1, model=["6", 0], positive=["6", 1], negative=["6", 2], vae=["6", 3], clip_vision=["6", 4],
                    reference_image=["6", 5], pose_video=["6", 6], width=32, height=64, frames_per_chunk=17,
                    total_frames=17, shift=5.0, sampler_name="lcm", scheduler="simple", steps=2, denoise=1.0, cfg=1.0,
                    seed=7, seed_mode="increment", continue_motion_max_frames=5, last_chunk="fit",
                    tail_padding="last_frame")
    if linked:
        prompt["7"]["inputs"]["extra_reference_images"] = ["3", len(node_class(PRE).RETURN_NAMES) - 1]
        prompt["7"]["inputs"]["extra_reference_start"] = "first_chunk"
    prompt["8"] = N("PreviewAny", source=["7", 1])
    return prompt


def sampled():
    """Each sampled chunk's positive concat latent and mask, and whether the extra reference's patch is on its model."""
    return [(call["positive"][0][1]["concat_latent_image"], call["positive"][0][1]["concat_mask"],
             wa.WHILE_SAMPLING in call["model"].wrappers.get("sampler_sample", {})) for call in Calls.sampler]


def test_the_sampler_with_face_reference_linked(comfy_runtime, runs, node_module):
    run(comfy_runtime, comfy_runtime.executor(), with_sampler(face_crop(face_crop="off"), linked=False))
    unlinked = sampled()
    Calls.sampler.clear()
    run(comfy_runtime, comfy_runtime.executor(), with_sampler(face_crop(face_crop="off")))
    off = sampled()
    Calls.sampler.clear()
    run(comfy_runtime, comfy_runtime.executor(), with_sampler(face_crop(face_crop="on")))
    on = sampled()

    # off: the run without the link, bit for bit, nothing patched
    assert len(unlinked) == len(off) == len(on) == 1
    for (latent, mask, patched), (latent_off, mask_off, patched_off) in zip(unlinked, off):
        assert torch.equal(latent, latent_off) and torch.equal(mask, mask_off) and not patched and not patched_off
    # on: one more reference latent frame in front, known, and the patch on the run's model
    (latent, mask, patched), = unlinked
    (latent_on, mask_on, patched_on), = on
    assert latent_on.shape[2] == latent.shape[2] + 1 and torch.equal(latent_on[:, :, 1:], latent)
    assert torch.all(mask_on[:, :, :2] == 0) and torch.equal(mask_on[:, :, 1:], mask)
    assert patched_on


def test_the_sampler_with_face_reference_values_scaled(comfy_runtime, runs, node_module):
    run(comfy_runtime, comfy_runtime.executor(), with_sampler(face_crop(face_crop="on")))
    full = sampled()
    Calls.sampler.clear()
    prompt = with_sampler(face_crop(face_crop="on"))
    prompt["7"]["inputs"]["extra_reference_strength"] = 0.5
    ex = run(comfy_runtime, comfy_runtime.executor(), prompt)
    assert outputs(ex, "7")[1] == 17

    # one sampling call, as at full strength: the same conditioning, the close-up in front; the values' hooks on
    (latent, mask, patched), = sampled()
    (call,) = Calls.sampler
    (latent_full, mask_full, _), = full
    assert torch.equal(latent, latent_full) and torch.equal(mask, mask_full) and patched
    assert wa.HOOKS_WHILE_SAMPLING in call["model"].wrappers.get("sampler_sample", {})
