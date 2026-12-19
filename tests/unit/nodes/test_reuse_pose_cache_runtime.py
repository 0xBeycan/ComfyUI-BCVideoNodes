"""The sampler's reused pose cache through ComfyUI's executor, in this process (the comfy_runtime fixture): prompts
validated and run by core's PromptExecutor under torch.inference_mode, as ComfyUI's prompt worker runs them, so the
cache's host buffers are made inside inference mode in one chunk and written again in the next.
BCVWanAnimate2LongVideoSampler samples a tiny Wan Animate 2 (core's WanAnimate2Model, random weights) behind core's
WanAnimate2Cache node (device cpu), three chunks (9, 9 and 5 frames: the last one of another length), 2 steps. The
sampler always swaps in its reusing cache there; the reference run keeps core's cache by stubbing the swap out.

- the images equal the run on core's cache bit for bit, at the default dtype, int8 and int4, and the sampler run
  again on the same executor (WanAnimate2Cache's output kept by the executor's cache) gives them again;
- the cache's buffers are pinned once per chunk length, not per chunk as core pins them, and every buffer is
  unpinned once by the end of each run;
- without a WanAnimate2Cache the node samples with no warning and pins nothing;
- a workflow that still sends the removed reuse_pose_cache widget runs as before (ComfyUI's executor drops an input
  the node does not declare).

Pinning is core's pin_memory, which pins nothing on the CPU: replaced by a record that says pinned (as in
tests/unit/models/test_wan_animate2_pose_cache.py).
"""

import logging

import comfy.ldm.wan.model_animate2 as core
import comfy.model_management as mm
import pytest
import torch

from _prompt import N
from sampler_fakes import ANIMATE2, CPU, FakeCLIPVision, IndexVAE, adapters, conditioning

SEEN = []  # the images Record got, per run
DIM, LAYERS = 64, 2


class RawVAE(IndexVAE):
    """IndexVAE's value-faithful encode (the pose video's frame indices reach the pose latents, so every chunk's
    differ); decoded unrounded, a frame the first 3 channels of its latent frame, so every bit the model made shows."""

    def decode(self, latent):
        frames = [0] + [1 + (f - 1) // 4 for f in range(1, (latent.shape[2] - 1) * 4 + 1)]
        pixels = latent[0, :3, frames].permute(1, 2, 3, 0)
        return pixels.repeat_interleave(8, 1).repeat_interleave(8, 2).unsqueeze(0)


class ViTHVision(FakeCLIPVision):
    """FakeCLIPVision whose hidden states have ViT-H's width, as the model's image embedding reads them."""

    def model(self, pixel_values, intermediate_output=None):
        states = pixel_values.mean() + torch.linspace(-1, 1, 4 * 1280).view(1, 4, 1280)
        return states, states, states, None


def tiny_model():
    """Core's Wan Animate 2 MODEL (its supported_models config and model_base class, under a ModelPatcher on the CPU)
    with a tiny WanAnimate2Model of seeded random weights."""
    import comfy.model_patcher
    import comfy.ops
    import comfy.supported_models

    config_cls = comfy.supported_models.WAN_Animate2
    model = config_cls(dict(config_cls.unet_config, disable_unet_model_creation=True)).get_model({})
    model.diffusion_model = core.WanAnimate2Model(in_dim=36, dim=DIM, ffn_dim=32, freq_dim=16, text_dim=8, out_dim=16,
                                                  num_heads=2, num_layers=LAYERS, device=CPU, dtype=torch.float32,
                                                  operations=comfy.ops.disable_weight_init)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.diffusion_model.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.05)
    return comfy.model_patcher.ModelPatcher(model, load_device=CPU, offload_device=CPU)


class TinyAnimate2:
    """The sampler's inputs: the tiny model, the VAE, the CLIP vision model, the prompts, the reference and a
    21-frame pose video whose frames carry their index."""

    RETURN_TYPES = ("MODEL", "VAE", "CLIP_VISION", "CONDITIONING", "CONDITIONING", "IMAGE", "IMAGE")
    FUNCTION = "make"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def make(self):
        pose = (torch.arange(21, dtype=torch.float32) / 21).view(-1, 1, 1, 1).expand(-1, 64, 32, 3).contiguous()
        return (tiny_model(), RawVAE(), ViTHVision(), conditioning(1.0), conditioning(), torch.full((1, 64, 32, 3), 0.5),
                pose)


class Record:
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = "record"
    CATEGORY = "testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    def record(self, images):
        SEEN.append(images.clone())
        return ()


class Pins:
    """core's pin_memory and unpin_memory replaced: every tensor pinned, each call recorded by data pointer."""

    def __init__(self, monkeypatch):
        self.pinned, self.unpinned = [], []
        monkeypatch.setattr(mm, "pin_memory", lambda tensor, evict_active=True: self.pinned.append(tensor.data_ptr()) or True)
        monkeypatch.setattr(mm, "unpin_memory", lambda tensor: self.unpinned.append(tensor.data_ptr()) or True)

    def take(self):
        """The pins and unpins since the last take."""
        out = (list(self.pinned), list(self.unpinned))
        self.pinned.clear()
        self.unpinned.clear()
        return out


@pytest.fixture
def run(comfy_runtime, monkeypatch):
    """Runs the prompt (with WanAnimate2Cache at `dtype`, or without it) on `executor`; -> the images it made."""
    import nodes

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestTinyAnimate2", TinyAnimate2)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestRecord", Record)
    SEEN.clear()

    def run(dtype="default", executor=None, total_frames=0, **widgets):
        model = ["1", 0]
        prompt = {"1": N("TestTinyAnimate2")}
        if dtype is not None:
            prompt["2"] = N("WanAnimate2Cache", model=["1", 0], device="cpu", dtype=dtype)
            model = ["2", 0]
        prompt["3"] = N(ANIMATE2, model=model, vae=["1", 1], clip_vision=["1", 2], positive=["1", 3], negative=["1", 4],
                        reference_image=["1", 5], pose_video=["1", 6], width=32, height=64, frames_per_chunk=9,
                        total_frames=total_frames, shift=5.0, sampler_name="euler", scheduler="simple", steps=2, denoise=1.0,
                        cfg=1.0, seed=7, seed_mode="increment", reference_image_strength=1.0, pose_strength=1.0,
                        pose_start_percent=0.0, pose_end_percent=1.0, attn_log_scale=-1.3, last_chunk="fit",
                        tail_padding="last_frame", **widgets)
        prompt["4"] = N("TestRecord", images=["3", 0])
        executor, valid = comfy_runtime.run(prompt, executor)
        assert valid[0], valid
        assert executor.success, executor.status_messages
        return SEEN[-1], executor

    return run


@pytest.mark.parametrize("dtype", ["default", "int8", "int4"])
def test_the_images_are_cores_bit_for_bit_and_every_buffer_is_unpinned_by_the_end(run, monkeypatch, dtype):
    pins = Pins(monkeypatch)
    with pytest.MonkeyPatch.context() as core:  # the reference: the sampler's swap stubbed out, core's cache kept
        core.setattr(adapters.WanAnimate2Adapter, "_reusing_cache", lambda self, patched, options: None)
        theirs, _ = run(dtype)
    core_pinned, core_unpinned = pins.take()
    ours, executor = run(dtype)
    pinned, unpinned = pins.take()
    again, _ = run(dtype, executor, total_frames=21)  # the sampler again, on WanAnimate2Cache's output the executor kept
    pinned_again, unpinned_again = pins.take()

    assert theirs.shape[0] == 21
    assert torch.equal(ours, theirs) and torch.equal(again, theirs)
    assert len(core_pinned) == 3 * LAYERS  # core: every block again every chunk (its scales stay pageable)
    per_block = 1 if dtype == "default" else 2  # int8 / int4: the data and its scale, both pinned here
    assert len(pinned) == len(pinned_again) == 2 * LAYERS * per_block  # here: once per chunk length (9, 9, 5 frames)
    assert sorted(unpinned) == sorted(pinned) and sorted(unpinned_again) == sorted(pinned_again)
    assert sorted(core_unpinned) == sorted(core_pinned)


def test_without_a_cache_it_samples_with_no_warning(run, monkeypatch, caplog):
    pins = Pins(monkeypatch)
    images, _ = run(None)
    assert images.shape[0] == 21
    assert pins.take() == ([], [])
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and ANIMATE2 in r.getMessage()]


def test_a_workflow_sending_the_removed_reuse_pose_cache_widget_runs_as_before(run):
    images, _ = run()
    for value in (False, True):
        assert torch.equal(run(reuse_pose_cache=value)[0], images)
