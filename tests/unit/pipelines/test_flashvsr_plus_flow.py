"""FlashVSR+ Upscale's flow (pipelines/flashvsr_plus.py): the output size and canvas, the model timeline against the
official expansion written out, the repeats' merge and the colour correction against their formulas, the sink's
writes, the memory plan and the RAM check, and the whole run on tiny random models (its output, its dtypes, the
latents it keeps).

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_flashvsr_plus_flow.py
"""
import math
import types

import pytest
import torch

from flashvsr_plus_fakes import fvsr, tiny_models

GIB = 1 << 30


# --- sizes and timeline ----------------------------------------------------------------------------

@pytest.mark.parametrize("height, width, target, out, canvas", [
    (720, 1280, "1440p (QHD)", (1440, 2560), (1536, 2560)),
    (1280, 720, "1440p (QHD)", (2560, 1440), (2560, 1536)),
    (720, 1280, "2160p (4K UHD)", (2160, 3840), (2176, 3840)),
    (480, 854, "1080p (Full HD)", (1080, 1922), (1152, 2048)),  # 854 * 2.25 = 1921.5 -> even 1922
])
def test_the_output_has_the_targets_short_side_and_the_clips_aspect(height, width, target, out, canvas):
    assert fvsr.geometry(height, width, target) == fvsr.Geometry(out, canvas)


def test_a_target_not_above_the_clip_stops():
    with pytest.raises(ValueError, match="not above the clip's 1280x720"):
        fvsr.geometry(720, 1280, "720p (HD)")


@pytest.mark.parametrize("frames, compression, head, repeat, effective, chunks", [
    (5, 4, [0, 1, 2, 3, 4], 1, 5, 1),
    (3, 2, [0, 1, 1, 2, 2], 2, 3, 1),
    (2, 1, [0, 1, 1, 1, 1], 4, 2, 1),
    (17, 4, list(range(17)), 1, 17, 2),  # 5 latent frames: two chunks
    (18, 4, list(range(18)) + [17, 17, 17], 1, 21, 2),  # padded to 1 + 4k frames by the last
])
def test_the_timeline_repeats_and_pads_as_the_official_expansion(frames, compression, head, repeat, effective, chunks):
    tl = fvsr.timeline(frames, compression)
    assert tl.sources[:len(head)] == head
    assert (tl.repeat, tl.effective, tl.chunks) == (repeat, effective, chunks)
    assert len(tl.sources) == 1 + 16 * chunks and set(tl.sources[len(head):]) <= {frames - 1}


def test_a_model_frame_maps_to_the_frame_it_repeats():
    assert [fvsr.effective_frame(m, 2) for m in range(6)] == [0, 1, 1, 2, 2, 3]
    assert [fvsr.effective_frame(m, 1) for m in range(4)] == [0, 1, 2, 3]


def test_the_decoder_reads_four_frames_per_latent_after_the_first():
    assert fvsr._decoder_frames(0, 4) == (0, 13)
    assert fvsr._decoder_frames(4, 4) == (13, 16)
    assert fvsr._decoder_frames(2, 1) == (5, 4)


# --- the post-processing ---------------------------------------------------------------------------

def test_gaussian_merge_is_the_weighted_mean_of_the_repeats():
    frames = torch.arange(8, dtype=torch.float32).view(8, 1, 1, 1).expand(8, 3, 2, 2)
    weights = [math.exp(-0.5 * ((p - 1.5) / 1.0) ** 2) for p in range(4)]
    expected = [sum(w * (4 * g + p) for p, w in enumerate(weights)) / sum(weights) for g in range(2)]
    merged = fvsr.merge_repeats(frames, 4, "gaussian", 1.0)
    torch.testing.assert_close(merged[:, 0, 0, 0], torch.tensor(expected))
    assert torch.equal(fvsr.merge_repeats(frames, 4, "first", 1.0)[:, 0, 0, 0], torch.tensor([0.0, 4.0]))
    assert fvsr.merge_repeats(frames, 1, "gaussian", 1.0) is frames


def test_colour_correction_puts_the_frames_detail_on_the_references_colour():
    detail = torch.zeros(1, 3, 64, 64)
    detail[..., 32, 32] = 0.2
    frames = 0.3 + detail
    reference = torch.full((1, 3, 64, 64), 0.6)
    corrected = fvsr.color_correct(frames, reference, 5)
    assert abs(corrected[..., :8, :8].mean().item() - 0.6) < 1e-3   # flat areas take the reference
    assert corrected[..., 32, 32].mean() > corrected[..., 0, 0].mean() + 0.1  # the detail stays
    assert corrected.min() >= 0 and corrected.max() <= 1


def test_the_sink_merges_across_calls_crops_and_drops_the_padding():
    tl = fvsr.Timeline(sources=[], repeat=2, effective=3, chunks=1)
    geo = fvsr.Geometry((2, 3), (4, 4))
    output = torch.zeros(2, 2, 3, 3)
    sink = fvsr.Sink(output, geo, tl, {"color_correction": False, "temporal_merge": "first",
                                       "temporal_gaussian_sigma": 1.0})
    frames = torch.arange(6, dtype=torch.float32).view(6, 1, 1, 1).expand(6, 3, 4, 4) / 10
    sink.add(frames[:2], frames[:2])   # model frames 0 and 1: frame 0 written, 1 waits for its repeat
    assert torch.equal(output[0], torch.zeros(2, 3, 3))
    sink.add(frames[2:], frames[2:])   # model frames 2..5: groups (1, 2) and (3, 4) -> frames 1, 2 (dropped)
    assert torch.allclose(output[:, 0, 0, 0], torch.tensor([0.0, 0.1]))


# --- the memory plan -------------------------------------------------------------------------------

def test_the_plan_keeps_the_caches_on_the_gpu_when_they_fit():
    geo = fvsr.geometry(720, 1280, "1440p (QHD)")
    plan = fvsr.plan(geo, fvsr.TURBO_SLIDING_LAYERS, 40 * GIB, "tiny")
    assert plan.offload == frozenset() and not plan.decoder_parallel  # 1440p frames: one at a time


def test_the_decoder_runs_parallel_only_on_small_frames_that_fit():
    small = fvsr.geometry(360, 640, "720p (HD)")
    assert fvsr.plan(small, fvsr.TURBO_SLIDING_LAYERS, 40 * GIB, "tiny").decoder_parallel
    assert not fvsr.plan(small, fvsr.TURBO_SLIDING_LAYERS, 2 * GIB, "tiny").decoder_parallel
    assert not fvsr.plan(small, fvsr.TURBO_SLIDING_LAYERS, 40 * GIB, "vae").decoder_parallel


def test_the_plan_moves_the_full_layers_then_every_layer_to_host_memory():
    geo = fvsr.geometry(720, 1280, "2160p (4K UHD)")
    turbo = fvsr.plan(geo, fvsr.TURBO_SLIDING_LAYERS, 31 * GIB, "tiny")
    assert turbo.offload == frozenset({0, 6, 12, 18, 24}) and "host memory" in turbo.reason
    # an RTX 5090 (about 26 GiB free beside the weights): the decoder's 4K chunk beside the local layers' caches does
    # not fit either [MEASURED: full layers only ran out of VRAM at 2160p]
    assert fvsr.plan(geo, fvsr.TURBO_SLIDING_LAYERS, 26 * GIB, "tiny").offload == frozenset(range(30))
    base = fvsr.plan(geo, frozenset(), 26 * GIB, "tiny")
    assert base.offload == frozenset(range(30))
    starved = fvsr.plan(geo, fvsr.TURBO_SLIDING_LAYERS, 10 * GIB, "tiny")
    assert starved.offload == frozenset(range(30)) and not starved.decoder_parallel


def test_the_wan_vae_stops_before_the_run_where_its_frame_does_not_fit():
    full_hd = fvsr.geometry(720, 1280, "1080p (Full HD)")
    assert fvsr.plan(full_hd, fvsr.TURBO_SLIDING_LAYERS, 30 * GIB, "vae").offload == frozenset()
    with pytest.raises(ValueError, match="Wan 2.1 VAE decoder needs about .* Use the tiny decoder"):
        fvsr.plan(fvsr.geometry(720, 1280, "1440p (QHD)"), fvsr.TURBO_SLIDING_LAYERS, 30 * GIB, "vae")


def test_the_plan_without_cuda_figures_offloads_nothing():
    plan = fvsr.plan(fvsr.geometry(64, 64, "720p (HD)"), frozenset(), None, "tiny")
    assert plan.offload == frozenset()


def test_the_cache_of_a_full_layer_is_three_windows_of_tokens():
    geo = fvsr.Geometry((128, 256), (128, 256))
    caches = fvsr.cache_bytes(geo, fvsr.TURBO_SLIDING_LAYERS, 30)
    window = 2 * (1 * 2) * 128 * 1536 * 2  # K and V of 2 spatial windows of 128 tokens, bf16
    assert caches[0] == 3 * window and caches[1] == window


def test_the_ram_check_stops_a_run_that_would_not_fit(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=10 * GIB))
    fvsr.host_check(4 * GIB, 4 * GIB)
    with pytest.raises(MemoryError, match="needs about 12.0 GiB of RAM"):
        fvsr.host_check(8 * GIB, 4 * GIB)


# --- the whole run ---------------------------------------------------------------------------------

@pytest.fixture
def models(monkeypatch):
    dit, decoder = tiny_models()
    monkeypatch.setattr(fvsr, "load_dit", lambda mode: dit)
    monkeypatch.setattr(fvsr, "load_decoder", lambda kind: decoder)
    monkeypatch.setitem(fvsr.TARGETS, "tiny", 128)
    return dit, decoder


def clip(frames, dtype=torch.float32):
    """Frames of 8-bit levels, as Load Video gives them."""
    generator = torch.Generator().manual_seed(7)
    return (torch.rand(frames, 64, 112, 3, generator=generator) * 255).round().div(255).to(dtype)


@pytest.mark.parametrize("compression", ["4: standard", "2: large motion (~2x time)"])
def test_a_run_upscales_every_frame_into_one_output(models, compression):
    images = clip(19)
    with torch.inference_mode():
        out = fvsr.upscale(images, "turbo", "tiny", compression, "tiny", True, 5, 1)
    assert out.shape == (19, 128, 224, 3) and out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1 and out.std() > 0


def test_a_half_clip_gives_a_half_output_with_the_same_frames_as_float32(models):
    with torch.inference_mode():
        half = fvsr.upscale(clip(5, torch.float16), "turbo", "tiny", "4: standard", "tiny", False, 5, 1)
        full = fvsr.upscale(clip(5), "turbo", "tiny", "4: standard", "tiny", False, 5, 1)
    assert half.dtype == torch.float16
    torch.testing.assert_close(half.float(), full, rtol=0, atol=1e-3)


@pytest.fixture
def short_gpu(monkeypatch, caplog):
    """A GPU where other models ComfyUI keeps hold VRAM the run needs: the free figure reads 1 GiB until
    model management's free_memory is called, then 400 GiB; the free_memory calls recorded."""
    import comfy.model_management as mm

    calls = []
    monkeypatch.setattr(mm, "free_memory", lambda memory_required, device, keep_loaded=(), **kwargs: calls.append(
        (memory_required, device, {loaded.model for loaded in keep_loaded}, kwargs)) or [])
    monkeypatch.setattr(fvsr, "_free_bytes", lambda device, patchers: (400 if calls else 1) * GIB)
    caplog.set_level("INFO")
    return calls


def test_other_models_are_freed_until_the_runs_whole_need_fits(models, short_gpu, caplog):
    dit, decoder = models
    with torch.inference_mode():
        fvsr.upscale(clip(5), "turbo", "tiny", "4: standard", "tiny", False, 5, 1)
    need = fvsr.run_bytes(fvsr.geometry(64, 112, "tiny"), dit.module.sliding, "tiny")
    weights = dit.patcher.model_size() + decoder.patcher.model_size()
    assert short_gpu == [(need / fvsr.HEADROOM + fvsr.DYNAMIC_VRAM_RESERVE + weights, torch.device("cpu"),
                          {decoder.patcher, dit.patcher}, {})]
    assert "the caches fit the GPU" in caplog.text  # the plan read the figure after the models were freed


def test_the_latent_reuse_frees_what_the_decoder_alone_needs(models, short_gpu):
    from bcvideonodes.nodes.common import LastResult

    dit, decoder = models
    images, kept = clip(5), LastResult()
    with torch.inference_mode():
        fvsr.upscale(images, "turbo", "tiny", "4: standard", "tiny", False, 5, 1, kept=kept)
        short_gpu.clear()
        fvsr.upscale(images, "turbo", "tiny", "4: standard", "tiny", False, 5, 1, kept=kept)
    need = fvsr.run_bytes(fvsr.geometry(64, 112, "tiny"), None, "tiny")
    assert need < fvsr.run_bytes(fvsr.geometry(64, 112, "tiny"), dit.module.sliding, "tiny")
    assert short_gpu == [(need / fvsr.HEADROOM + fvsr.DYNAMIC_VRAM_RESERVE + decoder.patcher.model_size(),
                          torch.device("cpu"), {decoder.patcher}, {})]


def test_nothing_is_freed_when_the_run_fits(models, monkeypatch):
    import comfy.model_management as mm

    calls = []
    monkeypatch.setattr(mm, "free_memory", lambda *args, **kwargs: calls.append(args) or [])
    monkeypatch.setattr(fvsr, "_free_bytes", lambda device, patchers: 400 * GIB)
    with torch.inference_mode():
        fvsr.upscale(clip(5), "turbo", "tiny", "4: standard", "tiny", False, 5, 1)
    assert calls == []


def test_the_kept_latents_give_a_fresh_runs_output(models):
    from bcvideonodes.nodes.common import LastResult

    images = clip(9)
    kept = LastResult()
    with torch.inference_mode():
        first = fvsr.upscale(images, "turbo", "tiny", "4: standard", "tiny", True, 5, 3, kept=kept)
        reused = fvsr.upscale(images, "turbo", "tiny", "4: standard", "tiny", True, 5, 3, kept=kept)
    assert torch.equal(first, reused)
    assert kept.reused(images, ("turbo", "tiny", "4: standard", 3)) is not None
    assert kept.reused(images, ("turbo", "tiny", "4: standard", 4)) is None
