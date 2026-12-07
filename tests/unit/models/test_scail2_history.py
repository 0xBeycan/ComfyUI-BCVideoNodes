"""SCAIL-2's history frames as official SCAIL-2 feeds them (zai-org/SCAIL-2 wan/scail.py,
wan-scail2 branch): on every chained chunk the model gets the encoded previous frames clean at
every step, and the 4 mask channels of the video tokens 1 on those latent frames, 0 elsewhere.

The loop runs core's real WanSCAILToVideo and SamplerCustom on the scripted SCAIL-2 MODEL
(sampler_fakes.scripted_model): core's sampler calls the model's apply_model at every sigma (cfg 1:
the cond alone, one batch), whose APPLY_MODEL wrappers hand the call on to _apply_model, which feeds
the diffusion model. Both are wrapped to record, per chunk and sigma, what the wrappers were handed
and what reached the model.
"""

import comfy.latent_formats
import comfy.model_base
import pytest
import torch

from sampler_fakes import SCAIL2, Calls, IndexVAE, run, scripted_model, wrap_core

SIGMAS = 6  # run()'s steps: the model calls per chunk
LATENT_FRAMES, LATENT_H, LATENT_W = 21, 8, 4  # an 81-frame chunk of run()'s 64 x 32 frames


@pytest.fixture
def history(aligned, monkeypatch):
    """(the sampler Names, views): per chunk, per model call, what the APPLY_MODEL wrappers were handed
    ("x", "x_before" its copy, "c_concat") and what reached the model ("seen_x", "seen_c")."""
    views = []
    apply_model, inner = comfy.model_base.BaseModel.apply_model, comfy.model_base.BaseModel._apply_model

    def sample(call, **handed):
        views.append([])
        return call(**handed)

    def handed(self, x, t, c_concat=None, *args, **kwargs):
        views[-1].append({"x": x, "x_before": x.clone(), "c_concat": c_concat})
        return apply_model(self, x, t, c_concat, *args, **kwargs)

    def reached(self, x, t, c_concat=None, *args, **kwargs):
        views[-1][-1].update(seen_x=x, seen_c=c_concat)
        return inner(self, x, t, c_concat, *args, **kwargs)

    wrap_core(monkeypatch, "SamplerCustom", sample)
    monkeypatch.setattr(comfy.model_base.BaseModel, "apply_model", handed)
    monkeypatch.setattr(comfy.model_base.BaseModel, "_apply_model", reached)
    return aligned, views


def clean_history(values):
    """The history latent the model must see, written out: IndexVAE puts pixel frame 0 in channel
    0 of latent frame 0 and frame 4k - 3 + j in channel j of latent frame k, everything else 0;
    then in the sampling space (Wan 2.1's latent format, the scripted SCAIL-2 model's)."""
    latent = torch.zeros(1, 16, (len(values) - 1) // 4 + 1, LATENT_H, LATENT_W)
    latent[0, 0, 0] = values[0]
    for f, value in enumerate(values[1:], start=1):
        latent[0, (f - 1) % 4, (f - 1) // 4 + 1] = value
    return comfy.latent_formats.Wan21().process_in(latent)


# previous_frame_count -> (the run's frames: two chunks, the previous frames' driving frames, their latent frames)
HISTORY = {5: (157, [76.0, 77.0, 78.0, 79.0, 80.0], 2), 1: (161, [80.0], 1)}


@pytest.mark.parametrize("previous_frame_count", [5, 1])
def test_the_model_sees_the_clean_history_and_its_mask_at_every_sigma(history, previous_frame_count):
    module, views = history
    frames, values, known = HISTORY[previous_frame_count]
    images, count, plan = run(module, pose_frames=frames, node=SCAIL2, vae=IndexVAE(), previous_frame_count=previous_frame_count)
    assert [c["previous"] for c in Calls.animate] == [None, previous_frame_count]
    chunk = views[1]
    assert len(chunk) == SIGMAS
    mask = torch.zeros(1, 4, LATENT_FRAMES, LATENT_H, LATENT_W)
    mask[:, :, :known] = 1.0
    expected = clean_history(values)
    for view in chunk:
        assert torch.equal(view["seen_x"][:, :, :known], expected)  # clean, not re-noised
        assert torch.equal(view["seen_x"][:, :, known:], view["x"][:, :, known:])  # the generated frames untouched
        assert torch.equal(view["seen_c"], mask)
        assert torch.equal(view["x"], view["x_before"])  # the sampler's tensor is not written into
    # the frames stay aligned, the history trimmed back off
    assert images[:, 0, 0, 0].tolist() == [float(i) for i in range(frames)]


def test_the_first_chunk_reaches_the_model_untouched(history):
    module, views = history
    run(module, pose_frames=81, node=SCAIL2, vae=IndexVAE())
    assert len(views) == 1 and len(views[0]) == SIGMAS
    for view in views[0]:
        # the same tensors: bit-identical to a run without the wrapper
        assert view["seen_x"] is view["x"] and view["seen_c"] is view["c_concat"]


def test_every_chunk_after_the_first_gets_its_own_history(history):
    module, views = history
    run(module, pose_frames=240, node=SCAIL2, vae=IndexVAE())
    assert len(views) == 4
    assert all(view["seen_x"] is view["x"] for view in views[0])
    for chunk, first in zip(views[1:], (76.0, 152.0, 228.0)):
        expected = clean_history([first + i for i in range(5)])
        assert all(torch.equal(view["seen_x"][:, :, :2], expected) for view in chunk)


def test_the_wrapper_is_installed_once_on_a_clone(history):
    module, views = history
    model = scripted_model(SCAIL2)
    run(module, pose_frames=81, node=SCAIL2, model=model)
    patched = Calls.sampler[0]["model"]
    assert list(patched.wrappers) == ["apply_model", "sampler_sample"]  # the history, and the pose RoPE while it samples
    assert list(patched.wrappers["apply_model"]) == [module.HISTORY_WRAPPER]
    assert len(patched.wrappers["apply_model"][module.HISTORY_WRAPPER]) == 1
    assert model.wrappers == {}  # the model the node was handed is not patched


def test_the_history_calls_are_logged_per_chained_chunk(history, caplog):
    module, views = history
    caplog.set_level("INFO")
    run(module, pose_frames=157, node=SCAIL2, vae=IndexVAE())
    lines = [line for line in caplog.text.splitlines() if "clean history" in line]
    assert len(lines) == 1
    assert "chunk 2: 2 clean history latent frames, marked in the mask channels, in 6 model calls." in lines[0]


def test_a_model_call_without_mask_channels_is_an_error(history):
    # a model that takes the 16 latent channels alone: core feeds it no concat channels
    module, views = history
    with pytest.raises(RuntimeError, match="not the chunk's 21 latent frames with 4 mask channels"):
        run(module, pose_frames=157, node=SCAIL2, vae=IndexVAE(), model=scripted_model(SCAIL2, in_dim=16))


def test_previous_frames_without_a_noise_mask_are_an_error(history, monkeypatch):
    def no_noise_mask(call, **handed):
        output = call(**handed)
        output.args[2].pop("noise_mask", None)
        return output

    module, views = history
    wrap_core(monkeypatch, "WanSCAILToVideo", no_noise_mask)
    with pytest.raises(RuntimeError, match="returned the previous frames without a noise_mask"):
        run(module, pose_frames=157, node=SCAIL2, vae=IndexVAE())
