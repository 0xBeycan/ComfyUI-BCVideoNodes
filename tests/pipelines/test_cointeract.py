"""The CoInteract flow (pipelines/cointeract.py) against hand-derived values and core's own helpers: the
config's defaults (the official values); the model checked before its checkpoint is fetched, the pose
checkpoint put on it with a pose video and the standard one without, at the config's strength and
routing; the audio on a 25 Hz feature grid, chunk r's window 4L + 1 buckets long from (4L + 1) x r, the
official batching (4L x r: the pod's experiment), the speech encoded as it is and the buckets past it
from the silence-padded copy, read 0 frames late (the official audio history's pairing; 3: core's
encoder's); the model with the official audio history (off: the pod's experiment); the person stretched
and the raw product padded at the config's product_scale, joined to it in ONE reference latent; the
motion of chunk r >= 1 the last 73 frames before it, encoded (grey before a short clip); the pose's
first frame doubled and its first latent dropped, so latent i covers the chunk's frames 4i..4i+3, black
past its end (held: the pod's experiment); the chunks that cover the clip, the last as last_chunk
says; the product pad's box, bars and resize; the chunk loop: each chunk decoded behind the person
latent or its motion latents (the last only over the clip's frames), its last 4L frames kept, the next chunk's
motion read from them, one prompt, seeds per chunk; a Prompt Timeline's blocks per chunk on the model's
grid. The audio encoder and the VAE are stand-ins
(tests/s2v_fakes.py); core's sampling nodes are stubbed (tests/wan_fakes.py).
"""
import types

import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True

from av_fakes import av  # noqa: E402
from cointeract_fakes import checkpoint, ci, has_moe, s2v_model, stubs  # noqa: E402,F401
from s2v_fakes import FrameVAE, TimeEncoder, comfy_cpu, s2v, tiny_s2v  # noqa: E402,F401
from timeline_fakes import chunk_bounds, note, server, timeline, timeline_calls  # noqa: E402,F401  (fixtures)
from wan_fakes import core  # noqa: E402,F401
from while_sampling_fakes import while_sampling  # noqa: E402

SIZE = 64
RATE = 16000


def clock():
    return av.make_clock(25.0, 1, 30.0, av.RESAMPLE)


def ramp(seconds):
    """Mono 16 kHz speech whose sample s is s / 1e6: a waveform's first value tells where it starts."""
    return {"waveform": (torch.arange(round(seconds * RATE), dtype=torch.float64) / 1e6).float()[None, None], "sample_rate": RATE}


def flat(value, height=SIZE, width=SIZE):
    return torch.full((1, height, width, 3), value)


def cond(tag=0.0):
    return [[torch.full((1, 4, 8), tag), {}]]


def config(chunk_latents=2, audio_offset_frames=0):
    return ci.CoInteractConfig(chunk_latents=chunk_latents, audio_offset_frames=audio_offset_frames)


def test_the_config_defaults_are_the_official_values():
    assert ci.CoInteractConfig() == ci.CoInteractConfig(lora_strength=1.0, routing_sigma=0.9, product_scale=0.8, chunk_latents=20,
                                                        audio_offset_frames=0)
    assert ci.PRODUCT_SCALE == 1 / 1.25 and ci.ROUTING_SIGMA == 0.9


# --- the model ------------------------------------------------------------------------------------------

def test_the_model_is_checked_before_the_checkpoint_is_fetched(monkeypatch):
    fetched = []
    monkeypatch.setattr(ci, "checkpoint_path", fetched.append)
    with pytest.raises(ValueError, match="not a Wan S2V model"):
        ci.patched_model(types.SimpleNamespace(model=object()), ci.CoInteractConfig())
    assert fetched == []


@pytest.mark.parametrize("variant", ["standard", "pose"])
def test_a_pose_video_picks_the_pose_checkpoint_put_on_at_the_config_s_strength_and_routing(s2v_model, tmp_path, monkeypatch,
                                                                                           variant):
    from safetensors.torch import save_file

    files = {}
    for seed, name in enumerate(ci.VARIANTS):
        files[name] = str(tmp_path / f"{name}.safetensors")
        save_file(checkpoint(tiny_s2v(), seed=seed), files[name])
    applied = []
    real = ci.cointeract_patched
    monkeypatch.setattr(ci, "checkpoint_path", files.__getitem__)
    monkeypatch.setattr(ci, "cointeract_patched", lambda *args: applied.append(args) or real(*args))
    config = ci.CoInteractConfig(lora_strength=0.5, routing_sigma=0.25)
    patched = ci.patched_model(s2v_model, config, pose=variant == ci.POSE)
    assert (ci.STANDARD, ci.POSE) == ("standard", "pose") and set(ci.VARIANTS) == {ci.STANDARD, ci.POSE}
    model, lora, moe, strength, sigma = applied[0]
    expected_lora, expected_moe = ci.load(files[variant])
    assert model is s2v_model and (strength, sigma) == (0.5, 0.25) and has_moe(patched)
    assert lora.keys() == expected_lora.keys() and all(torch.equal(lora[key], expected_lora[key]) for key in lora)
    assert torch.equal(moe[1]["router.0.weight"], expected_moe[1]["router.0.weight"])
    assert {patch[0] for patches in patched.patches.values() for patch in patches} == {0.5}


def prepare(chunks=(2, 2, 2), encoder=None, vae=None, product=None, pose=None, pose_tail="black", stride="official", **values):
    return ci.prepare(clock(), config(**values), encoder or TimeEncoder(feature_rate=25), ramp(2.0), vae or FrameVAE(), SIZE, SIZE,
                      flat(0.25), list(chunks), product, pose, pose_tail=pose_tail, audio_window_stride=stride)


# --- the audio -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("offset, first_sample", [(0, 0), (3, 1920)])
@pytest.mark.parametrize("stride", ["official", "chunk"])
def test_chunk_r_reads_4l_plus_1_buckets_back_to_back_on_a_25_hz_grid(core, offset, first_sample, stride):
    """The ramp encoder's bucket value is the 25 Hz feature it took: chunk r (L = 2) reads its 9 buckets from
    9r, the official batching (its audio a frame further ahead of its video every chunk); from 8r, the
    video's stride, as the pod's A/B switch audio_window_stride chunk. The speech reaches the encoder offset
    frames (x 640 samples) late: 0, the official pairing; 3, core's encoder's (the pod's audio_prefix off)."""
    encoder = TimeEncoder(feature_rate=25)
    clip = prepare(encoder=encoder, audio_offset_frames=offset, stride=stride)
    step = 9 if stride == "official" else 8
    assert ci.window_buckets(2) == 9 and clip["stride"] == step and ci.AUDIO_WINDOW_STRIDES == ("official", "chunk")
    assert float(encoder.waveforms[0][0, 0, 0]) == pytest.approx(first_sample / 1e6)
    assert clip["buckets"].shape == (1, 2, 3, 2 * step + 9)
    for index in range(3):
        motion = torch.rand(8 * index, SIZE, SIZE, 3) if index else None
        positive, negative, _, _ = ci.chunk_conditioning(clip, index, cond(), cond(), FrameVAE(), motion)
        window = positive[0][1]["audio_embed"]
        assert window[0, 0, 0].round().long().tolist() == list(range(step * index, step * index + 9))
        assert not negative[0][1]["audio_embed"].any() and negative[0][1]["audio_embed"].shape == window.shape
    with pytest.raises(ValueError, match="audio_window_stride must be one of official, chunk"):
        prepare(stride="81")


def test_the_speech_is_encoded_as_it_is_and_padded_with_silence_past_it(core):
    """The official input (the speech as it is) for the features inside it; the buckets after its last
    feature from the copy padded with silence up to the last window."""
    encoder = TimeEncoder(feature_rate=25)
    ci.prepare(clock(), config(), encoder, ramp(0.2), FrameVAE(), SIZE, SIZE, flat(0.25), [2, 2, 2])
    unpadded, padded = encoder.waveforms
    assert unpadded.shape[-1] == round(0.2 * RATE) and torch.equal(padded[..., :unpadded.shape[-1]], unpadded)
    assert padded.shape[-1] > 0.2 * RATE and not padded[..., round(0.2 * RATE):].any()


# --- the reference, the motion and the pose -------------------------------------------------------------------

@pytest.mark.parametrize("scale", [0.8, 0.5])
def test_the_person_is_stretched_and_the_padded_product_joins_it_in_one_reference_latent(core, scale):
    """The raw product (two frames: the first is used) is padded at the config's product_scale, so the
    product latent (FrameVAE: the encoded frame's mean) is 0.75 (lanczos on 8-bit pixels: 191 / 255) over
    the padded box only."""
    person = torch.zeros(1, 32, 128, 3)
    person[:, :, :32] = 1.0  # its left quarter white: stretched, a quarter of the frame stays white
    product = torch.cat([flat(0.75), flat(0.1)])
    vae = FrameVAE()
    clip = ci.prepare(clock(), ci.CoInteractConfig(chunk_latents=2, product_scale=scale), TimeEncoder(feature_rate=25),
                      ramp(1.0), vae, SIZE, SIZE, person, [2], product)
    assert vae.encoded[0].shape == (1, SIZE, SIZE, 3) and float(vae.encoded[0].mean()) == pytest.approx(0.25, abs=0.01)
    assert torch.equal(vae.encoded[1], ci.product_pad(product, SIZE, SIZE, scale))
    _, _, side, _ = ci.contain_box(SIZE, SIZE, SIZE, SIZE, scale)
    assert clip["reference"].shape == (1, 16, 2, 8, 8) and clip["person"].shape == (1, 16, 1, 8, 8)
    assert float(clip["reference"][0, 0, 1, 0, 0]) == pytest.approx(191 / 255 * side ** 2 / SIZE ** 2)
    positive, negative, _, prefix = ci.chunk_conditioning(clip, 0, cond(), cond(), vae)
    for conditioning in (positive, negative):  # core keeps reference_latents[-1]: one tensor, both images
        assert len(conditioning[0][1]["reference_latents"]) == 1
        assert conditioning[0][1]["reference_latents"][0] is clip["reference"]
    assert prefix is clip["person"] and "reference_motion" not in positive[0][1]


def test_the_person_and_product_stretch_is_pil_s_default_resize():
    """Official batch_infer.py: Image.open(...).convert("RGB").resize((width, height)), no filter given,
    which in Pillow is BICUBIC; ProductImageEmbedder resizes the product the same way."""
    import numpy as np
    from PIL import Image

    image = torch.rand(1, 40, 90, 3, generator=torch.Generator().manual_seed(3))
    pixels = torch.round(image[0] * 255).to(torch.uint8).numpy()
    official = np.array(Image.fromarray(pixels).convert("RGB").resize((SIZE, 48)))
    assert torch.equal(ci.stretched(image, SIZE, 48)[0], torch.from_numpy(official).float() / 255)


def test_chunk_r_moves_with_the_last_73_frames_before_it_encoded(core):
    vae = FrameVAE()
    clip = prepare(vae=vae)
    frames = torch.arange(100, dtype=torch.float32).div(1000).reshape(100, 1, 1, 1).expand(100, SIZE, SIZE, 3)
    positive, negative, _, prefix = ci.chunk_conditioning(clip, 1, cond(), cond(), vae, frames)
    assert torch.allclose(vae.encoded[-1], frames[27:])
    assert prefix.shape == (1, 16, 19, 8, 8)
    assert positive[0][1]["reference_motion"] is prefix and negative[0][1]["reference_motion"] is prefix
    ci.chunk_conditioning(clip, 1, cond(), cond(), vae, frames[:10])  # a short clip: grey before it
    assert vae.encoded[-1].shape[0] == 73 and torch.all(vae.encoded[-1][:63] == s2v.MOTION_GREY)
    assert torch.allclose(vae.encoded[-1][63:], frames[:10])


@pytest.mark.parametrize("pose_tail, tail", [("black", 0.0), ("last_frame", 0.20)])
def test_the_pose_doubles_its_first_frame_and_drops_the_first_latent(core, pose_tail, tail):
    """FrameVAE's latent q holds frame 4q of what it encodes: with the first frame doubled and latent 0
    dropped, latent i holds pose frame start + 4i + 3, the last of the chunk's frames 4i..4i+3 it covers;
    past the pose's end the frames are black, the official tail (held: the pod's experiment)."""
    import comfy.latent_formats

    pose = torch.arange(1, 21, dtype=torch.float32).div(100).reshape(20, 1, 1, 1).expand(20, SIZE, SIZE, 3)
    vae = FrameVAE()
    clip = prepare(vae=vae, pose=pose, pose_tail=pose_tail)
    frames = torch.rand(16, SIZE, SIZE, 3)
    _, _, _, _ = ci.chunk_conditioning(clip, 1, cond(), cond(), vae, frames[:8])
    assert torch.allclose(vae.encoded[-1][0], pose[8]) and torch.allclose(vae.encoded[-1][1:], pose[8:16])
    positive, negative, latent, _ = ci.chunk_conditioning(clip, 2, cond(), cond(), vae, frames)
    control = positive[0][1]["control_video"]
    assert control.shape == latent["samples"].shape == (1, 16, 2, 8, 8)
    assert control[0, 0, :, 0, 0].tolist() == pytest.approx([0.20, tail])  # frame 19, then black or held
    assert negative[0][1]["control_video"] is control
    without = prepare()
    positive, _, latent, _ = ci.chunk_conditioning(without, 0, cond(), cond(), FrameVAE())
    assert torch.equal(positive[0][1]["control_video"], comfy.latent_formats.Wan21().process_out(torch.zeros_like(latent["samples"])))


# --- the chunks and the product image ---------------------------------------------------------------------

def test_the_chunks_cover_the_clip():
    """5 s at 30 fps is 150 frames; 25 -> 30 resampling gives floor((n - 1) x 1.2) + 1 of n, so 126
    generated frames: two chunks of 80, the last full (the official, its frames past the clip cut), fit
    (46 frames: 12 latents) or min29 (at least 8). No cap: the clip's seconds set the length."""
    assert av.frames_to_cover(5.0, clock()) == 126
    assert ci.chunk_plan(5.0, clock(), 20) == ([20, 20], 126)
    assert ci.chunk_plan(5.0, clock(), 20, "fit") == ci.chunk_plan(5.0, clock(), 20, "min29") == ([20, 12], 126)
    assert ci.chunk_plan(5.0, clock(), 10) == ([10] * 4, 126)
    assert ci.chunk_plan(5.0, clock(), 10, "fit") == ([10, 10, 10, 2], 126)
    assert ci.chunk_plan(5.0, clock(), 10, "min29") == ([10, 10, 10, 8], 126)
    assert ci.chunk_plan(30.0, clock(), 20) == ([20] * 10, av.frames_to_cover(30.0, clock()))


def test_the_product_pad_box_bars_and_resize():
    """100 x 50 into 64 x 64 at 1 / 1.25: min(0.64, 1.28) x 0.8 = 0.512, 51 x 26 at (6, 19), lanczos; a 10 x 10
    image grows (5.12): 51 x 51 at (6, 6), bilinear (core's common_upscale). Only the first frame is padded."""
    import comfy.utils

    wide = torch.rand(1, 50, 100, 3, generator=torch.Generator().manual_seed(3))
    padded = ci.product_pad(wide, SIZE, SIZE, ci.PRODUCT_SCALE)
    assert ci.contain_box(100, 50, SIZE, SIZE, ci.PRODUCT_SCALE) == (6, 19, 51, 26)
    inside = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    inside[19:45, 6:57] = True
    assert not padded[0][~inside].any() and padded[0][inside].min() >= 0 and padded[0][inside].any()
    small = torch.rand(2, 10, 10, 3, generator=torch.Generator().manual_seed(4))
    grown = ci.product_pad(small, SIZE, SIZE, ci.PRODUCT_SCALE)
    expected = comfy.utils.common_upscale(small[:1].movedim(-1, 1), 51, 51, "bilinear", "disabled").movedim(1, -1)
    assert grown.shape == (1, SIZE, SIZE, 3)
    assert torch.equal(grown[:, 6:57, 6:57], expected) and not grown[:, :6].any() and not grown[:, 57:].any()
    with pytest.raises(ValueError, match="product_scale must be above 0"):
        ci.product_pad(small, SIZE, SIZE, 0)


# --- the chunk loop -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("chunks", [(2, 2, 2), (2, 2, 1)])
def test_each_chunk_is_decoded_behind_its_prefix_and_its_last_frames_kept(stubs, s2v_model, chunks):
    """20 frames in chunks of 2 latents (8 frames), the last full (the official) or fit (1 latent): either way
    the last decodes only the latent that covers the speech's last 4 frames."""
    vae = FrameVAE()
    clip = prepare(vae=vae, chunks=chunks)
    images = ci.generate("Test", s2v_model, cond(1.0), cond(), vae, clip, 20, 7.0, "euler", "simple", 4, 1.0, 7.0, 7, "increment")
    assert images.shape == (20, SIZE, SIZE, 3)
    expected = [7.0] * 4 + [7.01] * 4 + [8.0] * 4 + [8.01] * 4 + [9.0] * 4  # each chunk's sampled latents, the last cut
    assert images[:, 0, 0, 0].tolist() == pytest.approx(expected)
    sampled = stubs.of("SamplerCustom")
    assert [call["noise_seed"] for call in sampled] == [7, 8, 9] and all(call["cfg"] == 7.0 for call in sampled)
    assert [call["latent_image"]["samples"].shape[2] for call in sampled] == list(chunks)
    assert [float(call["positive"][0][0][0, 0, 0]) for call in sampled] == [1.0, 1.0, 1.0]  # one prompt
    (shifted,) = stubs.of("ModelSamplingSD3")
    model = sampled[0]["model"]  # ModelSamplingSD3's clone, the run's one clone of the model, patched in place
    assert shifted["shift"] == 7.0 and shifted["model"] is s2v_model and model.parent is s2v_model and model.stub_shift == 7.0
    assert all(call["model"] is model for call in sampled) and s2v.is_patched(model) and not s2v.is_patched(s2v_model)
    assert while_sampling.replacements(model)[s2v.AUDIO_ENCODER_FORWARD] is s2v._prefixed_audio_encoder
    decoded = stubs.of("VAEDecode")
    assert [call["samples"]["samples"].shape[2] for call in decoded] == [3, 21, 20]
    assert torch.equal(decoded[0]["samples"]["samples"][:, :, :1], clip["person"])
    for index in (1, 2):
        motion = sampled[index]["positive"][0][1]["reference_motion"]
        assert torch.equal(decoded[index]["samples"]["samples"][:, :, :19], motion)
    # chunk 2's motion: the 16 frames before it, grey in front (FrameVAE's latent q is frame 4q's mean)
    motion = sampled[2]["positive"][0][1]["reference_motion"][0, 0, :, 0, 0]
    assert motion[-1].item() == pytest.approx(8.01) and motion[0].item() == pytest.approx(s2v.MOTION_GREY)
    # the S2V patches official: the FramePack fix and the per-token timestep layout (CoInteract splits per token too)
    assert while_sampling.replacements(model)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_forward
    assert while_sampling.replacements(model)[s2v.CONTEXT_FORWARD] is s2v._context_forward_orig


def test_the_checkpoint_goes_on_the_run_s_one_clone(stubs, s2v_model, monkeypatch):
    """With a config, generate puts CoInteract's checkpoint on ModelSamplingSD3's clone of the model it was
    handed, in place (the pose variant when the clip has a pose video); without one, none."""
    seen = []
    monkeypatch.setattr(ci, "patched_model", lambda model, config, pose=False: seen.append((model, config, pose)) or model)
    settings = config()
    pose = torch.rand(20, SIZE, SIZE, 3)
    for clip_pose in (None, pose):
        vae = FrameVAE()
        ci.generate("Test", s2v_model, cond(), cond(), vae, prepare(vae=vae, pose=clip_pose), 20, 7.0, "euler", "simple", 4,
                    1.0, 7.0, 7, "increment", None, settings)
    ci.generate("Test", s2v_model, cond(), cond(), FrameVAE(), prepare(), 20, 7.0, "euler", "simple", 4, 1.0, 7.0, 7,
                "increment")
    shifted = [call["model"] for call in stubs.of("SamplerCustom")]
    assert [(config, pose) for _, config, pose in seen] == [(settings, False), (settings, True)]
    assert seen[0][0] is shifted[0] and seen[1][0] is shifted[3] and all(model.parent is s2v_model for model in shifted)


def test_the_pod_switches_reach_the_s2v_patches(stubs, s2v_model):
    assert ci.AB_DEFAULTS == {"audio_prefix": True, "padded_encode": False, "audio_window_stride": "official", "pose_tail": "black",
                              "framepack_rope": "official", "timestep_layout": "official"}
    vae = FrameVAE()
    ci.generate("Test", s2v_model, cond(), cond(), vae, prepare(vae=vae), 20, 7.0, "euler", "simple", 4, 1.0, 7.0, 7, "increment",
                framepack_rope="temporal", timestep_layout="core")
    patched = stubs.of("SamplerCustom")[0]["model"]
    assert while_sampling.replacements(patched)[s2v.FRAMEPACK_FORWARD] is s2v._framepack_temporal_forward
    assert while_sampling.replacements(patched)[s2v.CONTEXT_FORWARD] is s2v._core_layout_forward_orig


def test_the_audio_history_off_leaves_core_s_encoder(stubs, s2v_model):
    vae = FrameVAE()
    clip = ci.prepare(clock(), config(), TimeEncoder(feature_rate=25), ramp(2.0), vae, SIZE, SIZE, flat(0.25), [2], audio_prefix=False)
    ci.generate("Test", s2v_model, cond(), cond(), vae, clip, 8, 7.0, "euler", "simple", 4, 1.0, 7.0, 7, "increment")
    assert s2v.AUDIO_ENCODER_FORWARD not in while_sampling.replacements(stubs.of("SamplerCustom")[0]["model"])


# --- the Prompt Timeline --------------------------------------------------------------------------------------

def test_a_timeline_s_blocks_reach_the_model_chunk_by_chunk(stubs, s2v_model, timeline_calls, server):
    """Chunks of 2 latents (8 frames) at frames 0, 8, 16 at 25 fps, decoded behind a prefix: latent g shows the
    chunk's frames 4g..4g+3, so the clip's latent of frame f is f // 4 and chunk r starts at latent 2r. Blocks
    0-0.32 s and 0.32-0.8 s: frames 0, 8, 20, latents 0, 2, 5; each chunk gets them minus its first latent.
    The model carries one Prompt Relay (on ModelSamplingSD3's clone); the seams sent are frames 8 and 16."""
    vae = FrameVAE()
    positive = [[torch.full((1, 4, 8), 1.0), {timeline.NOTE: note((0.0, 0.32, [(1, 2)]), (0.32, 0.8, [(2, 3)]))}]]
    ci.generate("Test", s2v_model, positive, cond(), vae, prepare(vae=vae), 20, 7.0, "euler", "simple", 4, 1.0, 7.0, 7,
                "increment")
    assert len(timeline_calls) == 1 and s2v.is_patched(timeline_calls[0][0])
    assert chunk_bounds(stubs) == [([(0, 2), (2, 5)], 1), ([(-2, 0), (0, 3)], 1), ([(-4, -2), (-2, 1)], 1)]
    assert all(call["model"].get_wrappers("diffusion_model", timeline.KEY) and call["model"].parent is s2v_model
               for call in stubs.of("SamplerCustom"))
    assert server.sent == [(timeline.CHUNKS_EVENT, {"node": "7", "seconds": [8 / 25, 16 / 25]})]


def test_without_a_timeline_the_model_is_not_patched(stubs, s2v_model, timeline_calls, server):
    vae = FrameVAE()
    ci.generate("Test", s2v_model, cond(1.0), cond(), vae, prepare(vae=vae), 20, 7.0, "euler", "simple", 4, 1.0, 7.0, 7,
                "increment")
    assert timeline_calls == [] and server.sent == []
    assert not any(call["model"].get_wrappers("diffusion_model", timeline.KEY) for call in stubs.of("SamplerCustom"))
