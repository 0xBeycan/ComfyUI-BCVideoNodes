"""The video-to-audio pipeline (pipelines/v2a.py) on fakes: the windows and their equal-power crossfade, the
frames each model reads (HunyuanVideo-Foley by timestamp at 8 and 25 fps, as the reference's get_frames_av;
LTX as shown at 24 fps, padded to 1 + 8k frames), the mouth mask, and the audio out exactly as long as the
clip at the model's rate, for one window and several."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

import v2a_fakes
from v2a_fakes import FakeCore, FakeHunyuanFoley, fake_audio_vae, v2a


def clip(frames, height=48, width=64):
    """A clip whose frame i is the constant level i / 255 (so a read frame names its index)."""
    return (torch.arange(frames, dtype=torch.float32) / 255).view(frames, 1, 1, 1).expand(frames, height, width, 3).contiguous()


# --- windows ---------------------------------------------------------------------------------------------

def test_one_window_when_the_clip_fits():
    assert v2a.windows(100, 100, 10) == [(0, 100)]
    assert v2a.windows(7, 100, 0) == [(0, 7)]


@pytest.mark.parametrize("total, window, overlap, expected", [
    (100, 40, 10, [(0, 40), (30, 40), (60, 40)]),
    # 4 windows of ceil((101 + 3 * 10) / 4) = 33: starts i * 68 // 3
    (101, 40, 10, [(0, 33), (22, 33), (45, 33), (68, 33)]),
    (50, 40, 0, [(0, 25), (25, 25)]),
])
def test_equal_windows(total, window, overlap, expected):
    assert v2a.windows(total, window, overlap) == expected


@pytest.mark.parametrize("total, window, overlap", [(960000, 720000, 48000), (12345, 1000, 999), (5000, 333, 100)])
def test_windows_cover_the_clip_overlapping_by_at_least_the_crossfade(total, window, overlap):
    plan = v2a.windows(total, window, overlap)
    assert plan[0][0] == 0 and plan[-1][0] + plan[-1][1] == total
    assert all(length <= window and length == plan[0][1] for _, length in plan)
    assert all(start + length - following >= overlap for (start, length), (following, _) in zip(plan, plan[1:]))
    # the fewest windows: one fewer of at most `window` samples overlapping by `overlap` cannot cover the clip
    assert (len(plan) - 1) * window - (len(plan) - 2) * overlap < total


def test_a_crossfade_as_long_as_the_window_raises():
    with pytest.raises(ValueError, match="crossfade"):
        v2a.windows(100, 10, 10)


def test_equal_power_crossfade():
    out = torch.zeros(1, 1, 10)
    v2a.crossfade_into(out, 0, torch.full((1, 1, 6), 2.0), 0)
    v2a.crossfade_into(out, 4, torch.full((1, 1, 6), 3.0), 6)
    angle = (torch.arange(2, dtype=torch.float32) + 0.5) * (math.pi / 4)  # (k + 0.5) / overlap * pi / 2
    assert torch.equal(out[0, 0, :4], torch.full((4,), 2.0))
    assert torch.allclose(out[0, 0, 4:6], 2.0 * torch.cos(angle) + 3.0 * torch.sin(angle))
    assert torch.equal(out[0, 0, 6:], torch.full((4,), 3.0))
    assert torch.allclose(torch.cos(angle) ** 2 + torch.sin(angle) ** 2, torch.ones(2))  # power kept


# --- frames ----------------------------------------------------------------------------------------------

def first_at_or_after(frames, fps, rate, count):
    """The reference's get_frames_av rule written out, exactly: target k / rate takes the first frame whose
    time i / fps is at or after it (the reference accumulates the target time in floats, which at an exact
    tie, i / fps == k / rate, can land a frame later), the frames past the last one held."""
    out = []
    for k in range(count):
        i = next((i for i in range(frames) if Fraction(i) / Fraction(fps) >= Fraction(k) / Fraction(rate)), frames - 1)
        out.append(i)
    return out


@pytest.mark.parametrize("frames, fps, rate", [(150, 30.0, 25), (150, 30.0, 8), (80, 16.0, 25), (161, 30.0, 25)])
def test_hunyuan_frames_by_timestamp(frames, fps, rate):
    total = v2a.resampled_length(frames, fps, 48000)
    count = v2a.read_count(total, 48000, rate)
    assert count == math.ceil(Fraction(frames) / Fraction(fps) * rate)  # every time before the clip's end
    indices = [v2a.frame_at(t, fps, frames, shown=False) for t in v2a.read_times(0, 48000, rate, count)]
    assert indices == first_at_or_after(frames, fps, rate, count)


def test_frame_at_shown_and_next():
    assert v2a.frame_at(Fraction(1, 24), 30.0, 100, shown=True) == 1  # 1.25 frames: frame 1 on screen
    assert v2a.frame_at(Fraction(1, 24), 30.0, 100, shown=False) == 2  # the next frame starts after it
    assert v2a.frame_at(Fraction(1, 5), 30.0, 100, shown=True) == v2a.frame_at(Fraction(1, 5), 30.0, 100, shown=False) == 6
    assert v2a.frame_at(Fraction(10), 30.0, 100, shown=True) == 99  # past the end: the last frame held


def test_window_times_start_at_the_window():
    times = v2a.read_times(24000, 48000, 8, 3)
    assert times == [Fraction(1, 2), Fraction(5, 8), Fraction(3, 4)]


def test_model_frames_copies_repeats_and_reads_a_half_clip_at_8_bit():
    images = clip(5).half()
    out = torch.zeros(4, 3)
    seen = []

    def prepare(frame, target):
        seen.append(frame.dtype)
        target.copy_(frame[0, 0])

    v2a.model_frames(images, [0, 0, 3, 3], out, prepare)
    assert seen == [torch.float32, torch.float32]  # one read per distinct frame
    assert torch.equal(out[:, 0] * 255, torch.tensor([0.0, 0.0, 3.0, 3.0]))


# --- mouth mask --------------------------------------------------------------------------------------------

def test_fill_paints_the_region_its_mean_colour():
    frame = torch.rand(8, 10, 3)
    mask = torch.zeros(8, 10)
    mask[2:4, 3:6] = 1.0
    out = v2a.mouth_masked(frame, mask, v2a.FILL, 1.0)
    colour = frame[2:4, 3:6].reshape(-1, 3).mean(dim=0)
    assert torch.allclose(out[2:4, 3:6], colour.expand(2, 3, 3))
    outside = mask == 0
    assert torch.equal(out[outside], frame[outside])


def test_soft_mask_blends():
    frame = torch.zeros(4, 4, 3)
    frame[0, 0] = 1.0
    mask = torch.zeros(4, 4)
    mask[0, 0], mask[0, 1] = 1.0, 0.5
    out = v2a.mouth_masked(frame, mask, v2a.FILL, 1.0)
    colour = 1.0 / 1.5  # the weighted mean of 1 (weight 1) and 0 (weight 0.5)
    assert torch.allclose(out[0, 0], torch.full((3,), colour))
    assert torch.allclose(out[0, 1], torch.full((3,), 0.5 * colour))


def test_blur_touches_only_the_box_and_its_reach():
    frame = torch.rand(40, 40, 3)
    mask = torch.zeros(40, 40)
    mask[18:22, 18:22] = 1.0
    out = v2a.mouth_masked(frame, mask, v2a.BLUR, 2.0)
    blurred = v2a.gaussian_blur(frame[12:28, 12:28], 2.0)  # the box grown by 3 sigma
    assert torch.allclose(out[18:22, 18:22], blurred[6:10, 6:10])
    outside = mask == 0
    assert torch.equal(out[outside], frame[outside])


def test_gaussian_blur_keeps_a_flat_image_and_spreads_an_impulse_to_its_sum():
    flat = torch.full((9, 9, 3), 0.25)
    assert torch.allclose(v2a.gaussian_blur(flat, 1.5), flat)
    impulse = torch.zeros(31, 31, 1)
    impulse[15, 15] = 1.0
    blurred = v2a.gaussian_blur(impulse, 2.0)
    assert blurred.sum().item() == pytest.approx(1.0, abs=1e-5) and blurred[15, 15] == blurred.max()


def test_an_empty_mask_leaves_the_frame():
    frame = torch.rand(4, 4, 3)
    assert v2a.mouth_masked(frame, torch.zeros(4, 4), v2a.BLUR, 3.0) is frame


def test_a_mask_of_another_size_raises():
    with pytest.raises(ValueError, match="mouth_mask"):
        v2a.checked_mouth_mask(torch.zeros(1, 10, 10), clip(3))
    assert v2a.checked_mouth_mask(torch.zeros(48, 64), clip(3)).shape == (1, 48, 64)


# --- HunyuanVideo-Foley ------------------------------------------------------------------------------------

def hvf_config(**changes):
    return replace(v2a.HunyuanFoleyConfig(), **changes)


@pytest.mark.parametrize("frames, siglip, sync", [(150, 40, 125), (161, 43, 135)])
def test_hunyuan_one_window_exact_duration(frames, siglip, sync):
    model = FakeHunyuanFoley()
    audio = v2a.hunyuan_foley(model, clip(frames), 30.0, "rain", hvf_config(), seed=7)
    total = round(frames * 48000 / 30)
    assert audio["sample_rate"] == 48000 and audio["waveform"].shape == (1, 1, total)
    (_, siglip_frames), = model.of("siglip")
    (_, sync_frames), = model.of("sync")
    assert siglip_frames.shape == (siglip, 3, 512, 512) and sync_frames.shape == (sync, 3, 224, 224)
    (_, noise, _, _, steps, cfg, label), = model.of("sample")
    assert noise.shape == (1, 128, 2 * sync)  # the reference's int(sync / 25 * 50) latents
    assert (steps, cfg, label) == (50, 4.5, "window 1/1")
    assert model.of("text") == [("text", "rain", "noisy, harsh")]
    # 161 frames: 135 sync frames reach 5.4 s, past the clip's 5.367 s; the last frame is held, the audio cut
    assert torch.equal(audio["waveform"], torch.ones(1, 1, total))


def test_hunyuan_reads_the_clip_by_timestamp():
    model = FakeHunyuanFoley()
    images = clip(150)
    v2a.hunyuan_foley(model, images, 30.0, "", hvf_config(), seed=0)
    (_, sync_frames), = model.of("sync")
    expected = torch.empty(125, 3, 224, 224)
    for k, index in enumerate(first_at_or_after(150, 30.0, 25, 125)):
        v2a.sync_input(images[index], expected[k])
    assert torch.equal(sync_frames, expected)


def test_hunyuan_windows_are_seeded_and_crossfaded():
    images = clip(90, 16, 16)  # 3 s in windows of 2 s overlapping by 0.5 s
    model = FakeHunyuanFoley(levels=(1.0, 2.0))
    audio = v2a.hunyuan_foley(model, images, 30.0, "", hvf_config(window_seconds=2.0, crossfade_seconds=0.5), seed=3)
    assert v2a.windows(144000, 96000, 24000) == [(0, 84000), (60000, 84000)]
    assert audio["waveform"].shape == (1, 1, 144000)
    first, second = (call[1] for call in model.of("sample"))
    generator = torch.Generator().manual_seed(3)
    assert torch.equal(first, torch.randn(first.shape, generator=generator))
    assert torch.equal(second, torch.randn(second.shape, generator=generator))
    waveform = audio["waveform"][0, 0]
    assert torch.equal(waveform[:60000], torch.ones(60000)) and torch.equal(waveform[84000:], torch.full((60000,), 2.0))
    angle = (torch.arange(24000, dtype=torch.float32) + 0.5) * (math.pi / 2 / 24000)
    assert torch.allclose(waveform[60000:84000], torch.cos(angle) + 2.0 * torch.sin(angle))
    # the second window is read from its own start: its first sync frame is the first at or after 1.25 s
    (_, sync_second) = model.of("sync")[1]
    expected = torch.empty(3, 224, 224)
    v2a.sync_input(images[38], expected)
    assert torch.equal(sync_second[0], expected)


def test_hunyuan_mouth_mask_reaches_the_encoders_not_the_clip():
    images = clip(30)
    images[..., 2] = torch.linspace(0, 1, 64)  # a gradient the fill flattens
    before = images.clone()
    mask = torch.zeros(48, 64)
    mask[10:30, 20:50] = 1.0
    model = FakeHunyuanFoley()
    v2a.hunyuan_foley(model, images, 30.0, "", hvf_config(mouth_mask_mode=v2a.FILL), seed=0, mouth_mask=mask)
    assert torch.equal(images, before)
    (_, siglip_frames), = model.of("siglip")
    filled, unmasked = torch.empty(3, 512, 512), torch.empty(3, 512, 512)
    v2a.siglip_input(v2a.mouth_masked(images[4], mask, v2a.FILL, 1.0), filled)  # 1 / 8 s: frame 4
    v2a.siglip_input(images[4], unmasked)
    assert torch.equal(siglip_frames[1], filled) and not torch.equal(filled, unmasked)


# --- LTX Foley ---------------------------------------------------------------------------------------------

def ltx_config(**changes):
    return replace(v2a.LTXFoleyConfig(), **changes)


def run_ltx(monkeypatch, images, fps=30.0, config=None, levels=(1.0,), seed=11):
    """LTX Foley on the fake core; the conditioning frames at the clip's own size (long_side -1) unless
    `config` says otherwise."""
    core = FakeCore(levels=levels)
    monkeypatch.setattr(v2a, "call_node", core)
    audio = v2a.ltx_foley("model", "clip", "vae", fake_audio_vae(), images, fps, "glass shatters",
                          config or ltx_config(long_side=-1), seed)
    return core, audio


def test_ltx_recipe_and_text(monkeypatch):
    core, _ = run_ltx(monkeypatch, clip(48, 64, 96))
    assert [inputs["text"] for inputs in core.of("CLIPTextEncode")] == [
        "glass shatters No speech is present. No music is present.", v2a.LTXFoleyConfig().negative_prompt]
    assert core.of("LTXVConditioning")[0]["frame_rate"] == 24.0
    (stg,), (modality,) = core.of("LTXVSpatioTemporalGuidance"), core.of("LTXVModalityGuidance")
    assert (stg["scale"], stg["blocks"], modality["modality_scale"]) == (1.0, "29", 3.0)
    (guider,) = core.of("LTXVDualCFGGuider")
    assert (guider["video_cfg"], guider["audio_cfg"]) == (1.0, 6.0)
    # one clone of the handed model (STG's) carrying both terms in core's order; the modality term is taken from
    # LTXVModalityGuidance's own clone of the handed model, never sampled
    assert stg["model"] == modality["model"] == "model" and guider["model"].parent == "model"
    assert guider["model"].model_options["sampler_post_cfg_function"] == ["LTXVSpatioTemporalGuidance", "LTXVModalityGuidance"]
    assert core.of("KSamplerSelect")[0]["sampler_name"] == "euler"
    (scheduler,) = core.of("LTXVScheduler")
    assert (scheduler["steps"], scheduler["max_shift"], scheduler["base_shift"], scheduler["terminal"]) == (30, 2.05, 0.95, 0.1)


def test_ltx_freezes_the_video_and_pads_to_1_plus_8k(monkeypatch):
    images = clip(161, 64, 96)
    core, audio = run_ltx(monkeypatch, images)
    (encode,) = core.of("VAEEncode")
    pixels = encode["pixels"]
    # 5.367 s at 24 fps shows 129 frames (1 + 8 * 16), but their 134 audio latents decode 4 * 134 - 3 = 533 mel
    # frames, 5.33 s: 8 frames more, 137 (143 latents, 5.69 s); the frame on screen at each k / 24 s, the last
    # frame held past the clip's end
    assert v2a.ltx_padded_frames(math.ceil(161 / 30 * 24)) == 129 and pixels.shape[0] == 137
    shown = [min(160, math.floor(Fraction(k, 24) * 30)) for k in range(137)]
    assert torch.equal(torch.round(pixels[:, 0, 0, 0] * 255), torch.tensor(shown, dtype=torch.float32))
    (empty,) = core.of("LTXVEmptyLatentAudio")
    assert (empty["frames_number"], empty["frame_rate"]) == (137, 24.0)
    (concat,) = core.of("LTXVConcatAVLatent")
    mask = concat["video_latent"]["noise_mask"]
    assert torch.equal(mask, torch.zeros_like(concat["video_latent"]["samples"]))
    assert "noise_mask" not in concat["audio_latent"]  # core gives the audio a mask of ones
    # the audio decoded for 137 frames is cut to the clip's 5.367 s: no silent tail
    assert audio["waveform"].shape == (1, 2, 257600) and audio["sample_rate"] == 48000
    assert torch.equal(audio["waveform"], torch.ones(1, 2, 257600))


def test_ltx_decoded_seconds_is_the_causal_audio_vae_s():
    # core: L = round(frames / fps * 25) latents decode to 4 L - 3 mel frames of 10 ms (16 kHz, hop 160)
    vae = v2a_fakes.fake_audio_vae()
    for frames in (1, 9, 129, 137, 161):
        assert v2a.decoded_seconds(vae, frames, 24.0) == Fraction(4 * round(frames / 24 * 25) - 3, 100)
    assert v2a.decoded_seconds(vae, 129, 24.0) == Fraction(533, 100) < Fraction(161, 30)


@pytest.mark.parametrize("frames, fps, read", [(161, 30.0, 137), (11, 30.0, 17), (1, 30.0, 9), (9, 24.0, 17),
                                               (6, 16.0, 17), (150, 30.0, 121)])
def test_ltx_audio_covers_the_whole_window(monkeypatch, frames, fps, read):
    # the frames that show the clip at 24 fps, padded to 1 + 8k, decode up to 45 ms short for these lengths
    # (161 and 11 at 30 fps, 9 at 24, 6 at 16): 8 more frames are read, and no sample of the audio is silence;
    # 150 frames at 30 fps (121 read) decode long enough as they are
    core, audio = run_ltx(monkeypatch, clip(frames, 64, 96), fps=fps)
    assert core.of("VAEEncode")[0]["pixels"].shape[0] == read
    total = round(frames * 48000 / fps)
    assert torch.equal(audio["waveform"], torch.ones(1, 2, total))


def test_ltx_a_decode_shorter_than_its_window_raises(monkeypatch):
    # 160 frames at 30 fps (256000 samples) read 137 frames, which core decodes to 569 mel frames, 273120
    # samples; a decode 17121 samples shorter is one short of the window: an error, never a silent tail
    core = FakeCore(short=273120 - 256000 + 1)
    monkeypatch.setattr(v2a, "call_node", core)
    with pytest.raises(RuntimeError, match="window 1 decoded 255999 samples for its 256000"):
        v2a.ltx_foley("model", "clip", "vae", v2a_fakes.fake_audio_vae(), clip(160, 64, 96), 30.0, "rain",
                      ltx_config(long_side=-1), 0)


def test_ltx_pads_a_short_window_with_the_last_frame(monkeypatch):
    core, audio = run_ltx(monkeypatch, clip(20, 64, 96))
    (encode,) = core.of("VAEEncode")
    pixels = encode["pixels"]
    assert pixels.shape[0] == 17  # 16 frames at 24 fps, padded to 1 + 8 * 2
    indices = torch.round(pixels[:, 0, 0, 0] * 255)
    assert torch.equal(indices[16:], torch.tensor([19.0]))  # past the clip's end: its last frame held
    assert audio["waveform"].shape == (1, 2, 32000)


def test_ltx_windows_are_seeded_and_crossfaded(monkeypatch):
    core, audio = run_ltx(monkeypatch, clip(360, 64, 96), levels=(1.0, 3.0), seed=5)
    plan = v2a.windows(576000, 336000, 48000)
    assert len(plan) == 2 and audio["waveform"].shape == (1, 2, 576000)
    assert [noise["noise_seed"] for noise in core.of("RandomNoise")] == [5, 6]
    second = core.of("VAEEncode")[1]["pixels"]
    start = Fraction(plan[1][0], 48000)
    assert torch.round(second[0, 0, 0, 0] * 255).item() == math.floor(start * 30)
    end = plan[0][0] + plan[0][1]
    assert torch.equal(audio["waveform"][..., :plan[1][0]], torch.ones(1, 2, plan[1][0]))
    assert torch.equal(audio["waveform"][..., end:], torch.full((1, 2, 576000 - end), 3.0))


def test_ltx_collects_each_window_s_audio_on_the_cpu(monkeypatch):
    # under --gpu-only the decoded audio comes back on the GPU; the second window's crossfade into the CPU output
    # would mix devices, so each window's audio is moved to the CPU where it is collected
    core = FakeCore(levels=(1.0, 3.0), on_gpu=True)
    monkeypatch.setattr(v2a, "call_node", core)
    audio = v2a.ltx_foley("model", "clip", "vae", fake_audio_vae(), clip(360, 64, 96), 30.0, "rain",
                          ltx_config(long_side=-1), 5)
    _, expected = run_ltx(monkeypatch, clip(360, 64, 96), levels=(1.0, 3.0), seed=5)
    assert type(audio["waveform"]) is torch.Tensor and torch.equal(audio["waveform"], expected["waveform"])


def test_ltx_conditioning_size():
    assert v2a.conditioning_size(720, 1280, 960) == (544, 960)
    assert v2a.conditioning_size(1280, 720, 960) == (960, 544)
    assert v2a.conditioning_size(720, 1280, -1) == (704, 1280)  # -1: the clip's size, cut to the grid
    assert v2a.conditioning_size(1280, 720, 1000) == (992, 576)  # any long side: the sides rounded to the grid
    with pytest.raises(ValueError, match="32-pixel"):
        v2a.conditioning_size(20, 20, -1)
    for long_side in (0, 31):  # 0 is not 'the clip's size' (-1 is): a long side under the grid raises
        with pytest.raises(ValueError, match=f"long_side {long_side}: -1 keeps the clip's size"):
            v2a.conditioning_size(720, 1280, long_side)


def test_ltx_resizes_the_conditioning_frames(monkeypatch):
    core, _ = run_ltx(monkeypatch, clip(10, 72, 128), config=ltx_config(long_side=64))
    assert core.of("VAEEncode")[0]["pixels"].shape[1:] == (32, 64, 3)
    core, _ = run_ltx(monkeypatch, clip(10, 72, 128), config=ltx_config(long_side=-1))
    assert core.of("VAEEncode")[0]["pixels"].shape[1:] == (64, 128, 3)


def test_ltx_without_suffix_sends_the_prompt_alone(monkeypatch):
    core, _ = run_ltx(monkeypatch, clip(10), config=ltx_config(prompt_suffix=""))
    assert core.of("CLIPTextEncode")[0]["text"] == "glass shatters"
