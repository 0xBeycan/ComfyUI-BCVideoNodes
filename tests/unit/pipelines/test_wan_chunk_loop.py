"""The Wan I2V long-video loop (pipelines/wan_chunk_loop.py) on stubbed core nodes, in both conditionings:
the frames and the chunk plan from the duration, the clock and last_chunk; svi_pro's chain in latent
space (each chunk conditioned on the anchor and the video's latents at its seed, its new latents
appended) and its official per-chunk decode (each chunk on its own, the first whole, every later one
without its first 1 + 4k frames; the single decode a pod experiment); standard's chain on decoded
frames (each chunk started from the video's frames at its start, which it regenerates and which are
trimmed back off); every image from a Prompt Timeline's keyframes: the one at frame 0 the start image
(none with continue_from, which refuses one; neither raises), a keyframe on the video's end on the
end-locked plan in both (FLF design B for svi_pro, core FLF for standard; the chunk before the lock cut
back; the colour anchor skipping the lock), a chunk ending on each other keyframe (design B generalised:
the anchor kept, the lock's end latent the next chunk's motion; the chunks after the last one as last_chunk
says; the errors naming the keyframe) and the Well-Made arms (the standalone cut, the keyframe anchor,
the 5-frame linear seam blend, svi_pro only); continue_from in
both (svi_pro's anchor re-encoded from the clip's frame 0); the pod experiments (SA-END, B-HI, resume,
the sampled anchor, core's resize, save_latent: the svi_pro video's latent saved as core's .latent,
read back by core's own Load Latent, which is how the svi_pro tests read the latent); the experts, the
seeds and the colour anchor; a Prompt Timeline's blocks at each chunk's place. A fake sampler writes seed and latent index into every latent it samples;
the frame-placement faithful PixelVAE decodes them. Two VAE facts the loop relies on are checked on
core's own WanVAE with tiny random weights."""
import logging
from typing import Any

import pytest

from timeline_fakes import chunk_bounds, note, positive_with, timeline
from wan_fakes import PixelVAE, load_latent, wan

torch = pytest.importorskip("torch")
folder_paths = pytest.importorskip("folder_paths")

WIDTH, HEIGHT = 32, 24  # latent 4 x 3
LENGTH = 17  # 5 latents; with an overlap of 5 frames (1 motion latent) every later chunk adds 12 frames


class LoopSampler:
    """SamplerCustom that fills the first pass's latent t with seed * 1000 + t and adds 0.25 on the
    second (no noise) pass, so every assembled latent names its chunk and its place."""

    @staticmethod
    def run(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        samples = latent_image["samples"]
        if add_noise:
            index = torch.arange(samples.shape[2], dtype=samples.dtype).view(1, 1, -1, 1, 1)
            samples = (noise_seed * 1000 + index).expand_as(samples).clone()
        else:
            samples = samples + 0.25
        out = dict(latent_image, samples=samples)
        return out, dict(out)


@pytest.fixture
def loop(core, tmp_path, monkeypatch):
    """The stubbed core with LoopSampler; ComfyUI's output folder (save_latent's) in tmp_path."""
    core.mappings["SamplerCustom"] = core.node("SamplerCustom", LoopSampler.run)
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path))
    return core


def clock():
    """16 generated frames a second, saved at 16: duration d is ceil(16 d) frames."""
    return wan.make_clock(16.0, 1, 16.0)


def start_image():
    return torch.rand(1, 40, 36, 3, generator=torch.Generator().manual_seed(0))


def outputs(frames=41, conditioning="svi_pro", continue_motion=None, seed=7, seed_mode="increment", last_chunk="fit",
            color_anchor_strength=0.0, start=True, ending=None, vae=None, **overrides):
    """(images, frame_count, chunk_plan) of a run. Its keyframes (the keyframes override, else the start image at 0 s
    unless `start` is False) and the keyframe `ending` (an image) on the video's end frame."""
    kwargs: dict[str, Any]  # wan.generate's keyword arguments, each of its own type
    kwargs = dict(node_name="Test", high_model="high", low_model="low", positive=[["pos", {}]], negative=[["neg", {}]],
                  vae=vae or PixelVAE(), clock=clock(), width=WIDTH, height=HEIGHT, duration=frames / 16,
                  conditioning=conditioning, frames_per_chunk=LENGTH,
                  # an overlap of 5 frames in both by default: svi_pro 1 motion latent (1 + 4), standard 5 seed frames
                  continue_motion=(1 if conditioning == "svi_pro" else 2) if continue_motion is None else continue_motion,
                  shift=5.0, sampler_name="euler",
                  scheduler="simple", steps=4, denoise=1.0, split_step=2, cfg=1.0, cfg_low=-1.0, seed=seed, seed_mode=seed_mode,
                  last_chunk=last_chunk, color_anchor_strength=color_anchor_strength)
    kwargs.update(overrides)
    fps = kwargs["clock"]["audio_map_fps"]
    keys = kwargs.get("keyframes") or {"fps": fps, "keys": [(0, start_image())] if start else []}
    if ending is not None:
        keys = dict(keys, keys=[*keys["keys"], (wan.end_frame(wan.frames_to_cover(kwargs["duration"], kwargs["clock"])), ending)])
    kwargs["keyframes"] = keys
    return wan.generate(**kwargs)


def run(**kwargs):
    """The frames of a run."""
    return outputs(**kwargs)[0]


def saved(name="video"):
    """The latent the save_latent experiment saved as `name`, read back by core's Load Latent."""
    return load_latent(f"{wan.LATENT_FOLDER}/{name}.latent [output]")["samples"]


def run_saved(**kwargs):
    """(images, the svi_pro video's latent): a run with the save_latent experiment, the latent read back."""
    return run(save_latent="video", **kwargs), saved()


def sampled(seed, count=5):
    """A chunk's latents as LoopSampler leaves them after both passes, one value per latent."""
    return [seed * 1000 + t + 0.25 for t in range(count)]


def latent_values(latent):
    return latent[0, 0, :, 0, 0].tolist()


def first_passes(recorder):
    return [call for call in recorder.of("SamplerCustom") if call["add_noise"]]


def chunk_lengths(recorder):
    return [wan.frame_count(call["latent_image"]["samples"].shape[2]) for call in first_passes(recorder)]


def given_clip(latents=5):
    """A clip's latent as a T2V run leaves it, its latents 500 + t."""
    return (500.0 + torch.arange(latents, dtype=torch.float32)).view(1, 1, -1, 1, 1).expand(1, 16, latents, 3, 4).clone()


# --- the frames and the plan ------------------------------------------------------------------------------------

@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
@pytest.mark.parametrize("make_clock, duration, last_chunk, plan, total", [
    ((16.0, 1, 16.0), 41 / 16, "fit", [17, 17, 17], 41),  # 17 + 12 + 12
    ((16.0, 1, 16.0), 30 / 16, "fit", [17, 17, 9], 30),  # the last chunk snapped up to 1 + 4 + 4
    ((16.0, 1, 16.0), 30 / 16, "full", [17, 17, 17], 30),
    ((16.0, 1, 16.0), 30 / 16, "min29", [17, 17, 17], 30),  # 29 capped at frames_per_chunk
    ((16.0, 2, 30.0), 2.0, "fit", [17, 17, 9], 31),  # 60 frames at 30 fps: 31 generated, interpolated x2
    ((25.0, 1, 30.0, "resample"), 0.5, "fit", [13], 13),  # 15 frames at 30 fps: 13 generated at 25
])
def test_the_frames_and_the_chunks_come_from_the_duration_the_clock_and_last_chunk(loop, conditioning, make_clock, duration,
                                                                                   last_chunk, plan, total):
    svi_pro = conditioning == "svi_pro"  # standard chains on frames: it keeps no latent to save
    images, frame_count, chunk_plan = outputs(conditioning=conditioning, last_chunk=last_chunk, clock=wan.make_clock(*make_clock),
                                              duration=duration, save_latent="video" if svi_pro else "")
    assert total == wan.frames_to_cover(duration, wan.make_clock(*make_clock))
    assert chunk_lengths(loop) == plan
    assert images.shape == (total, HEIGHT, WIDTH, 3) and frame_count == total
    # the chunks, the frames they cover (each later one overlapping the one before by 5), the frames kept
    produced = sum(plan) - 5 * (len(plan) - 1)
    assert chunk_plan == (f"{' + '.join(map(str, plan))} -> {produced} produced -> {total} frames ({conditioning}, from the start image, "
                          f"overlap 5, last_chunk {last_chunk})")
    if svi_pro:  # the saved latent: the fewest latents the frames decode from
        assert saved().shape[2] == wan.latent_count(wan.snap_up(total))


# --- svi_pro ------------------------------------------------------------------------------------------------------

def anchor_of(image, vae=None):
    """The anchor latent of a start image: fitted with SVI's kernel (the official PIL bicubic), encoded alone."""
    return (vae or PixelVAE()).encode(wan.resized(image[:1], WIDTH, HEIGHT, wan.BICUBIC_AA))


def test_svi_pro_chunks_hand_their_latents_on_and_each_is_decoded_on_its_own(loop):
    vae = PixelVAE()
    images, latent = run_saved(vae=vae)
    assembled = latent
    # chunk 0 whole, then each later chunk's latents after its anchor and motion latent
    assert latent_values(assembled) == sampled(7) + sampled(8)[2:] + sampled(9)[2:]
    assert assembled.shape == (1, 16, 11, 3, 4)
    # one VAE encode (the anchor, alone); each chunk's sampled latent decoded on its own
    assert len(vae.encoded) == 1 and vae.encoded[0].shape[0] == 1
    decodes = [call["samples"]["samples"] for call in loop.of("VAEDecode")]
    assert [latent_values(d) for d in decodes] == [sampled(7), sampled(8), sampled(9)]
    # the official stitching: chunk 0 whole, every later chunk without its first 1 + 4 frames
    chunks = [PixelVAE().decode(d) for d in decodes]
    assert torch.equal(images, torch.cat((chunks[0], chunks[1][5:], chunks[2][5:])))
    # the seams at 17 and 29: the first frame each chunk adds; the frames equal the one-pass decode (the
    # fake VAE has no temporal context)
    assert images[17, 0, 0, 0].item() == sampled(8)[2] and images[29, 0, 0, 0].item() == sampled(9)[2]
    assert torch.equal(images, PixelVAE().decode(assembled))


def test_svi_pro_decodes_once_as_a_pod_experiment(loop):
    images, latent = run_saved(frames=35, svi_decode="once")
    (decode,) = loop.of("VAEDecode")  # the whole latent, one pass, cut at the duration
    assert torch.equal(decode["samples"]["samples"], latent)
    assert images.shape[0] == 35 and torch.equal(images, PixelVAE().decode(latent)[:35])


def test_svi_pro_per_chunk_decodes_only_the_latents_its_frames_need(loop):
    images, latent = run_saved(frames=35)  # fit: 17 + 17 + 13, the last chunk's 11 frames kept of 13
    decodes = [call["samples"]["samples"].shape[2] for call in loop.of("VAEDecode")]
    assert chunk_lengths(loop) == [17, 17, 13] and decodes == [5, 5, 4]
    assert images.shape[0] == 35 and torch.equal(images, PixelVAE().decode(latent)[:35])


def test_svi_pro_conditions_every_chunk_on_the_anchor_and_the_last_latents(loop):
    run()
    highs = first_passes(loop)
    assert len(highs) == 3
    for call, last in zip(highs, [None, sampled(7)[4], sampled(8)[4]]):
        concat = call["positive"][0][1]["concat_latent_image"]
        assert torch.equal(concat[:, :, :1], anchor_of(start_image())), "the anchor, every chunk"
        if last is not None:
            assert bool((concat[:, :, 1] == last).all()), "the previous chunk's last latent"


def test_svi_pro_two_motion_latents(loop):
    # overlap 9: 17 + 8 = 25 frames in two chunks
    _, latent = run_saved(frames=25, continue_motion=2)
    assert latent_values(latent) == sampled(7) + sampled(8)[3:]
    concat = first_passes(loop)[1]["positive"][0][1]["concat_latent_image"]
    assert concat[0, 0, 1:3, 0, 0].tolist() == sampled(7)[3:5]


def test_a_short_first_svi_pro_chunk_is_the_anchor_and_padding(loop):
    images, latent = run_saved(frames=5)  # one chunk of 2 latents: the anchor and one padding latent
    assert chunk_lengths(loop) == [5] and images.shape[0] == 5 and latent.shape[2] == 2


def test_svi_pro_continues_a_given_clip_anchored_on_its_frame_0_encoded_again(loop):
    vae = PixelVAE()
    given = given_clip(5)  # 17 frames
    images, latent = run_saved(frames=41, start=False, continue_from=given, vae=vae)
    # the clip once, then two chunks of 12 new frames each (seeds 7 and 8: the first new chunk is chunk 0)
    assert chunk_lengths(loop) == [17, 17]
    assert latent_values(latent) == [500.0 + t for t in range(5)] + sampled(7)[2:] + sampled(8)[2:]
    decodes = [call["samples"]["samples"] for call in loop.of("VAEDecode")]
    # the anchor: latent 0 decoded alone (one latent), that frame encoded alone, E(D(z0)); not z0 itself
    assert torch.equal(decodes[0], given[:, :, :1])
    frame0 = PixelVAE().decode(given[:, :, :1])
    assert len(vae.encoded) == 1 and torch.equal(vae.encoded[0], frame0)
    first = first_passes(loop)[0]["positive"][0][1]["concat_latent_image"]
    assert torch.equal(first[:, :, :1], PixelVAE().encode(frame0)) and not torch.equal(first[:, :, :1], given[:, :, :1])
    assert first[0, 0, 1, 0, 0].item() == 504.0, "its last latent the first new chunk's motion"
    # the clip decoded on its own, then each new chunk on its own
    assert torch.equal(decodes[1], given) and len(decodes) == 4
    assert images.shape[0] == 41 and torch.equal(images[:17], PixelVAE().decode(given))
    assert torch.equal(images, PixelVAE().decode(latent))


def test_svi_pro_s_sampled_anchor_after_a_given_clip_is_a_pod_experiment(loop):
    vae = PixelVAE()
    given = given_clip(5)
    run(frames=41, start=False, continue_from=given, vae=vae, continue_anchor="sampled")
    first = first_passes(loop)[0]["positive"][0][1]["concat_latent_image"]
    assert torch.equal(first[:, :, :1], given[:, :, :1]) and vae.encoded == []
    assert latent_values(loop.of("VAEDecode")[0]["samples"]["samples"]) == latent_values(given)  # no 1-frame decode


def test_svi_pro_resizes_with_core_s_bilinear_as_a_pod_experiment(loop):
    import comfy.utils

    vae = PixelVAE()
    run(vae=vae, resize_kernel="core_bilinear")
    core = comfy.utils.common_upscale(start_image().movedim(-1, 1), WIDTH, HEIGHT, "bilinear", "center").movedim(1, -1)
    assert torch.equal(vae.encoded[0], core)
    with pytest.raises(ValueError, match="resize_kernel must be one of official, core_bilinear"):
        run(resize_kernel="lanczos")


# --- a keyframe on the video's end on svi_pro: FLF design B on the end-locked plan --------------------------------

def end_key():
    return torch.rand(1, 40, 36, 3, generator=torch.Generator().manual_seed(5))


def test_svi_pro_ends_on_the_end_keyframe_in_sequence(loop):
    vae = PixelVAE()
    # 30 frames: the lock ends on 32 (hold 3) and runs 17 frames from 16; chunk 1 (at 12) is cut back at the
    # lock's seed, so the lock's motion is latent 5, chunk 1's latent 2
    images, latent = run_saved(frames=30, vae=vae, ending=end_key())
    assert chunk_lengths(loop) == [17, 17, 17]
    lock = first_passes(loop)[2]["positive"][0][1]
    concat = lock["concat_latent_image"]
    assert torch.equal(concat[:, :, :1], anchor_of(start_image()))
    assert concat[0, 0, 1, 0, 0].item() == sampled(8)[2]
    # the end latent: the last latent of one encode of [anchor, gray, end x 4]
    clip = vae.encoded[1]
    fitted = wan.resized(end_key(), WIDTH, HEIGHT, wan.BICUBIC_AA)[0]
    assert len(vae.encoded) == 2 and clip.shape[0] == 17
    assert torch.equal(clip[0], wan.resized(start_image()[:1], WIDTH, HEIGHT, wan.BICUBIC_AA)[0])
    assert all(torch.equal(frame, fitted) for frame in clip[13:]) and bool((clip[1:13] == 0.5).all())
    assert torch.equal(concat[:, :, 4:], PixelVAE().encode(clip)[:, :, 4:])
    assert torch.equal(lock["concat_mask"], wan.concat_mask(5, 1, 4, 3, 4))
    # the latent: chunk 1's latents past the lock's seed overwritten by the lock's, end slot included
    assert latent_values(latent) == sampled(7) + sampled(8)[2:3] + sampled(9)[2:]
    # per chunk: chunk 0 whole, chunk 1 up to the lock's seed (frames 17-20: its first 3 latents decoded), the
    # lock from frame 21; the last frame (29) is the end slot's first sub-row (3 - hold = 0)
    decodes = [call["samples"]["samples"] for call in loop.of("VAEDecode")]
    assert [d.shape[2] for d in decodes] == [5, 3, 5]
    assert images.shape[0] == 30
    assert images[20, 0, 0, 0].item() == sampled(8)[2] and images[21, 0, 0, 0].item() == sampled(9)[2]
    assert images[29, 0, 0, 0].item() == sampled(9)[4]
    assert torch.equal(images, PixelVAE().decode(latent)[:30])


def test_svi_pro_s_end_lock_decoded_once(loop):
    images, latent = run_saved(frames=30, ending=end_key(), svi_decode="once")
    (decode,) = loop.of("VAEDecode")
    assert torch.equal(decode["samples"]["samples"], latent) and latent.shape[2] == 9
    assert images.shape[0] == 30 and images[29, 0, 0, 0].item() == sampled(9)[4]


@pytest.mark.parametrize("last_chunk", ["fit", "full", "min29"])
def test_last_chunk_is_not_used_with_a_keyframe_on_the_end(loop, last_chunk, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        images = run(frames=30, last_chunk=last_chunk, ending=end_key())
    assert chunk_lengths(loop) == [17, 17, 17] and images.shape[0] == 30
    assert "last_chunk {} is not used".format(last_chunk) in caplog.text


def test_the_chunk_plan_names_the_given_clip_and_the_end_keyframe(loop):
    """30 frames ending on a keyframe on the end line: the lock ends on frame 32 (the 4k + 1 grid past 30), the
    chunks cover 33; after a given clip of 17 frames, the one lock from its seed (12) to 28."""
    _, _, ending = outputs(frames=30, ending=end_key())
    assert ending == ("17 + 17 + 17 -> 33 produced -> 30 frames (svi_pro, from the start image, overlap 5, keyframes at "
                      "frames 32, ending on the last keyframe)")
    _, count, after = outputs(frames=29, start=False, continue_from=given_clip(5), ending=end_key())
    assert after == ("17 -> 29 produced -> 29 frames (svi_pro, after the given 17 frames, overlap 5, keyframes at frames 28, "
                     "ending on the last keyframe)")
    assert count == 29


def test_svi_pro_end_lock_after_a_given_clip(loop):
    vae = PixelVAE()
    given = given_clip(5)  # 17 frames: the lock starts at the clip's seed (12) and runs 17 frames to 28
    images, latent = run_saved(frames=29, start=False, continue_from=given, vae=vae, ending=end_key())
    assert chunk_lengths(loop) == [17]
    frame0 = PixelVAE().decode(given[:, :, :1])
    # two encodes: the anchor (frame 0 decoded alone) and the lock's clip, which starts on that frame
    assert len(vae.encoded) == 2 and torch.equal(vae.encoded[0], frame0) and torch.equal(vae.encoded[1][0], frame0[0])
    assert images.shape[0] == 29 and torch.equal(images[:17], PixelVAE().decode(given))
    assert latent_values(latent) == [500.0 + t for t in range(5)] + sampled(7)[2:]


def test_the_standalone_end_is_a_pod_experiment(loop):
    vae = PixelVAE()
    # SA-END: the end image encoded alone at the last slot, its 4 rows known; that slot is never shown
    images, latent = run_saved(frames=30, vae=vae, ending=end_key(), end_lock="standalone")
    lock = first_passes(loop)[2]["positive"][0][1]
    fitted = wan.resized(end_key(), WIDTH, HEIGHT, wan.BICUBIC_AA)
    assert torch.equal(lock["concat_latent_image"][:, :, 4:], PixelVAE().encode(fitted))
    assert torch.equal(lock["concat_mask"], wan.concat_mask(5, 1, 4, 3, 4))
    # the output ends 4 frames before the lock's end (frame 28), its latent without the end slot
    assert images.shape[0] == 29 and latent.shape[2] == 8
    assert latent_values(latent) == sampled(7) + sampled(8)[2:3] + sampled(9)[2:4]
    assert loop.of("VAEDecode")[-1]["samples"]["samples"].shape[2] == 4


def test_the_end_lock_on_the_high_expert_only_is_a_pod_experiment(loop):
    run(frames=30, ending=end_key(), end_lock_experts="high")
    high, low = loop.of("SamplerCustom")[4:6]  # the lock's two passes
    assert torch.equal(high["positive"][0][1]["concat_mask"], wan.concat_mask(5, 1, 4, 3, 4))
    assert torch.equal(low["positive"][0][1]["concat_mask"], wan.concat_mask(5, 1, 0, 3, 4))
    assert torch.equal(low["negative"][0][1]["concat_mask"], wan.concat_mask(5, 1, 0, 3, 4))
    plain = low["positive"][0][1]["concat_latent_image"]
    assert torch.equal(plain[:, :, :4], high["positive"][0][1]["concat_latent_image"][:, :, :4])
    assert not torch.equal(plain[:, :, 4:], high["positive"][0][1]["concat_latent_image"][:, :, 4:])
    # both passes get the lock's conditioning by default
    loop.calls.clear()
    run(frames=30, ending=end_key())
    high, low = loop.of("SamplerCustom")[4:6]
    assert high["positive"] is low["positive"]


@pytest.mark.parametrize("svi_decode", ["per_chunk", "once"])
def test_a_resumed_run_equals_the_full_run(loop, svi_decode, caplog):
    # every locked arm shares chunks 0-1: the earlier run (no end image: the same chunks 0-1) saves its latent
    # (save_latent), core's Load Latent reads it back as the next run's continue_from, and that run samples only
    # the lock
    full_images, full_latent = run_saved(frames=30, ending=end_key(), svi_decode=svi_decode)
    loop.calls.clear()
    with caplog.at_level(logging.WARNING):
        run(frames=41, svi_decode=svi_decode, save_latent="earlier")
    assert "save_latent (pod experiment): the video's 11 latents saved; Load Latent reads them as " \
           "'latents/earlier.latent [output]'" in caplog.text
    prefix = saved("earlier")
    loop.calls.clear()
    images, latent = run_saved(frames=30, ending=end_key(), svi_decode=svi_decode, continue_from=prefix,
                               resume_from_chunk=2)
    assert [call["noise_seed"] for call in first_passes(loop)] == [9]  # chunk 2 only, its own seed
    assert torch.equal(latent, full_latent)
    assert torch.equal(images, full_images[21:])  # the frames from the lock's first new frame on
    with pytest.raises(ValueError, match="resumes an svi_pro run from its start image without the colour anchor: place the "
                                         "start image at 0 s on the Prompt Timeline"):
        run(frames=30, ending=end_key(), start=False, continue_from=prefix, resume_from_chunk=2)
    with pytest.raises(ValueError, match="resume_from_chunk must be 0 to 2"):
        run(frames=30, ending=end_key(), continue_from=prefix, resume_from_chunk=3)


# --- keyframes on svi_pro: design B generalised, and the Well-Made arms ------------------------------------------

def key_image(seed):
    return torch.rand(1, 40, 36, 3, generator=torch.Generator().manual_seed(seed))


def keyframes(*frames, fps=16.0):
    """A BCV_KEYFRAMES of the start image at frame 0 and keyframes at `frames` (images key_image(10 + i))."""
    return {"fps": fps, "keys": [(0, start_image())] + [(frame, key_image(10 + index)) for index, frame in enumerate(frames)]}


def fitted(image, kernel=None):
    return wan.resized(image[:1], WIDTH, HEIGHT, kernel or wan.BICUBIC_AA)


def test_svi_pro_ends_a_chunk_on_each_keyframe_in_sequence(loop):
    """41 frames, keyframes on 16 and 40 (the video's end): the lock on 16 is the first chunk; a free chunk at 12;
    the lock on 40 at 24. Each lock's end latent is the last latent of one encode of [anchor, gray, keyframe] (its
    frame known: 1 row); the anchor stays the start image; the lock's sampled end latent is the next chunk's
    motion."""
    vae = PixelVAE()
    images, latent = run_saved(frames=41, vae=vae, keyframes=keyframes(16, 40))
    assert chunk_lengths(loop) == [17, 17, 17]
    first, free, last = (call["positive"][0][1] for call in first_passes(loop))
    assert len(vae.encoded) == 3  # the anchor, then each lock's clip
    for lock, clip, key in ((first, vae.encoded[1], key_image(10)), (last, vae.encoded[2], key_image(11))):
        assert torch.equal(lock["concat_latent_image"][:, :, :1], anchor_of(start_image()))
        assert clip.shape[0] == 17 and torch.equal(clip[0], fitted(start_image())[0]) and torch.equal(clip[16], fitted(key)[0])
        assert bool((clip[1:16] == 0.5).all())
        assert torch.equal(lock["concat_latent_image"][:, :, 4:], PixelVAE().encode(clip)[:, :, 4:])
        assert torch.equal(lock["concat_mask"], wan.concat_mask(5, 1, 1, 3, 4))  # the start frame and the keyframe's row
    assert free["concat_latent_image"][0, 0, 1, 0, 0].item() == sampled(7)[4], "the first lock's end latent, as sampled"
    assert torch.equal(free["concat_mask"], wan.concat_mask(5, 1, 0, 3, 4))
    assert last["concat_latent_image"][0, 0, 1, 0, 0].item() == sampled(8)[4]
    assert latent_values(latent) == sampled(7) + sampled(8)[2:] + sampled(9)[2:]
    # the keyframes' frames show the locks' end latents' last rows
    assert images.shape[0] == 41 and images[16, 0, 0, 0].item() == sampled(7)[4] and images[40, 0, 0, 0].item() == sampled(9)[4]
    assert torch.equal(images, PixelVAE().decode(latent)[:41])


def test_the_chunks_after_the_last_keyframe_run_as_last_chunk_says(loop):
    # 41 frames, a keyframe on 16: the lock is chunk 0; then chained chunks of 17 at 12 and 24 (fit)
    _, _, chunk_plan = outputs(frames=41, keyframes=keyframes(16))
    assert chunk_lengths(loop) == [17, 17, 17]
    assert chunk_plan == ("17 + 17 + 17 -> 41 produced -> 41 frames (svi_pro, from the start image, overlap 5, keyframes at "
                          "frames 16, last_chunk fit)")
    loop.calls.clear()
    # 35 frames: after 29 made, 6 more: fit snaps the last chunk to 13 frames, full runs 17
    run(frames=35, keyframes=keyframes(16), last_chunk="fit")
    assert chunk_lengths(loop) == [17, 17, 13]
    loop.calls.clear()
    run(frames=35, keyframes=keyframes(16), last_chunk="full")
    assert chunk_lengths(loop) == [17, 17, 17]


def test_the_keyframe_input_errors(loop):
    with pytest.raises(ValueError, match="placed at 15 fps .* at 16 fps"):
        run(frames=41, keyframes=keyframes(16, fps=15.0))
    with pytest.raises(ValueError, match=r"the keyframe at frame 44 \(2.75 s\) is past the video's end \(frame 40"):
        run(frames=41, keyframes=keyframes(44))
    with pytest.raises(ValueError, match=r"The chunk that ends on the keyframe at frame 20 \(1.25 s\) would add only 4 frames "
                                         r"after the keyframe at frame 16 .*space the locks at least 8 frames apart"):
        run(frames=41, keyframes=keyframes(16, 20))
    with pytest.raises(ValueError, match=r"the keyframe at frame 4 \(0.25 s\): on svi_pro the first chunk needs the anchor, a "
                                         r"free latent and the keyframe's latent: move it to frame 8 or later"):
        run(frames=41, keyframes=keyframes(4))
    assert loop.of("SamplerCustom") == []  # refused before anything is sampled


def test_the_well_made_arms(loop):
    """end_lock standalone + keyframe_anchor keyframe + seam_blend linear5, 41 frames, a keyframe on 16: the lock
    holds the keyframe encoded alone (4 rows known) and its sampled end latent is cut: the chunk after it is
    chained at 8, on the latent before it, anchored on the keyframe encoded alone; every seam's last 5 shared
    frames are KJNodes' linear_blend of the frames before it and the chunk's own."""
    vae = PixelVAE()
    images, latent = run_saved(frames=41, vae=vae, keyframes=keyframes(16), end_lock="standalone",
                               keyframe_anchor="keyframe", seam_blend="linear5")
    assert chunk_lengths(loop) == [17, 17, 17, 9]
    lock, after, later, last = (call["positive"][0][1] for call in first_passes(loop))
    alone = PixelVAE().encode(fitted(key_image(10)))
    assert torch.equal(lock["concat_latent_image"][:, :, 4:], alone)
    assert torch.equal(lock["concat_mask"], wan.concat_mask(5, 1, 4, 3, 4))
    assert torch.equal(lock["concat_latent_image"][:, :, :1], anchor_of(start_image()))
    for chunk in (after, later, last):
        assert torch.equal(chunk["concat_latent_image"][:, :, :1], alone), "anchored on the keyframe"
    assert after["concat_latent_image"][0, 0, 1, 0, 0].item() == sampled(7)[3], "the latent before the cut end latent"
    assert latent_values(latent) == sampled(7)[:4] + sampled(8)[2:] + sampled(9)[2:] + sampled(10, 3)[2:]
    # the per-chunk decodes: the lock without its end latent (13 frames), then each chained chunk on its own
    decodes = [PixelVAE().decode(call["samples"]["samples"]) for call in loop.of("VAEDecode")]
    assert [d.shape[0] for d in decodes] == [13, 17, 17, 9]
    alpha = torch.linspace(0, 1, 7)[1:-1].view(-1, 1, 1, 1)
    expected = torch.empty_like(images)
    expected[:13] = decodes[0]
    for index, start in ((1, 8), (2, 20), (3, 32)):  # (1 - a) * the frames before the seam + a * the chunk's own
        own = decodes[index][:41 - start]
        expected[start:start + 5] = (1 - alpha) * expected[start:start + 5] + alpha * own[:5]
        expected[start + 5:start + own.shape[0]] = own[5:]
    assert torch.allclose(images, expected, rtol=0, atol=1e-6)


def test_the_keyframe_anchor_alone_anchors_the_next_lock_s_clip_on_the_keyframe(loop):
    # keyframe_anchor keyframe, design B locks: the second lock's in-sequence clip starts on the first keyframe
    vae = PixelVAE()
    run(frames=41, vae=vae, keyframes=keyframes(16, 40), keyframe_anchor="keyframe")
    free, last = (call["positive"][0][1] for call in first_passes(loop)[1:])
    alone = PixelVAE().encode(fitted(key_image(10)))
    assert torch.equal(free["concat_latent_image"][:, :, :1], alone) and torch.equal(last["concat_latent_image"][:, :, :1], alone)
    second_clip = vae.encoded[-1]
    assert second_clip.shape[0] == 17 and torch.equal(second_clip[0], fitted(key_image(10))[0])


def test_the_seam_blend_crossfades_every_seam_without_keyframes(loop):
    images = run(frames=41, seam_blend="linear5")
    decodes = [PixelVAE().decode(call["samples"]["samples"]) for call in loop.of("VAEDecode")]
    alpha = torch.linspace(0, 1, 7)[1:-1].view(-1, 1, 1, 1)
    assert torch.equal(images[:12], decodes[0][:12])
    assert torch.allclose(images[12:17], (1 - alpha) * decodes[0][12:17] + alpha * decodes[1][:5], rtol=0, atol=1e-6)
    assert torch.allclose(images[24:29], (1 - alpha) * decodes[1][12:17] + alpha * decodes[2][:5], rtol=0, atol=1e-6)
    assert torch.equal(images[29:], decodes[2][5:])


@pytest.mark.parametrize("switch, value", [("end_lock", "standalone"), ("keyframe_anchor", "keyframe"),
                                           ("seam_blend", "linear5")])
def test_the_well_made_arms_are_svi_pro_only(loop, switch, value):
    with pytest.raises(ValueError, match=f"{switch} {value} \\(a pod experiment\\) is an svi_pro arm"):
        run(conditioning="standard", **{switch: value})
    with pytest.raises(ValueError, match=f"{switch} must be one of"):
        run(**{switch: "other"})


def test_the_seam_blend_needs_the_per_chunk_decode(loop):
    with pytest.raises(ValueError, match="seam_blend linear5 .* set svi_decode per_chunk"):
        run(seam_blend="linear5", svi_decode="once")


# --- standard -----------------------------------------------------------------------------------------------------

def test_standard_chunks_start_from_the_last_frames_which_are_trimmed_off(loop):
    vae = PixelVAE()
    images = run(conditioning="standard", vae=vae)
    decodes = loop.of("VAEDecode")
    assert len(decodes) == 3 and len(vae.encoded) == 3  # each chunk's clip encoded, each chunk decoded
    chunks = [PixelVAE().decode(call["samples"]["samples"]) for call in decodes]
    # chunk 0 whole, then each later chunk's frames after the 5 it started from
    assert torch.equal(images, torch.cat((chunks[0], chunks[1][5:], chunks[2][5:])))
    # chunk k started from the output's last 5 frames before it, known on their own rows
    for index in (1, 2):
        start = 17 + 12 * (index - 1)
        assert torch.equal(vae.encoded[index][:5], images[start - 5:start])
        mask = first_passes(loop)[index]["positive"][0][1]["concat_mask"]
        assert torch.equal(mask, wan.concat_mask(5, 5, 0, 3, 4))
    # chunk 0 from the start image (one frame), as the official Wan I2V
    assert torch.equal(first_passes(loop)[0]["positive"][0][1]["concat_mask"], wan.concat_mask(5, 1, 0, 3, 4))


@pytest.mark.parametrize("continue_motion, seed_frames, frames", [(1, 1, 33), (2, 5, 29), (3, 9, 25)])
def test_standard_continue_motion_n_seeds_a_chunk_with_the_frames_of_n_latents(loop, continue_motion, seed_frames, frames):
    # 4(n - 1) + 1 seed frames, each known on its own rows: 1 (the official Wan I2V conditioning), 5, 9; two chunks of 17
    images = run(frames=frames, conditioning="standard", continue_motion=continue_motion)
    assert chunk_lengths(loop) == [17, 17]
    assert torch.equal(first_passes(loop)[1]["positive"][0][1]["concat_mask"], wan.concat_mask(5, seed_frames, 0, 3, 4))
    assert images.shape[0] == frames


def test_standard_ends_on_the_end_keyframe_on_the_end_locked_plan(loop):
    vae, end = PixelVAE(), end_key()
    # 30 frames at overlap 5: the lock runs 17 frames from 16 and ends on 32 (hold 3); chunk 1 is cut back at
    # its seed, frames 16-20
    images = run(frames=30, conditioning="standard", ending=end, vae=vae)
    assert chunk_lengths(loop) == [17, 17, 17]
    masks = [call["positive"][0][1]["concat_mask"] for call in first_passes(loop)]
    assert torch.equal(masks[0], wan.concat_mask(5, 1, 0, 3, 4)) and torch.equal(masks[1], wan.concat_mask(5, 5, 0, 3, 4))
    assert torch.equal(masks[2], wan.concat_mask(5, 5, 4, 3, 4))
    # the lock starts from the output's frames 16-20 and holds the end image (plain bicubic) over its last 4
    lock = vae.encoded[2]
    assert torch.equal(lock[:5], images[16:21])
    fitted = wan.resized(end, WIDTH, HEIGHT, wan.BICUBIC)[0]
    assert all(torch.equal(frame, fitted) for frame in lock[13:])
    # the output: chunk 1's frames past 20 are the lock's
    decodes = [PixelVAE().decode(call["samples"]["samples"]) for call in loop.of("VAEDecode")]
    assert torch.equal(images[17:21], decodes[1][5:9]) and torch.equal(images[21:], decodes[2][5:14])


def test_standard_end_keyframe_in_one_chunk_is_core_first_last_frame(loop):
    vae = PixelVAE()
    run(frames=17, conditioning="standard", continue_motion=1, ending=end_key(), vae=vae)
    (mask,) = [call["positive"][0][1]["concat_mask"] for call in first_passes(loop)]
    known = [4 * latent + row for latent in range(5) for row in range(4) if mask[0, row, latent, 0, 0] == 0]
    assert known == [0, 1, 2, 3, 19]  # core WanFirstLastFrameToVideo at 17 frames: the first and the last frame


def test_standard_chunks_at_one_seed_frame_know_only_it(loop):
    # continue_motion 1 (the default): every chained chunk knows its first frame only, the
    # official Wan I2V mask, and adds 16 frames
    run(frames=33, conditioning="standard", continue_motion=1)
    assert chunk_lengths(loop) == [17, 17]
    assert torch.equal(first_passes(loop)[1]["positive"][0][1]["concat_mask"], wan.concat_mask(5, 1, 0, 3, 4))


def test_standard_ends_a_chunk_on_each_keyframe_as_core_first_last_frame(loop):
    """continue_motion 1 (one seed frame), 41 frames, a keyframe on 16: the lock is the first chunk, core FLF of
    the start image and the keyframe over its last frame (plain bicubic); the chunk after it starts from the
    keyframe's frame as decoded."""
    vae = PixelVAE()
    images = run(frames=41, conditioning="standard", continue_motion=1, keyframes=keyframes(16), vae=vae)
    assert chunk_lengths(loop) == [17, 17, 9]
    masks = [call["positive"][0][1]["concat_mask"] for call in first_passes(loop)]
    assert torch.equal(masks[0], wan.concat_mask(5, 1, 1, 3, 4)) and torch.equal(masks[1], wan.concat_mask(5, 1, 0, 3, 4))
    lock = vae.encoded[0]
    assert torch.equal(lock[16], fitted(key_image(10), wan.BICUBIC)[0]) and bool((lock[1:16] == 0.5).all())
    assert torch.equal(vae.encoded[1][0], images[16])


def test_standard_end_keyframe_is_not_colour_anchored(loop):
    # the lock is left as decoded: the output's last frame is the decoded end frame bit for bit
    images = run(frames=30, conditioning="standard", ending=end_key(), color_anchor_strength=0.5)
    lock = PixelVAE().decode(loop.of("VAEDecode")[-1]["samples"]["samples"])
    assert torch.equal(images[21:], lock[5:14])


def test_standard_continues_a_given_clip(loop):
    vae = PixelVAE()
    given = given_clip(5)  # 17 frames
    images = run(frames=41, conditioning="standard", start=False, continue_from=given, vae=vae)
    clip = PixelVAE().decode(given)
    assert chunk_lengths(loop) == [17, 17]
    # the clip decoded once, whole; its last 5 frames start the first new chunk; the output holds it once
    assert torch.equal(loop.of("VAEDecode")[0]["samples"]["samples"], given)
    assert torch.equal(vae.encoded[0][:5], clip[-5:])
    assert images.shape[0] == 41 and torch.equal(images[:17], clip)


# --- both -------------------------------------------------------------------------------------------------------------

def test_the_experts_and_their_split(loop):
    run(denoise=0.5)
    calls = loop.of("SamplerCustom")
    assert [call["model"][1] for call in calls] == ["high", "low"] * 3
    assert all(call["model"][2] == 5.0 for call in calls)
    sigmas = [call["sigmas"].tolist() for call in calls[:2]]
    assert sigmas == [pytest.approx([1.0, 0.9375, 0.8333]), pytest.approx([0.8333, 0.625, 0.0])]
    # the schedule is read off the shifted high expert
    (schedule,) = loop.of("BasicScheduler")
    assert schedule["model"] == ("shifted", "high", 5.0) and schedule["steps"] == 4 and schedule["scheduler"] == "simple"
    assert schedule["denoise"] == 0.5


def test_sigmas_override_replaces_the_schedule(loop):
    run(sigmas_override=torch.tensor([1.0, 0.5, 0.0]), split_step=1)
    assert loop.of("BasicScheduler") == []
    assert [call["sigmas"].tolist() for call in loop.of("SamplerCustom")[:2]] == [[1.0, 0.5], [0.5, 0.0]]


@pytest.mark.parametrize("conditioning, split", [("svi_pro", 2), ("standard", 1)])
def test_split_step_minus_1_is_the_conditioning_s_official_boundary(loop, conditioning, split):
    """svi_pro: SVI 2.0 Pro's switch_DiT_boundary 0.875; standard: I2V A14B's 0.900. 0.89 lies between."""
    run(conditioning=conditioning, split_step=-1, sigmas_override=torch.tensor([1.0, 0.89, 0.5, 0.0]), cfg=3.5, cfg_low=2.0)
    calls = loop.of("SamplerCustom")[:2]
    assert [len(call["sigmas"]) - 1 for call in calls] == [split, 3 - split]
    assert [call["cfg"] for call in calls] == [3.5, 2.0]


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
def test_split_step_minus_1_at_the_lightx2v_preset_is_split_2(loop, conditioning):
    run(conditioning=conditioning, split_step=2)
    preset = [(call["sigmas"].tolist(), call["cfg"]) for call in loop.of("SamplerCustom")]
    loop.calls.clear()
    run(conditioning=conditioning, split_step=-1)
    assert [(call["sigmas"].tolist(), call["cfg"]) for call in loop.of("SamplerCustom")] == preset


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
@pytest.mark.parametrize("seed_mode, seeds", [("increment", [7, 8, 9]), ("fixed", [7, 7, 7])])
def test_seeds(loop, conditioning, seed_mode, seeds):
    run(conditioning=conditioning, seed_mode=seed_mode)
    assert [call["noise_seed"] for call in loop.of("SamplerCustom")] == [s for s in seeds for _ in range(2)]


def test_save_latent_is_an_svi_pro_file_name(loop):
    with pytest.raises(ValueError, match="save_latent .* set conditioning svi_pro"):
        run(conditioning="standard", save_latent="video")
    for name in ("sub/video", "..", "a\\b"):
        with pytest.raises(ValueError, match="save_latent is a file name"):
            run(save_latent=name)
    assert loop.of("SamplerCustom") == []  # refused before anything is sampled


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
@pytest.mark.parametrize("start, given, message", [
    (False, False, r"No start image: place the start image at 0 s on the Prompt Timeline \(or connect continue_from to "
                   r"continue a clip\)"),
    (True, True, "continue_from is connected and the Prompt Timeline has a keyframe at 0 s, a start image: the video "
                 "starts from one of them"),
])
def test_the_video_starts_from_the_keyframe_at_0_s_or_continues_a_clip(loop, conditioning, start, given, message):
    """The keyframe at frame 0 is the start image; without one, continue_from's clip is the start; both, or
    neither, raise before anything is sampled. Later keyframes do not start the video."""
    with pytest.raises(ValueError, match=message):
        run(conditioning=conditioning, start=start, continue_from=given_clip() if given else None)
    with pytest.raises(ValueError, match="No start image"):
        run(conditioning=conditioning, keyframes={"fps": 16.0, "keys": [(16, key_image(10))]})
    assert loop.of("SamplerCustom") == []


@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
def test_a_given_clip_must_be_shorter_than_the_duration_and_the_video_s_size(loop, conditioning):
    with pytest.raises(ValueError, match="Raise duration above the clip's"):
        run(frames=17, conditioning=conditioning, start=False, continue_from=given_clip(5))
    with pytest.raises(ValueError, match="Set width and height"):
        run(conditioning=conditioning, start=False, continue_from=given_clip(5), width=48)


def test_a_given_clip_too_short_to_continue(loop):
    with pytest.raises(ValueError, match=r"its last 5 \(continue_motion 2\). Lower continue_motion"):
        run(conditioning="standard", start=False, continue_from=given_clip(1))
    with pytest.raises(ValueError, match=r"its last 2 \(continue_motion\). Lower continue_motion"):
        run(frames=41, continue_motion=2, start=False, continue_from=given_clip(1))


def test_a_chunk_not_above_the_overlap_raises(loop):
    with pytest.raises(ValueError, match="must exceed the overlap"):
        run(frames_per_chunk=9, continue_motion=2)
    with pytest.raises(ValueError, match="continue_motion must be a whole number of at least 1"):
        run(continue_motion=0)


# --- the colour anchor ----------------------------------------------------------------------------------------

def drifting_clip(spans, total):
    """Frames whose chunks after the first carry a growing colour cast."""
    base = 0.3 + 0.4 * torch.rand(total, HEIGHT, WIDTH, 3, generator=torch.Generator().manual_seed(4))
    clip = base.clone()
    for index, (start, count) in enumerate(spans[1:], 1):
        cast = torch.tensor([1.0 + 0.06 * index, 1.0, 1.0 - 0.05 * index])
        clip[start:start + count] = (base[start:start + count] * cast + 0.02 * index).clamp(0, 1)
    return clip


def lab_statistics(images):
    lab = wan.srgb_to_lab(images).reshape(-1, 3)
    return lab.mean(dim=0).tolist() + lab.std(dim=0, unbiased=False).tolist()


def chunk_decode(clip):
    """A VAEDecode that decodes chunk i's latent (LoopSampler: seed 7 + i) to the clip's frames it spans,
    chunk i at frame 12 i (17-frame chunks, overlap 5)."""
    def decode(vae, samples):
        latent = samples["samples"]
        index = int(latent[0, 0, 0, 0, 0].item() // 1000) - 7
        return (clip[12 * index:12 * index + wan.frame_count(latent.shape[2])].clone(),)
    return decode


@pytest.mark.parametrize("strength", [0.0, 1.0])
@pytest.mark.parametrize("frames, spans", [
    (41, [(0, LENGTH), (17, 12), (29, 12)]),  # three chunks, every frame they make
    (35, [(0, LENGTH), (17, 12), (29, 6)]),  # the last chunk's frames cut at the duration
])
def test_the_svi_pro_color_anchor_moves_every_later_chunk_to_the_first(loop, strength, frames, spans):
    clip = drifting_clip(spans, 41)
    loop.mappings["VAEDecode"] = loop.node("VAEDecode", chunk_decode(clip))
    images = run(frames=frames, color_anchor_strength=strength)
    assert images.shape[0] == frames
    reference = lab_statistics(clip[:LENGTH])
    assert torch.equal(images[:LENGTH], clip[:LENGTH])
    for start, count in spans[1:]:
        got = lab_statistics(images[start:start + count])
        if strength:
            assert got == pytest.approx(reference, abs=0.02)
        else:
            assert torch.equal(images[start:start + count], clip[start:start + count])
            assert got != pytest.approx(reference, abs=0.5)


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_the_standard_color_anchor_maps_each_chunk_s_overlap_onto_its_start(loop, strength):
    # chunk k decodes to the base frames it spans with its own colour cast: anchored, every chunk is
    # moved back onto the base (one transfer from its 5 regenerated frames onto the 5 it started from)
    base = 0.3 + 0.4 * torch.rand(41, HEIGHT, WIDTH, 3, generator=torch.Generator().manual_seed(6))
    decodes = []

    def decode(vae, samples):
        index, frames = len(decodes), wan.frame_count(samples["samples"].shape[2])
        start = 0 if index == 0 else 17 + 12 * (index - 1) - 5
        cast = torch.tensor([1.0 + 0.06 * index, 1.0, 1.0 - 0.05 * index])
        decodes.append(start)
        return ((base[start:start + frames] * cast + 0.02 * index).clamp(0, 1),)

    loop.mappings["VAEDecode"] = loop.node("VAEDecode", decode)
    images = run(conditioning="standard", color_anchor_strength=strength)
    assert torch.equal(images[:17], base[:17])
    for start in (17, 29):
        got, want = lab_statistics(images[start:start + 12]), lab_statistics(base[start:start + 12])
        off = max(abs(g - w) for g, w in zip(got, want))  # Lab units (L 0 to 100)
        assert off < 0.1 if strength else off > 1.0


def test_the_svi_pro_color_anchor_leaves_the_end_locked_chunk(loop):
    spans = [(0, LENGTH), (17, 4), (21, 9)]  # 30 frames: chunk 1 cut back at the lock's seed
    clip = drifting_clip(spans, 41)
    loop.mappings["VAEDecode"] = loop.node("VAEDecode", lambda vae, samples: (
        clip[[0, 12, 16][int(samples["samples"][0, 0, 0, 0, 0].item() // 1000) - 7]:][
            :wan.frame_count(samples["samples"].shape[2])].clone(),))
    images = run(frames=30, ending=end_key(), color_anchor_strength=1.0)
    assert torch.equal(images[21:], clip[21:30])  # the lock as decoded: the video ends on the end image
    assert lab_statistics(images[17:21]) == pytest.approx(lab_statistics(clip[:LENGTH]), abs=0.02)


# --- the VAE facts the loop relies on, on core's own WanVAE (tiny, random weights, float64) ---------------------

def tiny_wan_vae():
    """Core's WanVAE at dim 4, every weight seeded (core's layers skip their init: empty memory)."""
    from comfy.ldm.wan.vae import WanVAE

    vae = WanVAE(dim=4, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                 temperal_downsample=[False, True, True], dropout=0.0).to(torch.float64)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in vae.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=torch.float64) * 0.2)
    return vae


def test_latent_0_decodes_alone_to_frame_0_and_the_last_latent_only_to_the_last_4_frames():
    # continue_from's anchor decodes latent 0 alone (one latent, frame 0 as in the whole decode);
    # SA-END drops its end latent before decoding (the frames before it as with it); both to float64
    # rounding: a decode of another length can sum in another order on the CPU
    vae = tiny_wan_vae()
    latents = torch.randn(1, 4, 6, 2, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        whole = vae.decode(latents)
        assert bool(torch.isfinite(whole).all()) and whole.shape[2] == 21
        assert torch.allclose(vae.decode(latents[:, :, :1]), whole[:, :, :1], rtol=0, atol=1e-12)
        assert torch.allclose(vae.decode(latents[:, :, :5]), whole[:, :, :-4], rtol=0, atol=1e-12)


# --- the Prompt Timeline --------------------------------------------------------------------------------------

@pytest.mark.parametrize("conditioning", ["svi_pro", "standard"])
@pytest.mark.parametrize("start", [True, False])
def test_a_timeline_s_blocks_reach_each_chunk_at_its_place(loop, timeline_calls, server, conditioning, start):
    """41 frames in chunks of 17 overlapping 5: from a start image chunks at frames 0, 12 and 24 (global latents
    0, 3, 6); after a given clip of 17 frames chunks at 12 and 24. Blocks 0-1 s and 1-2.5625 s at 16 fps: frames
    0, 16, 41, global latents 0, 5, 11; each chunk gets them minus its first latent before both experts sample
    it, both experts patched once with one shared Prompt Relay. The seams sent are where each chunk's own frames
    start (17 and 29: after the given clip, its end too)."""
    positive = positive_with(note((0.0, 1.0, [(1, 2)]), (1.0, 41 / 16, [(2, 4)])))
    outputs(conditioning=conditioning, positive=positive, start=start, continue_from=None if start else given_clip(5))
    # on the experts' one clones (the stub ModelSamplingSD3's), in place
    shifted = [("shifted", "high", 5.0), ("shifted", "low", 5.0)]
    assert [model for model, _ in timeline_calls] == shifted and timeline_calls[0][1] is timeline_calls[1][1]
    chunks = [([(0, 5), (5, 11)], 2), ([(-3, 2), (2, 8)], 2), ([(-6, -1), (-1, 5)], 2)]
    assert chunk_bounds(loop) == (chunks if start else chunks[1:])
    assert [call["model"] for call in loop.of("SamplerCustom")] == [("relay", model) for model in shifted] * len(
        chunk_bounds(loop))
    assert server.sent == [(timeline.CHUNKS_EVENT, {"node": "7", "seconds": [17 / 16, 29 / 16]})]


def test_without_a_timeline_nothing_is_patched_or_sent(loop, timeline_calls, server):
    outputs()
    assert timeline_calls == [] and chunk_bounds(loop) == [] and server.sent == []
    assert [call["model"][1] for call in loop.of("SamplerCustom")] == ["high", "low"] * 3
