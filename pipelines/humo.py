"""HuMo (Phantom-video/HuMo, Apache-2.0: text, image and audio driven human video on Wan 2.1 14B / 1.3B) on core's
own HuMo model (comfy/model_base.py WAN21_HuMo, comfy/ldm/wan/model.py HumoWanModel): the conditioning core's
WanHuMoImageToVideo sets (comfy_extras/nodes_wan.py:1047: audio_embed, reference_latents), with every
reference image instead of the first only, on the clip's clock.

HuMo is Wan 2.1 based (its own 17B and 1.7B checkpoints on the Wan 2.1 VAE and umt5 text encoder), not
Wan 2.2: it does not run on the Wan 2.2 S2V model or take its LoRAs.

- The references (the official generate.py load_image_latent_ref_id, img_paths): each image resized
  with its aspect to fit width x height (lanczos), centred on white, encoded alone as one frame, the
  latents joined along time: the person and the products, in order. Core encodes the first image,
  bilinear and centre-cropped. One reference latent of R frames: core's model puts it after the
  video's latents in RoPE time and pads the audio with R zero frames; the negative's references are
  zeros (core's node).
- The audio: whisper-large-v3 (core's Load Audio Encoder), every layer; the official audio_emb_enc:
  the means of layers 0-7, 8-15, 16-23, 24-31 and layer 32, each interpolated from whisper's 50 Hz to
  the clock's audio_map_fps (HuMo is trained at 25 fps: an AV Clock with gen_fps 25, retime
  resample), then core's get_audio_emb_window: 8 frames per latent. The speech's 16 kHz mono copy is
  encoded whole, as core's WanHuMoImageToVideo and the official preprocess encode it (whisper is not
  causal: the speech after the clip changes every feature), padded with real silence (zero samples)
  when it is shorter than the frames the windows read: core's window fills frames past the audio
  with zero vectors, which is the negative's audio, not silence. Core's whisper reads at most 30 s.

comfy.*, node_helpers and comfy_extras are imported inside the functions that use them.
"""
import math

from ..libs import log
from ..libs.audio import S2V_SAMPLE_RATE, pad_to, s2v_copy
from ..libs.av_timing import frame_count, latent_count
from ..libs.resize import LANCZOS, PAD, fit
from ..libs.video import requantized

TRAINED_FPS = 25
# whisper's frame rate, and its frames' hop in samples at 16 kHz (two per 640 samples, the official
# audio_len // 640 * 2)
WHISPER_RATE = 50
WHISPER_PAIR = 640
# whisper-large-v3's hidden states (the conv output and 32 layers) and the official audio_emb_enc's groups
WHISPER_LAYERS = 33
LAYER_GROUPS = ((0, 8), (8, 16), (16, 24), (24, 32), (32, 33))
# core's whisper reads 30 s (comfy/audio_encoders/whisper.py n_samples)
WHISPER_SAMPLES = 480000
# the official reference background
WHITE = 1.0


def references(images, width, height):
    """Every frame of every IMAGE in `images`, in order, as the official reference image: resized with its
    aspect to fit width x height (lanczos), centred on white; [count, height, width, 3] float32."""
    import torch

    frames = [image[index, :, :, :3] for image in images for index in range(image.shape[0])]
    out = torch.empty((len(frames), height, width, 3))
    for index, frame in enumerate(frames):
        fit(requantized(frame), out[index], PAD, LANCZOS, fill=WHITE)
    return out


def reference_latent(vae, images, width, height):
    """The reference latent [1, 16, count, height / 8, width / 8]: each reference encoded alone (a Wan VAE
    encodes a batch as a video), joined along time."""
    import torch

    padded = references(images, width, height)
    return torch.cat([vae.encode(padded[index:index + 1]) for index in range(padded.shape[0])], dim=2)


def audio_embedding(audio_encoder, audio, map_fps, frames):
    """The audio embedding of a clip of `frames` frames (4k + 1) mapped at `map_fps`: [1, latents, 8, 5,
    1280], core's get_audio_emb_window of the official whisper features (module docstring)."""
    import torch
    from comfy_extras.nodes_wan import get_audio_emb_window, linear_interpolation

    # the windows read frames up to frames + 1 (core's audio_shift 2): their samples, whole whisper pairs
    needed = math.ceil((frames + 2) * S2V_SAMPLE_RATE / map_fps / WHISPER_PAIR) * WHISPER_PAIR
    if needed > WHISPER_SAMPLES:
        raise ValueError(f"{frames} frames at {map_fps:g} fps read {needed / S2V_SAMPLE_RATE:.1f} s of audio; core's whisper "
                         f"reads at most {WHISPER_SAMPLES / S2V_SAMPLE_RATE:g} s: lower length.")
    copy = pad_to(s2v_copy(audio), needed)
    encoded = audio_encoder.encode_audio(copy["waveform"], S2V_SAMPLE_RATE)
    layers = encoded["encoded_audio_all_layers"]
    if len(layers) != WHISPER_LAYERS:
        raise ValueError(f"The audio encoder gives {len(layers)} layers; HuMo reads whisper-large-v3's {WHISPER_LAYERS}: load "
                         "whisper_large_v3 with core's Load Audio Encoder.")
    # the whisper frames of the whole speech, as core's node takes them (audio_samples // 640 * 2): the
    # interpolation below maps the ends of what it gets onto each other, so the count sets every value
    feats = torch.stack(layers, dim=2)[:, :copy["waveform"].shape[-1] // WHISPER_PAIR * 2]
    groups = [feats[:, :, first:last].mean(dim=2) for first, last in LAYER_GROUPS]
    embedding = torch.stack([linear_interpolation(group, WHISPER_RATE, map_fps) for group in groups], dim=2)[0]
    window, _ = get_audio_emb_window(embedding, frames, frame0_idx=0)
    return window.unsqueeze(0)


def humo_conditioning(positive, negative, vae, audio_encoder, clock, audio, width, height, length, images=()):
    """(positive, negative, latent) of a HuMo clip of `length` frames (rounded down to 4k + 1, as core does):
    the audio embedding of `audio` (the speech's AUDIO) on `clock`, zeros on the negative; the reference
    latent of `images` (IMAGEs; every frame a reference), zeros on the negative, or core's zero
    reference without one; the empty latent."""
    import comfy.model_management
    import node_helpers
    import torch

    map_fps = clock["audio_map_fps"]
    if map_fps != TRAINED_FPS:
        log.warning(f"HuMo is trained at {TRAINED_FPS} fps and the clock maps the audio at {map_fps:g}: set AV Clock to "
                    f"gen_fps {TRAINED_FPS}, retime resample.")
    latents = latent_count(length)
    device = comfy.model_management.intermediate_device()
    latent = torch.zeros([1, 16, latents, height // 8, width // 8], device=device)
    images = [image for image in images if image is not None]
    if images:
        reference = reference_latent(vae, images, width, height)
        log.info(f"HuMo: {reference.shape[2]} reference images")
        positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [reference]}, append=True)
        negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [torch.zeros_like(reference)]},
                                                        append=True)
    else:
        zero = torch.zeros([1, 16, 1, height // 8, width // 8], device=device)
        positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [zero]}, append=True)
        negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [zero]}, append=True)
    embedding = audio_embedding(audio_encoder, audio, map_fps, frame_count(latents))
    positive = node_helpers.conditioning_set_values(positive, {"audio_embed": embedding})
    negative = node_helpers.conditioning_set_values(negative, {"audio_embed": torch.zeros_like(embedding)})
    return positive, negative, {"samples": latent}
