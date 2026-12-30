"""LTX-2.x AV (LTX-2.3, LTX-2.5) as a video-to-audio model: the recipe of Lightricks' Foley V2A LoRA card
and workflow (huggingface.co/Lightricks/LTX-2.3-22b-LoRA-Foley-V2A, ltx-2.3-foley-v2a.json), through core
ComfyUI's LTXV nodes. The LoRA is applied to the model upstream (a LoRA loader); this module takes the
patched model.

The workflow's two ComfyUI-LTXVideo nodes, as ported here (logic only, no dependency on that pack):
- LTXVSetAudioVideoMaskByTime with mask_video off, mask_audio on, both start values 0 and the time range
  past the clip (start 0, end 30 s): the video's noise mask all 0 (its encoded latent kept at every step),
  the audio's all 1 (denoised). frozen_video gives the video latent that mask; core's LTXVConcatAVLatent
  gives an audio latent without one a mask of ones.
- MultimodalGuider with GuiderParameters (AUDIO cfg 6, VIDEO cfg 1, both stg 1 with the self-attention of
  both modalities perturbed in block 29 ("stg_av"), modality_scale 3, rescale 0, skip_step 0, cross_attn
  on): per modality pos + (cfg - 1)(pos - neg) + stg (pos - perturbed) + (modality - 1)(pos - no_av_cross).
  Core composes the same sum: LTXVDualCFGGuider (a cfg per modality) with LTXVSpatioTemporalGuidance
  (self-attention of the listed blocks passed through as V, both modalities) and LTXVModalityGuidance
  (audio-video cross-attention severed) as post-CFG terms, per-model patches instead of the pack's global
  attention patch. tests/unit/models/test_ltx_foley.py states the equality.

core: comfy_extras/nodes_lt.py (LTXVConditioning, LTXVScheduler, LTXVConcatAVLatent, LTXVSeparateAVLatent,
LTXVSpatioTemporalGuidance, LTXVModalityGuidance, LTXVDualCFGGuider), nodes_lt_audio.py
(LTXVEmptyLatentAudio, LTXVAudioVAEDecode), nodes_custom_sampler.py."""
from fractions import Fraction

from ..common.core_nodes import call_node

# the card's recipe
AUDIO_CFG = 6.0
VIDEO_CFG = 1.0
STG_SCALE = 1.0
STG_BLOCKS = "29"
MODALITY_SCALE = 3.0  # the workflow's GuiderParameters, both modalities
STEPS = 30
MODEL_FPS = 24.0  # the LoRA's training rate (960 x 544, 89 frames at 24 fps)
LONG_SIDE = 960
MAX_SECONDS = 7.0  # the card's workflow loads at most 169 frames at 24 fps (7.04 s)
PROMPT_SUFFIX = "No speech is present. No music is present."
NEGATIVE_PROMPT = ("music, melody, song, singing, vocals, score, soundtrack, beat, rhythm bed, instrumental backing, "
                   "speech, dialogue, talking, narration, tinny, thin, harsh, clipped, distorted, low bitrate")
SAMPLER = "euler"
# LTXVScheduler as the workflow sets it
MAX_SHIFT, BASE_SHIFT, STRETCH, TERMINAL = 2.05, 0.95, True, 0.1


def audio_rate(audio_vae):
    """The sample rate the audio VAE decodes to (LTX-2.3: 48 kHz stereo, the vocoder's bandwidth
    extension), as core's LTXVAudioVAEDecode reads it."""
    return int(audio_vae.first_stage_model.output_sample_rate)


def decoded_seconds(audio_vae, frames, frame_rate):
    """The seconds of audio (a Fraction) the audio VAE decodes from the empty audio latent of `frames` video
    frames at `frame_rate` (LTXVEmptyLatentAudio): core's num_of_latents_from_frames latents (round(frames /
    frame_rate * latents_per_second)) decode to target_shape_from_latents' mel frames, 4 L - 3 on the causal
    VAE (up to 45 ms less than the frames last), mel_hop_length samples each at the VAE's sample_rate; the
    vocoder keeps that duration at its output rate (comfy/ldm/lightricks/vae/audio_vae.py)."""
    vae = audio_vae.first_stage_model
    latents = vae.num_of_latents_from_frames(frames, frame_rate)
    mel_frames = vae.target_shape_from_latents((1, vae.latent_channels, latents, vae.latent_frequency_bins))[2]
    return Fraction(mel_frames * vae.mel_hop_length, vae.sample_rate)


def conditioning(clip, prompt, negative_prompt, frame_rate):
    """(positive, negative) of the two prompts, encoded by `clip` and set to the video's frame rate
    (LTXVConditioning): the model places the video frames in time by it, against the audio. The card's
    workflow leaves it out, so its 24 fps clip is placed at core's default 25 fps."""
    positive = call_node("CLIPTextEncode", clip=clip, text=prompt)[0]
    negative = call_node("CLIPTextEncode", clip=clip, text=negative_prompt)[0]
    return call_node("LTXVConditioning", positive=positive, negative=negative, frame_rate=frame_rate)[:2]


def guided_model(model, stg_scale, stg_blocks, modality_scale):
    """One clone of `model` (core LTXVSpatioTemporalGuidance's) with the STG term (stg_scale 0 or no
    block: off), then the modality term (modality_scale 1: off), each core's post-CFG function. The
    modality term is taken from core LTXVModalityGuidance's clone of `model`, which is never sampled:
    the sampled model is one clone below `model`, never a clone of a clone (CLAUDE.md, Coding style)."""
    guided = call_node("LTXVSpatioTemporalGuidance", model=model, scale=stg_scale, blocks=stg_blocks)[0]
    modality = call_node("LTXVModalityGuidance", model=model, modality_scale=modality_scale)[0]
    guided.set_model_sampler_post_cfg_function(modality.model_options["sampler_post_cfg_function"][-1])
    return guided


def guider(model, positive, negative, audio_cfg):
    """Core's dual-CFG guider: `audio_cfg` for the audio of the AV latent, the card's VIDEO_CFG for the video.
    The video's cfg cannot change the audio: the guider applies it to the video half of the output only
    (nodes_lt.py dual_cfg), and with the video frozen core's KSamplerX0Inpaint replaces that half, and the
    video the model reads, by the encoded latent at every step (samplers.py; LTXAV.scale_latent_inpaint)."""
    return call_node("LTXVDualCFGGuider", model=model, positive=positive, negative=negative,
                     video_cfg=VIDEO_CFG, audio_cfg=audio_cfg)[0]


def sampler():
    return call_node("KSamplerSelect", sampler_name=SAMPLER)[0]


def frozen_video(video_latent):
    """The video latent with a noise mask of 0 everywhere: kept as encoded at every step."""
    import torch

    return {**video_latent, "noise_mask": torch.zeros_like(video_latent["samples"])}


def encode_video(vae, frames):
    """The video latent of `frames` (1 + 8k IMAGE frames), encoded by the video VAE."""
    return call_node("VAEEncode", pixels=frames, vae=vae)[0]


def av_latent(video, audio_vae, frame_count, frame_rate):
    """The AV latent of the video latent `video` (encode_video of `frame_count` frames at `frame_rate`):
    the video frozen, an empty audio latent of the clip's length (LTXVEmptyLatentAudio) to denoise."""
    audio = call_node("LTXVEmptyLatentAudio", frames_number=frame_count, frame_rate=frame_rate, batch_size=1,
                      audio_vae=audio_vae)[0]
    return call_node("LTXVConcatAVLatent", video_latent=frozen_video(video), audio_latent=audio)[0]


def generate(guider, sampler, video, audio_vae, frame_count, frame_rate, steps, seed):
    """The AUDIO LTX generates for the video latent `video` (encode_video of `frame_count` frames): the AV
    latent (av_latent) sampled through LTXVScheduler's sigmas for its token count, the audio latent
    separated and decoded. `video` is not written into: a kept latent serves the next run."""
    latent = av_latent(video, audio_vae, frame_count, frame_rate)
    sigmas = call_node("LTXVScheduler", steps=steps, max_shift=MAX_SHIFT, base_shift=BASE_SHIFT, stretch=STRETCH,
                       terminal=TERMINAL, latent=latent)[0]
    noise = call_node("RandomNoise", noise_seed=seed)[0]
    sampled = call_node("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                        latent_image=latent)[0]
    audio_latent = call_node("LTXVSeparateAVLatent", av_latent=sampled)[1]
    return call_node("LTXVAudioVAEDecode", samples=audio_latent, audio_vae=audio_vae)[0]
