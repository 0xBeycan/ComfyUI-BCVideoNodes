# Ported from Tencent HunyuanVideo-Foley (https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley:
# hunyuanvideo_foley/constants.py, utils/feature_utils.py, utils/model_utils.py), Copyright (C) 2025 Tencent.
# All rights reserved. Tencent Hunyuan is licensed under the Tencent Hunyuan Community License Agreement
# (LICENSE in this directory). Changed by ComfyUI-BCVideoNodes: the constants the pack's V2A pipeline
# reads, and the encoders' frame preprocessing written on float IMAGE frames with torch (the reference
# resizes uint8 frames with PIL and torchvision).
"""HunyuanVideo-Foley's rates and its encoders' inputs: the SigLIP2 frames (8 fps, stretched to
512 x 512), the Synchformer frames (25 fps, the short side to 224 then a centred 224 x 224 crop), both
normalised to [-1, 1] at 8-bit levels as the reference's uint8 resizes leave them. Torch only."""
import torch.nn.functional as F

SAMPLE_RATE = 48000  # the DAC VAE's rate, mono
LATENT_RATE = 50  # audio latents per second
SIGLIP_FPS = 8
SYNC_FPS = 25
SIGLIP_SIZE = 512
SYNC_SIZE = 224
TEXT_LENGTH = 77  # CLAP tokens the model reads; longer prompts are cut
MAX_SECONDS = 15.0  # the reference's longest clip
NEGATIVE_PROMPT = "noisy, harsh"
STEPS = 50
CFG = 4.5


def latent_length(sync_frames):
    """Audio latents of a window read as `sync_frames` 25 fps frames: the reference's
    int(sync_frames / 25 * 50)."""
    return sync_frames * LATENT_RATE // SYNC_FPS


def _eight_bit(x):
    """x clamped to [0, 1] and rounded to 8-bit levels, as a uint8 resize leaves it."""
    return x.clamp_(0, 1).mul_(255).round_().div_(255)


def _normalised(x):
    return x.sub_(0.5).div_(0.5)


def siglip_input(frame, out):
    """`frame` [H, W, 3] in [0, 1] as SigLIP2 reads it, written into `out` [3, 512, 512]: stretched
    (bilinear, antialiased, as PIL resizes), 8-bit, normalised."""
    x = frame.permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(SIGLIP_SIZE, SIGLIP_SIZE), mode="bilinear", align_corners=False, antialias=True)[0]
    out.copy_(_normalised(_eight_bit(x)))


def sync_size(height, width):
    """(height, width) torchvision's Resize(224) gives: the short side 224, the long one truncated."""
    if height <= width:
        return SYNC_SIZE, int(SYNC_SIZE * width / height)
    return int(SYNC_SIZE * height / width), SYNC_SIZE


def sync_input(frame, out):
    """`frame` [H, W, 3] in [0, 1] as Synchformer reads it, written into `out` [3, 224, 224]: the short
    side to 224 (bicubic, antialiased), 8-bit, the centred 224 x 224 crop (torchvision's CenterCrop
    rounding), normalised."""
    height, width = sync_size(frame.shape[0], frame.shape[1])
    x = frame.permute(2, 0, 1)[None].float()
    x = _eight_bit(F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False, antialias=True)[0])
    top, left = int(round((height - SYNC_SIZE) / 2.0)), int(round((width - SYNC_SIZE) / 2.0))
    out.copy_(_normalised(x[:, top:top + SYNC_SIZE, left:left + SYNC_SIZE]))
