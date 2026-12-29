# Derived from index-tts/index-tts (d9e41aa) indextts/infer_v2_5.py (the S2M steps of IndexTTS2.infer_generator),
# bilibili Model Use License Agreement (models/indextts2/LICENSE).
# Modified: on Seed-VC's S2M modules (models/common/tts/s2m.py).
"""IndexTTS-2.5's S2M step on Seed-VC's S2M (models/common/tts/s2m.py, GPL-3.0): a line's semantic features -> the
22.05 kHz 80-band mel BigVGAN voices. The length regulator stretches the codec's 50 Hz features to the mel's 86.13 Hz
frames (x1.72, nearest) after the reference's prompt; the flow-matching solve takes 25 steps with classifier-free
guidance 0.7, infer_v2_5.py's fixed settings. The estimator runs in the file's float32, as upstream runs it."""
import torch

from ..common.tts import s2m

# infer_v2_5.py's fixed S2M settings: the codec's 50 Hz features to mel frames, the Euler steps, the guidance rate
FRAMES_PER_FEATURE, STEPS, CFG_RATE = 1.72, 25, 0.7


def generate(model, features, prompt, prompt_mel, style, generator, duration=1.0):
    """The mel of a line, [1, mels, frames]: `features` [1, n, 1024] (the codec's, 50 Hz) regulated to
    int(n * 1.72 * duration) frames (infer_v2_5.py's duration_factor: above 1 slower speech, below 1 faster) after
    `prompt` (the reference's features regulated to its mel's length: model.length_regulator(reference features,
    prompt_mel.shape[-1])), solved (s2m.solve) from noise drawn with `generator` after `prompt_mel` [1, mels, prompt
    frames] (bigvgan.mel of the reference), with the reference's `style` [1, 192]."""
    frames = int(features.shape[1] * FRAMES_PER_FEATURE * duration)
    mu = torch.cat([prompt, model.length_regulator(features, frames)], dim=1)
    return s2m.solve(model, mu, prompt_mel, style, generator, STEPS, CFG_RATE)
