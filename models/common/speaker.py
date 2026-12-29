"""CAMPPlus on its own (models/common/tts/campplus.py): the speaker embedding Speech Gate compares a line's voice with a
reference's by. Its file is the one IndexTTS-2.5 and Seed-VC read (models/tts/indextts2/funasr--campplus/), downloaded
there on first use, so no other model is fetched. The model is kept in the speech engines' cache (engine.loaded), under
ComfyUI's model management (engine.managed: on the offload device between runs, moved to the compute device by load),
which the full clear empties."""
import os

from . import engine
from .tts import campplus, weights

SAMPLE_RATE = 16000
# the shortest wave CAMPPlus embeds: 3 fbank frames (25 ms windows every 10 ms), which its stride-2 TDNN halves to 2;
# one frame left there has no standard deviation for the statistics pooling (NaN)
MIN_SAMPLES = 720
KEY, LABEL = ("campplus", campplus.FILE), "CAMPPlus speaker encoder"


def _build():
    import comfy.ops

    folder = engine.fetch(campplus.FOLDER, campplus.REPO, (campplus.FILE,))
    model = campplus.build(weights.read(os.path.join(folder, campplus.FILE))[0], comfy.ops.disable_weight_init)
    return engine.managed(LABEL, model)


def load():
    """(CAMPPlus on the compute device, that device): built from its file on first use, brought back when ComfyUI
    evicted it."""
    loaded = engine.loaded(KEY, LABEL, _build)
    return loaded.load(), loaded.device


def embedding(model, device, wave):
    """The 192-d speaker embedding of `wave` (a 1-D float tensor, mono at SAMPLE_RATE, at least MIN_SAMPLES long), as a
    1-D float32 CPU tensor. Run it under torch.inference_mode and engine.default_precision."""
    if wave.dim() != 1 or wave.shape[0] < MIN_SAMPLES:
        raise ValueError(f"CAMPPlus embeds a 1-D wave of at least {MIN_SAMPLES} samples at {SAMPLE_RATE} Hz, got shape "
                         f"{tuple(wave.shape)}.")
    return campplus.style(model, wave.float().to(device))[0].float().cpu()
