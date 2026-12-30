"""CoInteract's audio encoder: jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn, the only one the official
code loads (luoxyhappy/CoInteract 8858e65: diffsynth/models/wav2vec.py builds WanS2VAudioEncoder from that model's
config, vocab_size 3503, and diffsynth/configs/model_config.py recognises its file by the hash of its keys and
shapes), as an fp16 safetensors file without the CTC head, which core's audio encoder loader reads. The sampler
loads it itself: downloaded from beycanai/video-models' audio_encoders/ into ComfyUI's models/audio_encoders on
first use, built as core's Load Audio Encoder builds it, and held by the model center (models/shared/center.py,
this pack's kind KIND; unload drops it). Standard library only at module level."""
import os

from ...libs import log
from ...libs.tensor_bytes import module_bytes

FOLDER = "audio_encoders"
FILE = "wav2vec2_large_xlsr53_zh_cn_fp16.safetensors"
KIND = "bcvideonodes/cointeract_audio_encoder"


def unload():
    """Drops the encoder the model center holds (the next load builds it again): {file name: bytes of its weights},
    {} when it was not loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(encoder.model) for _, real, encoder in center.drop([KIND])}


def _build(path):
    """Core's AudioEncoderModel of the file `path`, as core's Load Audio Encoder builds it
    (comfy_extras/nodes_audio_encoder.py AudioEncoderLoader)."""
    import comfy.audio_encoders.audio_encoders
    import comfy.utils

    encoder = comfy.audio_encoders.audio_encoders.load_audio_encoder_from_sd(comfy.utils.load_torch_file(path, safe_load=True))
    if encoder is None:
        raise RuntimeError(f"{path} holds no audio encoder core can load: delete it to download it again.")
    return encoder


def load_audio_encoder():
    """The encoder (core's AudioEncoderModel) from models/audio_encoders, downloaded there on first use; built once
    and held by the model center."""
    from ..common.download import VIDEO_MODELS, model_file
    from ..shared import center

    return center.load(KIND, model_file(FOLDER, FILE, VIDEO_MODELS), _build, step=log.step)
