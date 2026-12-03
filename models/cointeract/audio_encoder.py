"""CoInteract's audio encoder: jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn, the only one the official
code loads (luoxyhappy/CoInteract 8858e65: diffsynth/models/wav2vec.py builds WanS2VAudioEncoder from that model's
config, vocab_size 3503, and diffsynth/configs/model_config.py recognises its file by the hash of its keys and
shapes), as an fp16 safetensors file without the CTC head, which core's audio encoder loader reads. The sampler
loads it itself: downloaded from beycanai/video-models' audio_encoders/ into ComfyUI's models/audio_encoders on
first use, built as core's Load Audio Encoder builds it, and kept (unload drops it). Standard library only at
module level."""
from ...libs import log
from ...libs.tensor_bytes import module_bytes

FOLDER = "audio_encoders"
FILE = "wav2vec2_large_xlsr53_zh_cn_fp16.safetensors"

_loaded = {"encoder": None}


def unload():
    """Drops the encoder (the next load builds it again): {file name: bytes of its weights}, {} when it was not
    loaded. The full clear calls it (nodes/full_clear.py)."""
    encoder, _loaded["encoder"] = _loaded["encoder"], None
    return {FILE: module_bytes(encoder.model)} if encoder is not None else {}


def load_audio_encoder():
    """The encoder (core's AudioEncoderModel) from models/audio_encoders, downloaded there on first use; built once
    and kept."""
    if _loaded["encoder"] is None:
        import comfy.audio_encoders.audio_encoders
        import comfy.utils

        from ..common.download import VIDEO_MODELS, model_file

        path = model_file(FOLDER, FILE, VIDEO_MODELS)
        with log.step(f"loading {FILE}"):
            # core's Load Audio Encoder (comfy_extras/nodes_audio_encoder.py AudioEncoderLoader)
            encoder = comfy.audio_encoders.audio_encoders.load_audio_encoder_from_sd(
                comfy.utils.load_torch_file(path, safe_load=True))
        if encoder is None:
            raise RuntimeError(f"{path} holds no audio encoder core can load: delete it to download it again.")
        _loaded["encoder"] = encoder
    return _loaded["encoder"]
