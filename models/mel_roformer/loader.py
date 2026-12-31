"""Kim's Mel-Band-RoFormer vocal model (KimberleyJSN/melbandroformer, MIT) from ComfyUI's
models/separation, built once and held by the model center (models/shared/center.py, this pack's kind KIND),
run through ComfyUI's model management. Its file is the published MelBandRoformer.ckpt's state dict as
safetensors, the weights its float16 autocast rounds on CUDA (pipelines/separation.py) stored in float16, the norms
and rotary tables in float32; elsewhere every weight is widened to float32. A missing file is downloaded there from
its copy in beycanai/tts-models' separation/; the all-float32 copy earlier versions downloaded is used where it is."""
import os

from ...libs import log
from ...libs.tensor_bytes import module_bytes

FOLDER = "separation"
# the file downloaded, then the one earlier versions downloaded
KIM_FILES = ("MelBandRoformer_fp16_fp32.safetensors", "MelBandRoformer_fp32.safetensors")
# ZFTurbo's configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml: the model, then the
# audio and inference settings
KIM_CONFIG = dict(dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
                  num_bands=60, dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, dim_freqs_in=1025,
                  sample_rate=44100, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
                  stft_normalized=False, mask_estimator_depth=2)
SAMPLE_RATE = 44100
CHANNELS = 2
CHUNK_SIZE = 352800  # 8 s at 44.1 kHz, 800 STFT hops
BATCH_SIZE = 4
KIND = "bcvideonodes/mel_band_roformer"


def unload():
    """Drops the model the model center holds (the next load builds it again): {file name: bytes of its weights},
    {} when none was loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    return {os.path.basename(real): module_bytes(model) for _, real, (model, _) in center.drop([KIND])}


def _build(path):
    """(model, patcher) of the Mel-Band-RoFormer safetensors file `path` (the TTS core's reader, which refuses any
    other file), in eval mode."""
    from comfy import model_management as mm
    from comfy.model_patcher import ModelPatcher

    from ..common.tts import weights
    from .net import MelBandRoformer

    with weights.rng_kept():  # its default init draws; its band tables are buffers no file holds (not on meta)
        model = MelBandRoformer(**KIM_CONFIG)
    device = mm.get_torch_device()
    state = weights.read(path)[0]
    model.load_state_dict(state if device.type == "cuda" else weights.widened(state), strict=True, assign=True)
    model.eval()
    return model, ModelPatcher(model, load_device=device, offload_device=mm.unet_offload_device())


def load_kim():
    """(model, patcher): Kim's vocal Mel-Band-RoFormer from models/separation (KIM_FILES;
    downloaded on first use), in eval mode, built once and held by the model center."""
    from ..common.download import TTS_MODELS, file_held, model_file
    from ..shared import center

    return center.load(KIND, model_file(FOLDER, file_held(FOLDER, "", KIM_FILES), TTS_MODELS), _build, step=log.step)
