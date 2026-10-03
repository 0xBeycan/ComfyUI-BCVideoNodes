"""Kim's Mel-Band-RoFormer vocal model (KimberleyJSN/melbandroformer, MIT) from ComfyUI's
models/separation, built once and kept, run through ComfyUI's model management. Nothing is
downloaded: a missing file raises with where to get it."""
import os

from ...libs import log
from ...libs.tensor_bytes import module_bytes
from ..common.folders import find_in_folder

FOLDER = "separation"
KIM_FILE = "MelBandRoformer.ckpt"
KIM_SOURCE = "https://huggingface.co/KimberleyJSN/melbandroformer"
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

_loaded = {"model": None, "patcher": None}


def unload():
    """Drops the model (the next load builds it again): {file name: bytes of its weights}, {} when none
    was loaded. The full clear calls it (nodes/full_clear.py)."""
    held = {KIM_FILE: module_bytes(_loaded["model"])} if _loaded["model"] is not None else {}
    _loaded["model"] = _loaded["patcher"] = None
    return held


def load_kim():
    """(model, patcher): Kim's vocal Mel-Band-RoFormer from models/separation/MelBandRoformer.ckpt, in
    eval mode, built once and kept."""
    if _loaded["model"] is None:
        import comfy.utils
        from comfy import model_management as mm
        from comfy.model_patcher import ModelPatcher

        from .net import MelBandRoformer

        path = find_in_folder(FOLDER, KIM_FILE)
        if path is None:
            raise FileNotFoundError(f"Mel-Band-RoFormer is missing: put {KIM_FILE} from {KIM_SOURCE} into ComfyUI's "
                                    f"models/{FOLDER} folder.")
        with log.step(f"loading {os.path.basename(path)}"):
            model = MelBandRoformer(**KIM_CONFIG)
            model.load_state_dict(comfy.utils.load_torch_file(path, safe_load=True), strict=True)
            model.eval()
            patcher = ModelPatcher(model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())
        _loaded["model"], _loaded["patcher"] = model, patcher
    return _loaded["model"], _loaded["patcher"]
