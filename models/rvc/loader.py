"""RVC's files and loaded models: the voice models (.pth) and their retrieval indexes (.index) in
ComfyUI's models/rvc, the shared models in models/rvc_base (RVC's assets folder: hubert_base/,
rmvpe.pt, pretrained_v2/), each loaded once and kept, and run through ComfyUI's model management
(ModelPatcher, load_models_gpu), so Wan and the other models can evict them. A missing shared model is
downloaded into models/rvc_base from its copy in beycanai/tts-models' rvc_base/.

Precision: fp16 on a CUDA device ComfyUI runs fp16 on, as upstream's GPU configs; float32
elsewhere."""
import os
from typing import Optional, TypedDict

import torch

from ...libs import log
from ...libs.optional import missing_package
from ...libs.tensor_bytes import module_bytes
from ..common.engine import container_patcher
from ..common.folders import model_folder
from .hubert import FEATURE_DIMS

VOICE_FOLDER = "rvc"
BASE_FOLDER = "rvc_base"
HUBERT_DIR = "hubert_base"
RMVPE_FILE = "rmvpe.pt"
PRETRAINED_DIR = "pretrained_v2"
# the files of hubert_base/: ContentVec as a transformers HuBERT
HUBERT_FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")
VOICE_EXTENSION = ".pth"
INDEX_EXTENSION = ".index"
# an RVC retrieval index (convert with an index, training); numpy and packaging come with ComfyUI
FAISS_INSTALL = "pip install --no-deps faiss-cpu==1.15.1"


class _Loaded(TypedDict):
    voices: dict[tuple, tuple]
    indexes: dict[str, tuple]
    hubert: Optional[tuple]
    rmvpe: Optional[tuple]


# (voice path, index path) -> (their files' stamps, Voice); index path -> (its file's stamp, faiss index, its
# vectors), shared by the voices that use it; "hubert" and "rmvpe": the shared models, None until loaded
_loaded: _Loaded = {"voices": {}, "indexes": {}, "hubert": None, "rmvpe": None}


class Voice:
    """A loaded voice model: its synthesizer and what the file says about it, its index and the
    index's vectors (None without one), and, once prepare() ran, the device and dtype it runs in."""

    def __init__(self, path, net, version, f0, sample_rate, speakers, index=None, vectors=None, patcher=None,
                 dtype=torch.float32):
        self.path = path
        self.net = net
        self.version = version
        self.f0 = f0
        self.sample_rate = sample_rate
        self.speakers = speakers
        self.index = index
        self.vectors = vectors
        self.patcher = patcher
        self.dtype = dtype
        self.device = torch.device("cpu")


def _files(extension):
    import folder_paths

    model_folder(VOICE_FOLDER)
    return [f for f in folder_paths.get_filename_list(VOICE_FOLDER) if f.lower().endswith(extension)]


def voice_files():
    """The .pth voice models in models/rvc (subfolders included)."""
    return _files(VOICE_EXTENSION)


def index_files():
    """The .index retrieval indexes in models/rvc (subfolders included)."""
    return _files(INDEX_EXTENSION)


def voice_path(name):
    """The full path of `name` in models/rvc; FileNotFoundError when it is not there."""
    import folder_paths

    model_folder(VOICE_FOLDER)
    path = folder_paths.get_full_path(VOICE_FOLDER, name)
    if path is None:
        raise FileNotFoundError(f"{name} is not in ComfyUI's models/{VOICE_FOLDER} folder.")
    return path


def base_dir(path, files):
    """The folder `path` of models/rvc_base holding `files`, their missing ones downloaded from beycanai/tts-models'
    rvc_base/ (models/common/download.model_dir)."""
    from ..common.download import TTS_MODELS, model_dir

    return model_dir(BASE_FOLDER, path, files, TTS_MODELS)


def _precision(device):
    from comfy import model_management as mm

    return torch.float16 if device.type == "cuda" and mm.should_use_fp16(device) else torch.float32


def _patcher(net):
    """`net` under one ModelPatcher, through a container (ContentVec is a transformers model, whose
    `device` the patcher cannot write); the callers keep using `net`."""
    return container_patcher({"model": net})


def read_voice(path):
    """The checkpoint dict of the voice model `path` (weights_only), checked: weight, config, f0, version."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"{os.path.basename(path)} could not be read as an RVC voice model ({error}).") from error
    if not isinstance(checkpoint, dict) or "weight" not in checkpoint or "config" not in checkpoint:
        raise ValueError(f"{os.path.basename(path)} is not an RVC voice model (no 'weight' and 'config'): a "
                         f"training checkpoint (G_*.pth, D_*.pth) or a pretrained base cannot be loaded as a voice.")
    version = checkpoint.get("version", "v1")
    if version not in FEATURE_DIMS:
        raise ValueError(f"{os.path.basename(path)} has RVC version {version!r}; expected v1 or v2.")
    return checkpoint


def voice_metadata(checkpoint):
    """(version, pitch-guided, sample rate, speakers) of a voice checkpoint."""
    from .synthesizer import sr2sr

    rate = checkpoint["config"][-1]
    return (checkpoint.get("version", "v1"), bool(checkpoint.get("f0", 1)), int(sr2sr.get(rate, rate)),
            int(checkpoint["weight"]["emb_g.weight"].shape[0]))


def build_synthesizer(checkpoint):
    """The voice checkpoint's synthesizer, its weights loaded, without the posterior encoder (enc_q:
    training only), in eval mode on the CPU."""
    from .synthesizer import SYNTHESIZERS

    version, f0, _, speakers = voice_metadata(checkpoint)
    config = list(checkpoint["config"])
    config[-3] = speakers
    net = SYNTHESIZERS[(version, int(f0))](*config)
    del net.enc_q
    weights = {k: v for k, v in checkpoint["weight"].items() if not k.startswith("enc_q.")}
    net.load_state_dict(weights, strict=True)
    return net.eval()


def _stamp(path):
    """(path, mtime_ns, size) of the file `path`: what a kept model is checked against, so a file written
    again under the same name (RVC Train's voice and index) is read again."""
    stat = os.stat(path)
    return path, stat.st_mtime_ns, stat.st_size


def read_index(path, version):
    """(faiss index, its vectors) of the retrieval index `path`, read once and kept while the file stays
    the same: the checkpoints of one voice share it. Checked against the voice's feature size."""
    name = os.path.basename(path)
    stamp = _stamp(path)
    if _loaded["indexes"].get(path, (None,))[0] != stamp:
        try:
            import faiss
        except ImportError as error:
            raise missing_package("faiss-cpu (an RVC retrieval index)", FAISS_INSTALL,
                                  error) from error
        index = faiss.read_index(path)
        if index.ntotal == 0:
            raise ValueError(f"{name} holds no vectors: it is a trained_ index; pick the added_ index of the same "
                             f"voice.")
        _loaded["indexes"][path] = (stamp, index, index.reconstruct_n(0, index.ntotal))
    _, index, vectors = _loaded["indexes"][path]
    if index.d != FEATURE_DIMS[version]:
        raise ValueError(f"{name} holds {index.d}-dim features, the {version} voice {FEATURE_DIMS[version]}-dim ones.")
    return index, vectors


def load_voice(path, index_path=None):
    """The Voice of `path` with the index `index_path` (None for none), built once and kept while both
    files stay the same (a file written again replaces it)."""
    key = (path, index_path)
    stamps = (_stamp(path), _stamp(index_path) if index_path else None)
    if _loaded["voices"].get(key, (None,))[0] != stamps:
        from comfy import model_management as mm

        with log.step(f"loading RVC voice {os.path.basename(path)}"):
            checkpoint = read_voice(path)
            version, f0, rate, speakers = voice_metadata(checkpoint)
            dtype = _precision(mm.get_torch_device())
            net = build_synthesizer(checkpoint).to(dtype)
            index, vectors = read_index(index_path, version) if index_path else (None, None)
            _loaded["voices"][key] = (stamps, Voice(path, net, version, f0, rate, speakers, index, vectors,
                                                    _patcher(net), dtype))
    return _loaded["voices"][key][1]


def load_hubert():
    """(ContentVec model, its patcher), built once from models/rvc_base/hubert_base and kept."""
    if _loaded["hubert"] is None:
        from comfy import model_management as mm

        from .hubert import load_hubert as build

        folder = base_dir(HUBERT_DIR, HUBERT_FILES)
        with log.step("loading ContentVec"):
            model = build(folder, _precision(mm.get_torch_device()))
            _loaded["hubert"] = (model, _patcher(model))
    return _loaded["hubert"]


def load_rmvpe():
    """(RMVPE network, mel extractor, patcher), built once from models/rvc_base/rmvpe.pt and kept."""
    if _loaded["rmvpe"] is None:
        from comfy import model_management as mm

        from ..common.download import TTS_MODELS, model_file
        from .rmvpe import E2E, MelSpectrogram

        path = model_file(BASE_FOLDER, RMVPE_FILE, TTS_MODELS)
        with log.step("loading RMVPE"):
            network = E2E(4, 1, (2, 2))
            network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            network = network.eval().to(_precision(mm.get_torch_device()))
            mel = MelSpectrogram()
            _loaded["rmvpe"] = (network, mel, _patcher(network))
    return _loaded["rmvpe"]


def prepare(voice, rmvpe=False):
    """Loads the voice's synthesizer, ContentVec and, with `rmvpe`, RMVPE onto the compute device together
    (ComfyUI frees room for them); (ContentVec, the RMVPE tuple for convert.pitch_hz or None)."""
    from comfy import model_management as mm

    hubert, hubert_patcher = load_hubert()
    patchers = [voice.patcher, hubert_patcher]
    rmvpe_model = None
    if rmvpe:
        network, mel, rmvpe_patcher = load_rmvpe()
        patchers.append(rmvpe_patcher)
    mm.load_models_gpu(patchers, force_full_load=True)
    voice.device = voice.patcher.load_device
    if rmvpe:
        mel.to(voice.device)
        rmvpe_model = (network, mel, voice.device, next(network.parameters()).dtype)
    return hubert, rmvpe_model


def unload():
    """Drops every voice, index, ContentVec and RMVPE (the next use loads them again): {name: bytes of their
    weights; an index: of its vectors, faiss' own copy not counted}, {} when none was loaded. The full clear
    calls it (nodes/full_clear.py)."""
    held = {}
    for (path, _), (_, voice) in _loaded["voices"].items():
        held[os.path.basename(path)] = module_bytes(voice.net)
    for path, (_, _, vectors) in _loaded["indexes"].items():
        held[os.path.basename(path)] = int(vectors.nbytes)
    if _loaded["hubert"] is not None:
        held[HUBERT_DIR] = module_bytes(_loaded["hubert"][0])
    if _loaded["rmvpe"] is not None:
        held[RMVPE_FILE] = module_bytes(_loaded["rmvpe"][0])
    _loaded["voices"].clear()
    _loaded["indexes"].clear()
    _loaded["hubert"] = _loaded["rmvpe"] = None
    return held
