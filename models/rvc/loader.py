"""RVC's files and loaded models: the voice models (.safetensors, RVC Train's; .pth, RVC WebUI's) and their
retrieval indexes (.index) in ComfyUI's models/rvc, the shared models in models/rvc_base (RVC's assets folder as
safetensors: hubert_base/, rmvpe_fp16.safetensors, pretrained_v2/), each loaded once and held by the model center
(models/shared/center.py, the kinds of this pack's FAMILY), and run through ComfyUI's model management
(ModelPatcher, load_models_gpu), so Wan and the other models can evict them. A missing shared model is downloaded
into models/rvc_base from its copy in beycanai/tts-models' rvc_base/. A .pth voice is the one pickle the pack reads,
and only with torch.load(weights_only=True).

Precision: fp16 on a CUDA device ComfyUI runs fp16 on, as upstream's GPU configs; float32
elsewhere."""
import json
import os
import pickle

import torch

from ...libs import log
from ...libs.optional import missing_package
from ...libs.tensor_bytes import module_bytes
from ..common.engine import container_patcher
from ..common.folders import model_folder
from .hubert import FEATURE_DIMS, WEIGHTS

VOICE_FOLDER = "rvc"
BASE_FOLDER = "rvc_base"
HUBERT_DIR = "hubert_base"
RMVPE_FILE = "rmvpe_fp16.safetensors"
PRETRAINED_DIR = "pretrained_v2"
# the files of hubert_base/: ContentVec as a transformers HuBERT, its weights float16 (hubert.WEIGHTS)
HUBERT_FILES = ("config.json", "preprocessor_config.json", WEIGHTS)
VOICE_EXTENSIONS = (".safetensors", ".pth")
# a voice's entries besides its weights ("weight"): a .pth holds them beside the weights, a .safetensors voice as
# JSON in its metadata, each under its own name
VOICE_ENTRIES = ("config", "f0", "version", "info", "sr")
INDEX_EXTENSION = ".index"
# an RVC retrieval index (convert with an index, training); numpy and packaging come with ComfyUI
FAISS_INSTALL = "pip install --no-deps faiss-cpu==1.15.1"

# The model center kinds of RVC's models (models/shared/center.py), all of FAMILY: ContentVec (its folder) and
# RMVPE (its file) one each; a voice (its file) per index it is used with, an index (its file) shared by the voices
# that use it, each kind carrying its files' stamps, so a file written again is read again and replaces the entry
# of the old one (_replacing).
FAMILY = "bcvideonodes/rvc"
CONTENTVEC_KIND, RMVPE_KIND = f"{FAMILY}:contentvec", f"{FAMILY}:rmvpe"
VOICE_FAMILY, INDEX_FAMILY = f"{FAMILY}:voice", f"{FAMILY}:index"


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
    """The .safetensors and .pth voice models in models/rvc (subfolders included)."""
    return _files(VOICE_EXTENSIONS)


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


def _read_pth(path):
    """The dict a .pth voice holds, unpickled by torch.load(weights_only=True): tensors and plain values only, so no
    code in the file runs; a file that needs any other object is refused."""
    name = os.path.basename(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        raise ValueError(f"{name} is refused: it holds pickled Python objects besides tensors and plain values, and a "
                         f".pth voice is read only with torch.load(weights_only=True), so that no code in it runs. Use "
                         f"the voice as .safetensors, or a .pth that holds only its weights and config (RVC WebUI's "
                         f"voices do).") from error
    except Exception as error:
        raise ValueError(f"{name} could not be read as an RVC voice model ({error}).") from error


def read_voice(path):
    """The voice model `path` as a checkpoint dict (its weights under "weight", the VOICE_ENTRIES it has), checked:
    weight, config, version. A .pth through _read_pth; any other file through the TTS core's safetensors reader, its
    entries JSON in the file's metadata (write_voice)."""
    from ..common.tts import weights

    if path.lower().endswith(".pth"):
        checkpoint = _read_pth(path)
    else:
        state, metadata = weights.read(path)
        checkpoint = {"weight": state, **{key: json.loads(metadata[key]) for key in VOICE_ENTRIES if key in metadata}}
    if not isinstance(checkpoint, dict) or "weight" not in checkpoint or "config" not in checkpoint:
        raise ValueError(f"{os.path.basename(path)} is not an RVC voice model (no 'weight' and 'config'): a "
                         f"training checkpoint (G_*.pth, D_*.pth) or a pretrained base cannot be loaded as a voice.")
    version = checkpoint.get("version", "v1")
    if version not in FEATURE_DIMS:
        raise ValueError(f"{os.path.basename(path)} has RVC version {version!r}; expected v1 or v2.")
    return checkpoint


def write_voice(checkpoint, path):
    """The voice `checkpoint` (training.voice_checkpoint) as the safetensors file `path`: its weights the tensors,
    every other entry JSON in the metadata under its own name. Written beside `path` and moved onto it, so a voice
    the model center still holds from the old file (its tensors mapped from it) keeps them."""
    from safetensors.torch import save_file

    part = path + ".tmp"
    save_file(checkpoint["weight"], part,
              metadata={key: json.dumps(value) for key, value in checkpoint.items() if key != "weight"})
    os.replace(part, path)


def voice_metadata(checkpoint):
    """(version, pitch-guided, sample rate, speakers) of a voice checkpoint."""
    from .synthesizer import sr2sr

    rate = checkpoint["config"][-1]
    return (checkpoint.get("version", "v1"), bool(checkpoint.get("f0", 1)), int(sr2sr.get(rate, rate)),
            int(checkpoint["weight"]["emb_g.weight"].shape[0]))


def build_synthesizer(checkpoint):
    """The voice checkpoint's synthesizer without the posterior encoder (enc_q: training only), in eval mode on the
    CPU, holding the checkpoint's own tensors in their dtype (weights.build: strict, no second copy)."""
    from ..common.tts import weights
    from .synthesizer import SYNTHESIZERS

    version, f0, _, speakers = voice_metadata(checkpoint)
    config = list(checkpoint["config"])
    config[-3] = speakers

    def synthesizer():
        net = SYNTHESIZERS[(version, int(f0))](*config)
        del net.enc_q
        return net

    return weights.build(synthesizer, checkpoint["weight"], drop=lambda key: key.startswith("enc_q.")).eval()


def _stamp(path):
    """mtime_ns:size of the file `path`: what a held model is checked against, so a file written again under
    the same name (RVC Train's voice and index) is read again."""
    stat = os.stat(path)
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _replacing(family, build):
    """`build` that first drops the model center's entries of `family` (the same files at older stamps), so a file
    written again replaces its entry instead of being held beside it."""
    def replaced(path):
        from ..shared import center

        center.drop([family])
        return build(path)

    return replaced


def read_index(path, version):
    """(faiss index, its vectors) of the retrieval index `path`, read once and held by the model center while
    the file stays the same: the checkpoints of one voice share it. Checked against the voice's feature size."""
    from ..shared import center

    name = os.path.basename(path)

    def build(path):
        try:
            import faiss
        except ImportError as error:
            raise missing_package("faiss-cpu (an RVC retrieval index)", FAISS_INSTALL,
                                  error) from error
        index = faiss.read_index(path)
        if index.ntotal == 0:
            raise ValueError(f"{name} holds no vectors: it is a trained_ index; pick the added_ index of the same "
                             f"voice.")
        return index, index.reconstruct_n(0, index.ntotal)

    family = f"{INDEX_FAMILY}:{os.path.realpath(path)}"
    index, vectors = center.load(f"{family}:{_stamp(path)}", path, _replacing(family, build))
    if index.d != FEATURE_DIMS[version]:
        raise ValueError(f"{name} holds {index.d}-dim features, the {version} voice {FEATURE_DIMS[version]}-dim ones.")
    return index, vectors


def load_voice(path, index_path=None):
    """The Voice of `path` with the index `index_path` (None for none), built once and held by the model center
    while both files stay the same (a file written again replaces it)."""
    from ..shared import center

    def build(path):
        from comfy import model_management as mm

        with log.step(f"loading RVC voice {os.path.basename(path)}"):
            checkpoint = read_voice(path)
            version, f0, rate, speakers = voice_metadata(checkpoint)
            dtype = _precision(mm.get_torch_device())
            net = build_synthesizer(checkpoint).to(dtype)
            index, vectors = read_index(index_path, version) if index_path else (None, None)
            return Voice(path, net, version, f0, rate, speakers, index, vectors, _patcher(net), dtype)

    family = f"{VOICE_FAMILY}:{os.path.realpath(path)}|{os.path.realpath(index_path) if index_path else ''}"
    stamps = f"{_stamp(path)}|{_stamp(index_path) if index_path else ''}"
    return center.load(f"{family}:{stamps}", path, _replacing(family, build))


def load_hubert():
    """(ContentVec model, its patcher), built once from models/rvc_base/hubert_base and held by the model
    center."""
    from ..shared import center

    def build(folder):
        from comfy import model_management as mm

        from .hubert import load_hubert as built

        with log.step("loading ContentVec"):
            model = built(folder, _precision(mm.get_torch_device()))
            return model, _patcher(model)

    return center.load(CONTENTVEC_KIND, base_dir(HUBERT_DIR, HUBERT_FILES), build)


def load_rmvpe():
    """(RMVPE network, mel extractor, patcher), built once from models/rvc_base/rmvpe_fp16.safetensors and held by the
    model center."""
    from ..common.download import TTS_MODELS, model_file
    from ..shared import center

    def build(path):
        from comfy import model_management as mm

        from ..common.tts import weights
        from .rmvpe import E2E, MelSpectrogram

        with log.step("loading RMVPE"):
            network = weights.build(lambda: E2E(4, 1, (2, 2)), weights.read(path)[0])
            network = network.eval().to(_precision(mm.get_torch_device()))
            return network, MelSpectrogram(), _patcher(network)

    return center.load(RMVPE_KIND, model_file(BASE_FOLDER, RMVPE_FILE, TTS_MODELS), build)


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
    """Drops every voice, index, ContentVec and RMVPE the model center holds (the next use loads them again):
    {name: bytes of their weights; an index: of its vectors, faiss' own copy not counted}, {} when none was
    loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    held = {}
    for kind, real, value in center.drop([FAMILY]):
        if kind.startswith(VOICE_FAMILY + ":"):
            held[os.path.basename(real)] = module_bytes(value.net)
        elif kind.startswith(INDEX_FAMILY + ":"):
            held[os.path.basename(real)] = int(value[1].nbytes)
        elif kind == CONTENTVEC_KIND:
            held[HUBERT_DIR] = module_bytes(value[0])
        else:  # RMVPE_KIND
            held[RMVPE_FILE] = module_bytes(value[0])
    return held
