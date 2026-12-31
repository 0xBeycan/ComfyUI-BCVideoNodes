"""HunyuanVideo-Foley's files in ComfyUI's models/foley folder, loaded once and held by the model center
(models/shared/center.py, this pack's FAMILY: one set of files at a time; unload() drops them).

models/foley holds the diffusion transformer (a safetensors conversion of tencent/HunyuanVideo-Foley's
hunyuanvideo_foley.pth or hunyuanvideo_foley_xl.pth, fp8 and int8 convrot ones included), the DAC VAE and
Synchformer (vae_128d_48k.pth's decoder and synchformer_state_dict.pth's visual extractor as safetensors, or another conversion),
and two folders with the Hugging Face repositories google/siglip2-base-patch16-512 and laion/larger_clap_general
(their config, weights and tokenizer files; the weights of the tower read alone, or the
repository's model.safetensors). Weight files are
safetensors only: the released pickles are never read. The files of beycanai/video-models' foley/ (DOWNLOADS: the
two transformers as int8 convrot conversions, the others without the parts nothing reads (scripts/slim_models.py); the weights are under the
Tencent Hunyuan Community License) are listed by the loader's widgets before they are there, and the one picked
is downloaded into models/foley on first use."""
import os

import torch

from ...libs import log
from ..common.folders import find_in_folder, model_folder
from ..common.quant import quantized_operations
from . import clap_text as clap_module
from . import dac as dac_module
from . import net as net_module
from . import siglip_vision as siglip_module
from . import synchformer as synchformer_module

FOLDER = "foley"
WEIGHT_EXTENSIONS = (".safetensors", ".sft")
# which weight files each loader widget lists, by a word in the file name
MODEL, VAE, SYNCHFORMER = "model", "vae", "synch"
# the files and folders of beycanai/video-models' foley/, downloaded into models/foley when picked and missing: the
# widgets' defaults (the XXL transformer, the default until the two are compared) and the XL transformer
DEFAULT_MODEL, XL_MODEL = "hunyuanvideo_foley_int8_convrot.safetensors", "hunyuanvideo_foley_xl_int8_convrot.safetensors"
DEFAULT_VAE = "vae_128d_48k_decoder_fp32.safetensors"  # the decoder alone: nothing reads the encoder
# the visual extractor alone, the weights its float16 autocast rounds on CUDA stored in float16
DEFAULT_SYNCHFORMER = "synchformer_visual_fp16_fp32.safetensors"
DEFAULT_SIGLIP2, DEFAULT_CLAP = "siglip2-base-patch16-512", "larger_clap_general"
DOWNLOADS = (DEFAULT_MODEL, XL_MODEL, DEFAULT_VAE, DEFAULT_SYNCHFORMER)
# an encoder folder's weights: the tower the nodes read, then the source repository's whole model
SIGLIP2_WEIGHTS = ("vision_model_fp32.safetensors", "model.safetensors")
CLAP_WEIGHTS = ("text_model_fp32.safetensors", "model.safetensors")
# each folder's files (its source repository's but the README and the unread tower)
DOWNLOAD_FOLDERS = {
    DEFAULT_SIGLIP2: ("config.json", SIGLIP2_WEIGHTS[0], "preprocessor_config.json", "special_tokens_map.json",
                      "tokenizer.json", "tokenizer.model", "tokenizer_config.json"),
    DEFAULT_CLAP: ("config.json", "merges.txt", "preprocessor_config.json", CLAP_WEIGHTS[0], "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json", "vocab.json"),
}
# the model center family of a loaded set: its kind names the files beside the transformer, the transformer's path
# is the entry's path
FAMILY = "bcvideonodes/hunyuan_foley"


def weight_files(kind):
    """The weight files for a widget, sorted: those of DOWNLOADS (listed before they are downloaded) and those in
    the foley folders; VAE the files with "vae" in their name, SYNCHFORMER those with "synch", MODEL the others."""
    import folder_paths

    model_folder(FOLDER)
    names = [name for name in folder_paths.get_filename_list(FOLDER) if name.lower().endswith(WEIGHT_EXTENSIONS)]

    def kind_of(name):
        base = os.path.basename(name).lower()
        return VAE if VAE in base else SYNCHFORMER if SYNCHFORMER in base else MODEL

    return sorted({name for name in (*DOWNLOADS, *names) if kind_of(name) == kind})


def encoder_folders():
    """The folders for the SigLIP2 and CLAP widgets, sorted: those of DOWNLOAD_FOLDERS (listed before they are
    downloaded) and those in the foley folders that hold a Hugging Face model (a config.json)."""
    import folder_paths

    model_folder(FOLDER)
    found = set(DOWNLOAD_FOLDERS)
    for folder in folder_paths.get_folder_paths(FOLDER):
        if os.path.isdir(folder):
            found.update(name for name in os.listdir(folder) if os.path.isfile(os.path.join(folder, name, "config.json")))
    return sorted(found)


def _file(name, what):
    """The path of the weight file `name` in the foley folders, a DOWNLOADS file downloaded when missing."""
    from ..common.download import VIDEO_MODELS, model_file

    if name in DOWNLOADS:
        return model_file(FOLDER, name, VIDEO_MODELS)
    path = find_in_folder(FOLDER, name)
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(f"{what} {name!r} is not in models/{FOLDER}; put the file there and refresh.")
    return path


def _folder(name, what, repo):
    """The folder `name` in the foley folders, a DOWNLOAD_FOLDERS one with its missing files downloaded."""
    from ..common.download import VIDEO_MODELS, model_dir

    if name in DOWNLOAD_FOLDERS:
        return model_dir(FOLDER, name, DOWNLOAD_FOLDERS[name], VIDEO_MODELS)
    config = find_in_folder(FOLDER, name, "config.json")
    if config is not None:
        return os.path.dirname(config)
    raise FileNotFoundError(f"{what} folder {name!r} is not in models/{FOLDER}; put the files of the Hugging Face "
                            f"repository {repo} into models/{FOLDER}/{name}.")


def _loaded_module(module, state_dict, what):
    """`module` (built on the meta device) with `state_dict` assigned; raises naming the missing keys,
    logs how many keys of the file it does not use."""
    missing, unexpected = module.load_state_dict(state_dict, strict=False, assign=True)
    if missing:
        raise ValueError(f"{what} is missing {len(missing)} weights ({', '.join(missing[:5])}, ...); the file is not "
                         f"the one this loader expects.")
    if unexpected:
        log.info(f"{what}: {len(unexpected)} weights of the file are not used ({', '.join(unexpected[:3])}, ...)")
    return module.eval()


def load_transformer(path, dtype):
    """The diffusion transformer of `path` (XXL or XL, found from its weights) with ComfyUI's operations,
    as core picks them for a diffusion model file: a plain file (bf16, fp8) with the casting operations,
    the weights kept in the file's dtype and cast per layer to the compute dtype; a quantized one (int8
    convrot: `.comfy_quant` tensors or the `_quantization_metadata` header, as convert_to_quant writes
    them) with core's mixed-precision operations computing in `dtype`, its quantized Linears holding
    core's quantized tensors."""
    import comfy.model_management as mm
    import comfy.ops
    import comfy.utils

    state_dict, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    state_dict, _ = comfy.utils.convert_old_quants(state_dict, "", metadata=metadata)
    config = net_module.config_from_state_dict(state_dict)
    state_dict = {key: value for key, value in state_dict.items() if not key.startswith(net_module.UNUSED_KEYS)}
    operations = quantized_operations(state_dict, dtype, mm.get_torch_device())
    with torch.device("meta"):
        net = net_module.HunyuanVideoFoley(config, operations=operations or comfy.ops.manual_cast)
    log.info(f"HunyuanVideo-Foley {config['name']} ({config['depth_triple']} + {config['depth_single']} blocks"
             f"{', quantized layers' if operations else ''})")
    return _loaded_module(net, state_dict, f"HunyuanVideo-Foley {os.path.basename(path)}")


def load_dac(path):
    """The DAC VAE decoder of `path`, float32 (the reference decodes in float32)."""
    import comfy.utils

    state_dict = dac_module.decoder_state_dict(comfy.utils.load_torch_file(path, safe_load=True))
    with torch.device("meta"):
        decoder = dac_module.DacDecoder()
    return _loaded_module(decoder, state_dict, f"DAC VAE {os.path.basename(path)}")


def load_synchformer(path):
    """Synchformer's visual extractor of `path`, run under float16 autocast on CUDA (its weights as the file stores
    them: DEFAULT_SYNCHFORMER's in float16 but for the norms and embeddings) and in float32 elsewhere."""
    import comfy.model_management as mm
    import comfy.utils

    from ..common.tts import weights

    state_dict = synchformer_module.visual_state_dict(comfy.utils.load_torch_file(path, safe_load=True))
    if mm.get_torch_device().type != "cuda":
        state_dict = weights.widened(state_dict)
    with torch.device("meta"):
        visual = synchformer_module.SynchformerVisual()
    return _loaded_module(visual, state_dict, f"Synchformer {os.path.basename(path)}")


def _encoder(path, module, names, what):
    """The module `module` (clap_text or siglip_vision) of the Hugging Face folder `path`: built on the meta device
    from its config.json with ComfyUI's casting operations, its weights (the first file of `names` there, below the
    module's PREFIX; another tower's are not read into it) assigned in float32."""
    import json

    import comfy.ops
    import comfy.utils

    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        cfg = module.config(json.load(f))
    name = next((name for name in names if os.path.isfile(os.path.join(path, name))), names[0])
    weights = comfy.utils.load_torch_file(os.path.join(path, name), safe_load=True)
    state_dict = {key[len(module.PREFIX):]: value.float() for key, value in weights.items()
                  if key.startswith(module.PREFIX)}
    with torch.device("meta"):
        built = (module.ClapText if module is clap_module else module.SiglipVision)(cfg, comfy.ops.manual_cast)
    return _loaded_module(built, state_dict, f"{what} {os.path.basename(path)}")


def load_siglip(path):
    """SigLIP2's vision tower of the Hugging Face folder `path` (the text tower is not loaded), float32."""
    return _encoder(path, siglip_module, SIGLIP2_WEIGHTS, "SigLIP2")


def load_clap(path):
    """(CLAP's text model, its tokenizer) of the Hugging Face folder `path`, float32."""
    return _encoder(path, clap_module, CLAP_WEIGHTS, "CLAP"), clap_module.tokenizer(path)


def compute_dtype():
    """bfloat16 where the compute device runs it (the reference's dtype), else float32."""
    from comfy import model_management as mm

    return torch.bfloat16 if mm.should_use_bf16(mm.get_torch_device()) else torch.float32


def unload():
    """Drops the models the model center holds (the next load call loads them again): {file name: bytes of its
    weights}, {} when none is loaded. The full clear calls it (nodes/full_clear.py)."""
    from ..shared import center

    held = {}
    for _, _, loaded in center.drop([FAMILY]):
        held.update(loaded.held())
    return held


def load(model, vae, synchformer, siglip2, clap):
    """The HunyuanFoley (wrapper.py) of the files and folders named by the loader's widgets, loaded once and held
    by the model center while the same names are asked for; another set replaces it."""
    from ..shared import center
    from .wrapper import HunyuanFoley

    key = (model, vae, synchformer, siglip2, clap)
    paths = (_file(model, "The HunyuanVideo-Foley model"), _file(vae, "The DAC VAE"),
             _file(synchformer, "Synchformer"))
    folders = (_folder(siglip2, "The SigLIP2", "google/siglip2-base-patch16-512"),
               _folder(clap, "The CLAP", "laion/larger_clap_general"))

    def build(transformer):
        center.drop([FAMILY])  # one set at a time: the one held before goes first
        with log.step(f"loading HunyuanVideo-Foley ({model})"):
            clap_model, tokenizer = load_clap(folders[1])
            dtype = compute_dtype()
            return HunyuanFoley(load_transformer(transformer, dtype), load_dac(paths[1]), load_synchformer(paths[2]),
                                load_siglip(folders[0]), clap_model, tokenizer, dtype, names=key)

    return center.load(f"{FAMILY}:{vae}|{synchformer}|{siglip2}|{clap}", paths[0], build)
