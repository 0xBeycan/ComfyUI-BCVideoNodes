"""The values the voice nodes pass between them: an RVC voice model (BCV_RVC_MODEL) and an RVC
training dataset (BCV_RVC_DATASET). Plain dicts at runtime; the TypedDicts are their annotations
and fix their keys. Standard library only: node modules read the type names at import."""
from typing import Optional, TypedDict

RVC_MODEL_TYPE = "BCV_RVC_MODEL"
RVC_DATASET_TYPE = "BCV_RVC_DATASET"


class RVCModel(TypedDict):
    """A voice model as RVC Load hands it on: its .safetensors or .pth file (name in ComfyUI's models/rvc
    and full path), its retrieval index (None for none), and what the file says about it: the feature version
    (v1: 256-dim, v2: 768-dim), whether it is pitch-guided, its sample rate and its speaker count.
    The weights stay in the model center (models/rvc/loader.py loads them there), which the full clear empties."""
    name: str
    path: str
    index: Optional[str]
    index_path: Optional[str]
    version: str
    f0: bool
    sample_rate: int
    speakers: int


class RVCDataset(TypedDict):
    """A prepared RVC training set: its experiment name and folder (sliced audio at the model rate and
    at 16 kHz, RMVPE pitch, features, the file list), the model rate, the feature version, the
    unvoiced mode it was made with, its slice count and its total seconds."""
    name: str
    folder: str
    sample_rate: int
    version: str
    unvoiced_f0: str
    slices: int
    seconds: float
