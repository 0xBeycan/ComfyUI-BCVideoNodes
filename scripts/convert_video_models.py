"""Convert the pickled files of beycanai/video-models to safetensors: the Stand-In weights and HunyuanVideo-Foley's
DAC VAE, Synchformer and CLAP, each as its source releases it (BowenXue/Stand-In, tencent/HunyuanVideo-Foley,
laion/larger_clap_general). Format only: every tensor is written unchanged (dtype, shape, values), and each
output is checked against its source as ComfyUI reads both (comfy.utils.load_torch_file). Entries beside the
weights at the top of a checkpoint (the DAC VAE's `metadata` with its constructor arguments) go into the
file's metadata as JSON.

    PYTHONPATH=/path/to/ComfyUI python scripts/convert_video_models.py --src /path/to/src --out /path/to/out

`--src` holds the files under their paths in beycanai/video-models (FILES, the left side); the outputs are
written under `--out` at the same paths with their new names (the right side). Offline and CPU only; the
sources are read with torch's weights-only unpickler, so no code in them runs. Uploading is by hand, with the
repository's README rows (one commit adding the outputs and deleting the pickles).
"""
import argparse
import json
import os
from collections import Counter

# path in beycanai/video-models of each pickle -> path of its safetensors copy
FILES = {
    "stand_in/Stand-In_wan2.2_T2V_A14B_high.ckpt": "stand_in/Stand-In_wan2.2_T2V_A14B_high_fp32.safetensors",
    "stand_in/Stand-In_wan2.2_T2V_A14B_low.ckpt": "stand_in/Stand-In_wan2.2_T2V_A14B_low_fp32.safetensors",
    "foley/vae_128d_48k.pth": "foley/vae_128d_48k_fp32.safetensors",
    "foley/synchformer_state_dict.pth": "foley/synchformer_fp32.safetensors",
    "foley/larger_clap_general/pytorch_model.bin": "foley/larger_clap_general/model.safetensors",
}


def convert(src, dst):
    """Write the tensors of the pickle `src` (as comfy.utils.load_torch_file unwraps them) to `dst`, check them
    against the source and return a summary of what was written."""
    import comfy.utils
    import torch
    from safetensors.torch import load_file, save_file

    whole = torch.load(src, map_location="cpu", weights_only=True)
    state_dict = comfy.utils.load_torch_file(src, safe_load=True)
    extra = ({key: value for key, value in whole.items() if key != "state_dict" and not isinstance(value, torch.Tensor)}
             if isinstance(whole, dict) else {})
    metadata = {"format": "pt", **{key: json.dumps(value) for key, value in extra.items()}}
    storages = Counter(t.untyped_storage().data_ptr() for t in state_dict.values())
    shared = any(count > 1 for count in storages.values())
    # safetensors refuses tensors that share storage: those are copied apart (none of FILES has any)
    out = {key: t.detach().contiguous().clone() if shared else t.detach().contiguous() for key, t in state_dict.items()}
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    save_file(out, dst, metadata=metadata)
    written, read = load_file(dst), comfy.utils.load_torch_file(dst, safe_load=True)
    if not set(written) == set(read) == set(state_dict):
        raise SystemExit(f"{dst}: its tensor names differ from {src}'s")
    for key, tensor in state_dict.items():
        for other in (written[key], read[key]):
            if other.dtype != tensor.dtype or other.shape != tensor.shape or not torch.equal(other, tensor):
                raise SystemExit(f"{dst}: {key} differs from {src}'s")
    return {"src": src, "dst": dst, "tensors": len(state_dict),
            "dtypes": dict(Counter(str(t.dtype) for t in state_dict.values())), "metadata": sorted(extra)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", required=True, help="folder holding FILES' pickles under their repository paths")
    parser.add_argument("--out", required=True, help="folder the safetensors files are written into")
    args = parser.parse_args()
    for src, dst in FILES.items():
        print(json.dumps(convert(os.path.join(args.src, src), os.path.join(args.out, dst))))


if __name__ == "__main__":
    main()
