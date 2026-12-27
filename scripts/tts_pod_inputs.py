"""Inputs the TTS pod run makes on the pod (docs/process/tts-pod-run.md): the RVC voice the RVC Convert arms convert
with, from RVC's own pretrained_v2 f0G40k generator (no voice of anyone's: the base model's speaker 0), as a .pth for
alpha's RVC Loader and as a .safetensors for this pack's, the same weights in both.

    python scripts/tts_pod_inputs.py rvc-voice --pretrained /path/to/f0G40k.pth --out /path/to/models/rvc/<name>

The voice is RVC's own savee of the generator (models/rvc/training.voice_checkpoint: fp16 weights without the
posterior encoder, the 40k v2 config list); the .safetensors is written by models/rvc/loader.write_voice, read back
by its read_voice, and both files checked to hold the same tensors.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tts_pod_checks import bind  # the scripts folder is not a package


def rvc_voice(pretrained, out):
    import torch

    bind()
    from bcvideonodes.models.rvc import loader, training

    generator = torch.load(pretrained, map_location="cpu", weights_only=True)["model"]
    checkpoint = training.voice_checkpoint(generator, training.CONFIGS["40k"], "40k", 0)
    checkpoint["info"] = "RVC pretrained_v2 f0G40k (the base model's speaker 0)"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(checkpoint, out + ".pth")
    loader.write_voice(checkpoint, out + ".safetensors")
    pth, safetensors = loader.read_voice(out + ".pth"), loader.read_voice(out + ".safetensors")
    if set(pth["weight"]) != set(safetensors["weight"]) or any(
            not torch.equal(pth["weight"][k], safetensors["weight"][k]) for k in pth["weight"]):
        raise SystemExit("the .pth and the .safetensors voice hold different tensors")
    print(f"wrote {out}.pth and {out}.safetensors: {len(pth['weight'])} tensors, config {checkpoint['config']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    voice = commands.add_parser("rvc-voice", help="the RVC Convert arms' voice")
    voice.add_argument("--pretrained", required=True, help="RVC's pretrained_v2/f0G40k.pth")
    voice.add_argument("--out", required=True, help="the voice's path without its extension, in models/rvc/")
    args = parser.parse_args(argv)
    rvc_voice(args.pretrained, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
