"""The loaders' unloads the full clear calls (models/common/loader.py, models/sam3_1_multiplex/
loader.py, models/kandinsky6_vsr/loader.py): every model they keep dropped from the model center
(models/shared/center.py), each only its own family, the bytes of its weights reported, idempotent,
and the next load builds it again."""
import types
import weakref

import torch

from full_clear_fakes import full_clear


def patcher(n):
    """A pose model's or the detector's ModelPatcher as the model center holds it: its module in `.model` (n
    float32 weights)."""
    return types.SimpleNamespace(model=torch.nn.Linear(n, 1, bias=False))


def test_the_pose_loader_drops_every_built_model():
    center = full_clear.center
    built = {"/m/detection/vitpose.safetensors": ("pose:vitpose", patcher(1000)),
             "/m/detection/yolo.safetensors": ("pose:yolov10", patcher(10)),
             "/m/detection/sapiens2.safetensors": ("bcvideonodes/sapiens2_pose:float32",
                                                   (patcher(100), torch.float32, False))}
    refs = [weakref.ref((value[0] if isinstance(value, tuple) else value).model.weight) for _, value in built.values()]
    for path, (kind, value) in built.items():
        center.load(kind, path, lambda _, value=value: value)
    center.load("sam3", "/m/checkpoints/sam.safetensors", lambda _: (patcher(5), None))  # not a pose model
    del built, value  # the loop's last value too: the center holds the only references
    assert full_clear.pose_unload() == {"vitpose.safetensors": 4000, "yolo.safetensors": 40, "sapiens2.safetensors": 400}
    assert all(r() is None for r in refs)
    assert full_clear.pose_unload() == {} and full_clear.sam3_unload() == {"sam.safetensors": 20}


def test_the_sam_loader_drops_its_model_and_text_encoder():
    model, clip = torch.nn.Linear(100, 1, bias=False), torch.nn.Linear(50, 1, bias=False)
    refs = [weakref.ref(model.weight), weakref.ref(clip.weight)]
    held = (types.SimpleNamespace(model=model), types.SimpleNamespace(cond_stage_model=clip))  # ModelPatcher, CLIP
    full_clear.center.load("sam3", "/m/checkpoints/sam.safetensors", lambda _, value=held: value)
    del model, clip, held
    assert full_clear.sam3_unload() == {"sam.safetensors": 600}
    assert all(r() is None for r in refs)
    assert full_clear.sam3_unload() == {}


def test_the_kandinsky_loader_drops_its_models():
    center = full_clear.center
    dit, vae = torch.nn.Linear(100, 1, bias=False), torch.nn.Linear(25, 2, bias=False)
    refs = [weakref.ref(dit.weight), weakref.ref(vae.weight)]
    held = {(full_clear.kandinsky_dit_kind, "/m/diffusion_models/dit.safetensors"): types.SimpleNamespace(module=dit),
            (full_clear.kandinsky_kvae_kind, "/m/vae/vae.safetensors"): types.SimpleNamespace(module=vae)}  # DiT, KVAE
    for (kind, path), value in held.items():
        center.load(kind, path, lambda _, value=value: value)
    center.load("sam3", "/m/checkpoints/sam.safetensors", lambda _: (patcher(5), None))  # not a Kandinsky model
    del dit, vae, held, value
    assert full_clear.kandinsky_unload() == {"dit.safetensors": 400, "vae.safetensors": 200}
    assert all(r() is None for r in refs)
    assert full_clear.kandinsky_unload() == {} and full_clear.sam3_unload() == {"sam.safetensors": 20}
