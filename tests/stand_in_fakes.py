"""The `stand_in` and `relay` Names the Stand-In and Prompt Relay test bodies read pack names through
(tests/names.py), and the tiny Wan trunk both run on: core's own WanModel (comfy/ldm/wan/model.py)
at toy size with seeded random weights, held as ComfyUI holds a model (`diffusion_model` and
`latent_format` on a BaseModel stand-in) under a real ModelPatcher, so the patches go through
ModelPatcher's wrappers and a sampling run's (`run`). Standard library only at module level, but
pytest."""
import pytest

from names import Names, refs, seams
from while_sampling_fakes import sampling

stand_in = Names("stand_in", {
    **refs("models.stand_in.patch", "KEY", "video_extent", "reference_positions", "StandIn", "check", "apply"),
    **seams("models.stand_in.patch", "reference_kv"),
    **refs("models.stand_in.weights", "parse", "load", "REPO", "HIGH", "LOW", "FOLDER"),
    **refs("pipelines.stand_in", "CROP_SCALE", "SIZE", "BORDER", "white_background", "pad_square", "square_crop"),
    **seams("pipelines.stand_in", "reference_face", "patched_experts"),
    **refs("libs.av_types", "STAND_IN_TYPE", "StandIn"),
    **seams("models.common.download", "model_path", "download"),
    **refs("models.common.download", "repo_url"),
    **seams("pipelines.pose", "detect"),
    **refs("pipelines.face", "face_bboxes_from_pose"),
    **refs("models.common.attention", "OVERRIDE", "scoped", "call_next", "patch_blocks"),
    **refs("nodes.stand_in", "BCVStandInPreprocess"),
    **refs("nodes.common", "WAN_STAND_IN"),
})

relay = Names("relay", {
    **refs("models.prompt_relay.relay", "sigma", "full_prompt", "token_spans", "frame_costs"),
    **refs("models.prompt_relay.patch", "KEY", "GRID", "latent_grid", "PromptRelay", "apply"),
})

def relayed(patcher, spans, bounds, sigma=0.1448):
    """A clone of `patcher` (a sampler's one clone) with Prompt Relay put on its text cross-attention in
    place: the local prompts at the token `spans`, their segments `bounds` in the window's latent frames."""
    prompt_relay = relay.PromptRelay(spans, sigma)
    prompt_relay.bounds = bounds
    run = patcher.clone()
    assert relay.apply(run, prompt_relay) is run and not patcher.get_wrappers("diffusion_model", relay.KEY)
    return run

# the toy trunk: 2 blocks of width 24, 2 heads of 12 (RoPE axes 4 + 4 + 4), patch (1, 2, 2),
# Wan's 16 latent channels, an 8-token text context of width 8
LAYERS, DIM, HEADS, TEXT, TEXT_DIM = 2, 24, 2, 8, 8


def tiny_wan(seed=0, in_dim=16, layers=LAYERS, model_class=None, **options):
    """A ModelPatcher over core's WanModel (or the Wan trunk `model_class`, with its own `options`) at toy
    size, with seeded random weights."""
    torch = pytest.importorskip("torch")
    import comfy.latent_formats
    import comfy.model_patcher
    import comfy.ops
    from comfy.ldm.wan.model import WanModel

    generator = torch.Generator().manual_seed(seed)
    model = (model_class or WanModel)(model_type="t2v", patch_size=(1, 2, 2), text_len=TEXT, in_dim=in_dim, dim=DIM,
                                      ffn_dim=32, freq_dim=16, text_dim=TEXT_DIM, out_dim=16, num_heads=HEADS,
                                      num_layers=layers, device="cpu", dtype=torch.float32,
                                      operations=comfy.ops.disable_weight_init, **options)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)

    class BaseModel(torch.nn.Module):  # handed the trunk, not closing over it: a dropped model is freed by reference counting
        def __init__(self, diffusion_model):
            super().__init__()
            self.diffusion_model = diffusion_model
            self.latent_format = comfy.latent_formats.Wan21()

    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(BaseModel(model), load_device=cpu, offload_device=cpu)


def lora_blocks(seed=1, layers=LAYERS, dim=DIM, rank=4, scale=0.3):
    """Stand-In LoRA blocks (weights.parse's form) with seeded random down and up."""
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(seed)
    return [{p: (torch.randn(rank, dim, generator=generator) * scale, torch.randn(dim, rank, generator=generator) * scale)
             for p in "qkv"} for _ in range(layers)]


def state_dict(blocks, prefix=""):
    """`blocks` as the file holds them: Kijai's layout with prefix "diffusion_model.", the official one
    with ""."""
    return {f"{prefix}blocks.{i}.self_attn.{p}_loras.{part}.weight": pair[j]
            for i, block in enumerate(blocks) for p, pair in block.items() for j, part in enumerate(("down", "up"))}


def run(patcher, body):
    """`body()` as one sampling run of `patcher`: its object patches set, as ModelPatcher sets them
    when it loads the model for sampling, inside its OUTER_SAMPLE wrappers and, within them as core's
    sampler runs, its SAMPLER_SAMPLE wrappers (the methods it replaces set); all taken off after."""
    import comfy.patcher_extension

    wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                                                        {"wrappers": patcher.wrappers})
    patcher.patch_model(load_weights=False)
    try:
        return comfy.patcher_extension.WrapperExecutor.new_executor(lambda: sampling(patcher, body), wrappers).execute()
    finally:
        patcher.unpatch_model(unpatch_weights=False)


def forward(patcher, x, timestep, context, cond_or_uncond, **options):
    """The trunk's forward as the sampler calls it: the patcher's wrappers and the batch's cond_or_uncond
    in transformer_options."""
    model = patcher.get_model_object("diffusion_model")
    return model(x, timestep, context, transformer_options={"wrappers": patcher.wrappers,
                                                             "cond_or_uncond": list(cond_or_uncond), **options})


@pytest.fixture
def stand_in_files(tmp_path, monkeypatch):
    """The official weights of the two experts as plain checkpoints of different LoRAs (seed 1: HIGH,
    seed 2: LOW), returned by a mocked models/common/download.model_path, which records what it was
    asked for (nothing is downloaded): {"calls": [(folder, filename, url)], file name: its blocks}."""
    torch = pytest.importorskip("torch")
    files = {"calls": []}
    paths = {}
    for filename, seed in ((stand_in.HIGH, 1), (stand_in.LOW, 2)):
        files[filename] = lora_blocks(seed=seed)
        paths[filename] = str(tmp_path / filename)
        torch.save(state_dict(files[filename]), paths[filename])

    def model_path(folder, filename, url):
        files["calls"].append((folder, filename, url))
        return paths[filename]

    monkeypatch.setattr(stand_in, "model_path", model_path)
    return files


def same_blocks(a, b):
    """Two LoRA block lists (weights.parse's form) hold equal tensors."""
    torch = pytest.importorskip("torch")
    return len(a) == len(b) and all(torch.equal(x[p][i], y[p][i]) for x, y in zip(a, b) for p in "qkv" for i in (0, 1))
