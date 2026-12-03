"""The `ci` Names the CoInteract test bodies read pack names through (tests/names.py): the CoInteract
model package, the CoInteract pipeline and its nodes. Also a synthetic CoInteract checkpoint for the
tiny Wan S2V model of tests/s2v_fakes.py (width 128, 2 blocks): the official layout (no prefix, the
FFN's LoRA under `ffn.ffn_base.N`, the MoE per block, the HOI branch), rank 4, random values; that
model loaded (s2v_model); core's SamplerCustom and VAEDecode stubbed for the chunk loop (stubs).
Standard library only at module level, but pytest."""
import pytest
from names import Names, Ref, Seam, refs, seams

ci = Names("ci", {
    **refs("models.cointeract.checkpoint", "PREFIX", "MOE_KEYS", "STANDARD", "POSE", "VARIANTS", "FOLDER", "lora_key",
           "split", "load"),
    **refs("models.cointeract.patch", "KEY", "MOE_ATTR", "MOE_MODULE", "FFN_FORWARD", "TIMESTEPS", "ROUTING_SIGMA",
           "HumanAwareMoE", "target_tokens", "routing", "_moe_ffn", "_call"),
    # read where they are defined, patched there and where the pipeline holds them
    "checkpoint_path": Seam(Ref("models.cointeract.checkpoint", "checkpoint_path"),
                            Ref("pipelines.cointeract", "checkpoint_path")),
    "cointeract_patched": Seam(Ref("models.cointeract.patch", "cointeract_patched"),
                               Ref("pipelines.cointeract", "cointeract_patched")),
    "check_model": Seam(Ref("models.cointeract.patch", "check_model"), Ref("pipelines.cointeract", "check_model")),
    "download": Ref("models.common.download"),
    "audio_encoder": Ref("models.cointeract.audio_encoder"),
    **seams("models.cointeract.audio_encoder", "load_audio_encoder"),
    **refs("pipelines.cointeract", "TRAINED_FPS", "FEATURE_RATE", "PRODUCT_SCALE", "CHUNK",
           "AUDIO_WINDOW_STRIDES", "AB_DEFAULTS", "CoInteractConfig", "product_pad", "stretched", "window_buckets", "chunk_plan",
           "pose_input", "chunk_conditioning"),
    **seams("pipelines.cointeract", "patched_model", "prepare", "generate"),
    **refs("libs.av_types", "COINTERACT_CONFIG_TYPE"),
    **refs("libs.resize", "fit", "contain_box", "PAD", "STRETCH", "LANCZOS"),
    **refs("nodes.cointeract", "BCVCoInteractLongVideoSampler", "BCVCoInteractConfig"),
})

RANK = 4
ROUTER_HIDDEN = 64
EXPERT_HIDDEN = 16
# the tiny model's LoRA targets, in the official names
ATTENTION = ("q", "k", "v", "o")


def checkpoint(model_state, seed=0, prefix=""):
    """A CoInteract checkpoint for the model whose state dict is `model_state` (tests/s2v_fakes.tiny_s2v):
    the LoRA of every block's attention and FFN Linears (the FFN's under `ffn.ffn_base.N`) and of every
    audio injector, the MoE of every block, the HOI branch's tensors; `prefix` before every key."""
    import torch

    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.05

    out = {}
    modules = []
    blocks = sorted({int(key.split(".")[1]) for key in model_state if key.startswith("blocks.")})
    injectors = sorted({int(key.split(".")[2]) for key in model_state if key.startswith("audio_injector.injector.")})
    for block in blocks:
        modules += [f"blocks.{block}.{attention}.{name}" for attention in ("self_attn", "cross_attn") for name in ATTENTION]
        modules += [f"blocks.{block}.ffn.ffn_base.{index}" for index in (0, 2)]
    modules += [f"audio_injector.injector.{index}.{name}" for index in injectors for name in ATTENTION]
    for module in modules:
        out_dim, in_dim = model_state[module.replace("ffn.ffn_base.", "ffn.") + ".weight"].shape
        out[f"{module}.lora_A.default.weight"] = rand(RANK, in_dim)
        out[f"{module}.lora_B.default.weight"] = rand(out_dim, RANK)
    dim = model_state["blocks.0.ffn.0.weight"].shape[1]
    for block in blocks:
        moe = {"router.0.weight": rand(ROUTER_HIDDEN, dim), "router.0.bias": rand(ROUTER_HIDDEN),
               "router.2.weight": 1 + rand(ROUTER_HIDDEN), "router.2.bias": rand(ROUTER_HIDDEN),
               "router.3.weight": rand(3, ROUTER_HIDDEN) * 20, "router.3.bias": rand(3)}
        for expert in ("hand_expert", "face_expert"):
            moe.update({f"{expert}.fc1.weight": rand(EXPERT_HIDDEN, dim), f"{expert}.fc1.bias": rand(EXPERT_HIDDEN),
                        f"{expert}.fc2.weight": rand(dim, EXPERT_HIDDEN) * 20, f"{expert}.fc2.bias": rand(dim)})
        out.update({f"blocks.{block}.ffn.{name}": tensor for name, tensor in moe.items()})
        out[f"blocks.{block}.depth_modulation"] = rand(1, 6, dim)
    out.update({"depth_cond_mask.weight": rand(1, dim), "depth_head.head.weight": rand(64, dim), "depth_head.head.bias": rand(64),
                "depth_head.modulation": rand(1, 2, dim), "depth_patch_embedding.weight": rand(dim, 16, 1, 2, 2),
                "depth_patch_embedding.bias": rand(dim)})
    return {prefix + key: value for key, value in out.items()}


def has_moe(patcher):
    """True when `patcher` carries the CoInteract MoE: its DIFFUSION_MODEL wrapper."""
    import comfy.patcher_extension

    return bool(patcher.get_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, ci.KEY))


@pytest.fixture
def s2v_model(comfy_cpu, tmp_path):
    """The tiny Wan S2V model of tests/s2v_fakes.py, loaded by the pack's S2V loader on the CPU in float32
    (its test module imports comfy_cpu)."""
    import torch
    from s2v_fakes import cpu_options, s2v, tiny_s2v, write_files

    paths = write_files(str(tmp_path), tiny_s2v())
    return s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


@pytest.fixture
def stubs(core):
    """The core stubs of tests/wan_fakes.py (its test module imports core) with SamplerCustom: the empty
    latent plus its seed, latent t plus t / 100 (each chunk's latents carry its seed and their order);
    VAEDecode: 4T - 3 frames, frame 0 latent 0's value, frames 4g-3..4g latent g's."""
    import torch

    def sample(model, add_noise, noise_seed, cfg, positive, negative, sampler, sigmas, latent_image):
        samples = latent_image["samples"].clone()
        samples += noise_seed + torch.arange(samples.shape[2]).reshape(1, 1, -1, 1, 1) / 100
        out = dict(latent_image, samples=samples)
        return out, dict(out)

    def decode(vae, samples):
        latent = samples["samples"]
        values = latent[0, 0, :, 0, 0]
        per_frame = torch.cat([values[:1], values[1:].repeat_interleave(4)])
        return (per_frame.reshape(-1, 1, 1, 1).expand(-1, latent.shape[3] * 8, latent.shape[4] * 8, 3).clone(),)

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", sample)
    core.mappings["VAEDecode"] = core.node("VAEDecode", decode)
    return core

