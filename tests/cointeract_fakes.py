"""The `ci` Names the CoInteract and HuMo test bodies read pack names through (tests/names.py): the CoInteract
model package, the CoInteract and HuMo pipelines and their nodes. Also a synthetic CoInteract checkpoint
for the tiny Wan S2V model of tests/s2v_fakes.py (width 128, 2 blocks): the official layout (no prefix,
the FFN's LoRA under `ffn.ffn_base.N`, the MoE per block, the HOI branch), rank 4, random values, and a
fake whisper-large-v3 encoder. Standard library only at module level, but pytest."""
from names import Names, refs

ci = Names("ci", {
    **refs("models.cointeract.checkpoint", "PREFIX", "MOE_KEYS", "lora_key", "split", "load"),
    **refs("models.cointeract.patch", "KEY", "MOE_ATTR", "MOE_MODULE", "FFN_FORWARD", "TIMESTEPS", "ROUTING_SIGMA",
           "HumanAwareMoE", "target_tokens", "routing", "has_moe", "cointeract_patched", "_moe_ffn", "_call"),
    **refs("pipelines.cointeract", "TRAINED_FPS", "FEATURE_RATE", "PRODUCT_SCALE", "MOTION_GREY", "CoInteractConfig",
           "product_pad", "stretched", "chunk_plan", "prepare", "motion_input", "pose_input", "chunk_conditioning",
           "decode_chunk", "generate"),
    **refs("pipelines.humo", "WHISPER_LAYERS", "WHISPER_PAIR", "LAYER_GROUPS", "WHISPER_SAMPLES", "references",
           "reference_latent", "audio_embedding", "humo_conditioning"),
    **refs("libs.resize", "fit", "contain_box", "PAD", "STRETCH", "LANCZOS"),
    **refs("nodes.cointeract", "BCVCoInteractApply", "BCVProductPadImage", "BCVCoInteractConditioning",
           "BCVCoInteractLongVideoSampler"),
    **refs("nodes.wan_audio", "BCVHuMoConditioning"),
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


class WhisperEncoder:
    """A stand-in for core's whisper-large-v3 audio encoder: encode_audio(waveform, rate) gives
    `layers` hidden states of 1500 frames (core's 30 s window) x `dim`, frame f of layer l holding
    l * 1000 + f + its first sample (so a frame's value says where the audio started); records the
    waveforms."""

    def __init__(self, layers=33, dim=4):
        self.layers, self.dim = layers, dim
        self.waveforms = []

    def encode_audio(self, waveform, sample_rate):
        import torch

        assert sample_rate == 16000
        self.waveforms.append(waveform)
        frames = torch.arange(1500, dtype=torch.float32)[None, :, None].expand(1, 1500, self.dim) + float(waveform[0, 0, 0])
        return {"encoded_audio": frames, "encoded_audio_all_layers": tuple(frames + 1000 * k for k in range(self.layers)),
                "audio_samples": waveform.shape[-1]}
