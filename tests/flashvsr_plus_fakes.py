"""The `fvsr` Names the FlashVSR+ Upscale test bodies read pack names through (tests/names.py), and what its test files
share: a tiny DiT shape and tiny random models of the loader in CPU ModelPatchers.

Standard library only at module level; torch and ComfyUI are imported inside the helpers.
"""
from names import Names, Ref, refs, seams

fvsr = Names("flashvsr_plus", {
    **refs("models.flashvsr_plus.config", "DIT", "DiTShape", "MODES", "TURBO_SLIDING_LAYERS", "sliding_layers"),
    **refs("models.flashvsr_plus.attention", "stream_block_mask", "partition", "unpartition", "sdpa_block_sparse",
           "kernel_name"),
    **refs("models.flashvsr_plus.dit", "FlashVSRDiT", "KVStore"),
    **refs("models.flashvsr_plus.tiny_decoder", "TCDecoder"),
    **refs("models.flashvsr_plus.wan_vae", "WanStreamDecoder"),
    **refs("models.flashvsr_plus.loader", "Decoder", "DIT_FOLDER", "VAE_FOLDER", "DIT_FILES", "LQ_FILES",
           "CONTEXT_FILE", "TCDECODER_FILES", "WAN_VAE_FILE", "FAMILY", "unload"),
    "loader": Ref("models.flashvsr_plus.loader"),
    "DiTModel": Ref("models.flashvsr_plus.loader", "DiT"),
    **seams("models.flashvsr_plus.loader", "load_dit", "load_decoder"),
    **refs("pipelines.flashvsr_plus", "TARGETS", "COMPRESSIONS", "DEFAULT_COMPRESSION", "DECODERS", "MERGES",
           "FlashVSRPlusOptions", "Geometry", "Timeline", "Plan", "geometry", "timeline", "effective_frame",
           "lq_frames", "color_correct", "merge_repeats", "Sink", "cache_bytes", "plan", "host_check",
           "_decoder_frames", "upscale", "run_bytes", "HEADROOM", "DYNAMIC_VRAM_RESERVE"),
    **seams("pipelines.flashvsr_plus", "denoise", "_free_bytes"),
    **refs("nodes.flashvsr_plus", "BCVFlashVSRPlusUpscale", "BCVFlashVSRPlusOptions", "_KEPT"),
})

# a tiny DiT: 2 heads of 128 (the Triton kernel's head_dim; SDPA runs here), 3 layers (1 and 2 local in turbo)
TINY = dict(dim=256, text_dim=32, ffn_dim=384, num_heads=2, num_layers=3, lq_hidden=32, lq_hidden_2=48)
# a tiny TCDecoder width
TINY_DECODER = (32, 16, 16, 16)


def tiny_shape():
    return fvsr.DiTShape(**TINY)


def random_state(module, seed, std=0.05):
    """Seeded normal values for every parameter of `module`."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    return {key: torch.randn(value.shape, generator=generator) * std for key, value in module.state_dict().items()}


def tiny_models(mode="turbo", seed=0):
    """(DiT, Decoder) of the loader, tiny, random, float32, each in a ModelPatcher on the CPU."""
    import comfy.model_patcher
    import comfy.ops
    import torch

    cpu = torch.device("cpu")
    module = fvsr.FlashVSRDiT(mode, comfy.ops.disable_weight_init, shape=tiny_shape()).eval()
    module.load_state_dict(random_state(module, seed))
    context = torch.randn(1, 5, TINY["text_dim"], generator=torch.Generator().manual_seed(seed + 2))
    dit = fvsr.DiTModel(comfy.model_patcher.ModelPatcher(module, load_device=cpu, offload_device=cpu), module,
                        torch.float32, context)
    decoder = fvsr.TCDecoder(TINY_DECODER).eval()
    decoder.load_state_dict(random_state(decoder, seed + 1, std=0.1))
    return dit, fvsr.Decoder(comfy.model_patcher.ModelPatcher(decoder, load_device=cpu, offload_device=cpu), decoder,
                             torch.float32)
