"""FlashVSR+ (models/flashvsr_plus/): the modules' parameter names and shapes against the released files'
(beycanai/video-models, commit 9f485670), the stream attention's block mask (never an empty row, the spatial local
range, the cache it keeps per layer), the KV offload (host buffers allocated once and reused, the same result), the
FFN slabs, the TCDecoder chunk by chunk against one call, the Wan 2.1 VAE piece by piece against core's whole-clip
decode, and the loader's files and unload.

The port was checked bit-identical to OpenImagingLab's FlashVSR_Plus (commit b515ffc) on tiny random configs when it
was written (the DiT stream over three chunks in turbo and base with offloaded layers, the LQ projection, the
TCDecoder chunked against the official serial whole decode, the wavelet colour correction, the temporal expansion and
merge); the official code is not in this repo, so these tests state the behaviour.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_flashvsr_plus.py
"""
import comfy.ops
import pytest
import torch

from flashvsr_plus_fakes import TINY_DECODER, fvsr, random_state, tiny_shape


# --- the released files' names --------------------------------------------------------------------

def test_the_dit_has_the_released_checkpoint_names_and_shapes():
    with torch.device("meta"):
        module = fvsr.FlashVSRDiT("turbo", comfy.ops.disable_weight_init)
    shapes = {key: tuple(value.shape) for key, value in module.state_dict().items()}
    # from the safetensors headers of flashvsr_plus_turbo_dit_int8_convrot and flashvsr_plus_turbo_lq_proj_in_bf16
    expected = {"blocks.0.self_attn.q.weight": (1536, 1536), "blocks.0.self_attn.norm_q.weight": (1536,),
                "blocks.0.cross_attn.norm_k.weight": (1536,), "blocks.0.ffn.0.weight": (8960, 1536),
                "blocks.0.ffn.2.weight": (1536, 8960), "blocks.0.modulation": (1, 6, 1536),
                "blocks.0.norm3.weight": (1536,), "blocks.29.self_attn.o.bias": (1536,),
                "head.modulation": (1, 2, 1536), "head.proj.weight": (64, 1536),
                "patch_embedding.weight": (1536, 16, 1, 2, 2), "text_embedding.0.weight": (1536, 4096),
                "time_embedding.0.weight": (1536, 256), "time_projection.1.weight": (9216, 1536),
                "LQ_proj_in.conv1.weight": (2048, 768, 4, 3, 3), "LQ_proj_in.conv2.weight": (3072, 2048, 4, 3, 3),
                "LQ_proj_in.norm1.weight": (2048, 1, 1, 1), "LQ_proj_in.norm2.weight": (3072, 1, 1, 1),
                "LQ_proj_in.linear_layers.0.weight": (1536, 3072)}
    assert {key: shapes.get(key) for key in expected} == expected
    assert sum(key.startswith("LQ_proj_in.") for key in shapes) == 8
    assert not any(".norm1." in key or ".norm2." in key for key in shapes if key.startswith("blocks."))
    # every block: 4 + 4 attention linears (weight, bias), 4 RMS norms, 2 FFN linears, norm3, modulation
    assert sum(key.startswith("blocks.0.") for key in shapes) == 8 * 2 + 4 + 2 * 2 + 2 + 1


def test_the_tcdecoder_has_the_released_checkpoint_names_and_shapes():
    with torch.device("meta"):
        module = fvsr.TCDecoder()
    shapes = {key: tuple(value.shape) for key, value in module.state_dict().items()}
    assert len(shapes) == 66  # the tensors of flashvsr_plus_tcdecoder.safetensors
    assert shapes["decoder.1.weight"] == (512, 784, 3, 3)
    assert shapes["decoder.3.weight"] == (512, 512, 3, 3)  # the identity deepening after the first ReLU
    assert shapes["decoder.15.conv.weight"] == (512, 256, 1, 1)  # TGrow x2
    assert shapes["decoder.21.conv.weight"] == (256, 128, 1, 1)
    assert shapes["decoder.26.weight"] == (3, 128, 3, 3)


def test_turbo_runs_local_attention_on_the_hybrid_layers_and_base_on_none():
    assert fvsr.sliding_layers("turbo") == fvsr.TURBO_SLIDING_LAYERS
    assert len(fvsr.TURBO_SLIDING_LAYERS) == 25 and not {0, 6, 12, 18, 24} & fvsr.TURBO_SLIDING_LAYERS
    assert fvsr.sliding_layers("base") == frozenset()
    with pytest.raises(ValueError, match="mode must be one of turbo, base"):
        fvsr.sliding_layers("v1")


# --- the stream attention -------------------------------------------------------------------------

def windows(blocks, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, 2, blocks, 128, 16, generator=generator)


@pytest.mark.parametrize("local_range", [3, 11])
def test_the_block_mask_keeps_the_local_range_and_never_an_empty_row(local_range):
    grid = (2, 2, 7)  # 2 temporal windows of 2 x 7 spatial windows in the chunk
    q, k = windows(28, 0), windows(28 * 2, 1)  # the chunk and one chunk of cache in front
    mask = fvsr.stream_block_mask(q, k, grid, local_range)
    assert mask.shape == (1, 2, 28, 56) and mask.any(dim=-1).all()
    q_col = torch.arange(28) % 7
    k_col = torch.arange(56) % 7
    far = (k_col[None] - q_col[:, None]).abs() > local_range // 2
    assert not mask[..., far].any()


def test_sdpa_block_sparse_is_softmax_over_the_selected_key_blocks():
    q, k, v = windows(2, 0), windows(3, 1), windows(3, 2)
    mask = torch.tensor([[True, False, True], [False, True, False]]).view(1, 1, 2, 3).expand(1, 2, 2, 3)
    out = fvsr.sdpa_block_sparse(q, k, v, mask)
    for row, keys in ((0, [0, 2]), (1, [1])):
        selected_k = k[:, :, keys].reshape(1, 2, -1, 16)
        selected_v = v[:, :, keys].reshape(1, 2, -1, 16)
        weights = torch.softmax(q[:, :, row] @ selected_k.transpose(-1, -2) / 4.0, dim=-1)
        torch.testing.assert_close(out[:, :, row], weights @ selected_v, rtol=1e-5, atol=1e-6)


def test_partition_and_unpartition_are_inverse():
    value = torch.randn(1, 2, 4 * 16 * 24, 8)
    windowed = fvsr.partition(value, (4, 16, 24))
    assert windowed.shape == (1, 2, 2 * 2 * 3, 128, 8)
    assert torch.equal(fvsr.unpartition(windowed, (4, 16, 24)), value)


def test_the_kernel_is_triton_on_cuda_half_and_sdpa_elsewhere():
    assert fvsr.kernel_name(torch.device("cuda"), torch.bfloat16) == "triton block-sparse"
    assert fvsr.kernel_name(torch.device("cuda"), torch.float32) == "sdpa"
    assert fvsr.kernel_name(torch.device("cpu"), torch.bfloat16) == "sdpa"


# --- the DiT ---------------------------------------------------------------------------------------

def tiny_dit(mode="turbo", seed=0):
    module = fvsr.FlashVSRDiT(mode, comfy.ops.disable_weight_init, shape=tiny_shape()).eval()
    module.load_state_dict(random_state(module, seed))
    return module


def run_chunks(module, store, chunks=3, ffn_tokens=None):
    generator = torch.Generator().manual_seed(5)
    shared = module.prepare(torch.randn(1, 5, 32, generator=generator), torch.float32)
    tokens = 4 * 8 * 16
    outputs = []
    with torch.inference_mode():
        for chunk in range(chunks):
            noise = torch.randn(1, 16, 4, 16, 32, generator=generator)
            condition = torch.randn(1, tokens, 256, generator=generator)
            outputs.append(module.forward_chunk(noise, condition, shared, store, chunk, chunk + 1 < chunks, ffn_tokens))
    return outputs


def test_a_layer_keeps_three_temporal_windows_of_cache_and_a_local_layer_one():
    module = tiny_dit("turbo")
    store = fvsr.KVStore(3, (), torch.device("cpu"))
    run_chunks(module, store, chunks=2)  # the second chunk writes no cache: it is the last
    assert store.caches[0] is None
    store = fvsr.KVStore(3, (), torch.device("cpu"))
    generator = torch.Generator().manual_seed(1)
    shared = module.prepare(torch.randn(1, 5, 32), torch.float32)
    with torch.inference_mode():
        for chunk in range(3):
            module.forward_chunk(torch.randn(1, 16, 4, 16, 32, generator=generator),
                                 torch.randn(1, 512, 256, generator=generator), shared, store, chunk, True)
    spatial = 1 * 2  # (128 / 128) x (256 / 128) windows
    assert store.caches[0][0].shape[2] == 3 * spatial   # layer 0: full attention
    assert store.caches[1][0].shape[2] == 1 * spatial   # layer 1: turbo's local layer


def test_offloaded_layers_give_the_same_result_from_host_buffers_allocated_once():
    module = tiny_dit("base")
    resident = run_chunks(module, fvsr.KVStore(3, (), torch.device("cpu")), chunks=4)
    store = fvsr.KVStore(3, (0, 2), torch.device("cpu"))
    pointers = []
    original_put = store.put

    def put(index, cache):
        original_put(index, cache)
        if index == 0 and cache is not None:
            pointers.append(store.caches[0][0].data_ptr())

    store.put = put
    offloaded = run_chunks(module, store, chunks=4)
    for a, b in zip(resident, offloaded):
        assert torch.equal(a, b)
    # the buffer is allocated after chunk 0 (2 windows), again once for the full cache (3), then reused
    assert len(set(pointers[1:])) == 1 and pointers[0] != pointers[1]


def test_the_ffn_in_slabs_gives_the_same_result():
    module = tiny_dit("turbo")
    whole = run_chunks(module, fvsr.KVStore(3, (), torch.device("cpu")), chunks=2)
    slabs = run_chunks(module, fvsr.KVStore(3, (), torch.device("cpu")), chunks=2, ffn_tokens=100)
    # each token's FFN is the same maths in a slab; a slab's fewer rows can make the BLAS pick another GEMM kernel,
    # which sums in another order: float32's last bits (seen: 1.2e-6 on a value of 2), so a relative tolerance
    for a, b in zip(whole, slabs):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


# --- the decoders ----------------------------------------------------------------------------------

def test_the_tcdecoder_chunk_by_chunk_gives_one_calls_result():
    decoder = fvsr.TCDecoder(TINY_DECODER).eval()
    decoder.load_state_dict(random_state(decoder, 3, std=0.1))
    latents = torch.randn(1, 16, 8, 4, 4)
    frames = torch.rand(1, 3, 29, 32, 32) * 2 - 1
    with torch.inference_mode():
        decoder.reset()
        whole = decoder(latents, frames)
        decoder.reset()
        parts = [decoder(latents[:, :, :1], frames[:, :, :1]), decoder(latents[:, :, 1:4], frames[:, :, 1:13]),
                 decoder(latents[:, :, 4:8], frames[:, :, 13:29])]
    assert whole.shape == (1, 3, 29, 32, 32)
    # equal to float32 rounding: the convolutions run on batches of another size
    torch.testing.assert_close(torch.cat(parts, 2), whole, rtol=0, atol=2e-4)


def test_the_tcdecoder_one_frame_at_a_time_gives_the_parallel_result_and_memory():
    decoder = fvsr.TCDecoder(TINY_DECODER).eval()
    decoder.load_state_dict(random_state(decoder, 4, std=0.1))
    latents = torch.randn(1, 16, 8, 4, 4)
    frames = torch.rand(1, 3, 29, 32, 32) * 2 - 1
    with torch.inference_mode():
        decoder.reset()
        parallel = [decoder(latents[:, :, :4], frames[:, :, :13]), decoder(latents[:, :, 4:], frames[:, :, 13:])]
        decoder.reset()  # serial, then parallel: the memory one way leaves is the other's
        mixed = [decoder(latents[:, :, :4], frames[:, :, :13], parallel=False), decoder(latents[:, :, 4:], frames[:, :, 13:])]
        decoder.reset()
        first = decoder(latents[:, :, :4], frames[:, :, :13], parallel=False)
        before = decoder.memory()
        decoder(latents[:, :, 4:], frames[:, :, 13:], parallel=False)
        decoder.restore(before)  # an out-of-VRAM parallel call is redone from the memory before it
        redone = decoder(latents[:, :, 4:], frames[:, :, 13:], parallel=False)
    torch.testing.assert_close(torch.cat(mixed, 2), torch.cat(parallel, 2), rtol=0, atol=2e-4)
    torch.testing.assert_close(torch.cat((first, redone), 2), torch.cat(parallel, 2), rtol=0, atol=2e-4)


class _CoreVAE:
    """What WanStreamDecoder reads of comfy.sd.VAE, around core's real Wan 2.1 VAE module."""

    def __init__(self, module):
        self.first_stage_model = module
        self.device = torch.device("cpu")
        self.vae_dtype = torch.float32


def test_the_wan_vae_piece_by_piece_gives_the_official_one_latent_at_a_time_decode():
    import comfy.latent_formats
    from comfy.ldm.wan.vae import WanVAE, count_cache_layers

    torch.manual_seed(0)
    module = WanVAE(dim=8, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1).eval()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0, 0.05)
    latents = torch.randn(1, 16, 8, 4, 4)
    with torch.inference_mode():
        # the official stream decode (models/vae/wan.py _stream_decode_untiled): one latent frame a call, one cache
        x, cache = module.conv2(comfy.latent_formats.Wan21().process_out(latents)), [None] * count_cache_layers(
            module.decoder)
        whole = torch.cat([torch.cat(module.decoder(x[:, :, i:i + 1], feat_cache=cache, feat_idx=[0]), dim=2)
                           for i in range(x.shape[2])], dim=2).clamp(-1, 1)
        stream = fvsr.WanStreamDecoder(_CoreVAE(module))
        parts = [stream.decode(latents[:, :, :4], last=False), stream.decode(latents[:, :, 4:8], last=True)]
    assert whole.shape[2] == 1 + 4 * 7
    torch.testing.assert_close(torch.cat(parts, 2), whole, rtol=0, atol=1e-5)


# --- the loader ------------------------------------------------------------------------------------

def test_each_file_lands_in_and_loads_from_its_path_in_the_video_models_repo(comfy_folders, monkeypatch):
    """A missing file is downloaded from its path in beycanai/video-models into the same path under ComfyUI's models
    folder (the DiT side in diffusion_models/flashvsr_plus/, never flat in diffusion_models/; the decoders in vae/),
    and the next load finds it there without a download."""
    from bcvideonodes.models.common import download

    fetched = []

    def fake_download(url, path):
        fetched.append((url, path))
        open(path, "wb").close()

    monkeypatch.setattr(download, "download", fake_download)
    files = [*((fvsr.DIT_FOLDER, name) for name in (*fvsr.DIT_FILES.values(), *fvsr.LQ_FILES.values(),
                                                     fvsr.CONTEXT_FILE)),
             (fvsr.VAE_FOLDER, fvsr.TCDECODER_FILES[0]), (fvsr.VAE_FOLDER, fvsr.WAN_VAE_FILE)]
    models = comfy_folders / "models"
    paths = [fvsr.loader._path(folder, name) for folder, name in files]
    expected = ["diffusion_models/flashvsr_plus/flashvsr_plus_turbo_dit_int8_convrot.safetensors",
                "diffusion_models/flashvsr_plus/flashvsr_plus_base_dit_int8_convrot.safetensors",
                "diffusion_models/flashvsr_plus/flashvsr_plus_turbo_lq_proj_in_bf16.safetensors",
                "diffusion_models/flashvsr_plus/flashvsr_plus_base_lq_proj_in_bf16.safetensors",
                "diffusion_models/flashvsr_plus/flashvsr_plus_prompt_context_bf16.safetensors",
                "vae/flashvsr_plus_tcdecoder_bf16.safetensors", "vae/wan_2.1_vae.safetensors"]
    base = "https://huggingface.co/beycanai/video-models/resolve/main/"
    assert sorted(fetched) == sorted((base + path, str(models / path)) for path in expected)
    assert sorted(paths) == sorted(str(models / path) for path in expected)
    assert [fvsr.loader._path(folder, name) for folder, name in files] == paths and len(fetched) == len(expected)


def test_unload_with_nothing_loaded_drops_nothing():
    assert fvsr.unload() == {}
