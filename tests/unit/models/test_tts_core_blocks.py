"""The TTS core's Llama-family decoder (models/common/tts/blocks.py): `Decoder` against transformers' own Qwen3Model
(qk-norm) and LlamaModel on random weights with their SDPA attention, bit for bit in float32 and bfloat16 for the full
sequence, step by step with the KV cache (int and tensor positions) within each dtype's rounding; `RMSNorm` bit for bit
against each upstream's; the residual scale and bidirectional attention against LlamaModel; a padding mask; ComfyUI's
manual-cast operations; a decoder built on the meta device (weights.build); the parameter names and shapes against
the released checkpoints' headers; the RoPE kinds against transformers' rotary embeddings (default, Qwen3-VL's
interleaved MRoPE) and MiniCPM4's longrope against a hand-computed case, and the tables each upstream rotates with.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_core_blocks.py
"""
import math

import comfy.ops
import pytest
import torch

from names import Names, refs, seams

tts_core = Names("tts_core", {**refs("models.common.tts.blocks", "Decoder", "LlamaConfig", "RMSNorm", "Rope"),
                              **seams("models.common.tts.blocks", "rotate"),
                              **refs("models.common.tts.kv_cache", "KVCache"),
                              **refs("models.common.tts.weights", "build")})

OPS = comfy.ops.disable_weight_init
HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN, EPS, THETA, CAPACITY = 48, 2, 4, 2, 16, 80, 1e-6, 10000.0, 32
BATCH, TOKENS = 2, 9
DTYPES = [torch.float32, torch.bfloat16]
SEGMENTS = ((0, 3), (3, 6), (6, 7), (7, 8), (8, 9))  # a prompt, a chunk after it, then single steps
# A step-by-step run against the full sequence computes the same math in other shapes: each segment's projections are
# matrix products of fewer rows (the GEMM kernel, so its summation order, depends on the row count on x86's MKL /
# oneDNN), an int position attends with enable_gqa under a mask and packs one query's heads without a mask
# (transformers: repeat_kv, enable_gqa), a tensor position attends to the whole capacity under a mask (the fixed shape
# a CUDA graph needs). So the two agree to their dtype's rounding, not bit for bit: a reordered float32 sum lands a few
# ulps apart; in bfloat16 every op's output is rounded to 8 bits, and a float32 accumulation that lands on the other
# side of a rounding boundary moves that output by one ulp, carried on through the layers (the decoder in bfloat16 is
# within ~2 ulps of its float32 value either way, so two runs may be twice that apart). Allowed: 4 ulps of the
# outputs' binade [2, 4) (|output| < 4 here), 8 * eps.
STEP_ATOL = {dtype: 8 * torch.finfo(dtype).eps for dtype in DTYPES}


def randomize(module, seed):
    """Random everything (norm weights around 1), so a wrongly mapped norm or projection shows."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.1 + (1.0 if p.ndim == 1 else 0.0))
    return module


def hf_model(kind, seed=0, dtype=torch.float32):
    """transformers' Qwen3Model (qk-norm) or LlamaModel at the test's shape, random weights, SDPA attention (its
    default), made in `dtype` as from_pretrained(dtype=...) makes it: under that default dtype, so the weights are in
    `dtype` and the rotary inv_freq, computed in float32 by name, stays float32 (`.to(dtype)` would round it)."""
    from transformers import LlamaConfig, LlamaModel, Qwen3Config, Qwen3Model

    def shaped(config_class):
        return config_class(vocab_size=8, hidden_size=HIDDEN, intermediate_size=FFN, num_hidden_layers=LAYERS,
                            num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
                            rms_norm_eps=EPS, max_position_embeddings=CAPACITY,
                            rope_parameters={"rope_type": "default", "rope_theta": THETA})

    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen3Model(shaped(Qwen3Config)) if kind == "qwen3" else LlamaModel(shaped(LlamaConfig))
    finally:
        torch.set_default_dtype(default)
    model.config._attn_implementation = "sdpa"
    return randomize(model.eval(), seed)


def config(**fields):
    shape = dict(qk_norm=False, rope=tts_core.Rope("default", HEAD_DIM, THETA, CAPACITY)) | fields
    return tts_core.LlamaConfig(HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN, EPS, **shape)


def decoder_of(model, ops=OPS, dtype=None, **fields):
    """A Decoder holding `model`'s weights: transformers' names below the model prefix load as they are (strict)."""
    decoder = tts_core.Decoder(config(qk_norm=hasattr(model.layers[0].self_attn, "q_norm"), **fields), ops,
                               dtype=dtype).eval()
    decoder.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("embed_tokens.")})
    return decoder


def embeds(seed=1, dtype=torch.float32):
    return torch.randn(BATCH, TOKENS, HIDDEN, generator=torch.Generator().manual_seed(seed)).to(dtype)


def stepped(decoder, x, graphed):
    """The decoder over x a segment at a time with a KV cache."""
    cache = tts_core.KVCache(LAYERS, x.shape[0], KV_HEADS, HEAD_DIM, CAPACITY, "cpu", x.dtype)
    return torch.cat([decoder(x[:, a:b], torch.tensor(a) if graphed else a, cache) for a, b in SEGMENTS], dim=1)


# --- against transformers ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["qwen3", "llama"])
def test_the_full_sequence_is_transformers_bit_for_bit(kind, dtype):
    model = hf_model(kind, dtype=dtype)
    x = embeds(dtype=dtype)
    with torch.no_grad():
        assert torch.equal(decoder_of(model, dtype=dtype)(x, 0), model(inputs_embeds=x).last_hidden_state)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["qwen3", "llama"])
def test_step_by_step_with_an_int_position_is_transformers_dynamic_cache(kind, dtype):
    from transformers import DynamicCache

    model = hf_model(kind, dtype=dtype)
    x = embeds(dtype=dtype)
    with torch.no_grad():
        cache = DynamicCache(config=model.config)
        expected = torch.cat([model(inputs_embeds=x[:, a:b], cache=cache, use_cache=True).last_hidden_state
                              for a, b in SEGMENTS], dim=1)
        torch.testing.assert_close(stepped(decoder_of(model, dtype=dtype), x, graphed=False), expected,
                                   rtol=0, atol=STEP_ATOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["qwen3", "llama"])
def test_step_by_step_with_a_tensor_position_is_transformers_full_sequence(kind, dtype):
    model = hf_model(kind, dtype=dtype)
    x = embeds(dtype=dtype)
    with torch.no_grad():
        torch.testing.assert_close(stepped(decoder_of(model, dtype=dtype), x, graphed=True),
                                   model(inputs_embeds=x).last_hidden_state, rtol=0, atol=STEP_ATOL[dtype])


def test_the_residual_scale_matches_llama_with_its_block_outputs_scaled():
    """h + s * o_proj(a) and h + s * down_proj(m) are Llama with o_proj and down_proj multiplied by s (MiniCPM4's
    muP scale_depth / sqrt(layers))."""
    scale = 1.4 / math.sqrt(LAYERS)
    model = hf_model("llama")
    decoder = decoder_of(model, residual_scale=scale)
    with torch.no_grad():
        for layer in model.layers:
            layer.self_attn.o_proj.weight.mul_(scale)
            layer.mlp.down_proj.weight.mul_(scale)
        x = embeds()
        torch.testing.assert_close(decoder(x, 0), model(inputs_embeds=x).last_hidden_state, rtol=1e-5, atol=1e-5)


def test_bidirectional_attention_matches_llama_with_every_key_visible():
    model = hf_model("llama")
    x = embeds()
    everything = torch.ones(BATCH, 1, TOKENS, TOKENS, dtype=torch.bool)
    with torch.no_grad():
        expected = model(inputs_embeds=x, attention_mask=everything).last_hidden_state
        assert torch.equal(decoder_of(model, causal=False)(x, 0), expected)
        assert not torch.allclose(decoder_of(model)(x, 0), expected, atol=1e-3)


@pytest.mark.parametrize("graphed", [False, True])
def test_a_padding_mask_matches_transformers_on_the_real_tokens(graphed):
    model = hf_model("qwen3")
    x = embeds()
    real = torch.ones(BATCH, TOKENS, dtype=torch.bool)
    real[1, :3] = False  # the second line is left-padded by three
    with torch.no_grad():
        expected = model(inputs_embeds=x, attention_mask=real.long()).last_hidden_state
        decoder = decoder_of(model)
        full = decoder(x, 0, mask=real[:, None, None, :])
        cache = tts_core.KVCache(LAYERS, BATCH, KV_HEADS, HEAD_DIM, CAPACITY, "cpu", torch.float32)
        keys = torch.zeros(BATCH, CAPACITY if graphed else TOKENS, dtype=torch.bool)
        keys[:, :TOKENS] = real
        parts = []
        for a, b in ((0, 4), (4, 5), (5, 9)):
            visible = keys[:, None, None, :] if graphed else keys[:, None, None, :b]
            parts.append(decoder(x[:, a:b], torch.tensor(a) if graphed else a, cache, mask=visible))
    for got, atol in ((full, 0.0), (torch.cat(parts, dim=1), STEP_ATOL[torch.float32])):
        torch.testing.assert_close(got[0], expected[0], rtol=0, atol=atol)
        torch.testing.assert_close(got[1, 3:], expected[1, 3:], rtol=0, atol=atol)


def test_comfy_manual_cast_computes_with_the_weights_cast_to_the_input():
    """bf16 weights under comfy.ops.manual_cast on float32 input: the float32 decoder holding the same values."""
    model = hf_model("qwen3").to(torch.bfloat16).float()
    cast = decoder_of(model, ops=comfy.ops.manual_cast, dtype=torch.bfloat16)
    assert cast.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    x = embeds()
    with torch.no_grad():
        torch.testing.assert_close(cast(x, 0), decoder_of(model)(x, 0), rtol=0, atol=0)


# --- RMSNorm: each upstream's rounding ---------------------------------------------------------------

def minicpm4_rms_layernorm(hidden, weight, eps):
    """voxcpm 2.0.3, src/voxcpm/modules/minicpm4/model.py, rms_layernorm (VoxCPM2's base LM, residual LM, local
    encoder and DiT): bf16 x times a float32 rsqrt promotes to float32."""
    old_dtype = hidden.dtype
    variance = hidden.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    hidden = (hidden * torch.rsqrt(variance + eps)).to(old_dtype)
    return hidden * weight


def qwen3_tts_rms_norm(hidden_states, weight, eps):
    """qwen-tts 0.1.1, qwen_tts/core/models/modeling_qwen3_tts.py, Qwen3TTSRMSNorm.forward (the talker and the code
    predictor)."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size, eps", [(128, 1e-6), (2048, 1e-5)])  # Qwen3-TTS' q/k norm, VoxCPM2's LM width
def test_rmsnorm_is_each_upstreams_bit_for_bit(size, eps, dtype):
    """transformers' Qwen3RMSNorm and LlamaRMSNorm run as they are; MiniCPM4's and qwen-tts' written out. (torch's
    fused rms_norm, comfy.ops' RMSNorm, is one ulp off on about a quarter of these bfloat16 values.)"""
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    x = (torch.randn(4, 9, size, generator=torch.Generator().manual_seed(size)) * 3).to(dtype)
    norm = randomize(tts_core.RMSNorm(size, eps, dtype=dtype), 0)
    with torch.no_grad():
        got = norm(x)
        for reference in (Qwen3RMSNorm(size, eps=eps), LlamaRMSNorm(size, eps=eps)):
            reference.to(dtype).weight.copy_(norm.weight)
            assert torch.equal(got, reference(x))
        assert torch.equal(got, minicpm4_rms_layernorm(x, norm.weight, eps))
        assert torch.equal(got, qwen3_tts_rms_norm(x, norm.weight, eps))


# --- every RoPE kind and none: the cache equals the full sequence ------------------------------------

LONGROPE = dict(short_factor=[1.0 + i / 4 for i in range(HEAD_DIM // 2)],
                long_factor=[2.0 + i for i in range(HEAD_DIM // 2)],
                original_max_position_embeddings=16, max_position_embeddings=64)


@pytest.mark.parametrize("rope", [None, ("default", {}), ("longrope", LONGROPE),
                                  ("interleaved_mrope", {"mrope_section": [4, 2, 2]})])
@pytest.mark.parametrize("graphed", [False, True])
def test_step_by_step_with_the_cache_equals_the_full_sequence(rope, graphed):
    rope = None if rope is None else tts_core.Rope(rope[0], HEAD_DIM, THETA, CAPACITY, **rope[1])
    decoder = randomize(tts_core.Decoder(config(qk_norm=True, rope=rope, residual_scale=0.7), OPS), 3).eval()
    x = embeds()
    with torch.no_grad():
        torch.testing.assert_close(stepped(decoder, x, graphed), decoder(x, 0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rope", [("default", {}), ("longrope", LONGROPE),
                                  ("interleaved_mrope", {"mrope_section": [4, 2, 2]})])
def test_a_decoder_built_on_the_meta_device_runs_as_one_built_on_the_cpu(rope):
    """weights.build makes the module under the meta device: a Rope made in its factory still holds CPU tables."""
    def make():
        return tts_core.Decoder(config(qk_norm=True, rope=tts_core.Rope(rope[0], HEAD_DIM, THETA, CAPACITY,
                                                                        **rope[1])), OPS)

    reference = randomize(make(), 5).eval()
    built = tts_core.build(make, reference.state_dict()).eval()
    x = embeds()
    with torch.no_grad():
        assert torch.equal(built(x, 0), reference(x, 0))


@pytest.mark.parametrize("kind, params", [("default", {}), ("longrope", LONGROPE)])
def test_bfloat16_rotates_with_the_tables_each_upstream_rotates_with(monkeypatch, kind, params):
    """transformers casts its float32 tables to the hidden states' dtype and rotates in it; MiniCPM4 rotates in
    float32 (apply_rotary_pos_emb) with its cached tables, buffers that VoxCPM2's model.to(bfloat16) has rounded to
    bfloat16 (voxcpm 2.0.3, src/voxcpm/model/voxcpm2.py, VoxCPM2Model.from_local; MiniCPMLongRoPE)."""
    rope = tts_core.Rope(kind, HEAD_DIM, THETA, CAPACITY, **params)
    seen, rotate = [], tts_core.rotate

    def spy(x, cos, sin):
        seen.append((cos, sin))
        return rotate(x, cos, sin)

    monkeypatch.setattr(tts_core, "rotate", spy)
    decoder = randomize(tts_core.Decoder(config(rope=rope), OPS, dtype=torch.bfloat16), 3).eval()
    with torch.no_grad():
        decoder(embeds(dtype=torch.bfloat16), 0)
    cos, sin = (table.bfloat16() for table in rope.at(torch.arange(TOKENS)))
    if kind == "longrope":
        cos, sin = cos.float(), sin.float()
    assert len(seen) == 2 * LAYERS  # queries and keys of each layer
    for got_cos, got_sin in seen:
        assert (got_cos.dtype, got_sin.dtype) == (cos.dtype, sin.dtype)
        assert torch.equal(got_cos, cos) and torch.equal(got_sin, sin)


# --- the released checkpoints' names -----------------------------------------------------------------

def shapes(**fields):
    with torch.device("meta"):
        decoder = tts_core.Decoder(tts_core.LlamaConfig(**fields), OPS)
    return {key: tuple(value.shape) for key, value in decoder.state_dict().items()}


def layer0(prefix, hidden, q, kv, ffn, qk_norm):
    """Layer 0's tensors and the final norm, as the released safetensors headers list them below `prefix`."""
    rows = {"input_layernorm.weight": (hidden,), "post_attention_layernorm.weight": (hidden,),
            "mlp.gate_proj.weight": (ffn, hidden), "mlp.up_proj.weight": (ffn, hidden),
            "mlp.down_proj.weight": (hidden, ffn), "self_attn.q_proj.weight": (q, hidden),
            "self_attn.k_proj.weight": (kv, hidden), "self_attn.v_proj.weight": (kv, hidden),
            "self_attn.o_proj.weight": (hidden, q)}
    if qk_norm:
        rows |= {"self_attn.q_norm.weight": (128,), "self_attn.k_norm.weight": (128,)}
    return {f"{prefix}layers.0.{key}": shape for key, shape in rows.items()} | {f"{prefix}norm.weight": (hidden,)}


@pytest.mark.parametrize("prefix, fields, header", [
    # Qwen/Qwen3-TTS-12Hz-1.7B-Base model.safetensors: the talker (308 layer tensors) and the code predictor (55)
    ("talker.model.", dict(hidden=2048, layers=28, heads=16, kv_heads=8, head_dim=128, ffn=6144, eps=1e-6,
                           qk_norm=True), (layer0("talker.model.", 2048, 2048, 1024, 6144, True), 308)),
    ("talker.code_predictor.model.", dict(hidden=1024, layers=5, heads=16, kv_heads=8, head_dim=128, ffn=3072,
                                          eps=1e-6, qk_norm=True),
     (layer0("talker.code_predictor.model.", 1024, 2048, 1024, 3072, True), 55)),
    # openbmb/VoxCPM2 model.safetensors: the base LM (252), the residual LM (72), the local encoder and DiT (108)
    ("base_lm.", dict(hidden=2048, layers=28, heads=16, kv_heads=2, head_dim=128, ffn=6144, eps=1e-5),
     (layer0("base_lm.", 2048, 2048, 256, 6144, False), 252)),
    ("residual_lm.", dict(hidden=2048, layers=8, heads=16, kv_heads=2, head_dim=128, ffn=6144, eps=1e-5),
     (layer0("residual_lm.", 2048, 2048, 256, 6144, False), 72)),
    ("feat_encoder.encoder.", dict(hidden=1024, layers=12, heads=16, kv_heads=2, head_dim=128, ffn=4096, eps=1e-5),
     (layer0("feat_encoder.encoder.", 1024, 2048, 256, 4096, False), 108)),
    ("feat_decoder.estimator.decoder.", dict(hidden=1024, layers=12, heads=16, kv_heads=2, head_dim=128, ffn=4096,
                                             eps=1e-5),
     (layer0("feat_decoder.estimator.decoder.", 1024, 2048, 256, 4096, False), 108)),
])
def test_the_decoder_has_the_released_checkpoint_names_below_their_prefix(prefix, fields, header):
    expected, layer_tensors = header
    got = {prefix + key: shape for key, shape in shapes(**fields).items()}
    assert {key: got.get(key) for key in expected} == expected
    assert len(got) == layer_tensors + 1  # the layers' tensors and the final norm


# --- RoPE -------------------------------------------------------------------------------------------

def test_default_rope_is_transformers_qwen3_rotary_embedding():
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    hf = Qwen3RotaryEmbedding(Qwen3Config(hidden_size=128, num_attention_heads=1, head_dim=128,
                                          rope_parameters={"rope_type": "default", "rope_theta": 1e6}))
    positions = torch.tensor([[0, 1, 2, 7, 500, 4095]])
    cos, sin = tts_core.Rope("default", 128, 1e6, 4096).at(positions)
    expected_cos, expected_sin = hf(torch.zeros(1, dtype=torch.float32), positions)
    torch.testing.assert_close((cos, sin), (expected_cos, expected_sin), rtol=0, atol=0)


def test_interleaved_mrope_is_transformers_qwen3_vl_recomposition():
    """The Qwen3-TTS talker's sections [24, 20, 20] (its config.json, rope_scaling) on distinct temporal, height and
    width positions; equal streams give the default tables."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

    hf = Qwen3VLTextRotaryEmbedding(Qwen3VLTextConfig(
        hidden_size=128, num_attention_heads=1, head_dim=128,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6, "mrope_section": [24, 20, 20]}))
    generator = torch.Generator().manual_seed(0)
    positions = torch.randint(0, 1000, (3, 2, 7), generator=generator)
    rope = tts_core.Rope("interleaved_mrope", 128, 1e6, 1000, mrope_section=[24, 20, 20])
    torch.testing.assert_close(rope.at(positions), hf(torch.zeros(1, dtype=torch.float32), positions),
                               rtol=0, atol=0)
    flat = positions[0]
    default = tts_core.Rope("default", 128, 1e6, 1000)
    torch.testing.assert_close(rope.at(flat.expand(3, -1, -1)), default.at(flat), rtol=0, atol=0)
    torch.testing.assert_close(rope.at(flat), default.at(flat), rtol=0, atol=0)


@pytest.mark.parametrize("maximum, factors, scale", [(64, (3.0, 5.0), math.sqrt(1.5)), (16, (2.0, 4.0), 1.0)])
def test_longrope_is_minicpm4s_formula_on_a_hand_computed_case(maximum, factors, scale):
    """head_dim 4, theta 100: inverse frequencies 1 and 0.1. MiniCPM4 (VoxCPM2's MiniCPMLongRoPE) takes the long
    factors when max_position_embeddings exceeds the original 16 (scale sqrt(1 + ln 4 / ln 16) = sqrt(1.5) at 64),
    else the short ones (scale 1)."""
    rope = tts_core.Rope("longrope", 4, 100, 8, short_factor=[2.0, 4.0], long_factor=[3.0, 5.0],
                         original_max_position_embeddings=16, max_position_embeddings=maximum)
    cos, sin = rope.at(torch.arange(8))
    for p in range(8):
        angles = [p / factors[0] * 1.0, p / factors[1] * 0.1] * 2
        torch.testing.assert_close(cos[p], torch.tensor([math.cos(a) * scale for a in angles]), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(sin[p], torch.tensor([math.sin(a) * scale for a in angles]), rtol=1e-6, atol=1e-6)


def test_longrope_agrees_with_transformers_longrope_at_the_same_factors():
    """transformers computes the same angles in another order (1 / (factor * theta^x)), so they agree to float32
    rounding; its attention factor is MiniCPM4's scale."""
    from transformers import Phi3Config
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rope_parameters = {"rope_type": "longrope", "rope_theta": THETA, "short_factor": LONGROPE["short_factor"],
                       "long_factor": LONGROPE["long_factor"], "original_max_position_embeddings": 16}
    hf_config = Phi3Config(hidden_size=HEAD_DIM, num_attention_heads=1, max_position_embeddings=64,
                           original_max_position_embeddings=16, rope_parameters=rope_parameters)
    inverse, factor = ROPE_INIT_FUNCTIONS["longrope"](hf_config, None, seq_len=64)
    positions = torch.arange(CAPACITY)
    angles = torch.outer(positions.float(), inverse)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = tts_core.Rope("longrope", HEAD_DIM, THETA, CAPACITY, **LONGROPE).at(positions)
    torch.testing.assert_close(cos, angles.cos() * factor, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sin, angles.sin() * factor, rtol=1e-5, atol=1e-5)


def test_rotate_computes_in_the_tables_dtype():
    """float32 tables on a bf16 x: MiniCPM4's apply_rotary_pos_emb (x in float32, back to bf16); bf16 tables:
    transformers' (all in bf16)."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 2, 3, 8, generator=generator).bfloat16()
    cos, sin = tts_core.Rope("default", 8, 100, 3).at(torch.arange(3))

    def half(t):
        return torch.cat((-t[..., 4:], t[..., :4]), dim=-1)

    expected = (x.float() * cos + half(x.float()) * sin).bfloat16()
    torch.testing.assert_close(tts_core.rotate(x, cos, sin), expected, rtol=0, atol=0)
    cos, sin = cos.bfloat16(), sin.bfloat16()
    torch.testing.assert_close(tts_core.rotate(x, cos, sin), x * cos + half(x) * sin, rtol=0, atol=0)


def test_a_wrong_kind_or_mrope_section_raises():
    with pytest.raises(ValueError, match="one of default, longrope, interleaved_mrope, not 'yarn'"):
        tts_core.Rope("yarn", 8, 100, 4)
    with pytest.raises(ValueError, match=r"mrope_section \[2, 2, 2\] must add up to head_dim / 2 = 4"):
        tts_core.Rope("interleaved_mrope", 8, 100, 4, mrope_section=[2, 2, 2])
