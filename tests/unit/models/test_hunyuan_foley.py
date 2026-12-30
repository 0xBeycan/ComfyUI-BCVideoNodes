"""The HunyuanVideo-Foley port (models/hunyuan_foley/) against the reference's own code written out here
with einops (the official repository's rearranges, RoPE, modulate, divided attention, weight norm): the
layouts it reads its weights in, the token orders of its attention, the final layer the reference leaves
unmodulated, the Euler flow sampler with classifier-free guidance, the encoders' frame preprocessing, the
model built from ComfyUI's casting operations, an int8 convrot file (its recipe on the released layouts,
a tiny one converted by it) built with core's mixed-precision operations, and the SigLIP2 and CLAP encoders
ported off transformers against transformers' own on tiny synthetic checkpoints. No real weights."""
import re
import types
from typing import Any

import einops
import pytest
import torch

from quant_fakes import cosine, ctq_layers, int8_convrot
from v2a_fakes import v2a

TINY = {"name": "tiny", "hidden_size": 256, "num_heads": 2, "depth_triple": 1, "depth_single": 1}


def tiny_net(operations=None, seed=0):
    torch.manual_seed(seed)
    net = v2a.HunyuanVideoFoley(TINY, operations=operations)
    with torch.no_grad():  # zero-initialised in the reference; random here so every path counts
        for p in net.parameters():
            p.normal_(0, 0.05)
    return net.eval()


def tiny_inputs(batch=2, length=10, visual=4, text=3, segments=2, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, 128, length, generator=generator), torch.tensor([900.0, 100.0])[:batch],
            torch.randn(batch, visual, 768, generator=generator), torch.randn(batch, text, 768, generator=generator),
            torch.randn(batch, 8 * segments, 768, generator=generator))


# --- the model's layout ------------------------------------------------------------------------------------

def released_keys(hidden, triple, single):
    """The state dict keys of the reference's HunyuanVideoFoley module tree (hifi_foley.py), written out."""
    keys = {"audio_embedder.proj.weight", "audio_embedder.proj.bias", "visual_proj.w1.weight", "visual_proj.w2.weight",
            "visual_proj.w3.weight", "cond_in.linear_1.weight", "cond_in.linear_1.bias", "cond_in.linear_2.weight",
            "cond_in.linear_2.bias", "time_in.mlp.0.weight", "time_in.mlp.0.bias", "time_in.mlp.2.weight",
            "time_in.mlp.2.bias", "sync_in.0.weight", "sync_in.0.bias", "sync_in.2.w1.weight", "sync_in.2.w2.weight",
            "sync_in.2.w3.weight", "sync_pos_emb", "final_layer.linear.weight", "final_layer.linear.bias",
            "final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias", "empty_clip_feat",
            "empty_sync_feat"}
    linear = ("audio_mod.linear", "audio_self_attn_qkv", "audio_self_proj", "v_cond_mod.linear", "v_cond_attn_qkv",
              "v_cond_self_proj", "audio_cross_q", "v_cond_cross_q", "text_cross_kv", "audio_cross_proj",
              "v_cond_cross_proj", "audio_mlp.fc1", "audio_mlp.fc2", "v_cond_mlp.fc1", "v_cond_mlp.fc2")
    norms = ("audio_self_q_norm", "audio_self_k_norm", "v_cond_attn_q_norm", "v_cond_attn_k_norm", "audio_cross_q_norm",
             "v_cond_cross_q_norm", "text_cross_k_norm")
    for i in range(triple):
        keys |= {f"triple_blocks.{i}.{name}.{p}" for name in linear for p in ("weight", "bias")}
        keys |= {f"triple_blocks.{i}.{name}.weight" for name in norms}
    for i in range(single):
        keys |= {f"single_blocks.{i}.{name}" for name in (
            "modulation.linear.weight", "modulation.linear.bias", "linear_qkv.weight", "linear_qkv.bias",
            "linear1.weight", "linear1.bias", "linear2.w1.weight", "linear2.w2.weight", "linear2.w3.weight",
            "q_norm.weight", "k_norm.weight")}
    return keys


def test_the_port_reads_the_released_layout_but_the_unused_modulation():
    with torch.device("meta"):
        net = v2a.HunyuanVideoFoley({**TINY, "depth_triple": 2, "depth_single": 3})
    expected = {key for key in released_keys(256, 2, 3) if not key.startswith(v2a.UNUSED_KEYS)}
    assert set(net.state_dict()) == expected


@pytest.mark.parametrize("hidden, inner", [(1536, 4096), (1408, 3840)])
def test_conv_mlp_width_is_the_reference_rule(hidden, inner):
    with torch.device("meta"):
        mlp = v2a.ConvMLP(hidden, hidden * 4, kernel_size=1, padding=0, ops=torch.nn)
    # hifi_foley.ConvMLP: int(2 * h / 3) rounded up to a multiple of 256
    assert mlp.w1.weight.shape == (inner, hidden, 1)


def test_config_from_the_released_weights():
    def weights(hidden, triple, single):
        state = {"audio_embedder.proj.weight": torch.empty(hidden, 128, 1, device="meta")}
        state.update({f"triple_blocks.{i}.audio_mod.linear.weight": None for i in range(triple)})
        state.update({f"single_blocks.{i}.linear1.weight": None for i in range(single)})
        return state

    assert v2a.config_from_state_dict(weights(1536, 18, 36)) == {
        "name": "XXL", "hidden_size": 1536, "num_heads": 12, "depth_triple": 18, "depth_single": 36}
    assert v2a.config_from_state_dict(weights(1408, 12, 24))["name"] == "XL"
    with pytest.raises(ValueError, match="unknown HunyuanVideo-Foley layout"):
        v2a.config_from_state_dict(weights(1408, 18, 36))
    with pytest.raises(ValueError, match="not a HunyuanVideo-Foley model"):
        v2a.config_from_state_dict({"x": None})


def test_forward_shapes():
    out = tiny_net()(*tiny_inputs())
    assert out.shape == (2, 128, 10) and torch.isfinite(out).all()


# --- the reference's functions written out -------------------------------------------------------------------

def reference_rope(xq, xk, positions, dim):
    """attn_layers.apply_rotary_emb's complex branch with get_1d_rotary_pos_embed(use_real=False)."""
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    cis = torch.polar(torch.ones(positions, dim // 2), torch.outer(torch.arange(positions).float(), freqs))
    shape = [1, positions, 1, dim // 2]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    return (torch.view_as_real(xq_ * cis.view(shape)).flatten(3), torch.view_as_real(xk_ * cis.view(shape)).flatten(3))


def test_rope_is_the_reference_complex_rotation():
    q, k = torch.randn(2, 7, 3, 128), torch.randn(2, 7, 3, 128)
    table = v2a.rope(7)
    ref_q, ref_k = reference_rope(q, k, 7, 128)
    assert torch.allclose(v2a.apply_rope(q, table, head_first=False), ref_q, atol=1e-5)
    assert torch.allclose(v2a.apply_rope(k, table, head_first=False), ref_k, atol=1e-5)
    head_first = v2a.apply_rope(q.transpose(1, 2), table, head_first=True)
    assert torch.allclose(head_first.transpose(1, 2), ref_q, atol=1e-5)


def reference_interleave(x1, x2):
    """hifi_foley.interleave_two_sequences."""
    B, N1, H, C = x1.shape
    B, N2, H, C = x2.shape
    if N1 != N2:
        x2 = x2.view(B, N2, -1).transpose(1, 2)
        x2 = torch.nn.functional.interpolate(x2, size=(N1), mode="nearest-exact")
        x2 = x2.transpose(1, 2).view(B, N1, H, C)
    return torch.stack((x1, x2), dim=2).reshape(B, N1 * 2, H, C)


def reference_decouple(x, len1, len2):
    """hifi_foley.decouple_interleaved_two_sequences."""
    B, N, H, C = x.shape
    x = x.reshape(B, -1, 2, H, C)
    x1, x2 = x[:, :, 0], x[:, :, 1]
    if x2.shape[1] != len2:
        x2 = x2.view(B, len1, H * C).transpose(1, 2)
        x2 = torch.nn.functional.interpolate(x2, size=(len2), mode="nearest-exact")
        x2 = x2.transpose(1, 2).view(B, len2, H, C)
    return x1, x2


@pytest.mark.parametrize("visual", [10, 4, 13])
def test_interleave_is_the_reference(visual):
    audio, frames = torch.randn(2, 10, 3, 8), torch.randn(2, visual, 3, 8)
    mixed = v2a.interleave(audio, frames)
    assert torch.equal(mixed, reference_interleave(audio, frames))
    for ours, ref in zip(v2a.deinterleave(mixed, 10, visual), reference_decouple(mixed, 10, visual)):
        assert torch.equal(ours, ref)


def test_single_stream_qkv_order_is_the_references():
    block = v2a.SingleStreamBlock(256, 2, torch.nn)
    qkv = torch.randn(1, 5, 3 * 256)
    q, k, v = einops.rearrange(qkv, "B L (H D K) -> B H L D K", K=3, H=2).chunk(3, dim=-1)
    ours = qkv.view(1, 5, 2, 128, 3).permute(0, 2, 1, 3, 4).unbind(-1)
    for ref, mine in zip((q, k, v), ours):
        assert torch.equal(ref.squeeze(-1), mine)
    assert block.heads == 2


def test_triple_stream_split_is_the_references():
    block = v2a.TripleStreamBlock(256, 2, torch.nn)
    qkv = torch.randn(1, 5, 3 * 256)
    ref = einops.rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=2)
    for i, mine in enumerate(block._split(qkv, 3)):
        assert torch.equal(ref[i], mine)


def test_final_layer_is_unmodulated_as_the_reference_leaves_it():
    def reference_modulate(x, shift=None, scale=None):  # modulate_layers.modulate
        if x.ndim == 3:
            shift = shift.unsqueeze(1) if shift is not None and shift.ndim == 2 else None
            scale = scale.unsqueeze(1) if scale is not None and scale.ndim == 2 else None
        if scale is None and shift is None:
            return x
        elif scale is None:  # the two one-sided cases in the other order, which ty can follow; the same results
            return x + shift
        elif shift is None:
            return x * (1 + scale)
        else:
            return x * (1 + scale) + shift

    layer = v2a.FinalLayer(256, 128, torch.nn)
    x, per_token = torch.randn(2, 5, 256), torch.randn(2, 5, 256)
    normed = layer.norm_final(x)
    assert torch.equal(reference_modulate(normed, per_token, per_token), normed)  # the reference drops it
    assert torch.equal(layer(x), layer.linear(normed))


def test_timestep_embedding_is_cos_then_sin():
    t = torch.tensor([0.0, 500.0])
    emb = v2a.timestep_embedding(t, 8)
    freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(4) / 4)
    assert torch.allclose(emb, torch.cat([torch.cos(t[:, None] * freqs), torch.sin(t[:, None] * freqs)], dim=-1))


# --- ComfyUI's casting operations --------------------------------------------------------------------------

def test_the_model_from_comfy_operations_equals_the_plain_one():
    import comfy.ops

    plain = tiny_net()
    state = {key: value.to(torch.bfloat16) for key, value in plain.state_dict().items()}
    with torch.device("meta"):
        cast = v2a.HunyuanVideoFoley(TINY, operations=comfy.ops.manual_cast)
    missing, unexpected = cast.load_state_dict(state, strict=False, assign=True)
    assert not missing and not unexpected
    reference = tiny_net()
    reference.load_state_dict({key: value.float() for key, value in state.items()})
    inputs = tiny_inputs()
    with torch.inference_mode():
        assert torch.allclose(cast.eval()(*inputs), reference(*inputs), atol=1e-4)
    assert cast.triple_blocks[0].audio_mlp.fc1.weight.dtype == torch.bfloat16  # kept as stored


# HunyuanVideo-Foley's int8 convrot recipe (docs/guide/v2a.md): every Linear but the input embedders and the
# final layer (the released file's discarded final modulation included); rotation groups of 256 on XXL
# (1536 wide), 64 on XL (1408 = 22 x 64)
FOLEY_EXCLUDE = r"^(time_in|cond_in|visual_proj|sync_in|final_layer)\."
FOLEY_GROUPS = {"XXL": 256, "XL": 64}


@pytest.mark.parametrize("hidden", sorted(v2a.VARIANTS))
def test_the_int8_recipe_quantizes_every_block_linear_in_whole_rotation_groups(hidden):
    """On the released layouts: the recipe quantizes each block's Linears (the triple blocks' 15, the single
    blocks' modulation and qkv; the convs stay as they are), and every one of them is a whole number of
    rotation groups wide."""
    name, triple, single = v2a.VARIANTS[hidden]
    config = {"name": name, "hidden_size": hidden, "num_heads": hidden // v2a.HEAD_DIM, "depth_triple": triple,
              "depth_single": single}
    with torch.device("meta"):
        state = v2a.HunyuanVideoFoley(config).state_dict()
    layers = ctq_layers(state, FOLEY_EXCLUDE)
    assert len(layers) == 15 * triple + 2 * single
    assert all(layer.startswith(("triple_blocks.", "single_blocks.")) for layer in layers)
    assert all(state[f"{layer}.weight"].shape[1] % FOLEY_GROUPS[name] == 0 for layer in layers)
    assert "triple_blocks.0.audio_mod.linear" in layers and "single_blocks.0.modulation.linear" in layers
    assert re.search(FOLEY_EXCLUDE, "final_layer.adaLN_modulation.1.weight")  # in the released file, not built


def write_tiny(path, state, metadata=None):
    from safetensors.torch import save_file

    save_file(state, str(path), metadata=metadata)
    return str(path)


@pytest.mark.parametrize("int8_matmul", [False, True])
def test_an_int8_convrot_transformer_loads_quantized(tmp_path, monkeypatch, int8_matmul):
    """A tiny transformer (the released key names, 256 wide) converted by the recipe: the loader builds it
    with core's mixed-precision operations, the recipe's Linears hold core's int8 convrot tensors and the
    others not, and its velocity is close to the bf16 file's (the cosine is printed), dequantized (a
    device without int8 compute: MPS) or through core's int8 matmul (CUDA's path). The bf16 file loads
    as before: core's casting operations, the weights as stored, the same velocity bit for bit."""
    import comfy.model_management
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    monkeypatch.setitem(v2a.VARIANTS, TINY["hidden_size"], (TINY["name"], TINY["depth_triple"], TINY["depth_single"]))
    monkeypatch.setattr(comfy.model_management, "supports_int8_compute", lambda device=None: int8_matmul)
    state = {key: value.to(torch.bfloat16) for key, value in tiny_net().state_dict().items()}
    layers = ctq_layers(state, FOLEY_EXCLUDE)
    assert len(layers) == 17
    bf16 = write_tiny(tmp_path / "foley_bf16.safetensors", state)
    int8 = write_tiny(tmp_path / "foley_int8_convrot.safetensors", *int8_convrot(state, layers))
    inputs = tiny_inputs()

    plain = v2a.load_transformer(bf16, torch.float32)
    with torch.device("meta"):  # the loader of 7b7ba39, written out
        before = v2a.HunyuanVideoFoley(TINY, operations=comfy.ops.manual_cast)
    before = v2a._loaded_module(before, dict(state), "tiny")
    assert type(plain.triple_blocks[0].audio_mlp.fc1) is comfy.ops.manual_cast.Linear
    assert plain.triple_blocks[0].audio_mlp.fc1.weight.dtype == torch.bfloat16
    with torch.inference_mode():
        expected = plain(*inputs)
        assert torch.equal(expected, before(*inputs))

    quantized = v2a.load_transformer(int8, torch.float32)
    for layer in layers:
        module = quantized.get_submodule(layer)
        assert isinstance(module.weight, QuantizedTensor) and module.weight._params.convrot, layer
        assert module._full_precision_mm is not int8_matmul
    for layer in ("time_in.mlp.0", "cond_in.linear_1", "visual_proj.w1", "sync_in.0", "final_layer.linear"):
        assert not isinstance(quantized.get_submodule(layer).weight, QuantizedTensor), layer
    with torch.inference_mode():
        similarity = cosine(quantized(*inputs), expected)
    print(f"HunyuanVideo-Foley int8 convrot, {'int8 matmul' if int8_matmul else 'dequantized'}: cosine {similarity:.6f} "
          f"to the bf16 file")
    assert similarity > 0.999


def test_loading_names_the_missing_weights():
    with torch.device("meta"):
        net = v2a.HunyuanVideoFoley(TINY)
    state = tiny_net().state_dict()
    state.pop("empty_clip_feat")
    with pytest.raises(ValueError, match="missing 1 weights \\(empty_clip_feat"):
        v2a._loaded_module(net, state, "tiny")


# --- the sampler -------------------------------------------------------------------------------------------

class VelocityNet(torch.nn.Module):
    """The exact flow velocity toward a fixed target per half of the batch ([unconditional, conditional]):
    (x - target) / sigma, sigma = t / 1000; records what the transformer is handed."""

    def __init__(self, targets):
        super().__init__()
        self.targets = targets
        self.seen = []
        self.empty_clip_feat = torch.nn.Parameter(torch.full((1, 768), -1.0))
        self.empty_sync_feat = torch.nn.Parameter(torch.full((1, 768), -2.0))

    def empty_features(self, clip_length, sync_length, dtype):
        return v2a.HunyuanVideoFoley.empty_features(self, clip_length, sync_length, dtype)

    def forward(self, x, t, clip_feat, cond, sync_feat):
        self.seen.append((x.shape[0], clip_feat.clone(), cond.clone(), sync_feat.clone(), t.clone()))
        sigma = (t / 1000).view(-1, 1, 1)
        return (x - self.targets[-x.shape[0]:]) / sigma


def sampling_model(net):
    model = v2a.HunyuanFoley.__new__(v2a.HunyuanFoley)
    model.dit = types.SimpleNamespace(load=lambda: net, patcher=types.SimpleNamespace(load_device=torch.device("cpu")))
    model.dtype = torch.float32
    return model


@pytest.mark.parametrize("cfg", [1.0, 4.5])
def test_euler_flow_reaches_the_guided_target(cfg):
    uncond_target, cond_target = torch.full((1, 128, 6), 0.25), torch.full((1, 128, 6), 1.0)
    net = VelocityNet(torch.cat((uncond_target, cond_target)))
    clip_feat, sync_feat = torch.ones(1, 3, 768), torch.ones(1, 8, 768)
    cond, uncond = torch.full((1, 4, 768), 5.0), torch.full((1, 4, 768), 6.0)
    out = sampling_model(net).sample(torch.randn(1, 128, 6), clip_feat, sync_feat, cond, uncond, 5, cfg, "test")
    expected = cond_target if cfg == 1.0 else uncond_target + cfg * (cond_target - uncond_target)
    assert torch.allclose(out, expected, atol=1e-5)
    batch, clips, texts, syncs, t = net.seen[0]
    assert torch.allclose(t, torch.full((batch,), 1000.0))  # timestep 1000 * sigma, from sigma 1
    assert [round(float(seen[4][0])) for seen in net.seen] == [1000, 800, 600, 400, 200]
    if cfg == 1.0:
        assert batch == 1 and torch.equal(texts, cond)  # no unconditional pass
    else:
        assert batch == 2
        assert torch.equal(clips[0], torch.full((3, 768), -1.0)) and torch.equal(syncs[0], torch.full((8, 768), -2.0))
        assert torch.equal(texts[0], uncond[0]) and torch.equal(texts[1], cond[0])


def test_flow_sigmas_and_guidance():
    assert torch.equal(v2a.flow_sigmas(4), torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]))
    velocity = torch.stack((torch.full((2,), 1.0), torch.full((2,), 3.0)))
    assert torch.equal(v2a.guided(velocity, 2.0), torch.full((1, 2), 5.0))


# --- Synchformer ------------------------------------------------------------------------------------------

def reference_divided_attention(attention, x, over_time):
    """vit_helper.DividedAttention.forward with its einops, the weights of `attention`."""
    from torch import einsum

    def qkv_attn(q, k, v):
        sim = einsum("b i d, b j d -> b i j", q, k)
        return einsum("b i j, b j d -> b i d", sim.softmax(dim=-1), v)

    h = attention.heads
    einops_from, einops_to, dims = ("b (f n) d", "(b n) f d", {"n": v2a.TOKENS_PER_FRAME}) if over_time else \
        ("b (f n) d", "(b f) n d", {"f": v2a.TIME_TOKENS})
    q, k, v = attention.qkv(x).chunk(3, dim=-1)
    q, k, v = map(lambda t: einops.rearrange(t, "b n (h d) -> (b h) n d", h=h), (q, k, v))
    q = q * attention.scale
    (cls_q, q_), (cls_k, k_), (cls_v, v_) = map(lambda t: (t[:, 0:1], t[:, 1:]), (q, k, v))
    cls_out = qkv_attn(cls_q, k, v)
    q_, k_, v_ = map(lambda t: einops.rearrange(t, f"{einops_from} -> {einops_to}", **dims), (q_, k_, v_))
    r = q_.shape[0] // cls_k.shape[0]
    cls_k, cls_v = map(lambda t: einops.repeat(t, "b () d -> (b r) () d", r=r), (cls_k, cls_v))
    out = qkv_attn(q_, torch.cat((cls_k, k_), dim=1), torch.cat((cls_v, v_), dim=1))
    out = einops.rearrange(out, f"{einops_to} -> {einops_from}", **dims)
    out = einops.rearrange(torch.cat((cls_out, out), dim=1), "(b h) n d -> b n (h d)", h=h)
    return attention.proj(out)


@pytest.mark.parametrize("over_time", [True, False])
def test_divided_attention_is_the_references(over_time):
    torch.manual_seed(0)
    attention = v2a.DividedAttention()
    x = torch.randn(2, 1 + v2a.TIME_TOKENS * v2a.TOKENS_PER_FRAME, 768) * 0.5
    with torch.inference_mode():
        assert torch.allclose(attention(x, over_time), reference_divided_attention(attention, x, over_time), atol=1e-5)


def test_segments_are_16_frames_every_8():
    frames = torch.arange(40, dtype=torch.float32).view(40, 1, 1, 1).expand(40, 3, 2, 2)
    segments = v2a.segments(frames)
    assert segments.shape == (4, 16, 3, 2, 2) == (v2a.segment_count(40), 16, 3, 2, 2)
    assert [int(s[0, 0, 0, 0]) for s in segments] == [0, 8, 16, 24]
    assert torch.equal(segments[2], frames[16:32])
    with pytest.raises(ValueError, match="at least 0.64 s"):
        v2a.segment_count(15)


def test_visual_state_dict_keeps_the_visual_extractor_in_this_modules_names():
    with torch.device("meta"):
        visual = v2a.SynchformerVisual()
    reference = {"vfeat_extractor." + key.replace("spatial_attn_agg.layer.", "spatial_attn_agg."): value
                 for key, value in visual.state_dict().items()}
    reference.update({"vfeat_extractor.patch_embed.proj.weight": None, "afeat_extractor.x": None, "vproj.weight": None,
                      "transformer.ln_f.weight": None})
    assert set(v2a.visual_state_dict(reference)) == set(visual.state_dict())
    with pytest.raises(ValueError, match="no Synchformer visual extractor"):
        v2a.visual_state_dict({"afeat_extractor.x": None})


# --- DAC VAE --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("conv", [torch.nn.Conv1d(4, 6, 3), torch.nn.ConvTranspose1d(4, 6, 3)])
def test_folded_weight_norm_is_torchs(conv):
    import warnings

    from torch.nn.utils import parametrizations

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = torch.nn.utils.weight_norm(type(conv)(4, 6, 3))
    with torch.no_grad():
        old.weight_g.mul_(torch.rand_like(old.weight_g) + 0.5)
    new = parametrizations.weight_norm(type(conv)(4, 6, 3))
    with torch.no_grad():
        new.parametrizations.weight.original0.mul_(torch.rand_like(new.parametrizations.weight.original0) + 0.5)
    with torch.no_grad():
        old(torch.zeros(1, 4, 5))  # the old API recomputes the weight in its forward pre-hook
        for module, g, v in ((old, old.weight_g, old.weight_v), (new, new.parametrizations.weight.original0,
                                                                 new.parametrizations.weight.original1)):
            assert torch.allclose(v2a.fold_weight_norm(g, v), module.weight, atol=1e-6)


def test_decoder_state_dict_reads_both_weight_norm_layouts():
    state = {"encoder.block.0.weight_g": None, "quant_conv.weight": None,
             "post_quant_conv.weight": torch.ones(2, 2, 1, dtype=torch.float16), "post_quant_conv.bias": torch.zeros(2),
             "decoder.model.0.weight_g": torch.full((2, 1, 1), 2.0), "decoder.model.0.weight_v": torch.ones(2, 3, 1),
             "decoder.model.1.parametrizations.weight.original0": torch.full((2, 1, 1), 3.0),
             "decoder.model.1.parametrizations.weight.original1": torch.ones(2, 4, 1),
             "decoder.model.2.alpha": torch.ones(1, 2, 1)}
    out = v2a.decoder_state_dict(state)
    assert set(out) == {"post_quant_conv.weight", "post_quant_conv.bias", "decoder.model.0.weight",
                        "decoder.model.1.weight", "decoder.model.2.alpha"}
    assert torch.allclose(out["decoder.model.0.weight"], torch.full((2, 3, 1), 2.0 / 3 ** 0.5))
    assert torch.allclose(out["decoder.model.1.weight"], torch.full((2, 4, 1), 1.5))
    assert out["post_quant_conv.weight"].dtype == torch.float32


def test_decoder_upsamples_by_its_rates():
    decoder = v2a.DacDecoder(latent_dim=8, channels=32, rates=(2, 3))
    assert decoder(torch.randn(1, 8, 5)).shape == (1, 1, 30)
    assert v2a.HOP == 960 and v2a.SAMPLE_RATE // v2a.HOP == v2a.LATENT_RATE


def test_snake():
    x, alpha = torch.randn(1, 3, 5), torch.rand(1, 3, 1) + 0.5
    assert torch.allclose(v2a.snake(x, alpha), x + torch.sin(alpha * x) ** 2 / alpha, atol=1e-6)


# --- frame preprocessing ------------------------------------------------------------------------------------

def test_sync_size_is_torchvisions_resize():
    assert v2a.sync_size(720, 1280) == (224, 398)  # int(224 * 1280 / 720)
    assert v2a.sync_size(1280, 720) == (398, 224)
    assert v2a.sync_size(224, 224) == (224, 224)


def test_encoder_inputs_are_8_bit_and_normalised():
    frame = torch.rand(90, 160, 3)
    siglip, sync = torch.empty(3, 512, 512), torch.empty(3, 224, 224)
    v2a.siglip_input(frame, siglip)
    v2a.sync_input(frame, sync)
    for out in (siglip, sync):
        levels = (out * 0.5 + 0.5) * 255
        assert out.min() >= -1 and out.max() <= 1 and torch.allclose(levels, levels.round(), atol=1e-4)
    flat = torch.full((90, 160, 3), 100 / 255)  # an 8-bit level stays itself
    v2a.sync_input(flat, sync)
    assert torch.allclose(sync, torch.full_like(sync, (100 / 255 - 0.5) / 0.5))


def test_latent_length_is_twice_the_sync_frames():
    assert v2a.latent_length(125) == 250 == int(125 / 25 * 50)


# --- the encoders, ported off transformers, against transformers on tiny synthetic checkpoints ----------------

def test_siglip_vision_tower_is_transformers_pooled_output(tmp_path):
    """The port of models/hunyuan_foley/siglip_vision.py, loaded from a full SigLIP checkpoint (its text tower
    skipped), gives transformers' SiglipVisionModel's pooled output tensor for tensor."""
    from transformers import SiglipConfig, SiglipModel

    config = SiglipConfig(text_config={"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
                                       "num_hidden_layers": 1, "num_attention_heads": 2},
                          vision_config={"image_size": 32, "patch_size": 16, "hidden_size": 16, "intermediate_size": 32,
                                         "num_hidden_layers": 2, "num_attention_heads": 2})
    torch.manual_seed(0)
    full = SiglipModel(config).eval()
    full.save_pretrained(tmp_path)
    vision = v2a.load_siglip(str(tmp_path))
    pixels = torch.randn(3, 3, 32, 32)
    with torch.inference_mode():
        expected = full.vision_model(pixel_values=pixels).pooler_output
        assert torch.equal(vision(pixels), expected)
    assert all(p.dtype == torch.float32 for p in vision.parameters())
    with pytest.raises(ValueError, match="32x32"):
        vision(torch.randn(1, 3, 48, 48))


def _clap_folder(tmp_path):
    """A tiny CLAP checkpoint with a RoBERTa tokenizer saved as transformers saves them; (the model, its folder)."""
    import json

    from transformers import ClapConfig, ClapModel, RobertaTokenizer

    tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "r", "a", "i", "n", "Ġ", "Ġr", "Ġa", "ra", "in"]
    vocab = {token: i for i, token in enumerate(tokens)}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\nĠ r\nĠ a\nr a\ni n\n")
    RobertaTokenizer(str(tmp_path / "vocab.json"), str(tmp_path / "merges.txt")).save_pretrained(tmp_path)
    config = ClapConfig(text_config={"vocab_size": len(vocab), "hidden_size": 16, "intermediate_size": 32,
                                     "num_hidden_layers": 2, "num_attention_heads": 2, "projection_dim": 8},
                        audio_config={"hidden_size": 16, "depths": [1, 1], "num_attention_heads": [1, 1],
                                      "patch_embeds_hidden_size": 8, "projection_dim": 8},
                        projection_dim=8)
    torch.manual_seed(0)
    model = ClapModel(config).eval()
    model.save_pretrained(tmp_path)
    return model, tmp_path


def test_clap_tokens_are_transformers_tokenizers(tmp_path):
    """The `tokenizers` backend on the folder's tokenizer.json gives the ids and mask transformers' tokenizer gives
    with padding=True: the special tokens around each text, right-padded with <pad> to the longest."""
    from transformers import AutoTokenizer

    _, folder = _clap_folder(tmp_path)
    reference: Any = AutoTokenizer.from_pretrained(str(folder))
    encode = v2a.clap_tokenizer(str(folder))
    for texts in (["", "rain"], ["a rain rain", "rain", "ra in a"], ["rain"]):
        expected = reference(texts, padding=True, return_tensors="pt")
        input_ids, attention_mask = encode(texts)
        assert torch.equal(input_ids, expected["input_ids"]) and torch.equal(attention_mask, expected["attention_mask"])


def test_clap_text_model_is_transformers_last_hidden_state(tmp_path):
    """The port of models/hunyuan_foley/clap_text.py, loaded from a full CLAP checkpoint (its audio side skipped), gives
    the last hidden state of transformers' ClapTextModelWithProjection tensor for tensor, on a padded batch (the pad
    keys masked, the pad positions kept at pad_token_id) and on one without padding (no mask)."""
    from transformers import ClapTextModelWithProjection

    _, folder = _clap_folder(tmp_path)
    reference = ClapTextModelWithProjection.from_pretrained(str(folder)).eval()
    model, encode = v2a.load_clap(str(folder))
    for texts in (["", "rain a rain"], ["rain", "a ra"]):
        input_ids, attention_mask = encode(texts)
        with torch.inference_mode():
            expected = reference(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            assert torch.equal(model(input_ids, attention_mask), expected)


def test_encoders_refuse_what_they_do_not_build():
    with pytest.raises(ValueError, match="only gelu"):
        v2a.clap_config({"text_config": {"hidden_act": "relu"}})
    with pytest.raises(ValueError, match="pooling head"):
        v2a.siglip_config({"vision_config": {"vision_use_head": False}})
    assert v2a.clap_config({})["layer_norm_eps"] == 1e-12 and v2a.siglip_config({})["image_size"] == 224


def test_synchformer_forward_is_the_reference_motionformer():
    """MotionFormer.forward_segments with the reference's position embedding tiling and its einops
    spatial aggregation, one block, on our modules' weights."""
    torch.manual_seed(0)
    visual = v2a.SynchformerVisual().eval()
    visual.blocks = visual.blocks[:1]
    with torch.no_grad():
        for p in (visual.pos_embed, visual.temp_embed, visual.cls_token, visual.spatial_attn_agg.cls_token):
            p.normal_(0, 0.02)
    segments = torch.rand(2, 16, 3, 224, 224) * 2 - 1

    def reference(segments):
        x = visual.patch_embed_3d.proj(segments.permute(0, 2, 1, 3, 4)).flatten(2).transpose(1, 2)
        x = torch.cat((visual.cls_token.expand(2, -1, -1), x), dim=1)
        tile_pos = visual.pos_embed[:, 1:, :].repeat(1, 8, 1)
        tile_temporal = visual.temp_embed.repeat_interleave(196, 1)
        x = x + torch.cat([visual.pos_embed[:, 0, :].unsqueeze(1), tile_pos + tile_temporal], dim=1)
        block = visual.blocks[0]
        x = x + reference_divided_attention(block.timeattn, block.norm3(x), over_time=True)
        x = x + reference_divided_attention(block.attn, block.norm1(x), over_time=False)
        x = x + block.mlp(block.norm2(x))
        x = visual.norm(x[:, 1:, :])
        x = x.permute(0, 2, 1).reshape(2, 768, 8, 14, 14)
        x = einops.rearrange(x, "BS D t h w -> (BS t) (h w) D")
        aggregation = visual.spatial_attn_agg
        x = torch.cat((aggregation.cls_token.expand(x.shape[0], -1, -1), x), dim=-2)
        x = aggregation.layer(x)[:, 0, :]
        return einops.rearrange(x, "(BS t) D -> BS t D", BS=2, t=8)

    with torch.inference_mode():
        assert torch.allclose(visual(segments), reference(segments), atol=1e-4)


def test_each_model_is_an_engine_model_under_comfys_management():
    modules = [torch.nn.Linear(2, 2, bias=False) for _ in range(5)]
    model = v2a.HunyuanFoley(*modules, tokenizer=None, dtype=torch.float32, names=("m", "v", "s", "g", "c"))
    assert model.held() == {"m": 16, "v": 16, "s": 16, "g": 16, "c": 16}
    assert model.siglip.load() is modules[3] and model.dit.patcher.model["model"] is modules[0]
