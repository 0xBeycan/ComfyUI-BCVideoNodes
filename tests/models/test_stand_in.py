"""Stand-In on core's Wan trunk at toy size: the reference tokens' RoPE positions and rotations against
the official table (WeChatCV/Stand-In models/wan_video_dit.py precompute_freqs_cis with positions from
-1, pipelines/wan_video.py offset 1), the patched model's output against the official forward written
out (one joint sequence [video, reference] under the restricted attention mask), the reference keys
computed once per sampling run and per latent grid, the trunk checks, and the weights' two layouts."""
import pickle

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.ldm.wan.model")

from stand_in_fakes import DIM, HEADS, LAYERS, TEXT, TEXT_DIM, forward, lora_blocks, run, stand_in, state_dict, tiny_wan  # noqa: E402

HEAD_DIM = DIM // HEADS


# --- the official RoPE table, written out ---------------------------------------------------------

def official_table(dim, end):
    """precompute_freqs_cis of the official code: complex rotations for positions -1 .. end - 1."""
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2)[: dim // 2].double() / dim))
    positions = torch.arange(-1, end).double()
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def official_freqs(f, h, w, h_ip, w_ip, d=HEAD_DIM, end=64):
    """(video freqs [f*h*w, d/2], reference freqs [h_ip*w_ip, d/2]) as pipelines/wan_video.py builds them
    (offset 1; the reference at table index 0 in time and from h + 1, w + 1 in space)."""
    t_table = official_table(d - 2 * (d // 3), end + 1)
    h_table, w_table = official_table(d // 3, end), official_table(d // 3, end)
    o = 1

    def grid(t_rows, h_rows, w_rows):
        nt, nh, nw = len(t_rows), len(h_rows), len(w_rows)
        return torch.cat([t_rows.view(nt, 1, 1, -1).expand(nt, nh, nw, -1),
                          h_rows.view(1, nh, 1, -1).expand(nt, nh, nw, -1),
                          w_rows.view(1, 1, nw, -1).expand(nt, nh, nw, -1)], dim=-1).reshape(nt * nh * nw, -1)

    video = grid(t_table[o:f + o], h_table[o:h + o], w_table[o:w + o])
    reference = grid(t_table[0:1], h_table[h + o:h + o + h_ip], w_table[w + o:w + o + w_ip])
    return video, reference


def official_rope(x, freqs, heads=HEADS):
    """rope_apply of the official code: x [B, S, heads * d] rotated by complex freqs [S, d/2]."""
    b, s, _ = x.shape
    complex_x = torch.view_as_complex(x.double().reshape(b, s, heads, -1, 2))
    return torch.view_as_real(complex_x * freqs[None, :, None]).flatten(2).to(x.dtype)


def test_reference_positions_are_the_official_layout():
    f, h, w, h_ip, w_ip = 3, 4, 5, 2, 3
    extent = stand_in.video_extent(2 * h, 2 * w, (1, 2, 2))
    ids = stand_in.reference_positions(extent, h_ip, w_ip).view(h_ip, w_ip, 3)
    table = torch.arange(-1, 64).float()  # the official table's positions; index i is position i - 1
    assert torch.equal(ids[..., 0], torch.full((h_ip, w_ip), table[0]))  # the video's first t is table[1] = 0
    assert torch.equal(ids[:, 0, 1], table[h + 1:h + 1 + h_ip])
    assert torch.equal(ids[0, :, 2], table[w + 1:w + 1 + w_ip])
    assert extent == (table[1].item(), table[h].item(), table[w].item())  # core's video: t from 0, h to h - 1


def test_reference_rotations_equal_the_official_freqs():
    patcher = tiny_wan()
    model = patcher.get_model_object("diffusion_model")
    f, h, w, h_ip, w_ip = 3, 4, 5, 2, 3
    video_official, reference_official = official_freqs(f, h, w, h_ip, w_ip)
    ids = stand_in.reference_positions(stand_in.video_extent(2 * h, 2 * w, (1, 2, 2)), h_ip, w_ip)
    ours = model.rope_embedder(ids[None]).movedim(1, 2)[0, :, 0]  # [S, d/2, 2, 2] rotation matrices
    assert torch.allclose(ours[..., 0, 0].double(), reference_official.real, atol=1e-6)
    assert torch.allclose(ours[..., 1, 0].double(), reference_official.imag, atol=1e-6)
    video = model.rope_encode(f, 2 * h, 2 * w, dtype=torch.float32)[0, :, 0]
    assert torch.allclose(video[..., 0, 0].double(), video_official.real, atol=1e-6)
    assert torch.allclose(video[..., 1, 0].double(), video_official.imag, atol=1e-6)


def test_rope_options_move_the_reference_with_the_video():
    # ScaleROPE shifts and scales the video's positions; the reference stays one frame before the
    # first and right after the last row and column
    extent = stand_in.video_extent(8, 10, (1, 2, 2), {"shift_t": 2.0, "shift_y": 1.0, "scale_x": 2.0})
    assert extent == (2.0, 1.0 + 3.0, 0.0 + (5 - 1) * 2.0)
    ids = stand_in.reference_positions(extent, 1, 2)
    assert ids.tolist() == [[1.0, 5.0, 9.0], [1.0, 5.0, 10.0]]


# --- the official forward, written out -------------------------------------------------------------

def official_forward(model, x, timestep, context, latent, blocks, strength):
    """Stand-In's official forward on core's modules: the joint sequence [video, reference], the
    reference with timestep-0 modulation and the LoRA (fp32) on its q, k, v, video queries over all
    keys and reference queries over the reference keys (one masked attention), the FFN for both, the
    text cross-attention for the video only. [B, C, F, H, W] out."""
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    batch = x.shape[0]
    video = model.patch_embedding(x.float())
    f, h, w = video.shape[2:]
    video = video.flatten(2).transpose(1, 2)
    reference = model.patch_embedding(latent.float())
    h_ip, w_ip = reference.shape[3:]
    reference = reference.flatten(2).transpose(1, 2).expand(batch, -1, -1)
    video_freqs, reference_freqs = official_freqs(f, h, w, h_ip, w_ip)
    freqs = torch.cat([video_freqs, reference_freqs])
    length = video.shape[1]
    allowed = torch.ones(length + reference.shape[1], length + reference.shape[1], dtype=torch.bool)
    allowed[length:, :length] = False  # reference queries never see the video keys
    e = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timestep))
    t_mod = model.time_projection(e).unflatten(1, (6, model.dim))
    e_ip = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, torch.zeros_like(timestep)))
    t_mod_ip = model.time_projection(e_ip).unflatten(1, (6, model.dim))
    text = model.text_embedding(context)

    def lora(x_in, pair):
        down, up = pair
        return (x_in.float() @ down.float().T @ up.float().T) * strength

    for block, weights in zip(model.blocks, blocks):
        m = (block.modulation + t_mod).chunk(6, dim=1)
        mi = (block.modulation + t_mod_ip).chunk(6, dim=1)
        attn = block.self_attn
        x_v = block.norm1(video) * (1 + m[1]) + m[0]
        x_r = block.norm1(reference) * (1 + mi[1]) + mi[0]
        q = torch.cat([attn.norm_q(attn.q(x_v)), attn.norm_q(attn.q(x_r) + lora(x_r, weights["q"]))], dim=1)
        k = torch.cat([attn.norm_k(attn.k(x_v)), attn.norm_k(attn.k(x_r) + lora(x_r, weights["k"]))], dim=1)
        v = torch.cat([attn.v(x_v), attn.v(x_r) + lora(x_r, weights["v"])], dim=1)
        q, k = official_rope(q, freqs), official_rope(k, freqs)
        heads = lambda t: t.view(batch, t.shape[1], HEADS, -1).transpose(1, 2)  # noqa: E731
        out = torch.nn.functional.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=allowed)
        out = attn.o(out.transpose(1, 2).reshape(batch, -1, model.dim))
        video = video + m[2] * out[:, :length]
        video = video + block.cross_attn(block.norm3(video), text, context_img_len=None, transformer_options={})
        video = video + m[5] * block.ffn(block.norm2(video) * (1 + m[4]) + m[3])
        reference = reference + mi[2] * out[:, length:]
        reference = reference + mi[5] * block.ffn(block.norm2(reference) * (1 + mi[4]) + mi[3])
    return model.unpatchify(model.head(video, e), (f, h, w))


def inputs(seed=3, batch=2, frames=3, height=8, width=10):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 16, frames, height, width, generator=generator)
    context = torch.randn(batch, TEXT, TEXT_DIM, generator=generator)
    latent = torch.randn(1, 16, 1, 4, 6, generator=generator)
    return x, torch.full((batch,), 600.0), context, latent


@pytest.mark.parametrize("strength", [1.0, 0.5])
def test_the_patched_model_is_the_official_forward(strength):
    patcher = tiny_wan()
    x, timestep, context, latent = inputs()
    blocks = lora_blocks()
    patched = stand_in.apply(patcher, latent, blocks, strength)
    with torch.inference_mode():
        ours = run(patched, lambda: forward(patched, x, timestep, context, [0, 1]))
        official = official_forward(patcher.get_model_object("diffusion_model"), x, timestep, context, latent,
                                    blocks, strength)
        plain = patcher.get_model_object("diffusion_model")(x, timestep, context)
    assert torch.allclose(ours, official, atol=2e-5, rtol=1e-4)
    assert not torch.allclose(ours, plain, atol=1e-3)  # the reference changed the output
    # the patches live on the clone only: the original model runs unpatched afterwards
    with torch.inference_mode():
        assert torch.equal(patcher.get_model_object("diffusion_model")(x, timestep, context), plain)


def counting(monkeypatch):
    """Counts the reference passes (reference_kv calls) and calls through."""
    real = stand_in.reference_kv
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[4])  # the video extent the keys were computed for
        return real(*args, **kwargs)

    monkeypatch.setattr(stand_in, "reference_kv", counted)
    return calls


def test_the_reference_keys_are_computed_once_per_run_and_reused(monkeypatch):
    calls = counting(monkeypatch)
    patcher = tiny_wan()
    x, timestep, context, latent = inputs()
    patched = stand_in.apply(patcher, latent, lora_blocks(), 1.0)
    state = patched.get_wrappers("diffusion_model", stand_in.KEY)[0].__self__

    def steps():
        # cond and uncond batched, then each alone, over three steps
        outs = []
        for t in (900.0, 600.0, 300.0):
            ts = torch.full((2,), t)
            outs.append(forward(patched, x, ts, context, [0, 1]))
            cond = forward(patched, x[:1], ts[:1], context[:1], [0])
            uncond = forward(patched, x[1:], ts[1:], context[1:], [1])
            outs.append(torch.cat([cond, uncond]))
        assert state.kv is not None
        return outs

    with torch.inference_mode():
        outs = run(patched, steps)
    assert len(calls) == 1
    assert state.kv is None  # dropped when the run ended
    for batched, alone in zip(outs[::2], outs[1::2]):
        assert torch.allclose(batched, alone, atol=1e-5)  # the uncond pass reuses the same keys
    with torch.inference_mode():
        run(patched, lambda: forward(patched, x, timestep, context, [0, 1]))
    assert len(calls) == 2  # a new run computes them again


def test_a_new_latent_grid_computes_the_keys_again(monkeypatch):
    calls = counting(monkeypatch)
    patcher = tiny_wan()
    x, timestep, context, latent = inputs()
    patched = stand_in.apply(patcher, latent, lora_blocks(), 1.0)
    wide, _, _, _ = inputs(width=14)

    def body():
        forward(patched, x, timestep, context, [0, 1])
        forward(patched, wide, timestep, context, [0, 1])
        forward(patched, wide, timestep, context, [0, 1])

    with torch.inference_mode():
        run(patched, body)
    assert calls == [(0.0, 3.0, 4.0), (0.0, 3.0, 6.0)]


def test_an_override_installed_before_gets_the_appended_keys():
    patcher = tiny_wan()
    x, timestep, context, latent = inputs()
    patched = stand_in.apply(patcher, latent, lora_blocks(), 1.0)
    seen = []

    def before(func, q, k, v, **kwargs):
        seen.append((q.shape[1], k.shape[1]))
        return func(q, k, v, **kwargs)

    with torch.inference_mode():
        run(patched, lambda: forward(patched, x, timestep, context, [0, 1], optimized_attention_override=before))
    video, reference = 3 * 4 * 5, 2 * 3
    # per block: the self-attention with the reference keys appended, the text cross-attention untouched;
    # the reference pass (reference keys only) comes first and runs on the same override
    assert seen[:LAYERS - 1] == [(reference, reference)] * (LAYERS - 1)
    assert seen[LAYERS - 1:] == [(video, video + reference), (video, TEXT)] * LAYERS


def test_an_i2v_trunk_is_refused():
    latent = torch.zeros(1, 16, 1, 4, 4)
    with pytest.raises(ValueError, match="T2V.*36"):
        stand_in.apply(tiny_wan(in_dim=36), latent, lora_blocks(), 1.0)


def test_weights_for_another_trunk_are_refused():
    latent = torch.zeros(1, 16, 1, 4, 4)
    with pytest.raises(ValueError, match="3-block, 24-wide"):
        stand_in.apply(tiny_wan(), latent, lora_blocks(layers=3), 1.0)
    with pytest.raises(ValueError, match="2-block, 32-wide"):
        stand_in.apply(tiny_wan(), latent, lora_blocks(dim=32), 1.0)


# --- the weights ----------------------------------------------------------------------------------

def same_blocks(a, b):
    return len(a) == len(b) and all(torch.equal(x[p][j], y[p][j]) for x, y in zip(a, b) for p in "qkv" for j in (0, 1))


@pytest.mark.parametrize("prefix", ["diffusion_model.", ""])
def test_both_layouts_parse_to_the_same_blocks(prefix):
    blocks = lora_blocks()
    assert same_blocks(stand_in.parse(state_dict(blocks, prefix)), blocks)


def test_a_file_that_is_not_stand_in_is_refused():
    sd = state_dict(lora_blocks(), "diffusion_model.")
    with pytest.raises(ValueError, match="not a Stand-In weights file"):
        stand_in.parse({**sd, "diffusion_model.blocks.0.self_attn.q.lora_A.weight": torch.zeros(1)})
    del sd["diffusion_model.blocks.1.self_attn.v_loras.up.weight"]
    with pytest.raises(ValueError, match="block 1 v_loras"):
        stand_in.parse(sd)
    with pytest.raises(ValueError, match="do not chain"):
        stand_in.parse(state_dict([{p: (torch.zeros(4, 24), torch.zeros(24, 3)) for p in "qkv"}]))
    with pytest.raises(ValueError, match="none missing"):
        stand_in.parse({k.replace("blocks.1.", "blocks.2."): v for k, v in state_dict(lora_blocks()).items()})


def test_the_files_load_safetensors_and_a_plain_checkpoint(tmp_path):
    import safetensors.torch

    blocks = lora_blocks()
    safetensors.torch.save_file(state_dict(blocks, "diffusion_model."), str(tmp_path / "kijai.safetensors"))
    torch.save({"state_dict": state_dict(blocks)}, str(tmp_path / "official.ckpt"))
    assert same_blocks(stand_in.load(str(tmp_path / "kijai.safetensors")), blocks)
    assert same_blocks(stand_in.load(str(tmp_path / "official.ckpt")), blocks)


class Payload:
    """An object a weights-only unpickler refuses: unpickling it would run code from the file."""


def test_a_checkpoint_with_code_is_refused_without_running_it(tmp_path):
    torch.save({"state_dict": state_dict(lora_blocks()), "extra": Payload()}, str(tmp_path / "code.ckpt"))
    with pytest.raises(ValueError, match="weights-only.*safetensors") as error:
        stand_in.load(str(tmp_path / "code.ckpt"))
    assert isinstance(error.value.__cause__, pickle.UnpicklingError)
