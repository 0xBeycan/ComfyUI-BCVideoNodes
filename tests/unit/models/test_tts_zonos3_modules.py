"""ZONOS3-Mini's modules outside the autoregressive loop (models/zonos3/): each against Zyphra's own pure-torch code,
copied below as the reference (file and function named), on tiny random weights.

- gdn: GatedDeltaNet (chunked prefill, then single steps) against the eager oracle of reference/lm.py
  (Zonos3LM._gdn, token by token), its output, recurrent state and conv history, float32 and bfloat16; from_reference
  maps the reference's fused in_proj; batch rows prefilled apart through cache slices; the step on meta tensors (no
  host read of a device value: a graphed step can replay it); the cache's fixed addresses, reset, free and restore;
  the release names and shapes.
- zac: Decoder against ZONOS3-Mini-hf's Zonos3MiniCodec (exact on the CPU); release_state's weight-norm folding
  against torch's weight_norm on a 1x1 conv; the receptive field and the one-frame lookahead by perturbing a frame;
  a windowed decode (codec.decode_windowed) with that context equal to the whole line; the release tensor counts.
- mect: SpeakerEncoder against ZONOS3-Mini-hf's Zonos3MiniSpeakerEncoder; the 60 s cut; the release tensor count.
- text: delay / undelay and the prompt rows against ZONOS3-Mini-hf's _shear_rows, _undelay and build_prompt; the
  condition buckets; text ids with a tokenizer built here; normalisation (the normaliser stood in for by one
  function; its absence raises with the install line); the language and voice tables.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_modules.py
"""
import math
import sys

import comfy.ops
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from names import Names, refs, seams

zonos3 = Names("zonos3", {
    **refs("models.zonos3.gdn", "GatedDeltaNet", "GDNCache", "from_reference"),
    **refs("models.zonos3.zac", "Decoder", "ZacConfig", "release_state", "receptive_field", "VARIANTS"),
    **refs("models.zonos3.mect", "SpeakerEncoder", "OWNMECT_S2"), **seams("models.zonos3.mect", "MAX_SECONDS"),
    **refs("models.zonos3.text", "delay", "undelay", "prompt", "condition_ids", "tokenizer", "text_ids",
           "normalize", "GRAMMARS", "VOICES"), **seams("models.zonos3.text", "_normalizer"),
    **refs("models.common.tts.codec", "decode_windowed"),
})

OPS = comfy.ops.disable_weight_init


def generator(seed):
    return torch.Generator().manual_seed(seed)


# --- gdn ---------------------------------------------------------------------------------------------------------

HIDDEN, HEADS, HEAD_DIM, KERNEL = 32, 2, 16, 4


def reference_gdn(w, x, conv_state, gdn_state, heads=HEADS, hd=HEAD_DIM, kernel=KERNEL):
    """Zyphra/ZONOS3-Mini 9d9dfaa model/src/zonos3/reference/lm.py, Zonos3LM._gdn (the eager oracle) for one
    sequence x [rows, dim], its LMCache entries passed in and returned: (output, conv history, state [heads, value,
    key])."""
    inner = heads * hd
    channels = 3 * inner
    projection = F.linear(x, w["in_proj.weight"])
    qkv, z, aa, b = projection.split((3 * inner, inner, heads, heads), -1)
    history = conv_state if conv_state is not None else torch.zeros(channels, kernel - 1, dtype=x.dtype)
    sequence = torch.cat((history, qkv.T), -1)
    conv = F.conv1d(sequence.unsqueeze(0), w["conv.weight"], groups=channels)
    conv = F.silu(conv.squeeze(0).T)
    conv_state = sequence[:, -(kernel - 1):].clone()
    q, k, v = [part.reshape(len(x), heads, hd).float() for part in conv.split(inner, -1)]
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    decay = torch.exp(-w["A_log"].float().exp() * F.softplus(aa.float() + w["dt_bias"].float()))
    beta = b.float().sigmoid()
    state = gdn_state if gdn_state is not None else torch.zeros(heads, hd, hd, dtype=torch.float32)
    outputs = []
    for token in range(len(x)):
        state = state * decay[token, :, None, None]
        prediction = (state * k[token, :, None, :]).sum(-1)
        delta = beta[token, :, None] * (v[token] - prediction)
        state = state + delta[:, :, None] * k[token, :, None, :]
        outputs.append((state * (q[token] * hd**-0.5)[:, None, :]).sum(-1))
    recurrent = torch.stack(outputs).to(x.dtype)
    normalized = F.rms_norm(recurrent, (hd,), weight=w["out_weight"], eps=1e-5)
    gated = (normalized.float() * F.silu(z.reshape(len(x), heads, hd).float())).to(x.dtype).reshape(len(x), inner)
    return F.linear(gated, w["wo.weight"]), conv_state, state


def reference_weights(seed=0, dtype=torch.float32):
    """One reference GDN layer's tensors (Zyphra's names), random."""
    g = generator(seed)
    inner = HEADS * HEAD_DIM
    w = {"in_proj.weight": torch.randn(4 * inner + 2 * HEADS, HIDDEN, generator=g) * 0.2,
         "conv.weight": torch.randn(3 * inner, 1, KERNEL, generator=g) * 0.5,
         "out_weight": 1 + 0.1 * torch.randn(HEAD_DIM, generator=g),
         "A_log": torch.randn(HEADS, generator=g) * 0.5, "dt_bias": torch.randn(HEADS, generator=g) * 0.5,
         "wo.weight": torch.randn(HIDDEN, inner, generator=g) * 0.2}
    return {k: v.to(dtype) for k, v in w.items()}


def gdn_of(w, dtype=torch.float32):
    layer = zonos3.GatedDeltaNet(HIDDEN, HEADS, HEAD_DIM, KERNEL, OPS, dtype=dtype).eval()
    layer.load_state_dict(zonos3.from_reference(w), strict=True)
    return layer


def cache(batch=1, dtype=torch.float32, layers=1, device=None):
    return zonos3.GDNCache(layers, batch, HEADS, HEAD_DIM, KERNEL, device, dtype)


def tokens(count, seed=1, batch=1, dtype=torch.float32):
    return torch.randn(batch, count, HIDDEN, generator=generator(seed)).to(dtype)


@pytest.mark.parametrize("count", [1, 5, 64, 150])
def test_gdn_prefill_matches_zyphras_eager_reference(count):
    w, x = reference_weights(), tokens(count)
    c = cache()
    with torch.no_grad():
        out = gdn_of(w)(x, c.state[0], c.history[0])
        expected, history, state = reference_gdn(w, x[0], None, None)
    torch.testing.assert_close(out[0], expected, rtol=1e-4, atol=1e-5)
    # the qkv projection's own Linear (3 * inner outputs) where the reference splits the fused in_proj's: a matrix
    # product of another width, which the GEMM kernel may block (so sum) otherwise, a float32 ulp apart
    torch.testing.assert_close(c.history[0, 0], history)
    torch.testing.assert_close(c.state[0, 0], state.transpose(-1, -2), rtol=1e-4, atol=1e-5)


def test_gdn_steps_after_a_prefill_continue_as_the_whole_sequence():
    w, x = reference_weights(), tokens(90)
    c = cache()
    layer = gdn_of(w)
    with torch.no_grad():
        outs = [layer(x[:, :70], c.state[0], c.history[0])]
        outs += [layer(x[:, i:i + 1], c.state[0], c.history[0]) for i in range(70, 90)]
        expected, _, state = reference_gdn(w, x[0], None, None)
    torch.testing.assert_close(torch.cat(outs, dim=1)[0], expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(c.state[0, 0], state.transpose(-1, -2), rtol=1e-4, atol=1e-5)


def test_gdn_single_steps_from_an_empty_state_are_the_reference_recurrence():
    w, x = reference_weights(), tokens(12)
    c = cache()
    layer = gdn_of(w)
    with torch.no_grad():
        out = torch.cat([layer(x[:, i:i + 1], c.state[0], c.history[0]) for i in range(12)], dim=1)
        expected, _, _ = reference_gdn(w, x[0], None, None)
    torch.testing.assert_close(out[0], expected)


def test_gdn_in_bfloat16_matches_the_reference_in_bfloat16():
    w, x = reference_weights(dtype=torch.bfloat16), tokens(80, dtype=torch.bfloat16)
    c = cache(dtype=torch.bfloat16)
    layer = gdn_of(w, dtype=torch.bfloat16)
    with torch.no_grad():
        out = torch.cat([layer(x[:, :75], c.state[0], c.history[0])]
                        + [layer(x[:, i:i + 1], c.state[0], c.history[0]) for i in range(75, 80)], dim=1)
        expected, _, _ = reference_gdn(w, x[0], None, None)
    torch.testing.assert_close(out[0], expected)


def test_gdn_on_comfy_manual_cast_computes_with_its_weights_cast_to_the_input():
    """bfloat16 weights, float32 activations (ComfyUI's manual cast): the reference on the weights cast to float32."""
    w, x = reference_weights(dtype=torch.bfloat16), tokens(70)
    c = cache()
    layer = zonos3.GatedDeltaNet(HIDDEN, HEADS, HEAD_DIM, KERNEL, comfy.ops.manual_cast, dtype=torch.bfloat16).eval()
    layer.load_state_dict(zonos3.from_reference(w), strict=True)
    with torch.no_grad():
        out = layer(x, c.state[0], c.history[0])
        expected, _, _ = reference_gdn({k: v.float() for k, v in w.items()}, x[0], None, None)
    assert layer.in_proj_qkv.weight.dtype == torch.bfloat16
    torch.testing.assert_close(out[0], expected, rtol=1e-4, atol=1e-5)


def test_gdn_rows_prefilled_apart_through_cache_slices_step_together():
    """A CFG pair's prompts differ in length: each is prefilled into its slice of the cache, then both step as one
    batch, each as it would alone."""
    w = reference_weights()
    prompts, steps = (tokens(40, seed=2), tokens(33, seed=3)), tokens(4, seed=4, batch=2)
    c = cache(batch=2)
    layer = gdn_of(w)
    with torch.no_grad():
        for row, prompt in enumerate(prompts):
            layer(prompt, c.state[0, row:row + 1], c.history[0, row:row + 1])
        out = torch.cat([layer(steps[:, i:i + 1], c.state[0], c.history[0]) for i in range(4)], dim=1)
        for row, prompt in enumerate(prompts):
            expected, _, _ = reference_gdn(w, torch.cat((prompt[0], steps[row])), None, None)
            torch.testing.assert_close(out[row], expected[-4:], rtol=1e-4, atol=1e-5)


def test_gdn_step_runs_on_meta_tensors_so_it_reads_no_device_value_on_the_host():
    """A host read (.item(), bool(), an int position) fails on meta tensors: the step a CUDA graph replays has none."""
    with torch.device("meta"):
        layer = zonos3.GatedDeltaNet(HIDDEN, HEADS, HEAD_DIM, KERNEL, OPS)
        c = cache(batch=2, device="meta")
        out = layer(torch.empty(2, 1, HIDDEN), c.state[0], c.history[0])
    assert out.shape == (2, 1, HIDDEN) and out.device.type == "meta"


def test_gdn_updates_its_cache_in_place_and_the_cache_resets_frees_and_restores():
    w, x = reference_weights(), tokens(10)
    c = cache(layers=2)
    addresses = (c.state.data_ptr(), c.history.data_ptr())
    layer = gdn_of(w)
    with torch.no_grad():
        first = layer(x, c.state[1], c.history[1])
        layer(x[:, :1], c.state[1], c.history[1])
    assert (c.state.data_ptr(), c.history.data_ptr()) == addresses
    assert c.state[0].abs().sum() == 0 and c.state[1].abs().sum() > 0
    c.reset()
    assert (c.state.data_ptr(), c.history.data_ptr()) == addresses
    assert c.state.abs().sum() == 0 and c.history.abs().sum() == 0
    with torch.no_grad():
        torch.testing.assert_close(layer(x, c.state[1], c.history[1]), first, rtol=0, atol=0)
    assert c.nbytes() == 2 * HEADS * HEAD_DIM * HEAD_DIM * 4 + 2 * 3 * HEADS * HEAD_DIM * (KERNEL - 1) * 4
    c.free()
    assert c.nbytes() == 0
    with pytest.raises(RuntimeError, match="restore"):
        c.reset()
    c.restore()
    assert c.state.abs().sum() == 0 and c.nbytes() > 0


def test_gdn_has_the_release_names_and_shapes():
    """Zyphra/ZONOS3-Mini model.safetensors below model.layers.0.linear_attn. (bf16), and ZONOS3-Mini-hf's
    lm.layers.0.attention. tensors through from_reference."""
    release = {"A_log": (4,), "conv1d.weight": (1536, 1, 4), "dt_bias": (4,), "in_proj_a.weight": (4, 1024),
               "in_proj_b.weight": (4, 1024), "in_proj_qkv.weight": (1536, 1024), "in_proj_z.weight": (512, 1024),
               "norm.weight": (128,), "out_proj.weight": (1024, 512)}
    with torch.device("meta"):
        layer = zonos3.GatedDeltaNet(1024, 4, 128, 4, OPS, dtype=torch.bfloat16)
        hf = {"A_log": torch.empty(4), "conv.weight": torch.empty(1536, 1, 4), "dt_bias": torch.empty(4),
              "in_proj.weight": torch.empty(2056, 1024), "out_weight": torch.empty(128),
              "wo.weight": torch.empty(1024, 512)}
    assert {k: tuple(v.shape) for k, v in layer.state_dict().items()} == release
    assert {k: tuple(v.shape) for k, v in zonos3.from_reference(hf).items()} == release


# --- zac: the reference ------------------------------------------------------------------------------------------
# Zyphra/ZONOS3-Mini-hf e39d30d modeling_zonos3.py: _ConvNeXt, _Patch, _MossLayer, _MossStage, _Quantizer,
# _ISTFTHead, Zonos3MiniCodec, copied as they are.

class _ConvNeXt(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden)
        self.pwconv2 = nn.Linear(hidden, width)

    def forward(self, x):
        h = self.dwconv(F.pad(x, (6, 0))).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        return x + h.transpose(1, 2)


class _Patch(nn.Module):
    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, c // 2, 2, t).permute(0, 1, 3, 2).reshape(b, c // 2, t * 2)


class _MossLayer(nn.Module):
    def __init__(self, s):
        super().__init__()
        d = s["d_model"]
        self.heads, self.head_dim, self.context = s["num_heads"], d // s["num_heads"], s["context_frames"]
        self.norm1 = nn.LayerNorm(d, eps=1e-5)
        self.norm2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention_out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(d, s["dim_feedforward"], bias=False),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(s["dim_feedforward"], d, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(d))
        self.ffn_scale = nn.Parameter(torch.empty(d))

    def attention(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim).unbind(2)
        frequency = torch.exp(
            torch.arange(self.head_dim // 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) * 2 / self.head_dim)
        )
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency[None, :]
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]

        def rope(z):
            zf = z.float().reshape(b, t, self.heads, self.head_dim // 2, 2)
            r, i = zf.unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype)

        q, k = rope(q), rope(k)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        outputs = []
        for start in range(0, t, 512):
            end = min(t, start + 512)
            left = max(0, start - self.context + 1)
            qp = torch.arange(start, end, device=x.device)
            kp = torch.arange(left, end, device=x.device)
            delta = qp[:, None] - kp[None, :]
            valid = (delta >= 0) & (delta < self.context)
            width = end - left
            bias = x.new_full((end - start, (width + 7) // 8 * 8), float("-inf"))
            bias[:, :width].masked_fill_(valid, 0)
            outputs.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, left:end], v[:, :, left:end], attn_mask=bias[:, :width]
                )
            )
        return self.attention_out(torch.cat(outputs, dim=2).transpose(1, 2).reshape(b, t, d))

    def forward(self, x):
        x = x + self.attention_scale * self.attention(self.norm1(x))
        return x + self.ffn_scale * self.ffn(self.norm2(x))


class _MossStage(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.input_proj = nn.Linear(s["input_dimension"], s["d_model"], bias=False)
        self.layers = nn.ModuleList(_MossLayer(s) for _ in range(s["num_layers"]))
        out = s["output_dimension"]
        self.output_proj = None if out is None else nn.Linear(s["d_model"], int(out), bias=False)

    def forward(self, x):
        x = self.input_proj(x.transpose(1, 2))
        for layer in self.layers:
            x = layer(x)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x.transpose(1, 2)


class _Quantizer(nn.Module):
    def __init__(self, size, dim, out):
        super().__init__()
        self.codebook = nn.Parameter(torch.empty(size, dim))
        self.out_proj = nn.Linear(dim, out)

    def forward(self, codes):
        return self.out_proj(F.embedding(codes, self.codebook)).transpose(1, 2)


class _ISTFTHead(nn.Module):
    def __init__(self, c, dim):
        super().__init__()
        self.n_ffts, self.hop = [int(n) for n in c["n_ffts"]], int(c["head_hop"])
        self.blocks = nn.Sequential(*[_ConvNeXt(dim, c["head_hidden"]) for _ in range(c["head_depth"])])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.outs = nn.ModuleList(nn.Linear(dim, n + 2) for n in self.n_ffts)
        k = int(c["fir_kernel"])
        self.mixer = nn.Conv1d(len(self.n_ffts), 1, k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        frames = x.shape[-1]
        branches = []
        with torch.autocast(x.device.type, enabled=False):
            h = self.norm(self.blocks(x).transpose(1, 2))
            for n, lin in zip(self.n_ffts, self.outs):
                log_magnitude, phase = lin(h).float().chunk(2, dim=-1)
                magnitude = torch.exp(log_magnitude.clamp(max=math.log(100.0))).transpose(1, 2)
                phase = phase.transpose(1, 2)
                spec = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
                window = torch.hann_window(n, periodic=True, device=x.device)
                branches.append(
                    torch.istft(
                        spec,
                        n,
                        hop_length=self.hop,
                        win_length=n,
                        window=window,
                        center=True,
                        length=frames * self.hop,
                    )
                )
            return self.mixer(torch.stack(branches, dim=1).float())


class Zonos3MiniCodec(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        size, dim, latent = c["codebook_size"], c["codebook_dim"], c["latent_dim"]
        width = c["semantic_width"]
        self.quantizers = nn.ModuleList(
            [_Quantizer(size, dim, width)] + [_Quantizer(size, dim, latent) for _ in range(c["residual_codebooks"])]
        )
        self.semantic_head = nn.ModuleList(
            [_ConvNeXt(width, c["semantic_hidden"]) for _ in range(c["semantic_depth"])] + [nn.Linear(width, latent)]
        )
        stages = []
        for i, spec in enumerate(c["stages"]):
            if i:
                stages.append(_Patch())
            stages.append(_MossStage(spec))
        self.stages = nn.ModuleList(stages)
        self.head = _ISTFTHead(c, c["stages"][-1]["d_model"])
        self.to_external_kernel = nn.Parameter(
            torch.empty(c["resample_new"], 1, 2 * c["resample_width"] + c["resample_orig"])
        )

    def latent(self, codes):
        with torch.autocast(codes.device.type, enabled=False):
            x = self.quantizers[0](codes[:, 0])
            for block in self.semantic_head[:-1]:
                x = block(x)
            z = self.semantic_head[-1](x.transpose(1, 2)).transpose(1, 2).float()
            for i, quantizer in enumerate(self.quantizers[1:]):
                z = z + quantizer(codes[:, 1 + i])
        return z

    def resample(self, x):
        orig, width = self.c["resample_orig"], self.c["resample_width"]
        batch, length = x.shape[0], x.shape[-1]
        x = F.pad(x.reshape(batch, length), (width, width + orig))
        y = F.conv1d(x[:, None], self.to_external_kernel, stride=orig).transpose(1, 2).reshape(batch, -1)
        return y[:, : math.ceil(self.c["resample_new"] * length / orig)]

    @torch.no_grad()
    def forward(self, codes):
        cuda = codes.device.type == "cuda"
        prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            x = self.latent(codes.long())
            with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=cuda):
                for stage in self.stages:
                    x = stage(x)
                internal = self.head(x)
            with torch.autocast(codes.device.type, enabled=False):
                audio = self.resample(internal.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        return audio[:, None, : codes.shape[-1] * self.c["hop"]]


# --- zac ---------------------------------------------------------------------------------------------------------

def tiny_codec(layers=(2, 1, 1)):
    """A tiny codec in the reference's config and ours: three stages (4 head positions a frame), 12 samples a
    frame."""
    widths, heads, ffn, context = (16, 12, 12), (2, 2, 2), (24, 20, 20), (5, 6, 7)
    inputs = (24, 8, 6)
    reference = {"codebook_size": 16, "codebook_dim": 4, "latent_dim": 24, "semantic_width": 12,
                 "semantic_hidden": 20, "semantic_depth": 2, "residual_codebooks": 9, "head_depth": 2,
                 "head_hidden": 20, "n_ffts": [8, 12], "head_hop": 4, "fir_kernel": 3, "resample_orig": 4,
                 "resample_new": 3, "resample_width": 1, "hop": 12,
                 "stages": [{"context_frames": context[i], "d_model": widths[i], "dim_feedforward": ffn[i],
                             "input_dimension": inputs[i], "num_heads": heads[i], "num_layers": layers[i],
                             "output_dimension": widths[i] if i < 2 else None} for i in range(3)]}
    ours = zonos3.ZacConfig(layers=layers, widths=widths, heads=heads, ffn=ffn, context=context, codebook_size=16,
                            codebook_dim=4, latent=24, semantic_width=12, semantic_hidden=20, semantic_depth=2,
                            head_depth=2, head_hidden=20, n_ffts=(8, 12), head_hop=4, fir_kernel=3, resample_orig=4,
                            resample_new=3, resample_width=1)
    return reference, ours


def randomize(module, seed):
    """Every float tensor random (1-d ones around 1), so a wrongly mapped one shows."""
    g = generator(seed)
    with torch.no_grad():
        for t in [*module.parameters(), *module.buffers()]:
            t.copy_(torch.randn(t.shape, generator=g) * 0.3 + (1.0 if t.ndim == 1 else 0.0))
    return module


def decoders(seed=0, layers=(2, 1, 1)):
    reference_config, config = tiny_codec(layers)
    reference = randomize(Zonos3MiniCodec(reference_config), seed).eval()
    ours = zonos3.Decoder(config, OPS).eval()
    ours.load_state_dict(reference.state_dict(), strict=True)
    return reference, ours


def codes(frames, seed=1):
    return torch.randint(0, 16, (frames, 10), generator=generator(seed))


@pytest.mark.parametrize("frames", [1, 9, 40])
def test_zac_decodes_as_zyphras_codec(frames):
    reference, ours = decoders()
    c = codes(frames)
    with torch.no_grad():
        wave = ours(c)
    assert wave.shape == (frames * 12,) and wave.dtype == torch.float32
    torch.testing.assert_close(wave, reference(c.T[None])[0, 0], rtol=0, atol=0)


def test_zac_samples_read_one_frame_ahead_and_the_receptive_field_back():
    _, decoder = decoders()
    field = zonos3.receptive_field(decoder.config)
    assert field == 28  # 6 x 2 + 2 x 4 + 1 x 5 / 2 + 1 x 6 / 4 + (6 x 2 x 4 + 6 + 1 + 1 + 4) / 16, rounded up
    c, hop = codes(60), decoder.config.hop
    with torch.no_grad():
        whole = decoder(c)
        for frame in (5, 30):
            changed = c.clone()
            changed[frame] = (changed[frame] + 1) % 16
            wave = decoder(changed)
            assert torch.equal(wave[:(frame - 1) * hop], whole[:(frame - 1) * hop])  # one frame ahead at most
            assert not torch.equal(wave[(frame - 1) * hop:(frame + 1) * hop], whole[(frame - 1) * hop:(frame + 1) * hop])
            after = (frame + field + 1) * hop
            assert torch.equal(wave[after:], whole[after:])  # nothing past the receptive field


def test_zac_windowed_with_its_receptive_field_decodes_as_the_whole_line():
    _, decoder = decoders()
    c, hop = codes(70), decoder.config.hop
    with torch.no_grad():
        windowed = zonos3.decode_windowed(decoder, c, 16, zonos3.receptive_field(decoder.config), hop,
                                          right_context=1)
        torch.testing.assert_close(windowed, decoder(c), rtol=1e-5, atol=1e-5)


def test_zac_refuses_tokens_that_are_not_codes():
    _, decoder = decoders()
    bad = codes(3)
    bad[1, 4] = 16  # an end-of-audio or pad id of a 16-code codebook
    with pytest.raises(ValueError, match="end or padding"):
        decoder(bad)
    with pytest.raises(ValueError, match=r"\[frames, 10\]"):
        decoder(codes(3).T)


def zac1_file(decoder, seed=2):
    """A ZAC-1 decoder file's tensors for `decoder`'s sizes (Zyphra's names, below codec.): weight-normed 1x1 convs
    (g, v) for the quantizers' output projections and the semantic head's last layer, the quantizers' encoder-side
    input projections, everything else as the decoder names it."""
    g = generator(seed)
    state = {}
    for key, value in decoder.state_dict().items():
        name = key.replace("to_external_kernel", "to_external.kernel")
        if key.startswith("quantizers."):
            index, rest = key.removeprefix("quantizers.").split(".", 1)
            rest = rest.replace("codebook", "codebook.weight")
            group = "semantic_quantizer.quantizers.0" if index == "0" else f"quantizer.quantizers.{int(index) - 1}"
            name = f"quantizer.{group}.{rest}"
            if rest == "codebook.weight":
                dim = value.shape[1]
                state[f"codec.quantizer.{group}.in_proj.weight_v"] = torch.randn(dim, 5, 1, generator=g)
                state[f"codec.quantizer.{group}.in_proj.weight_g"] = torch.randn(dim, 1, 1, generator=g)
                state[f"codec.quantizer.{group}.in_proj.bias"] = torch.randn(dim, generator=g)
        if name.endswith("out_proj.weight") or key == "semantic_head.2.weight":
            state["codec." + name[:-len("weight")] + "weight_v"] = torch.randn(*value.shape, 1, generator=g)
            state["codec." + name[:-len("weight")] + "weight_g"] = torch.rand(value.shape[0], 1, 1, generator=g) + 0.5
        else:
            state["codec." + name] = torch.randn(value.shape, generator=g)
    return state


def test_zac_release_state_folds_weight_norm_as_torch_and_maps_every_tensor():
    _, decoder = decoders()
    released = zac1_file(decoder)
    decoder.load_state_dict(zonos3.release_state(released), strict=True)
    x = torch.randn(2, 4, 7, generator=generator(3))
    for name, module in (("quantizer.quantizer.quantizers.3.out_proj", decoder.quantizers[4].out_proj),
                         ("quantizer.semantic_quantizer.quantizers.0.out_proj", decoder.quantizers[0].out_proj),
                         ("semantic_head.2", decoder.semantic_head[2])):
        conv = nn.Conv1d(module.in_features, module.out_features, 1)
        conv = nn.utils.parametrizations.weight_norm(conv)
        with torch.no_grad():
            conv.parametrizations.weight.original0.copy_(released[f"codec.{name}.weight_g"])
            conv.parametrizations.weight.original1.copy_(released[f"codec.{name}.weight_v"])
            conv.bias.copy_(released[f"codec.{name}.bias"])
            inputs = x if module.in_features == 4 else torch.randn(2, module.in_features, 7, generator=generator(4))
            torch.testing.assert_close(module(inputs.transpose(1, 2)).transpose(1, 2), conv(inputs))


@pytest.mark.parametrize("variant, tensors, values, file_tensors", [
    # Zyphra/ZAC-1 zac-1-decoder-keep2_plain.safetensors: 286 tensors (30 encoder-side in_proj, 11 g/v pairs); the
    # ZONOS3-Mini-hf bundle's codec.* is the same head folded: 245 tensors, 144006208 values
    ("keep2_plain", 245, 144006208, 286),
    # zac-1-decoder-full_mr.safetensors: 986 tensors, 1017451488 values, 91040 of them in_proj and g
    ("full_mr", 945, 1017360448, 986),
])
def test_zac_at_release_size_holds_the_release_tensors(variant, tensors, values, file_tensors):
    with torch.device("meta"):
        decoder = zonos3.Decoder(zonos3.ZacConfig(layers=zonos3.VARIANTS[variant]), OPS)
    state = decoder.state_dict()
    assert len(state) == tensors and sum(t.numel() for t in state.values()) == values
    assert len(zac1_file_names(state)) == file_tensors
    assert tuple(state["to_external_kernel"].shape) == (735, 1, 770)
    assert tuple(state["head.outs.1.weight"].shape) == (2210, 768)
    assert tuple(state["stages.8.layers.1.qkv.weight"].shape) == (2304, 768)
    assert "stages.8.output_proj.weight" not in state and decoder.config.hop == 2940
    assert zonos3.receptive_field(decoder.config) == {"keep2_plain": 1044, "full_mr": 9105}[variant]


def zac1_file_names(state):
    """The names a ZAC-1 decoder file holds for a release-size decoder state: each folded weight two (g, v), each
    quantizer three more (its in_proj's bias, g, v)."""
    folded = [k for k in state if k.startswith("quantizers.") and k.endswith("out_proj.weight")]
    folded.append("semantic_head.4.weight")
    quantizers = [k for k in state if k.endswith(".codebook")]
    return [*state, *folded, *(f"{k}.in_proj.{p}" for k in quantizers for p in ("bias", "weight_g", "weight_v"))]


# --- mect: the reference -----------------------------------------------------------------------------------------
# Zyphra/ZONOS3-Mini-hf e39d30d modeling_zonos3.py: _BatchNorm .. _ASTP, sinc_resample_kernel, sinc_resample,
# kaldi_fbank and Zonos3MiniSpeakerEncoder, copied as they are.

class _BatchNorm(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.running_mean = nn.Parameter(torch.empty(channels), requires_grad=False)
        self.running_var = nn.Parameter(torch.empty(channels), requires_grad=False)

    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)


class _ChannelsFirstLayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None] * x + self.bias[:, None]


def _new_gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class _ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=0, groups=cin, bias=False)
        self.conv_pw1 = nn.Conv2d(cout, cout, 1)
        self.bn1 = _BatchNorm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=0, groups=cin, bias=False)
        self.conv_pw2 = nn.Conv2d(cout, cout, 1)
        self.bn2 = _BatchNorm(cout)
        self.shortcut = nn.Sequential()
        if stride != (1, 1) or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), _BatchNorm(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv_pw1(self.conv1(F.pad(x, (1, 1, 1, 1))))))
        out = F.relu(self.bn2(self.conv_pw2(self.conv2(F.pad(out, (1, 1, 1, 1))))))
        return out + self.shortcut(x)


class _MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, t, d = x.shape

        def shape(z):
            return z.view(b, t, self.heads, self.head_dim).transpose(1, 2).contiguous().view(b * self.heads, t, -1)

        q = shape(self.q_proj(x) * self.head_dim**-0.5)
        k, v = shape(self.k_proj(x)), shape(self.v_proj(x))
        out = torch.bmm(F.softmax(torch.bmm(q, k.transpose(1, 2)), dim=-1), v)
        return self.out_proj(out.view(b, self.heads, t, self.head_dim).transpose(1, 2).reshape(b, t, d))


class _TokenSMoE(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.experts_n = experts
        self.gate = nn.Linear(dim, experts, bias=False)
        self.experts = nn.Linear(dim, dim * experts, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        x = x.view(-1, d)
        weights = F.softmax(self.gate(x), dim=1, dtype=torch.float)
        out = _new_gelu(self.experts(x)).view(-1, self.experts_n, d) * weights.unsqueeze(2)
        return out.sum(dim=1).reshape(b, t, d)


class _HybridMoE(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.token_moe = _TokenSMoE(dim, experts)


class _FeedForward(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.intermediate_dense = _HybridMoE(dim, experts)
        self.output_dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.output_dense(_new_gelu(self.intermediate_dense.token_moe(x)))


class _TransformerLayer(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.attention = _MultiHeadAttention(dim, 4)
        self.layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.feed_forward = _FeedForward(dim, experts)
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.layer_norm(x + self.attention(x))
        x = self.final_layer_norm(x + self.feed_forward(x))
        return x.permute(0, 2, 1)


class _PosConv(nn.Module):
    def __init__(self, dim, kernel=113):
        super().__init__()
        self.kernel = kernel
        self.pos_conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel, padding=0, groups=dim), _BatchNorm(dim), nn.GELU(), nn.Conv1d(dim, dim, 1)
        )

    def forward(self, x):
        return self.pos_conv(F.pad(x, (self.kernel // 2, self.kernel // 2)))


class _MECTBlock(nn.Module):
    def __init__(self, cnn_num, cin, cout, fdim, hidden, stride, expansion, experts):
        super().__init__()
        self.scale_f, self.scale_t = stride
        channels, blocks = cin, []
        for i in range(cnn_num):
            blocks.append(_ResBlock(channels, cout * expansion, stride if i == 0 else (1, 1)))
            channels = cout * expansion
        self.cnn_block = nn.Sequential(*blocks)
        if expansion > 1:
            self.reduce_conv = nn.Sequential(nn.Conv2d(channels, cin * self.scale_f, 1), _BatchNorm(cin * self.scale_f))
        else:
            self.reduce_conv = nn.Identity()
        fcdims = fdim * cout // self.scale_f
        self.reduce_project = nn.Sequential(nn.Conv1d(fcdims, hidden, 1), _ChannelsFirstLayerNorm(hidden))
        self.pos_conv = _PosConv(hidden)
        self.transformer = _TransformerLayer(hidden, experts)
        self.expansion_project = nn.Sequential(nn.Conv1d(hidden, fcdims, 1))

    def forward(self, x):
        t = x.shape[-1]
        out = self.reduce_conv(self.cnn_block(x))
        b, c, f, _ = out.shape
        x2 = out.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        out = self.reduce_project(x2)
        out = self.transformer(out + self.pos_conv(out))
        out = self.expansion_project(out) + x2
        out = out.repeat_interleave(self.scale_t, -1)[..., :t] + x.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        return out.reshape(b, f, c, out.shape[-1]).permute(0, 2, 1, 3)


class _DenseWeight(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.inputs_weights = nn.Parameter(torch.empty(1, n, dim, 1))

    def forward(self, xs):
        return (F.softmax(self.inputs_weights, dim=1) * xs).sum(dim=1)


class _MECT(nn.Module):
    def __init__(self, c):
        super().__init__()
        channels, fdim = c["in_channels"], c["feat_dim"]
        self.head = nn.Sequential(nn.Conv2d(1, channels, 3, stride=1, padding=1), _BatchNorm(channels))
        for s, stage in enumerate(c["stages"]):
            blocks = []
            for cnn_num, cout, stride_f, stride_t, expansion in stage:
                blocks.append(
                    _MECTBlock(
                        cnn_num,
                        channels,
                        cout,
                        fdim,
                        c["hidden_dim"],
                        (stride_f, stride_t),
                        expansion,
                        c["num_experts"],
                    )
                )
                channels, fdim = cout, fdim // stride_f
            setattr(self, f"mect_block{s + 1}", nn.Sequential(*blocks))
        self.n_stages = len(c["stages"])
        self.dense3 = _DenseWeight(self.n_stages, c["in_channels"] * c["feat_dim"])

    def forward(self, x):
        x = self.head(x.unsqueeze(1))
        feats = []
        for s in range(self.n_stages):
            x = getattr(self, f"mect_block{s + 1}")(x)
            feats.append(x.permute(0, 2, 1, 3).reshape(x.size(0), -1, x.size(-1)).unsqueeze(1))
        return self.dense3(torch.cat(feats, dim=1))


class _ASTP(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.linear1 = nn.Conv1d(dim, bottleneck, 1)
        self.linear2 = nn.Conv1d(bottleneck, dim, 1)

    def forward(self, x):
        alpha = torch.softmax(self.linear2(torch.tanh(self.linear1(x))), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * (x**2), dim=2) - mean**2
        return torch.cat([mean, torch.sqrt(var.clamp(min=1e-7))], dim=1)


def sinc_resample(x, orig, new):
    if int(orig) == int(new):
        return x
    raise AssertionError("the tests feed 16 kHz")


def kaldi_fbank(x, sample_rate=16000.0, num_mel_bins=80, frame_length=25.0, frame_shift=10.0):
    device, dtype = x.device, torch.float32
    shift, size = int(sample_rate * frame_shift * 0.001), int(sample_rate * frame_length * 0.001)
    padded = 1 if size == 0 else 2 ** (size - 1).bit_length()
    if len(x) < size:
        raise ValueError(f"speaker clip too short: {len(x)} samples at {sample_rate:g} Hz (at least {size})")
    x = x.contiguous()
    frames = x.as_strided((1 + (len(x) - size) // shift, size), (shift, 1))
    frames = frames - frames.mean(dim=1).unsqueeze(1)
    previous = F.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
    frames = frames - 0.97 * previous[:, :-1]
    window = torch.hamming_window(size, periodic=False, alpha=0.54, beta=0.46, device=device, dtype=dtype)
    frames = F.pad((frames * window.unsqueeze(0)).unsqueeze(0), (0, padded - size)).squeeze(0)
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    fft_bin_width = sample_rate / padded
    mel_low, mel_high = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + 0.5 * sample_rate / 700.0)
    delta = (mel_high - mel_low) / (num_mel_bins + 1)
    bins = torch.arange(num_mel_bins, dtype=dtype).unsqueeze(1)
    left, center, right = mel_low + bins * delta, mel_low + (bins + 1.0) * delta, mel_low + (bins + 2.0) * delta
    mel = (1127.0 * (1.0 + fft_bin_width * torch.arange(padded / 2, dtype=dtype) / 700.0).log()).unsqueeze(0)
    banks = torch.max(
        torch.zeros(1, dtype=dtype), torch.min((mel - left) / (center - left), (right - mel) / (right - center))
    )
    banks = F.pad(banks.to(device), (0, 1), mode="constant", value=0)
    eps = torch.tensor(torch.finfo(torch.float32).eps, device=device, dtype=dtype)
    return torch.max(torch.mm(spectrum, banks.T), eps).log()


class Zonos3MiniSpeakerEncoder(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.feature_extractor = _MECT(c)
        dim = c["in_channels"] * c["feat_dim"]
        self.encoding_layers = _ASTP(dim, c["bottleneck_dim"])
        self.bn = _BatchNorm(2 * dim)
        self.linear = nn.Linear(2 * dim, c["embed_dim"], bias=False)

    def prepare_input(self, wav, sample_rate):
        wav = torch.as_tensor(wav)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 2:
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
        else:
            raise ValueError(f"Expected mono/stereo waveform, got shape {tuple(wav.shape)}.")
        wav = wav.to(self.linear.weight.device, torch.float32)
        wav = sinc_resample(wav, int(sample_rate), int(self.c["sample_rate"]))
        return wav[..., : int(float(self.c["max_seconds"]) * int(self.c["sample_rate"]))]

    @torch.no_grad()
    def forward(self, wav, sample_rate):
        wav = self.prepare_input(wav, sample_rate)
        c = self.c
        with torch.autocast(device_type="cuda", enabled=False):
            feats = kaldi_fbank(
                wav[0].float() * float(c["waveform_scale"]),
                float(c["sample_rate"]),
                int(c["num_mel_bins"]),
                float(c["frame_length_ms"]),
                float(c["frame_shift_ms"]),
            )[None].transpose(1, 2)
            feats = feats - torch.mean(feats, -1, keepdim=True)
            pooled = self.encoding_layers(self.feature_extractor(feats))
            return self.linear(self.bn(pooled)).to(torch.float32)


# --- mect --------------------------------------------------------------------------------------------------------

TINY_MECT = dict(channels=4, mels=16, hidden=8, experts=2, bottleneck=6, embedding=5,
                 stages=(((2, 4, 1, 1, 2),), ((2, 8, 2, 2, 2), (1, 8, 1, 2, 2)), ((1, 16, 2, 1, 1),)))


def speaker_encoders(seed=0):
    c = TINY_MECT
    reference = Zonos3MiniSpeakerEncoder({
        "in_channels": c["channels"], "feat_dim": c["mels"], "hidden_dim": c["hidden"], "num_experts": c["experts"],
        "bottleneck_dim": c["bottleneck"], "embed_dim": c["embedding"], "stages": c["stages"], "sample_rate": 16000,
        "max_seconds": 60.0, "waveform_scale": 32768.0, "num_mel_bins": c["mels"], "frame_length_ms": 25.0,
        "frame_shift_ms": 10.0})
    randomize(reference, seed)
    with torch.no_grad():
        for name, t in reference.named_parameters():
            if name.endswith("running_var"):
                t.abs_().add_(0.5)
    ours = zonos3.SpeakerEncoder(TINY_MECT, OPS).eval()
    ours.load_state_dict(reference.state_dict(), strict=True)
    return reference.eval(), ours


def speech(seconds, seed=5):
    t = torch.arange(int(seconds * 16000)) / 16000
    return 0.3 * torch.sin(2 * math.pi * 180 * t) * (1 + 0.5 * torch.sin(2 * math.pi * 3 * t)) \
        + 0.05 * torch.randn(t.shape, generator=generator(seed))


def test_mect_embeds_as_zyphras_speaker_encoder():
    reference, ours = speaker_encoders()
    wave = speech(0.7)
    with torch.no_grad():
        embedding = ours(wave)
    assert embedding.shape == (5,) and embedding.dtype == torch.float32
    torch.testing.assert_close(embedding, reference(wave, 16000)[0], rtol=1e-4, atol=1e-4)


def test_mect_reads_only_the_first_minute(monkeypatch):
    _, ours = speaker_encoders()
    monkeypatch.setattr(zonos3, "MAX_SECONDS", 1)
    wave = speech(1.6)
    with torch.no_grad():
        torch.testing.assert_close(ours(wave), ours(wave[:16000]), rtol=0, atol=0)


def test_mect_at_release_size_holds_the_release_tensors():
    """ZONOS3-Mini-hf model.safetensors below speaker_encoder.: 1132 tensors, 11286912 values (the same weights as
    Zyphra/ZONOS3-Mini's speaker_encoder.*, under transformers' names, with 121 num_batches_tracked)."""
    with torch.device("meta"):
        state = zonos3.SpeakerEncoder(zonos3.OWNMECT_S2, OPS).state_dict()
    assert len(state) == 1132 and sum(t.numel() for t in state.values()) == 11286912
    shapes = {"feature_extractor.mect_block1.0.cnn_block.0.conv2.weight": (128, 4, 3, 3),
              "feature_extractor.mect_block4.1.pos_conv.pos_conv.0.weight": (64, 1, 113),
              "feature_extractor.mect_block1.0.transformer.feed_forward.intermediate_dense.token_moe.experts.weight":
                  (256, 64),
              "feature_extractor.dense3.inputs_weights": (1, 4, 2560, 1), "encoding_layers.linear1.weight":
                  (128, 2560, 1), "bn.running_var": (5120,), "linear.weight": (192, 5120)}
    assert {k: tuple(state[k].shape) for k in shapes} == shapes
    assert "feature_extractor.mect_block4.1.reduce_conv.0.weight" not in state


# --- text: the reference -----------------------------------------------------------------------------------------
# Zyphra/ZONOS3-Mini-hf e39d30d modeling_zonos3.py: _shear_rows, _undelay and build_prompt (its text rows passed in,
# its config's ids written out), copied.

N_CB, PAD_ID, TEXT_PAD_ID = 10, 4097, 8196
SILENCE = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337]


def _shear_rows(codes, pad, length):
    frames, n = codes.shape
    out = torch.full((length, n), pad, dtype=torch.int32)
    for j in range(n):
        end = min(length, frames + j)
        if end > j:
            out[j:end, j] = codes[: end - j, j].to(torch.int32)
    return out


def _undelay(buffer, start, end, n, pad):
    rows = buffer[start: min(end + n - 1, len(buffer))]
    out = torch.full_like(rows, pad)
    for j in range(n):
        if len(rows) > j:
            out[: len(rows) - j, j] = rows[j:, j]
    return out[: end - start]


def build_prompt(rows, *, speaker_embedding=None, speaker_reference_codes=None, condition_ids=None,
                 silence_prefill_frames=3):
    n, pad, text_pad = N_CB, PAD_ID, TEXT_PAD_ID
    width = n + 1
    silence = None
    if silence_prefill_frames > 0:
        frame = torch.tensor(SILENCE, dtype=torch.int32)
        silence = torch.full((silence_prefill_frames, width), text_pad, dtype=torch.int32)
        silence[:, :n] = _shear_rows(frame[None].repeat(silence_prefill_frames, 1), pad, silence_prefill_frames)
        rows = torch.cat((rows, silence))
    cond_count = 0 if condition_ids is None else len(condition_ids)
    blank = torch.full((1, width), pad, dtype=torch.int32)
    blank[:, n] = text_pad
    if cond_count:
        rows = torch.cat((blank.repeat(cond_count, 1), rows))
    prefix = 0
    if speaker_reference_codes is not None:
        prefix = len(speaker_reference_codes) + n - 1
        delayed = torch.full((prefix, width), text_pad, dtype=torch.int32)
        delayed[:, :n] = _shear_rows(speaker_reference_codes, pad, prefix)
        rows = torch.cat((delayed, rows))
    if speaker_embedding is not None:
        rows = torch.cat((blank, rows))
    lead = prefix + (1 if speaker_embedding is not None else 0)
    return rows, (0 if speaker_embedding is not None else None), (lead if cond_count else -1)


# --- text ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("frames, rows", [(1, 10), (5, 3), (5, 14), (20, 29), (20, 12)])
def test_delay_and_undelay_are_zyphras(frames, rows):
    c = codes(frames) * 200
    delayed = zonos3.delay(c, rows)
    assert torch.equal(delayed, _shear_rows(c, PAD_ID, rows))
    for start, end in ((0, rows), (2, rows - 1), (0, 1)):
        if start < end:
            assert torch.equal(zonos3.undelay(delayed, start, end), _undelay(delayed.long(), start, end, N_CB, PAD_ID))
    full = zonos3.delay(c, frames + N_CB - 1)
    assert torch.equal(zonos3.undelay(full, 0, frames), c)


@pytest.mark.parametrize("speaker, reference, silence", [
    (True, None, 3), (False, 7, 3), (True, 4, 0), (True, None, 1), (False, 1000, 3)])
def test_prompt_rows_are_zyphras_build_prompt(speaker, reference, silence):
    ids = [2, 50, 51, 4000, 3]
    rows = torch.full((len(ids), N_CB + 1), PAD_ID, dtype=torch.int32)
    rows[:, N_CB] = torch.tensor(ids, dtype=torch.int32)
    ref = None if reference is None else torch.randint(0, 4096, (reference, N_CB), generator=generator(reference))
    expected, speaker_row, condition_row = build_prompt(
        rows, speaker_embedding=torch.zeros(192) if speaker else None,
        speaker_reference_codes=None if ref is None else ref[:900], condition_ids=[10, 10, 30],
        silence_prefill_frames=silence)
    got = zonos3.prompt(ids, speaker, ref, silence)
    assert torch.equal(got.rows, expected)
    assert (got.speaker_row, got.lead) == (speaker_row, condition_row)


def test_prompt_refuses_reference_codes_that_are_not_codes():
    with pytest.raises(ValueError, match="0..4095"):
        zonos3.prompt([2, 3], False, torch.full((3, 10), 4096))
    with pytest.raises(ValueError, match=r"\[frames, 10\]"):
        zonos3.prompt([2, 3], False, torch.zeros(3, 9, dtype=torch.long))


def test_condition_buckets_bisect_the_release_edges_and_none_is_unknown():
    assert zonos3.condition_ids() == (10, 10, 30)
    assert zonos3.condition_ids(-40.0, 8437.5, 30.0) == (0, 1, 29)  # an edge itself falls in the bucket above
    assert zonos3.condition_ids(-15.0, 20000.0, 6.0) == (9, 9, 0)
    assert zonos3.condition_ids(speaking_rate=14.0) == (10, 10, 11)  # edges 0..10 (13.846) <= 14.0 < 14.196


def superbpe(tmp_path, size=8192):
    """A word-level tokenizer of `size` ids, saved as a tokenizer.json."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {f"w{i}": i for i in range(size)}
    built = Tokenizer(models.WordLevel(vocab, unk_token="w0"))
    built.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / f"superbpe{size}.json"
    built.save(str(path))
    return str(path)


def test_text_ids_offset_the_tokenizer_by_four_between_bos_and_eos(tmp_path):
    tokenizer = zonos3.tokenizer(superbpe(tmp_path))
    assert zonos3.text_ids(tokenizer, "w7 w0 w8191") == [2, 11, 4, 8195, 3]
    with pytest.raises(ValueError, match="not ZONOS3-Mini's SuperBPE"):
        zonos3.tokenizer(superbpe(tmp_path, size=100))


def test_normalize_collapses_line_breaks_then_applies_the_language_grammar(monkeypatch):
    calls = []

    class Normalizer:
        def normalize(self, line, grammar):
            calls.append((line, grammar))
            return line.upper()

    monkeypatch.setattr(zonos3, "_normalizer", lambda: Normalizer())
    assert zonos3.normalize("one\n two\t3  four", "pt-BR") == "ONE TWO 3  FOUR"
    zonos3.normalize("x", "no")
    zonos3.normalize("x", "zh-TW")
    assert calls[0] == ("one two 3  four", "pt") and calls[1][1] == "nb" and calls[2][1] == "zh"
    with pytest.raises(ValueError, match="does not speak 'fa'"):
        zonos3.normalize("x", "fa")


def test_normalize_without_zyphra_textnorm_names_its_install_line(monkeypatch):
    monkeypatch.setitem(sys.modules, "zyphra_textnorm", None)
    zonos3._normalizer.cache_clear()
    with pytest.raises(ImportError, match="zyphra-textnorm .* Install it with: pip install zyphra-textnorm=="):
        zonos3.normalize("12 apples", "en")
    zonos3._normalizer.cache_clear()


def test_the_language_and_voice_tables_are_the_releases():
    assert len(zonos3.GRAMMARS) == 43 and zonos3.GRAMMARS["no"] == "nb"
    assert len(zonos3.VOICES) == 27 and zonos3.VOICES["Cillian"] == ("English", "Irish", "male")
