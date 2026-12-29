# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/reference/lm.py (Zonos3LM._gdn), and
# huggingface/transformers (c1ac6b0, Apache-2.0): src/transformers/models/zonos3_mini/modeling_zonos3_mini.py
# (torch_chunk_gated_delta_rule, after Qwen3-Next's; Zonos3MiniGatedDeltaNet).
# Modified: ported onto this pack's layers.
"""ZONOS3-Mini's Gated DeltaNet layer (9 of its language model's 11 layers: every one but layers 3 and 7) and the
recurrent state it keeps between positions.

Per position the layer projects its input to q, k, v (one depthwise causal conv over the last `kernel` positions,
then SiLU), a log decay g = -exp(A_log) softplus(a + dt_bias) and a write strength beta = sigmoid(b); q and k are
L2-normalised (q also scaled by head_dim^-1/2). Each head's state S [key, value] (float32) is decayed by exp(g), then
corrected towards v along k (the delta rule: S += k (beta (v - S^T k))^T), and read with q. The read is RMS-normalised
per head (FLA's rms_norm_gated: its own eps), gated by SiLU(z) and projected out.

`GatedDeltaNet.forward` runs a prompt in chunks of CHUNK positions (the chunked form of the same recurrence, one
triangular solve per chunk) and a single position as the plain recurrence, both continuing the state they are given
and updating it in place: a step reads and writes the same memory every time (graph-safe: no host read, no new
state). Its parameter names are transformers' Zonos3MiniGatedDeltaNet's, the release model.safetensors' below
`model.layers.{i}.linear_attn.`: every projection its own Linear, so int8 ConvRot can leave the decay and write
gates (in_proj_a, in_proj_b) unquantised; an attached LoRA adapter (adapter.py) splits its fused in_proj shift the
same way. `from_reference` maps a layer of the ZONOS3-Mini-hf bundle (Zyphra's
model.pth names: one fused in_proj) onto them."""
import torch
import torch.nn.functional as F

from .adapter import adapted

CHUNK = 64  # positions per chunk of the prefill (transformers' and FLA's)
NORM_EPS = 1e-5  # FLA's rms_norm_gated has a fixed eps, not the model's norm_eps
L2_EPS = 1e-6  # FLA's l2norm


class GDNCache:
    """Every GDN layer's state [layers, batch, heads, head_dim, head_dim] in float32 and its conv's last kernel - 1
    inputs [layers, batch, 3 * heads * head_dim, kernel - 1] in the model's dtype, allocated once at fixed addresses
    (a captured step keeps reading the same memory). Layer slot i's `state[i]` and `history[i]`, or a batch slice of
    them (one prompt of a CFG pair prefilled on its own), are what GatedDeltaNet reads and updates.

    Unlike a KV cache nothing masks an old value: reset() zeroes both in place before a new line. free() drops them
    when ComfyUI evicts the model and restore() allocates them again, zeroed, at new addresses (a captured graph is
    captured again after it)."""

    def __init__(self, layers: int, batch: int, heads: int, head_dim: int, kernel: int,
                 device: torch.device | str | None, dtype: torch.dtype):
        self.state_shape = (layers, batch, heads, head_dim, head_dim)
        self.history_shape = (layers, batch, 3 * heads * head_dim, kernel - 1)
        self.device = device
        self.dtype = dtype
        self.state: torch.Tensor | None = None
        self.history: torch.Tensor | None = None
        self.restore()

    def reset(self):
        """Zeroes the state and the conv history in place for a new line."""
        if self.state is None or self.history is None:
            raise RuntimeError("the GDN cache was freed (ComfyUI evicted its model): restore() it before a line")
        self.state.zero_()
        self.history.zero_()

    def free(self):
        """Drops the buffers (ComfyUI evicted the model)."""
        self.state = self.history = None

    def restore(self):
        """Allocates the buffers again, zeroed, when they were freed."""
        if self.state is None or self.history is None:
            self.state = torch.zeros(self.state_shape, device=self.device, dtype=torch.float32)
            self.history = torch.zeros(self.history_shape, device=self.device, dtype=self.dtype)

    def nbytes(self) -> int:
        """The bytes the buffers take on their device: 0 once freed."""
        if self.state is None or self.history is None:
            return 0
        return self.state.nbytes + self.history.nbytes


class GatedDeltaNet(torch.nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, kernel: int, operations, dtype=None, device=None):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads * head_dim
        self.in_proj_qkv = operations.Linear(hidden, 3 * inner, bias=False, dtype=dtype, device=device)
        self.in_proj_z = operations.Linear(hidden, inner, bias=False, dtype=dtype, device=device)
        self.in_proj_b = operations.Linear(hidden, heads, bias=False, dtype=dtype, device=device)
        self.in_proj_a = operations.Linear(hidden, heads, bias=False, dtype=dtype, device=device)
        self.conv1d = operations.Conv1d(3 * inner, 3 * inner, kernel, groups=3 * inner, bias=False, dtype=dtype,
                                        device=device)
        self.dt_bias = torch.nn.Parameter(torch.empty(heads, dtype=dtype, device=device), requires_grad=False)
        self.A_log = torch.nn.Parameter(torch.empty(heads, dtype=dtype, device=device), requires_grad=False)
        self.norm = operations.RMSNorm(head_dim, eps=NORM_EPS, dtype=dtype, device=device)
        self.out_proj = operations.Linear(inner, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, state: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """The layer's output [B, T, hidden] for x [B, T, hidden] continuing `state` [B, heads, head_dim, head_dim]
        (float32) and `history` [B, 3 * heads * head_dim, kernel - 1] (x's dtype), both updated in place: a slot of
        a GDNCache, zeroed for the first position of a line."""
        batch, tokens, _ = x.shape
        heads, dim = self.heads, self.head_dim
        sequence = torch.cat((history, adapted(self.in_proj_qkv, x).transpose(1, 2)), dim=-1)
        history.copy_(sequence[:, :, tokens:])
        qkv = F.silu(self.conv1d(sequence)).transpose(1, 2).reshape(batch, tokens, 3, heads, dim).float()
        q, k, v = qkv.unbind(2)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + L2_EPS) * dim ** -0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + L2_EPS)
        g = -self.A_log.to(x.device, torch.float32).exp() * F.softplus(
            adapted(self.in_proj_a, x).float() + self.dt_bias.to(x.device, torch.float32))
        beta = torch.sigmoid(adapted(self.in_proj_b, x).float())
        read = (recurrent if tokens == 1 else chunked)(q, k, v, g, beta, state)
        gate = F.silu(adapted(self.in_proj_z, x).view(batch, tokens, heads, dim).float())
        gated = (self.norm(read.to(x.dtype)).float() * gate).to(x.dtype)
        return adapted(self.out_proj, gated.reshape(batch, tokens, heads * dim))


def recurrent(q, k, v, g, beta, state):
    """One position: q, k, v [B, 1, H, D], the log decay g and beta [B, 1, H] (float32) -> the read [B, 1, H, D];
    `state` [B, H, D, D] decayed and corrected in place."""
    q, k, v, g, beta = q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0]
    state.mul_(g.exp()[..., None, None])
    delta = (v - (state * k[..., None]).sum(-2)) * beta[..., None]
    state.add_(k[..., None] * delta[..., None, :])
    return (state * q[..., None]).sum(-2)[:, None]


def chunked(q, k, v, g, beta, state):
    """T positions as `recurrent` would run them one by one, in chunks of CHUNK (transformers'
    torch_chunk_gated_delta_rule): within a chunk the delta-rule corrections are one unit-lower-triangular solve,
    between chunks the state carries. -> the reads [B, T, H, D]; `state` [B, H, D, D] updated in place."""
    batch, tokens, heads, dim = k.shape
    pad = -tokens % CHUNK
    chunks = (tokens + pad) // CHUNK
    q, k, v = (F.pad(t.transpose(1, 2), (0, 0, 0, pad)).reshape(batch, heads, chunks, CHUNK, dim) for t in (q, k, v))
    beta, g = (F.pad(t.transpose(1, 2), (0, pad)).reshape(batch, heads, chunks, CHUNK) for t in (beta, g))
    decay = g.cumsum(-1)  # the log of the decay from the chunk's start to each position
    later = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)
    between = (decay[..., :, None] - decay[..., None, :]).masked_fill(later, float("-inf")).exp()
    k_beta = k * beta[..., None]
    system = (k_beta @ k.transpose(-1, -2)) * between
    values = torch.linalg.solve_triangular(system, v * beta[..., None], upper=False, unitriangular=True)
    k_decayed = torch.linalg.solve_triangular(system, k_beta * decay.exp()[..., None], upper=False,
                                              unitriangular=True)
    within = (q @ k.transpose(-1, -2)) * between
    q = q * decay.exp()[..., None]
    k = k * (decay[..., -1:] - decay).exp()[..., None]
    carry = decay[..., -1].exp()[..., None, None]
    out = torch.empty_like(values)
    for i in range(chunks):
        corrected = values[:, :, i] - k_decayed[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + within[:, :, i] @ corrected
        state.mul_(carry[:, :, i]).add_(k[:, :, i].transpose(-1, -2) @ corrected)
    return out.reshape(batch, heads, chunks * CHUNK, dim)[:, :, :tokens].transpose(1, 2)


def from_reference(state: dict, prefix: str = "") -> dict:
    """GatedDeltaNet's tensors from one GDN layer of Zyphra's names (model.pth, the ZONOS3-Mini-hf bundle below
    `lm.layers.{i}.attention.`): in_proj's rows split into qkv, z, a, b (views, not copies), conv -> conv1d,
    out_weight -> norm, wo -> out_proj."""
    heads, inner = state[prefix + "A_log"].shape[0], state[prefix + "wo.weight"].shape[1]
    qkv, z, a, b = state[prefix + "in_proj.weight"].split((3 * inner, inner, heads, heads))
    return {"in_proj_qkv.weight": qkv, "in_proj_z.weight": z, "in_proj_a.weight": a, "in_proj_b.weight": b,
            "conv1d.weight": state[prefix + "conv.weight"], "dt_bias": state[prefix + "dt_bias"],
            "A_log": state[prefix + "A_log"], "norm.weight": state[prefix + "out_weight"],
            "out_proj.weight": state[prefix + "wo.weight"]}
