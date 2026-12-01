# Copyright (c) 2026 kandinskylab
# degraded_start and sample derive from kandinskylab/kandinsky-video-sr (commit 2c9f25d),
# comfyui/kandinsky6_vsr/sampling.py (degraded_start, sample_piflow),
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The SR DiT's sampler: the degraded start and the π-Flow segment loop of the 2-step distilled DiT.

DXPolicy, shift_timesteps and policy_rollout_fm are vendored from kandinskylab's Kandinsky 6.0
video-sr (commit 2c9f25d, src/kandinsky_sr/core/algo/piflow_math.py, MIT: LICENSE in the package
folder), their math unchanged (type annotations dropped). degraded_start and sample follow the
official ComfyUI node's (comfyui/kandinsky6_vsr/sampling.py degraded_start, sample_piflow): denoising
starts at sigma 1 from the upscaled low-quality latent mixed with noise, not from pure noise, and every
step is one DiT call over the n_grid-wide head followed by the policy rollout. The state keeps the
official dtypes: the model dtype at the start, float32 after the first rollout; t * 1000 is cast to
the state's dtype.

Tensors are in the official tile layout (N, H, W, C), N = tiles * latent frames."""
import torch


class DXPolicy:
    """Network-free DX policy over one flow-matching segment."""

    def __init__(self, denoising_output, x_t_src, sigma_t_src, segment_size=1.0, shift=1.0, mode="grid", eps=1e-4):
        """Precompute the x0 grid and segment bounds for one segment."""
        self.x_t_src = x_t_src
        self.ndim = x_t_src.dim()
        self.shift = shift
        self.eps = eps
        if mode not in ("grid", "polynomial"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode

        self.sigma_t_src = sigma_t_src.reshape(*sigma_t_src.size(), *((self.ndim - sigma_t_src.dim()) * [1]))
        self.raw_t_src = self._unwarp_t(self.sigma_t_src)
        seg = segment_size
        if isinstance(seg, torch.Tensor) and seg.dim() < self.raw_t_src.dim():
            seg = seg.reshape(*seg.size(), *((self.raw_t_src.dim() - seg.dim()) * [1]))
        self.raw_t_dst = (self.raw_t_src - seg).clamp(min=0)
        self.segment_size = (self.raw_t_src - self.raw_t_dst).clamp(min=eps)
        self.denoising_output_x_0 = self._u_to_x_0(denoising_output, self.x_t_src, self.sigma_t_src)

    @staticmethod
    def _interpolate(x, t):
        """Linearly interpolate over the DX grid axis."""
        n = x.size(1)
        if n < 2:
            return x.squeeze(1)
        t = t.clamp(min=0, max=1) * (n - 1)
        t0 = t.floor().to(torch.long).clamp(min=0, max=n - 2)
        t1 = t0 + 1
        t0t1 = torch.stack([t0, t1], dim=1)
        x0x1 = torch.gather(x, dim=1, index=t0t1.expand(-1, -1, *x.shape[2:]))
        return (t1 - t) * x0x1[:, 0] + (t - t0) * x0x1[:, 1]

    def _unwarp_t(self, sigma_t):
        return sigma_t / (self.shift + (1 - self.shift) * sigma_t)

    @staticmethod
    def _u_to_x_0(denoising_output, x_t, sigma_t):
        return x_t.unsqueeze(1) - sigma_t.unsqueeze(1) * denoising_output

    def pi(self, x_t, sigma_t):
        """Return the policy velocity at state ``x_t`` and warped time."""
        sigma_t = sigma_t.reshape(*sigma_t.size(), *((self.ndim - sigma_t.dim()) * [1]))
        raw_t = self._unwarp_t(sigma_t)
        if self.mode == "grid":
            x_0 = self._interpolate(self.denoising_output_x_0, (raw_t - self.raw_t_dst) / self.segment_size)
        else:
            p_order = self.denoising_output_x_0.size(1)
            diff_t = self.raw_t_src - raw_t
            basis = torch.stack([diff_t**i for i in range(p_order)], dim=1)
            x_0 = torch.sum(basis * self.denoising_output_x_0, dim=1)
        return (x_t - x_0) / sigma_t.clamp(min=self.eps)


def shift_timesteps(t, shift):
    """Map raw flow-matching time to the shifted time consumed by the DiT."""
    return shift * t / (1 + (shift - 1) * t)


def policy_rollout_fm(x_t_start, sigma_t_start, raw_t_start, raw_t_end, total_substeps, policy):
    """Integrate ``policy.pi`` from ``raw_t_start`` to ``raw_t_end``."""
    num_batches = x_t_start.size(0)
    ndim = x_t_start.dim()
    raw_t_start = raw_t_start.reshape(num_batches, *((ndim - 1) * [1]))
    raw_t_end = raw_t_end.reshape(num_batches, *((ndim - 1) * [1]))

    delta_raw_t = raw_t_start - raw_t_end
    num_substeps = (delta_raw_t * total_substeps).round().to(torch.long).clamp(min=1)
    substep_size = delta_raw_t / num_substeps
    max_num_substeps = num_substeps.max()

    raw_t = raw_t_start
    sigma_t = sigma_t_start
    x_t = x_t_start
    for substep_id in range(max_num_substeps.item()):
        u = policy.pi(x_t, sigma_t)
        raw_t_minus = (raw_t - substep_size).clamp(min=0)
        sigma_t_minus = shift_timesteps(raw_t_minus, policy.shift)
        x_t_minus = x_t + u * (sigma_t_minus - sigma_t)

        active_mask = num_substeps > substep_id
        x_t = torch.where(active_mask, x_t_minus, x_t)
        sigma_t = torch.where(active_mask, sigma_t_minus, sigma_t)
        raw_t = torch.where(active_mask, raw_t_minus, raw_t)

    sigma_t_end = sigma_t
    t_end = sigma_t_end.flatten() * 1_000
    return x_t, sigma_t_end, t_end


def degraded_start(lq_latent, seed, noise_scale, noise_type):
    """The sampler's start (official degrade_lq_latent): the upscaled low-quality latent mixed with
    Gaussian noise drawn on its device, in its dtype, from a generator seeded with `seed`: "ddpm"
    sqrt(1 - s^2) * lq + s * eps, else (1 - s) * lq + s * eps."""
    generator = torch.Generator(device=lq_latent.device).manual_seed(int(seed))
    eps = torch.randn(lq_latent.shape, device=lq_latent.device, dtype=lq_latent.dtype, generator=generator)
    if noise_type == "ddpm":
        return (1 - noise_scale**2) ** 0.5 * lq_latent + noise_scale * eps
    return (1 - noise_scale) * lq_latent + noise_scale * eps


def segments(nfe, final_step_size_scale, eps):
    """(raw_src, raw_dst, segment) of each of the `nfe` steps in raw (unshifted) time from 1 to 0:
    equal segments but the last, final_step_size_scale of the others."""
    final_step = max(final_step_size_scale, eps)
    one_minus_final = 1.0 - final_step
    base_segment = 1.0 / (nfe - one_minus_final)
    final_segment = final_step * base_segment
    steps = []
    for step_index in range(nfe):
        index = nfe - step_index
        raw_src = min(max((index - one_minus_final) * base_segment, eps), 1.0)
        segment = final_segment if index == 1 else base_segment
        steps.append((raw_src, max(raw_src - segment, 0.0), segment))
    return steps


def sample(dit, start, batch, settings, compute_dtype, transformer_options=None, before_step=None, after_step=None):
    """The denoised latent (N, H, W, C) from `start` (N, H, W, C) (degraded_start), N = batch * latent
    frames: one call of `dit` (dit.Kandinsky6SRDiT) per step on (batch, 2C + 1, T, H, W) - the state,
    then the C conditioning channels and the mask channel, all zero (the release's instruct type
    "noise") - then the policy rollout of its n_grid predictions. `settings`: config.dit_config's
    sampling settings. before_step() runs before each step (an interrupt check), after_step() after it."""
    device = start.device
    nfe, shift, eps = settings["nfe"], settings["shift"], settings["eps"]
    channels = dit.out_visual_dim
    x = start
    tokens = x.shape[0]
    for raw_src, raw_dst, segment in segments(nfe, settings["final_step_size_scale"], eps):
        if before_step is not None:
            before_step()
        sigma_src = shift_timesteps(torch.tensor(raw_src, device=device), shift).item()
        timestep = torch.full((batch,), sigma_src * 1000.0, device=device, dtype=x.dtype).float()
        # (B*T, H, W, C) -> (B, C, T, H, W)
        model_input = x.reshape(batch, tokens // batch, *x.shape[1:]).permute(0, 4, 1, 2, 3)
        zeros = torch.zeros((batch, channels + 1, *model_input.shape[2:]), device=device, dtype=model_input.dtype)
        model_input = torch.cat([model_input, zeros], dim=1).to(compute_dtype)
        velocity = dit(model_input, timestep, transformer_options=transformer_options)
        grids = velocity.shape[1] // channels
        velocity = velocity.reshape(batch, grids, channels, *velocity.shape[2:]).permute(0, 3, 1, 4, 5, 2)
        velocity = velocity.reshape(tokens, grids, *velocity.shape[3:])

        sigma = torch.full((tokens, 1, 1, 1), sigma_src, device=device)
        policy = DXPolicy(velocity, x, sigma, torch.full((tokens,), segment, device=device), shift=shift, mode="grid",
                          eps=eps)
        x, _, _ = policy_rollout_fm(x, sigma, torch.full((tokens,), raw_src, device=device),
                                    torch.full((tokens,), raw_dst, device=device), settings["num_policy_substeps"], policy)
        if after_step is not None:
            after_step()
    return x
