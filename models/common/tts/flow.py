"""The Euler solve of a flow-matching ODE, with classifier-free guidance over one [cond, uncond] batch: VoxCPM2's LocDiT
and IndexTTS-2.5's S2M, each with its own schedule and guidance."""
import torch


def euler(estimator, x, t_span, cond, cfg=1.0, uncond=None, zero_star=False):
    """`x` (the noise, not written to) moved along t_span: x += (t_span[k + 1] - t_span[k]) * v(x, t_span[k]), where
    v is `estimator(x, t, *cond)` (t: [batch], t_span's dtype). The schedule is the engine's own, rising or falling.

    With `cfg` other than 1, v = cfg * v_cond - (cfg - 1) * v_uncond, the two halves from one call on a batch of two
    ([x; x] over [cond; uncond], `uncond` shaped as `cond`); IndexTTS-2.5 passes cfg = 1 + its rate.
    `zero_star` (CFG-Zero*, VoxCPM2): the first max(1, int(0.04 * len(t_span))) steps have no velocity, and the
    unconditional half is scaled by its projection s on the conditional: v = s * v_uncond + cfg * (v_cond - s *
    v_uncond)."""
    batch = x.shape[0]
    guided = cfg != 1.0
    if guided:
        if uncond is None:
            raise ValueError(f"euler: cfg {cfg} guides with the unconditional inputs; pass uncond.")
        cond = tuple(torch.cat(pair) for pair in zip(cond, uncond))
        pair = x.new_empty((2 * batch, *x.shape[1:]))
    start = max(1, int(len(t_span) * 0.04)) if zero_star else 0
    for k in range(start, len(t_span) - 1):
        t = t_span[k]
        if not guided:
            velocity = estimator(x, t.expand(batch), *cond)
        else:
            pair[:batch] = x
            pair[batch:] = x
            positive, negative = estimator(pair, t.expand(2 * batch), *cond).split(batch)
            if zero_star:
                flat_positive, flat_negative = positive.reshape(batch, -1), negative.reshape(batch, -1)
                scale = (torch.sum(flat_positive * flat_negative, dim=1, keepdim=True)
                         / (torch.sum(flat_negative**2, dim=1, keepdim=True) + 1e-8))
                scale = scale.view(batch, *[1] * (positive.dim() - 1))
                velocity = negative * scale + cfg * (positive - negative * scale)
            else:
                velocity = cfg * positive - (cfg - 1) * negative
        x = x + (t_span[k + 1] - t) * velocity
    return x
