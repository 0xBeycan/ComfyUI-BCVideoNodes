"""models/common/tts/flow.py: the Euler flow-matching solve against the two solvers the engines run upstream, written
out here as their code reads, on toy estimators (elementwise and per row, so the batch layout cannot change a value):

- VoxCPM2's LocDiT (OpenBMB/VoxCPM 2.0.3 UnifiedCFM.forward / solve_euler): t from 1 to 0 on a sway-sampled
  linspace, CFG-Zero* (the first max(1, int(0.04 * len(t_span))) steps without velocity, the unconditional half scaled
  by its optimised projection), CFG over [mu, 0];
- IndexTTS-2's S2M (index-tts/index-tts main, indextts 2.0.0, s2mel/modules/flow_matching.py BASECFM.inference /
  solve_euler, called with 25 steps and inference_cfg_rate 0.7 by infer_v2_5.py): t from 0 to 1 on a
  plain linspace, CFG (1 + rate) * cond - rate * uncond over [prompt, style, mu; 0, 0, 0], the prompt's frames held at
  zero (here by the adapter's estimator, which zeroes their velocity).

Both accumulate t step by step where `euler` reads t_span; on these schedules every step is exact, so the outputs are
the same bits.
"""
import pytest
import torch

from bcvideonodes.models.common.tts import flow

CHANNELS, PATCH, HIDDEN, STYLE, FRAMES, PROMPT = 3, 4, 5, 6, 10, 4


def tensors(seed, *shapes, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=generator).to(dtype) for shape in shapes]


def locdit(x, mu, t, cond, dt):
    """A toy VoxCPM2 LocDiT: (x [b, C, P], mu [b, H], t [b], cond [b, C, Pc], dt [b]) -> velocity [b, C, P]."""
    return (torch.tanh(x * 1.3 + mu.mean(-1)[:, None, None] * 0.7 + t[:, None, None] * 0.5
                       + cond.mean(-1, keepdim=True) * 0.2) - x * 0.1 + dt[:, None, None])


def voxcpm2_schedule(n_timesteps, dtype, sway_sampling_coef=1.0):
    t_span = torch.linspace(1, 0, n_timesteps + 1, dtype=dtype)
    return t_span + sway_sampling_coef * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)


def voxcpm2_solve(x, t_span, mu, cond, cfg_value):
    """UnifiedCFM.solve_euler with use_cfg_zero_star (VoxCPM2's call), mean_mode off."""
    t, dt = t_span[0], t_span[0] - t_span[1]
    sol = []
    zero_init_steps = max(1, int(len(t_span) * 0.04))
    for step in range(1, len(t_span)):
        if step <= zero_init_steps:
            dphi_dt = torch.zeros_like(x)
        else:
            b = x.size(0)
            x_in = torch.zeros([2 * b, x.size(1), x.size(2)], dtype=x.dtype)
            mu_in = torch.zeros([2 * b, mu.size(1)], dtype=x.dtype)
            t_in = torch.zeros([2 * b], dtype=x.dtype)
            dt_in = torch.zeros([2 * b], dtype=x.dtype)
            cond_in = torch.zeros([2 * b, x.size(1), cond.size(2)], dtype=x.dtype)
            x_in[:b], x_in[b:] = x, x
            mu_in[:b] = mu
            t_in[:b], t_in[b:] = t.unsqueeze(0), t.unsqueeze(0)
            cond_in[:b], cond_in[b:] = cond, cond
            dphi_dt = locdit(x_in, mu_in, t_in, cond_in, dt_in)
            dphi_dt, cfg_dphi_dt = torch.split(dphi_dt, [b, b], dim=0)
            positive_flat, negative_flat = dphi_dt.view(b, -1), cfg_dphi_dt.view(b, -1)
            dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
            squared_norm = torch.sum(negative_flat**2, dim=1, keepdim=True) + 1e-8
            st_star = (dot_product / squared_norm).view(b, *([1] * (len(dphi_dt.shape) - 1)))
            dphi_dt = cfg_dphi_dt * st_star + cfg_value * (dphi_dt - cfg_dphi_dt * st_star)
        x = x - dt * dphi_dt
        t = t - dt
        sol.append(x)
        if step < len(t_span) - 1:
            dt = t - t_span[step + 1]
    return sol[-1]


def voxcpm2_euler(x, t_span, mu, cond, cfg_value):
    """The VoxCPM2 adapter's call."""
    def estimator(x, t, mu, cond):
        return locdit(x, mu, t, cond, torch.zeros_like(t))

    return flow.euler(estimator, x, t_span, (mu, cond), cfg=cfg_value, uncond=(torch.zeros_like(mu), cond),
                      zero_star=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_timesteps", [10, 50])  # 1 and 2 steps without velocity
def test_voxcpm2_locdit_solve(dtype, n_timesteps):
    x, mu, cond = tensors(0, (1, CHANNELS, PATCH), (1, HIDDEN), (1, CHANNELS, PATCH), dtype=dtype)
    t_span = voxcpm2_schedule(n_timesteps, dtype)
    assert torch.equal(voxcpm2_euler(x, t_span, mu, cond, 2.0), voxcpm2_solve(x, t_span, mu, cond, 2.0))


def test_voxcpm2_at_cfg_1_runs_the_conditional_half_alone():
    """cfg_value 1.0: the guidance term is the conditional velocity itself (upstream still runs the batch of two and
    adds back its projection, the same up to rounding)."""
    x, mu, cond = tensors(1, (1, CHANNELS, PATCH), (1, HIDDEN), (1, CHANNELS, PATCH))
    t_span = voxcpm2_schedule(10, torch.float32)
    torch.testing.assert_close(voxcpm2_euler(x, t_span, mu, cond, 1.0), voxcpm2_solve(x, t_span, mu, cond, 1.0))


def s2m_dit(x, prompt_x, x_lens, t, style, mu):
    """A toy IndexTTS-2 S2M DiT: (x, prompt_x, mu [b, C, T], x_lens [1], t [b], style [b, S]) -> velocity [b, C, T],
    zero past x_lens."""
    valid = torch.arange(x.shape[-1]) < x_lens[:, None]
    return valid[:, None] * (torch.tanh(x * 1.1 + prompt_x * 0.4 + mu * 0.3 + style.mean(-1)[:, None, None] * 0.2
                                        + t[:, None, None] * 0.6) - x * 0.05)


def indextts2_solve(z, x_lens, prompt, mu, style, n_timesteps, inference_cfg_rate):
    """BASECFM.inference (from its noise z) and solve_euler."""
    t_span = torch.linspace(0, 1, n_timesteps + 1)
    x = z.clone()
    t = t_span[0]
    sol = []
    prompt_len = prompt.size(-1)
    prompt_x = torch.zeros_like(x)
    prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
    x[..., :prompt_len] = 0
    for step in range(1, len(t_span)):
        dt = t_span[step] - t_span[step - 1]
        if inference_cfg_rate > 0:
            stacked_dphi_dt = s2m_dit(torch.cat([x, x]), torch.cat([prompt_x, torch.zeros_like(prompt_x)]), x_lens,
                                      torch.cat([t.unsqueeze(0), t.unsqueeze(0)]),
                                      torch.cat([style, torch.zeros_like(style)]), torch.cat([mu, torch.zeros_like(mu)]))
            dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
            dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
        else:
            dphi_dt = s2m_dit(x, prompt_x, x_lens, t.unsqueeze(0), style, mu)
        x = x + dt * dphi_dt
        t = t + dt
        sol.append(x)
        x[:, :, :prompt_len] = 0
    return sol[-1]


def indextts2_euler(z, x_lens, prompt, mu, style, n_timesteps, inference_cfg_rate):
    """The IndexTTS-2.5 adapter's call: the prompt's frames start at zero and the estimator gives them no velocity."""
    prompt_len = prompt.size(-1)
    x = z.clone()
    x[..., :prompt_len] = 0
    prompt_x = torch.zeros_like(z)
    prompt_x[..., :prompt_len] = prompt

    def estimator(x, t, prompt_x, style, mu):
        velocity = s2m_dit(x, prompt_x, x_lens, t, style, mu)
        velocity[..., :prompt_len] = 0
        return velocity

    cond = (prompt_x, style, mu)
    return flow.euler(estimator, x, torch.linspace(0, 1, n_timesteps + 1), cond, cfg=1.0 + inference_cfg_rate,
                      uncond=tuple(torch.zeros_like(c) for c in cond))


@pytest.mark.parametrize("inference_cfg_rate", [0.7, 0.5, 0.0])
def test_indextts2_s2m_solve(inference_cfg_rate):
    z, prompt, mu, style = tensors(2, (1, CHANNELS, FRAMES), (1, CHANNELS, PROMPT), (1, CHANNELS, FRAMES), (1, STYLE))
    x_lens = torch.tensor([FRAMES - 2])
    expected = indextts2_solve(z, x_lens, prompt, mu, style, 25, inference_cfg_rate)
    assert torch.equal(indextts2_euler(z, x_lens, prompt, mu, style, 25, inference_cfg_rate), expected)


def test_euler_is_the_written_out_rule_with_guidance_over_one_batch_of_two():
    """x_{k+1} = x_k + (t_{k+1} - t_k) * (cfg * v(x_k, t_k, cond) - (cfg - 1) * v(x_k, t_k, uncond)), the two halves
    in one estimator call; cfg 1 calls the conditional half alone."""
    x0, cond = tensors(3, (2, CHANNELS), (2, CHANNELS))
    t_span = torch.tensor([0.0, 0.3, 0.55, 1.0])
    calls = []

    def velocity(x, t, c):
        calls.append((x.shape[0], t.tolist()))
        return torch.sin(x + c) * t[:, None]

    x = x0
    for i in range(3):
        t = t_span[i].expand(2)
        guided = 2.5 * velocity(x, t, cond) - 1.5 * velocity(x, t, -cond)
        x = x + (t_span[i + 1] - t_span[i]) * guided
    calls.clear()
    torch.testing.assert_close(flow.euler(velocity, x0, t_span, (cond,), cfg=2.5, uncond=(-cond,)), x)
    assert calls == [(4, [t] * 4) for t in t_span[:3].tolist()]
    calls.clear()
    flow.euler(velocity, x0, t_span, (cond,), cfg=1.0, uncond=(-cond,))
    assert [n for n, _ in calls] == [2, 2, 2]


def test_guidance_without_an_unconditional_input_raises():
    x, cond = tensors(4, (1, CHANNELS), (1, CHANNELS))
    with pytest.raises(ValueError, match="uncond"):
        flow.euler(lambda x, t, c: x, x, torch.tensor([0.0, 1.0]), (cond,), cfg=2.0)


def test_the_noise_is_not_written_to():
    x, cond = tensors(5, (1, CHANNELS), (1, CHANNELS))
    before = x.clone()
    flow.euler(lambda x, t, c: x + c, x, torch.tensor([1.0, 0.5, 0.0]), (cond,))
    assert torch.equal(x, before)
