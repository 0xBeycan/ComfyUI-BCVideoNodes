"""The scoped attention override (models/common/attention.py) Stand-In and Prompt Relay patch through: an
object patch another node put on the same forward runs inside it, with the override installed; the
override is seen only by the attention calls of the patched module; Stand-In and Prompt Relay patch one
model together, both set while it samples, never as object patches."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("comfy.ldm.wan.model")

from stand_in_fakes import LAYERS, TEXT, TEXT_DIM, forward, lora_blocks, relay, relayed, run, stand_in, tiny_wan  # noqa: E402
from while_sampling_fakes import while_sampling  # noqa: E402


def test_an_object_patch_made_before_runs_inside_with_the_override():
    patcher = tiny_wan()
    name = "diffusion_model.blocks.0.cross_attn.forward"
    original = patcher.get_model_object(name)
    seen = []

    def earlier(*args, transformer_options={}, **kwargs):
        seen.append(stand_in.OVERRIDE in transformer_options)
        return original(*args, transformer_options=transformer_options, **kwargs)

    patcher.add_object_patch(name, earlier)
    patched = relayed(patcher, [(1, 3)], [(0, 3)])
    x, context = torch.randn(1, 18, 24), torch.randn(1, TEXT, 24)
    model = patched.get_model_object("diffusion_model")
    with torch.inference_mode():
        run(patched, lambda: model.blocks[0].cross_attn(x, context, context_img_len=None,
                                                         transformer_options={"cond_or_uncond": [0], relay.GRID: (3, 2, 3)}))
    assert seen == [True]


def test_the_override_reaches_only_the_patched_modules_calls():
    calls = []

    def forward_of_module(x, transformer_options={}):
        override = transformer_options.get(stand_in.OVERRIDE)
        return override(lambda q, k, v, **kwargs: calls.append("core") or q, x, x, x, transformer_options=transformer_options)

    def override_for(*args, **kwargs):
        def override(func, inner, q, k, v, **kw):
            calls.append(("override", inner))
            return stand_in.call_next(func, inner, q, k, v, **kw)
        return override

    patched = stand_in.scoped(forward_of_module, override_for)
    options = {"other": 1}
    patched(torch.zeros(1), transformer_options=options)
    assert calls == [("override", None), "core"]
    assert options == {"other": 1}  # the caller's transformer_options are not written


def test_stand_in_and_prompt_relay_together():
    patcher = tiny_wan()
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(2, 16, 3, 4, 6, generator=generator)
    timestep, context = torch.full((2,), 500.0), torch.randn(2, TEXT, TEXT_DIM, generator=generator)
    latent = torch.randn(1, 16, 1, 4, 4, generator=generator)
    with_stand_in = stand_in.apply(patcher, latent, lora_blocks(), 1.0)
    both = relayed(with_stand_in, [(1, 3), (3, 5)], [(0, 2), (2, 3)])
    assert len(while_sampling.replacements(both)) == 2 * LAYERS and len(while_sampling.replacements(with_stand_in)) == LAYERS
    assert not both.object_patches
    with torch.inference_mode():
        alone = run(with_stand_in, lambda: forward(with_stand_in, x, timestep, context, [0, 1]))
        out = run(both, lambda: forward(both, x, timestep, context, [0, 1]))
    assert torch.allclose(out[1], alone[1], atol=1e-6)  # the uncond pass: Stand-In only
    assert not torch.allclose(out[0], alone[0], atol=1e-4)  # the cond pass: Prompt Relay on top
