"""An attention override scoped to one module: a Wan attention module's forward run with an override
of core's optimized attention installed for the attention calls that forward makes, and for no
other call. Stand-In appends the reference keys to each block's self-attention this way, Prompt
Relay adds its penalty to each block's text cross-attention.

Installed per model as an object patch on `diffusion_model.blocks.<i>.<module>.forward`
(ModelPatcher.add_object_patch), over what ModelPatcher.get_model_object gives for that name: the
module's own forward, or the object patch another node put there, which then runs inside. The
override another node installed in transformer_options (KJNodes' sage / flash patches write the
same slot) stays in place under it: `call_next` hands each call on to it, or to core's attention
when there is none."""

OVERRIDE = "optimized_attention_override"


def scoped(forward, override_for):
    """`forward` with an attention override installed for the attention calls it makes:
    `override_for(*args, **kwargs)`, called with the forward's own arguments (transformer_options
    apart), gives the override, which is called as `override(func, inner, q, k, v, **kwargs)`: `func`
    is core's attention function, `inner` the override installed before (None for none), the rest
    what core passes to the attention."""

    def patched(*args, transformer_options={}, **kwargs):
        inner = transformer_options.get(OVERRIDE)
        override = override_for(*args, **kwargs)

        def installed(func, *call_args, **call_kwargs):
            return override(func, inner, *call_args, **call_kwargs)

        return forward(*args, transformer_options={**transformer_options, OVERRIDE: installed}, **kwargs)

    return patched


def call_next(func, inner, *args, **kwargs):
    """The attention call handed on: to `inner`, the override installed before, or to core's `func`."""
    if inner is None:
        return func(*args, **kwargs)
    return inner(func, *args, **kwargs)


def patch_blocks(patcher, module, override_for):
    """Object patches on `module` (self_attn, cross_attn) of every block of `patcher`'s Wan trunk: its
    forward `scoped` under `override_for(index)`. Returns the number of blocks."""
    blocks = len(patcher.get_model_object("diffusion_model.blocks"))
    for index in range(blocks):
        name = f"diffusion_model.blocks.{index}.{module}.forward"
        patcher.add_object_patch(name, scoped(patcher.get_model_object(name), override_for(index)))
    return blocks
