# Derived from kandinskylab/kandinsky-video-sr (commit 2c9f25d), comfyui/kandinsky6_vsr/checkpoint_keys.py,
# Apache-2.0 (models/kandinsky6_vsr/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""The SR DiT file's Diffusers tensor names mapped to the names of core's Kandinsky 5 layers the DiT is
built from (dit.py): the time embedding's and the feed-forward's linears (the official ComfyUI port's
native_dit_state). The latent upscaler and the KVAE files load under their own names."""

# (Diffusers, native) name parts, replaced in this order
DIT_RENAMES = (
    ("time_embeddings.timestep_embedder.linear_1.", "time_embeddings.in_layer."),
    ("time_embeddings.timestep_embedder.linear_2.", "time_embeddings.out_layer."),
    (".feed_forward.net.0.proj.", ".feed_forward.in_layer."),
    (".feed_forward.net.2.", ".feed_forward.out_layer."),
)


def native_dit_state(state_dict):
    """`state_dict` under the native names: the same tensors (no copy, dtype and device kept), every
    name part of DIT_RENAMES replaced. Two names that land on one raise."""
    result = {}
    for original, tensor in state_dict.items():
        name = original
        for source, target in DIT_RENAMES:
            name = name.replace(source, target)
        if name in result:
            raise ValueError(f"two SR DiT tensors map to {name}; the file is not a Kandinsky 6.0 VSR DiT.")
        result[name] = tensor
    return result
