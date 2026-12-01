# Copyright (c) 2026 kandinskylab
"""The latent upscaler of Kandinsky 6.0 VSR 2.0: one scale's entry of the official cascaded
MultiScaleUpsampler, vendored from kandinskylab's video-sr (commit 2c9f25d,
src/kandinsky_sr/core/components/latent_upscaler/model/{multi_scale_model,x2_branch}.py, MIT:
LICENSE in the package folder), reduced to the path its file runs:

- x4 (forward(entry="x4")): input_proj -> pre_blocks -> upsample_1 -> mid_blocks -> upsample_2 ->
  post_blocks -> output_proj;
- x2 (forward(entry="x2"), x2_tail_mode private_full with the pxs_residual finisher):
  mid_input_proj -> x2_branch.adapter -> x2_branch.finisher -> x2_branch.mid_blocks ->
  x2_branch.upsample -> x2_branch.blocks -> x2_branch.output_proj.

Every norm is modulated by the input latent zq. Only the modules of the module's own entry are
built; the tensors a file may hold for the rest of the bank entry are left out (UNUSED): the x4
path's and the 2x training head (mid_output_head) in an older, untrimmed x2 file, the training head
in the x4 file. The released configuration is the only one supported
(config.latent_upscaler_config checks it)."""
from torch import nn

from .blocks import OutputHead, PXSv2Upsample, TemporalReplicateConv3d, X2Finisher, residual_stack, run_stack

# the tensors of each scale's file that its entry never reads, by prefix
UNUSED = {
    "x4": ("mid_output_head.",),
    "x2": ("input_proj.", "pre_blocks.", "upsample_1.", "mid_blocks.", "mid_output_head.", "upsample_2.",
           "post_blocks.", "output_proj."),
}


def temporal_radius(module):
    """The latent frames on either side that an output frame of `module` depends on (the pack's
    addition): every 3x3x3 convolution pads, and reads, `temporal_pad` frames on each side, and they
    all lie on the one path (the residual shortcuts are 1x1x1, the upsamples, the norms and their
    modulation 1 frame deep), so the radius is their sum. A piece of the sequence run with this many
    frames of context on either side gives the whole-sequence call's result on the piece."""
    radius = 0
    for layer in module.modules():
        if isinstance(layer, TemporalReplicateConv3d):
            radius += layer.temporal_pad
        elif isinstance(layer, nn.Conv3d) and layer.kernel_size[0] != 1:
            raise ValueError(f"{type(layer).__name__} with a temporal kernel {layer.kernel_size[0]}: the latent "
                             f"upscaler's temporal radius is not known for it.")
    return radius


class X2Branch(nn.Module):
    def __init__(self, config, w1, w2, w3, zq_dim):
        super().__init__()
        expand, padding = config["expand_ratio"], config["upsample_padding_mode"]
        self.adapter = residual_stack(config["x2_adapter_blocks"], w1, zq_dim, expand)
        self.finisher = X2Finisher(w1, padding)
        self.mid_blocks = residual_stack(config["num_mid_blocks"], w2, zq_dim, expand, w1 if w1 != w2 else None)
        self.upsample = PXSv2Upsample(w2, padding)
        self.blocks = residual_stack(config["num_post_blocks"], w3, zq_dim, expand, w2 if w2 != w3 else None)
        self.output_proj = OutputHead(w3, config["in_channels"], zq_dim)


class LatentUpscaler(nn.Module):
    """One entry ("x2" or "x4") of the released upscaler: forward(z) -> z upscaled `scale` times in H and
    W, z [B, C, T, h, w] the scaled latent (it is its own zq)."""

    def __init__(self, config, entry):
        super().__init__()
        if entry not in UNUSED:
            raise ValueError(f"latent upscaler entry must be one of {', '.join(UNUSED)}; got {entry!r}.")
        self.entry = entry
        self.scale = int(entry[1:])
        in_channels, zq_dim = config["in_channels"], config["in_channels"]
        w1, w2, w3 = config.get("stage_channels") or (config["hidden_channels"],) * 3
        expand, padding = config["expand_ratio"], config["upsample_padding_mode"]
        if entry == "x4":
            self.input_proj = nn.Sequential(TemporalReplicateConv3d(in_channels, w1, kernel_size=3, padding=1))
            self.pre_blocks = residual_stack(config["num_pre_blocks"], w1, zq_dim, expand)
            self.upsample_1 = PXSv2Upsample(w1, padding)
            self.mid_blocks = residual_stack(config["num_mid_blocks"], w2, zq_dim, expand, w1 if w1 != w2 else None)
            self.upsample_2 = PXSv2Upsample(w2, padding)
            self.post_blocks = residual_stack(config["num_post_blocks"], w3, zq_dim, expand, w2 if w2 != w3 else None)
            self.output_proj = OutputHead(w3, in_channels, zq_dim)
        else:
            self.mid_input_proj = nn.Sequential(TemporalReplicateConv3d(in_channels, config["hidden_channels"],
                                                                        kernel_size=3, padding=1))
            self.x2_branch = X2Branch(config, w1, w2, w3, zq_dim)

    def forward(self, z):
        zq = z
        if self.entry == "x4":
            x = self.upsample_1(run_stack(self.pre_blocks, self.input_proj(z), zq))
            x = self.upsample_2(run_stack(self.mid_blocks, x, zq))
            return self.output_proj(run_stack(self.post_blocks, x, zq), zq)
        branch = self.x2_branch
        x = run_stack(branch.adapter, self.mid_input_proj(z), zq)
        x = run_stack(branch.mid_blocks, branch.finisher(x), zq)
        x = run_stack(branch.blocks, branch.upsample(x), zq)
        return branch.output_proj(x, zq)
