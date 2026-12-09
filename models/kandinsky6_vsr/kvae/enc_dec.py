# Copyright (c) 2026 kandinskylab
"""The cached causal KVAE encoder and decoder, vendored from kandinskylab's Kandinsky 6.0 video-sr
(commit 2c9f25d, src/kandinsky_sr/core/components/video_kvae/cached_enc_dec.py, MIT: LICENSE in the
package folder), reduced to the released KVAE's configuration (layers.py): no attention, no time
embedding, no pre-end output. Every segment runs through the modules with the per-layer cache of
the frames before it (model.py)."""
import math

import torch
import torch.nn as nn

from .layers import (CachedCausalConv3d, CachedCausalResnetBlock3D, CachedPXSDownsample, CachedPXSUpsample,
                     Normalize3D, RMSNorm)


class CachedEncoder3D(nn.Module):
    def __init__(self, *, ch=128, ch_mult=(1, 2, 4, 8), num_res_blocks, in_channels, z_channels, double_z=True,
                 padding_mode=None, temporal_compress_times=4, fix_pxs=False, temporal_compress_start_level=0,
                 **ignore_kwargs):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks

        temporal_compress_level = int(math.log2(temporal_compress_times)) + temporal_compress_start_level
        in_ch_mult = (ch_mult[0],) + tuple(ch_mult)
        self.conv_in = CachedCausalConv3d(chan_in=in_channels, chan_out=round(in_ch_mult[0] * ch), kernel_size=3,
                                          padding_mode=padding_mode)

        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            block_in = round(ch * in_ch_mult[i_level])
            block_out = round(ch * ch_mult[i_level])
            if i_level > 0:
                block_in *= 2  # downsample version 2 doubles the channels
            for _ in range(self.num_res_blocks):
                block.append(CachedCausalResnetBlock3D(in_channels=block_in, out_channels=block_out,
                                                       normalization=RMSNorm, padding_mode=padding_mode))
                block_in = block_out
            down = nn.Module()
            down.block = block
            if i_level != self.num_resolutions - 1:
                down.downsample = CachedPXSDownsample(
                    block_in, compress_time=temporal_compress_start_level <= i_level < temporal_compress_level,
                    fixed_stride=fix_pxs, padding_mode=padding_mode)
            self.down.append(down)

        # a ModuleDict (the same checkpoint keys, mid.block_1.*) rather than a bare Module with
        # attributes, so a type checker sees its members as modules
        self.mid = nn.ModuleDict({
            'block_1': CachedCausalResnetBlock3D(in_channels=block_in, out_channels=block_in,
                                                 normalization=RMSNorm, padding_mode=padding_mode),
            'block_2': CachedCausalResnetBlock3D(in_channels=block_in, out_channels=block_in,
                                                 normalization=RMSNorm, padding_mode=padding_mode)})
        self.norm_out = RMSNorm(block_in)
        self.conv_out = CachedCausalConv3d(chan_in=block_in, chan_out=2 * z_channels if double_z else z_channels,
                                           kernel_size=3, padding_mode=padding_mode)

    def forward(self, x, cache_dict):
        h = self.conv_in(x, cache=cache_dict['conv_in'])
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h, layer_cache=cache_dict[i_level][i_block])  # ty: ignore[not-callable, not-subscriptable]  a ModuleList item is typed Module and its attributes Tensor | Module; down[i].block is the ModuleList of resnet blocks __init__ sets
            if i_level != self.num_resolutions - 1:
                h = self.down[i_level].downsample(h, cache=cache_dict[i_level]['down'])  # ty: ignore[not-callable]  a ModuleList item's attributes are typed Tensor | Module; down[i].downsample is the CachedPXSDownsample __init__ sets

        h = self.mid['block_1'](h, layer_cache=cache_dict['mid_1'])
        h = self.mid['block_2'](h, layer_cache=cache_dict['mid_2'])

        h = self.norm_out(h, cache=cache_dict['norm_out'])
        h = h * torch.sigmoid(h)  # the official nonlinearity
        return self.conv_out(h, cache=cache_dict['conv_out'])


class CachedDecoder3D(nn.Module):
    def __init__(self, ch=128, out_ch=None, ch_mult=(1, 2, 4, 8), num_res_blocks=2, z_channels=16, padding_mode=None,
                 temporal_compress_times=4, temporal_compress_start_level=0, **kwargs):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks

        temporal_compress_level = int(math.log2(temporal_compress_times)) + temporal_compress_start_level
        zq_ch = z_channels
        block_in = round(ch * ch_mult[self.num_resolutions - 1])

        self.conv_in = CachedCausalConv3d(chan_in=z_channels, chan_out=block_in, kernel_size=3, padding_mode=padding_mode)

        # a ModuleDict (the same checkpoint keys, mid.block_1.*) rather than a bare Module with
        # attributes, so a type checker sees its members as modules
        self.mid = nn.ModuleDict({
            'block_1': CachedCausalResnetBlock3D(in_channels=block_in, out_channels=block_in, zq_ch=zq_ch,
                                                 normalization=Normalize3D, padding_mode=padding_mode),
            'block_2': CachedCausalResnetBlock3D(in_channels=block_in, out_channels=block_in, zq_ch=zq_ch,
                                                 normalization=Normalize3D, padding_mode=padding_mode)})

        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            block_out = round(ch * ch_mult[i_level])
            for _ in range(self.num_res_blocks + 1):
                block.append(CachedCausalResnetBlock3D(in_channels=block_in, out_channels=block_out, zq_ch=zq_ch,
                                                       normalization=Normalize3D, padding_mode=padding_mode))
                block_in = block_out
            up = nn.Module()
            up.block = block
            if i_level != 0:
                compress_time = (self.num_resolutions - temporal_compress_start_level > i_level
                                 >= self.num_resolutions - temporal_compress_level)
                up.upsample = CachedPXSUpsample(block_in, compress_time=compress_time, padding_mode=padding_mode)
            self.up.insert(0, up)

        self.norm_out = Normalize3D(block_in, zq_ch)
        self.conv_out = CachedCausalConv3d(chan_in=block_in, chan_out=out_ch, kernel_size=3, padding_mode=padding_mode)

    def forward(self, z, cache_dict):
        zq = z
        h = self.conv_in(z, cache_dict['conv_in'])

        h = self.mid['block_1'](h, layer_cache=cache_dict['mid_1'], zq=zq)
        h = self.mid['block_2'](h, layer_cache=cache_dict['mid_2'], zq=zq)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, layer_cache=cache_dict[i_level][i_block], zq=zq)  # ty: ignore[not-callable, not-subscriptable]  a ModuleList item is typed Module and its attributes Tensor | Module; up[i].block is the ModuleList of resnet blocks __init__ sets
            if i_level != 0:
                h = self.up[i_level].upsample(h, cache_dict[i_level]['up'])  # ty: ignore[not-callable]  a ModuleList item's attributes are typed Tensor | Module; up[i].upsample is the CachedPXSUpsample __init__ sets

        h = self.norm_out(h, zq, cache_dict['norm_out'])
        h = h * torch.sigmoid(h)  # the official nonlinearity
        return self.conv_out(h, cache_dict['conv_out'])
