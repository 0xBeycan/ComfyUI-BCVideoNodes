# Copyright (c) 2026 kandinskylab
"""The cached causal KVAE layers, vendored from kandinskylab's Kandinsky 6.0 video-sr (commit 2c9f25d,
src/kandinsky_sr/core/components/video_kvae/{cached_layers,layers,utils}.py, MIT: LICENSE in the
package folder), reduced to what the released Kandinsky 6.0 VSR 2.0 KVAE runs: RMS norms
(norm_type rms_norm), downsample version 2 with a fixed stride, no add_conv, no attention. Changed:
einops' rearrange written as the permute and reshape it performs; the torch.cuda.empty_cache calls
the official resnet block makes on 17-frame 1080-high segments dropped (the SR decode never feeds
those). The math is the official's, op for op."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def cast_tuple(t, length=1):
    return t if isinstance(t, tuple) else ((t,) * length)


class SafeConv3d(nn.Conv3d):
    """nn.Conv3d that runs an input of over 2e9 elements in temporal chunks (their halo kept)."""

    def forward(self, input, write_to=None):  # `input`: nn.Conv3d.forward's name, so its keyword calls still work
        memory_count = input.numel() / (10 ** 9)
        if memory_count > 2:
            kernel_size = self.kernel_size[0]
            part_num = math.ceil(memory_count / 2)
            input_chunks = torch.chunk(input, part_num, dim=2)  # NCTHW

            if any(ch.size(2) < kernel_size for ch in input_chunks) and kernel_size > 1:
                assert input_chunks[0].numel() * (kernel_size / input_chunks[0].size(2)) < (2 * 10 ** 9), 'frames are too big for Conv3d'

                t_stride, output = self.stride[0], []
                for i in range(0, input.size(2) - kernel_size + 1, t_stride):
                    output.append(super().forward(input[:, :, i:i + kernel_size]))
                return torch.cat(output, dim=2)

            if write_to is None:
                output = []
                for i, chunk in enumerate(input_chunks):
                    if i == 0 or kernel_size == 1:
                        z = torch.clone(chunk)
                    else:
                        z = torch.cat([z[:, :, -kernel_size + 1:], chunk], dim=2)
                    output.append(super().forward(z))
                return torch.cat(output, dim=2)
            time_offset = 0
            for i, chunk in enumerate(input_chunks):
                if i == 0 or kernel_size == 1:
                    z = torch.clone(chunk)
                else:
                    z = torch.cat([z[:, :, -kernel_size + 1:], chunk], dim=2)
                z_time = z.size(2) - (kernel_size - 1)
                write_to[:, :, time_offset:time_offset + z_time] = super().forward(z)
                time_offset += z_time
            return write_to
        if write_to is None:
            return super().forward(input)
        write_to[...] = super().forward(input)
        return write_to


class RMSNorm(nn.Module):
    """The KVAE's RMS norm over the channels (the official WanRMS_norm, no bias); the extra arguments
    the cached blocks pass (zq_ch, add_conv, cache) are ignored, as the official's are."""

    def __init__(self, in_channels, *args, **kwargs):
        super().__init__()
        self.scale = in_channels ** 0.5
        self.gamma = nn.Parameter(torch.ones((in_channels, 1, 1, 1)))
        self.bias = 0.0

    def forward(self, x, *args, **kwargs):
        return F.normalize(x, dim=1) * self.scale * self.gamma + self.bias


class CachedCausalConv3d(nn.Module):
    """Causal 3D convolution over segments: the frames the kernel reaches back to are kept in the
    segment cache (the first segment pads with its first frame), H and W padded by padding_mode."""

    def __init__(self, chan_in, chan_out, kernel_size, stride=(1, 1, 1), dilation=(1, 1, 1), padding_mode=None, **kwargs):
        super().__init__()
        kernel_size = cast_tuple(kernel_size, 3)
        time_kernel_size, height_kernel_size, width_kernel_size = kernel_size
        assert (height_kernel_size % 2) and (width_kernel_size % 2)
        self.height_pad = height_kernel_size // 2
        self.width_pad = width_kernel_size // 2
        self.time_pad = time_kernel_size - 1
        self.time_kernel_size = time_kernel_size
        self.stride = stride
        self.conv = SafeConv3d(chan_in, chan_out, kernel_size, stride=stride, dilation=dilation, **kwargs)
        self.padding_mode = padding_mode

    def forward(self, input_, cache, fixed_stride=False):
        t_stride = self.stride[0]
        padding_3d = (self.height_pad, self.height_pad, self.width_pad, self.width_pad, 0, 0)
        input_parallel = F.pad(input_, padding_3d,
                               mode="constant" if self.padding_mode == 'zeros' else (self.padding_mode or 'replicate'),
                               value=0 if self.padding_mode in ['constant', 'zeros'] else None)

        if cache['padding'] is None:
            first_frame = input_parallel[:, :, :1]
            time_pad_shape = [i for i in first_frame.shape]
            time_pad_shape[2] = self.time_pad
            padding = first_frame.expand(time_pad_shape)
        else:
            padding = cache['padding']

        out_size = [i for i in input_.shape]
        out_size[1] = self.conv.out_channels
        if t_stride == 2:
            out_size[2] = (input_.size(2) + 1) // 2
        output = torch.empty(tuple(out_size), dtype=input_.dtype, device=input_.device)

        offset_out = math.ceil(padding.size(2) / t_stride)  # forward on `padding_poisoned` takes exactly this range
        offset_in = offset_out * t_stride - padding.size(2)  # so forward on `input_parallel` starts at this index

        if offset_out > 0:
            padding_poisoned = torch.cat([padding, input_parallel[:, :, :offset_in + self.time_kernel_size - t_stride]], dim=2)
            output[:, :, :offset_out] = self.conv(padding_poisoned)

        if offset_out < output.size(2):
            output[:, :, offset_out:] = self.conv(input_parallel[:, :, offset_in:])

        if t_stride == 2 and not fixed_stride and cache['padding'] is not None:
            expected_pad_size = padding.size(2) - 1
            offset_out = math.ceil(expected_pad_size / t_stride)
            offset_in = offset_out * t_stride - expected_pad_size

        # exact formula, doesn't depend on the size of the segments
        pad_offset = offset_in + t_stride * math.trunc((input_parallel.size(2) - offset_in - self.time_kernel_size) / t_stride) + t_stride

        # this condition is executed only for old models
        if t_stride == 2 and not fixed_stride:
            pad_offset -= 1

        if pad_offset < 0:  # small segments (inference on high resolution videos)
            cache['padding'] = torch.cat([padding[:, :, pad_offset:], input_parallel], dim=2)
        else:
            cache['padding'] = torch.clone(input_parallel[:, :, pad_offset:])

        return output


class CachedCausalResnetBlock3D(nn.Module):
    """norm -> SiLU -> causal conv, twice, plus the input (a 1x1x1 conv when the width changes); the
    decoder's norms are modulated by the latent zq."""

    def __init__(self, *, in_channels, out_channels=None, zq_ch=None, normalization=RMSNorm, padding_mode=None):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = normalization(in_channels, zq_ch=zq_ch, add_conv=False)
        self.conv1 = CachedCausalConv3d(chan_in=in_channels, chan_out=out_channels, kernel_size=3, padding_mode=padding_mode)
        self.norm2 = normalization(out_channels, zq_ch=zq_ch, add_conv=False)
        self.conv2 = CachedCausalConv3d(chan_in=out_channels, chan_out=out_channels, kernel_size=3, padding_mode=padding_mode)
        if self.in_channels != self.out_channels:
            self.nin_shortcut = SafeConv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x, layer_cache, zq=None):
        h = x
        if zq is None:
            h = self.norm1(h, cache=layer_cache['norm1'])
        else:
            h = self.norm1(h, zq, cache=layer_cache['norm1'])
        h = F.silu(h, inplace=True)
        h = self.conv1(h, cache=layer_cache['conv1'])

        if zq is None:
            h = self.norm2(h, cache=layer_cache['norm2'])
        else:
            h = self.norm2(h, zq, cache=layer_cache['norm2'])
        h = F.silu(h, inplace=True)
        h = self.conv2(h, cache=layer_cache['conv2'])

        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class CachedPXSDownsample(nn.Module):
    """Spatial 2x downsample (pixel-unshuffle mean + strided conv), and with compress_time a temporal
    2x one (average pool + two causal convs, downsample version 2); the channels double."""

    def __init__(self, in_channels, compress_time, factor=2, fixed_stride=False, padding_mode=None):
        super().__init__()
        self.temporal_compress = compress_time
        self.fixed_stride = fixed_stride
        self.factor = factor
        self.unshuffle = nn.PixelUnshuffle(self.factor)
        out_channels = in_channels * 2

        self.spatial_conv = SafeConv3d(in_channels, out_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2),
                                       padding=(0, 1, 1), padding_mode=padding_mode or 'reflect')
        if self.temporal_compress:
            self.temporal_conv = nn.Sequential(
                CachedCausalConv3d(out_channels, out_channels, kernel_size=(2, 1, 1), stride=(1, 1, 1),
                                   dilation=(1, 1, 1), padding_mode=padding_mode),
                CachedCausalConv3d(out_channels, out_channels, kernel_size=(2, 1, 1), stride=(2, 1, 1),
                                   dilation=(1, 1, 1), padding_mode=padding_mode))
        self.linear = nn.Conv3d(out_channels, out_channels, kernel_size=1, stride=1)

    def spatial_downsample(self, input_):
        # pixel-unshuffle part: 'b c t h w -> (b t) c h w', mean over the factor, back
        b, c, t, h, w = input_.shape
        pxs_input = input_.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        pxs_interm = self.unshuffle(pxs_input)
        bt, cu, hu, wu = pxs_interm.shape
        pxs_out = torch.mean(pxs_interm.view(bt, cu // self.factor, self.factor, hu, wu), dim=2)
        pxs_out = pxs_out.reshape(b, t, *pxs_out.shape[1:]).permute(0, 2, 1, 3, 4)
        # strided 3D convolution part
        return self.spatial_conv(input_) + pxs_out

    def temporal_downsample(self, input_, cache):
        # interpolation part: 'b c t h w -> (b h w) c t'
        b, c, t, h, w = input_.shape
        permuted = input_.permute(0, 3, 4, 1, 2).reshape(b * h * w, c, t)
        if cache[0]['padding'] is None:
            first, rest = permuted[..., :1], permuted[..., 1:]
            if rest.size(-1) > 0:
                full_interp = torch.cat([first, F.avg_pool1d(rest, kernel_size=2, stride=2)], dim=-1)
            else:
                full_interp = first
        else:
            full_interp = F.avg_pool1d(permuted, kernel_size=2, stride=2)
        full_interp = full_interp.reshape(b, h, w, c, full_interp.shape[-1]).permute(0, 3, 4, 1, 2)

        # convolution part
        conv_out = self.temporal_conv[0](input_, cache[0], fixed_stride=self.fixed_stride)
        conv_out = self.temporal_conv[1](conv_out, cache[1], fixed_stride=self.fixed_stride)
        return conv_out + full_interp

    def forward(self, x, cache):
        out = self.spatial_downsample(x)
        if self.temporal_compress:
            out = self.temporal_downsample(out, cache=cache)
        return self.linear(out)


class CachedSpatialNorm3D(nn.Module):
    """The decoder's norm, modulated by the latent: norm(f) * conv_y(zq) + conv_b(zq), zq resized
    (nearest) to f; on the first segment the first frame's zq is resized on its own."""

    def __init__(self, f_channels, zq_channels, normalization=RMSNorm):
        super().__init__()
        self.norm_layer = normalization(f_channels)
        self.conv_y = SafeConv3d(zq_channels, f_channels, kernel_size=1)
        self.conv_b = SafeConv3d(zq_channels, f_channels, kernel_size=1)

    def forward(self, f, zq, cache):
        if cache['norm']['mean'] is None and cache['norm']['var'] is None:
            f_first, f_rest = f[:, :, :1], f[:, :, 1:]
            f_first_size, f_rest_size = f_first.shape[-3:], f_rest.shape[-3:]
            zq_first, zq_rest = zq[:, :, :1], zq[:, :, 1:]
            zq_first = F.interpolate(zq_first, size=f_first_size, mode="nearest")
            if zq.size(2) > 1:
                zq_rest = torch.cat([F.interpolate(split, size=f_rest_size, mode="nearest")
                                     for split in torch.split(zq_rest, 32, dim=1)], dim=1)
                zq = torch.cat([zq_first, zq_rest], dim=2)
            else:
                zq = zq_first
        else:
            f_size = f.shape[-3:]
            zq = torch.cat([F.interpolate(split, size=f_size, mode="nearest") for split in torch.split(zq, 32, dim=1)],
                           dim=1)

        norm_f = self.norm_layer(f, cache['norm'])
        norm_f.mul_(self.conv_y(zq))
        norm_f.add_(self.conv_b(zq))

        if cache['norm']['mean'] is None and cache['norm']['var'] is None:
            cache['norm']['mean'] = 1
            cache['norm']['var'] = 1
        return norm_f


def Normalize3D(in_channels, zq_ch, add_conv=False):
    return CachedSpatialNorm3D(in_channels, zq_ch)


class CachedPXSUpsample(nn.Module):
    """Temporal 2x upsample (frame repeat + causal conv) when compress_time, then spatial 2x (nearest +
    conv residual) and a 1x1x1 conv."""

    def __init__(self, in_channels, compress_time, factor=2, padding_mode=None):
        super().__init__()
        self.temporal_compress = compress_time
        self.factor = factor
        self.spatial_conv = SafeConv3d(in_channels, in_channels, kernel_size=(1, 3, 3), stride=(1, 1, 1),
                                       padding=(0, 1, 1), padding_mode=padding_mode or 'reflect')
        if self.temporal_compress:
            self.temporal_conv = CachedCausalConv3d(in_channels, in_channels, kernel_size=(3, 1, 1), stride=(1, 1, 1),
                                                    dilation=(1, 1, 1), padding_mode=padding_mode)
        self.linear = SafeConv3d(in_channels, in_channels, kernel_size=1, stride=1)

    def spatial_upsample(self, input_):
        input_interp = F.interpolate(input_, scale_factor=(1, 2, 2), mode='nearest')
        input_interp.add_(self.spatial_conv(input_interp, write_to=torch.empty_like(input_interp)))
        return input_interp

    def temporal_upsample(self, input_, cache):
        repeated = input_.repeat_interleave(2, dim=2)
        tail = repeated[..., 1:, :, :] if cache['padding'] is None else repeated
        return self.temporal_conv(tail, cache) + tail

    def forward(self, x, cache):
        if self.temporal_compress:
            x = self.temporal_upsample(x, cache)
        s_out = self.spatial_upsample(x)
        return self.linear(s_out, write_to=torch.empty_like(s_out))
