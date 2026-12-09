# Copyright (c) 2026 kandinskylab
"""The cached causal KVAE of Kandinsky 6.0 VSR 2.0, vendored from kandinskylab's video-sr (commit
2c9f25d, src/kandinsky_sr/core/components/video_kvae/cached_model.py, MIT: LICENSE in the package
folder), reduced to inference: the encoder returns the regularizer's mode (the mean half of its
channels, which is all DiagonalGaussianRegularizer(sample=False) gives), no training checkpoint
format. Changed: encode reads each segment through a function instead of slicing one whole
normalized clip, and decode yields each segment instead of concatenating them, so the pipeline never
holds the clip as floats on the device; the segments and their caches are the official's.

Pixels are 0..255 (normalize_data: x / 128 - 1, denormalize_data: (x + 1) * 128); the latent is
unscaled (the pipeline applies the scaling factor)."""
import torch
import torch.nn as nn

from .enc_dec import CachedDecoder3D, CachedEncoder3D

# the official encode's segment length: the first segment seg_len + 1 frames, then seg_len
ENCODE_SEGMENT = 16
# decode_segment value that runs the official decode's segments (decode_segments)
OFFICIAL_DECODE_SEGMENT = 4


def encode_segments(frames, seg_len=ENCODE_SEGMENT):
    """The pixel frames of each encode segment, as the official encode splits `frames`: seg_len + 1,
    then seg_len, the last one cut to what is left."""
    split_list = [seg_len + 1]
    left = frames - (seg_len + 1)
    while left > 0:
        split_list.append(seg_len)
        left -= seg_len
    split_list[-1] += left
    return split_list


def decode_segments(latent_frames, per_segment):
    """The latent frames of each decode segment: OFFICIAL_DECODE_SEGMENT (4) the official decode's
    own split (split_list None: the first segment 5 frames, then 4, the rest last); 1 or 2 that many
    frames each, the rest last (`split_list=[4 * n] * ...` in the official's pixel units: the
    segments the decode memory was measured with)."""
    if per_segment == OFFICIAL_DECODE_SEGMENT:
        if latent_frames == 1:
            return [1]
        split_list = [per_segment] * ((latent_frames - 1) // per_segment)
        if (latent_frames - 1) % per_segment:
            split_list.append((latent_frames - 1) % per_segment)
        split_list[0] += 1
        return split_list
    if per_segment not in (1, 2):
        raise ValueError(f"decode segments of {per_segment} latent frames are not supported; use 1, 2 or 4.")
    return [per_segment] * (latent_frames // per_segment) + ([latent_frames % per_segment] if latent_frames % per_segment else [])


class KVAE(nn.Module):
    def __init__(self, encoder_params, decoder_params):
        super().__init__()
        self.conf = {'enc': dict(encoder_params), 'dec': dict(decoder_params)}
        self.encoder = CachedEncoder3D(**encoder_params)
        self.decoder = CachedDecoder3D(**decoder_params)

    @staticmethod
    def normalize_data(data):
        return data / 128 - 1.0

    @staticmethod
    def denormalize_data(data):
        return (data + 1) * 128

    def make_empty_cache(self, block):
        """Empty causal-convolution and normalization caches for 'enc' or 'dec'."""
        def make_dict(name, p=None):
            if name == 'conv':
                return {'padding': None}
            layer, module = name.split('_')
            if layer == 'norm':
                if module == 'enc':
                    return {'mean': None, 'var': None}
                return {'norm': make_dict('norm_enc'), 'add_conv': make_dict('conv')}
            if layer == 'resblock':
                return {'norm1': make_dict(f'norm_{module}'), 'norm2': make_dict(f'norm_{module}'),
                        'conv1': make_dict('conv'), 'conv2': make_dict('conv'), 'conv_shortcut': make_dict('conv')}
            assert p is not None  # every level's make_dict call passes its resnet block count
            out_dict = {'down': [make_dict('conv'), make_dict('conv')], 'up': make_dict('conv')}
            for i in range(p):
                out_dict[i] = make_dict(f'resblock_{module}')
            return out_dict

        cache = {'conv_in': make_dict('conv'), 'mid_1': make_dict(f'resblock_{block}'),
                 'mid_2': make_dict(f'resblock_{block}'), 'norm_out': make_dict(f'norm_{block}'),
                 'conv_out': make_dict('conv')}
        for i in range(len(self.conf[block].get("ch_mult", [1, 2, 4, 8]))):
            cache[i] = make_dict(f'{i}_block', p=self.conf[block]["num_res_blocks"] + 1)
        return cache

    def encode(self, segment, frames, latent_device=None):
        """The latent [B, z, T', h, w] of a `frames`-frame clip, encoded in the official segments
        (encode_segments) with one cache: segment(start, stop) gives frames start..stop as the encoder
        takes them, [B, C, stop - start, H, W] normalized (normalize_data) in the module's dtype on its
        device. The latent is gathered on `latent_device` (default: the module's)."""
        cache = self.make_empty_cache('enc')
        latent, at = None, 0
        start = 0
        for size in encode_segments(frames):
            moments = self.encoder(segment(start, start + size), cache)
            mode = torch.chunk(moments, 2, dim=1)[0]
            if latent is None:
                length = 1 + (frames - 1) // self.conf['enc']['temporal_compress_times']
                latent = torch.empty((*mode.shape[:2], length, *mode.shape[3:]), dtype=mode.dtype,
                                     device=latent_device or mode.device)
            latent[:, :, at:at + mode.shape[2]] = mode
            at += mode.shape[2]
            start += size
        assert latent is not None  # encode_segments gives at least one segment
        return latent[:, :, :at]

    def decode(self, z, per_segment):
        """Yields the decoded segments of the unscaled latent z [B, z, T', h, w] in order, each
        [B, C, t, H, W] in the normalized range, decoded with one cache in the segments of
        decode_segments(T', per_segment)."""
        cache = self.make_empty_cache('dec')
        for chunk in torch.split(z, decode_segments(z.shape[2], per_segment), dim=2):
            yield self.decoder(chunk, cache)
