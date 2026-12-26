# Derived from OpenImagingLab/FlashVSR_Plus (commit b515ffc): inference/decoders/tiny_model.py (TAEHV's decoder,
# its identity deepening, PixelShuffle3d, MemBlock, TGrow, _apply_parallel_chunk and the serial executor of
# apply_model_with_memblocks) and inference/decoders/tiny.py (_decode_chunks), Apache-2.0
# (models/flashvsr_plus/LICENSE-APACHE).
# Modified: ported onto this pack's layers.
"""FlashVSR+'s TCDecoder: a widened tiny video decoder (TAEHV) that reads the latents together with the upscaled
frames (pixel-unshuffled 4x8x8 into 768 extra channels) and carries a per-block memory of the frame before from
call to call, so a clip decodes chunk by chunk with the result of one whole decode. The module and its parameter
names are the official checkpoint's (the decoder Sequential with an IdentityConv2d + ReLU after every ReLU).

A call runs its frames either all at once through each block (parallel: fast, VRAM grows with the frames) or one
frame at a time through the whole network (serial: VRAM of one frame), with the same result and the same memory
carried on, so the two can follow each other within a clip."""
from collections import deque

import torch

CHANNELS = (512, 256, 128, 128)
LATENT_CHANNELS = 16 + 3 * 4 * 8 * 8  # the latents and the unshuffled frames
TRIM = 3  # the first call's leading frames that belong to the padded first group


def _conv(n_in, n_out, bias=True):
    return torch.nn.Conv2d(n_in, n_out, 3, padding=1, bias=bias)


class Clamp(torch.nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class MemBlock(torch.nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = torch.nn.Sequential(_conv(n_in * 2, n_out), torch.nn.ReLU(), _conv(n_out, n_out), torch.nn.ReLU(),
                                        _conv(n_out, n_out))
        self.skip = torch.nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else torch.nn.Identity()
        self.act = torch.nn.ReLU()

    def forward(self, x, past):
        return self.act(self.conv(torch.cat((x, past), 1)) + self.skip(x))


class TGrow(torch.nn.Module):
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = torch.nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x):
        _, channels, height, width = x.shape
        return self.conv(x).reshape(-1, channels, height, width)


def _deepened(layers):
    """`layers` with an identity-initialised 3x3 conv + ReLU after every ReLU that follows a conv or a MemBlock."""
    out = []
    for layer in layers:
        out.append(layer)
        if isinstance(layer, torch.nn.ReLU) and len(out) >= 2:
            before = out[-2]
            channels = (before.out_channels if isinstance(before, torch.nn.Conv2d)
                        else before.conv[-1].out_channels if isinstance(before, MemBlock) else None)
            if channels is not None:
                out += [torch.nn.Conv2d(channels, channels, 3, padding=1, bias=False), torch.nn.ReLU()]
    return out


class TCDecoder(torch.nn.Module):
    def __init__(self, channels=CHANNELS):
        super().__init__()
        c = channels
        self.decoder = torch.nn.Sequential(*_deepened([
            Clamp(), _conv(LATENT_CHANNELS, c[0]), torch.nn.ReLU(),
            MemBlock(c[0], c[0]), MemBlock(c[0], c[0]), MemBlock(c[0], c[0]),
            torch.nn.Upsample(scale_factor=2), TGrow(c[0], 1), _conv(c[0], c[1], bias=False),
            MemBlock(c[1], c[1]), MemBlock(c[1], c[1]), MemBlock(c[1], c[1]),
            torch.nn.Upsample(scale_factor=2), TGrow(c[1], 2), _conv(c[1], c[2], bias=False),
            MemBlock(c[2], c[2]), MemBlock(c[2], c[2]), MemBlock(c[2], c[2]),
            torch.nn.Upsample(scale_factor=2), TGrow(c[2], 2), _conv(c[2], c[3], bias=False),
            torch.nn.ReLU(), _conv(c[3], 3)]))
        self.reset()

    def reset(self):
        """Forget the memory of the frames before: the next call starts a clip."""
        self._memory: list[torch.Tensor | None] = [None] * len(self.decoder)

    @staticmethod
    def _unshuffle(frames):
        """[B, 3, F, H, W] -> [B, F', 768, H/8, W/8], F padded at the front to a multiple of 4 with the first frame."""
        batch, channels, count, height, width = frames.shape
        if count % 4:
            frames = torch.cat((frames[:, :, :1].expand(-1, -1, 4 - count % 4, -1, -1), frames), dim=2)
            count = frames.shape[2]
        x = frames.view(batch, channels, count // 4, 4, height // 8, 8, width // 8, 8)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(batch, channels * 4 * 8 * 8, count // 4, height // 8, width // 8)
        return x.transpose(1, 2)

    def memory(self):
        """A copy of the memory carried between calls, for restore."""
        return [None if m is None else m.clone() for m in self._memory]

    def restore(self, memory):
        """Puts back a memory that memory() copied (a parallel call that ran out of VRAM is redone serially)."""
        self._memory = list(memory)

    def forward(self, latents, frames, parallel=True):
        """latents [B, 16, T, h, w] and their upscaled frames [B, 3, F, 8h, 8w] in -1..1 (the first call of a clip:
        4T - 3 frames, later calls 4T) -> [B, 3, F, 8h, 8w] in about 0..1, the decoder's memory carried on."""
        first = self._memory[-8] is None
        x = torch.cat((self._unshuffle(frames), latents.transpose(1, 2)), dim=2)
        x = self._parallel(x) if parallel else self._serial(x)
        return (x[:, TRIM:] if first else x).transpose(1, 2)

    def _serial(self, x):
        """[B, T, C, h, w] -> [B, T', 3, H, W], one frame at a time: each frame goes as deep as it can before the
        next starts, so every MemBlock sees the frames in order (the official serial executor)."""
        batch = x.shape[0]
        out = []
        queue = deque((frame, 0) for frame in x.unbind(1))
        while queue:
            frame, index = queue.popleft()
            if index == len(self.decoder):
                out.append(frame)
                continue
            block = self.decoder[index]
            if isinstance(block, MemBlock):
                memory = self._memory[index]
                queue.appendleft((block(frame, frame * 0 if memory is None else memory), index + 1))
                self._memory[index] = frame
            elif isinstance(block, TGrow):
                grown = block(frame)
                channels, height, width = grown.shape[1:]
                for part in reversed(grown.view(batch, block.stride * channels, height, width).chunk(block.stride, 1)):
                    queue.appendleft((part, index + 1))
            else:
                queue.appendleft((block(frame), index + 1))
        return torch.stack(out, 1)

    def _parallel(self, x):
        """[B, T, C, h, w] -> [B, T', 3, H, W], every frame at once through each block."""
        batch, count = x.shape[:2]
        x = x.reshape(batch * count, *x.shape[2:])
        for index, block in enumerate(self.decoder):
            if isinstance(block, MemBlock):
                grid = x.view(batch, -1, *x.shape[1:])
                memory = self._memory[index]
                past = grid[:, 0].mul(0) if memory is None else memory
                x = block(x, torch.cat((past[:, None], grid[:, :-1]), dim=1).reshape(x.shape))
                self._memory[index] = grid[:, -1]
            else:
                x = block(x)
        return x.view(batch, -1, *x.shape[1:])
