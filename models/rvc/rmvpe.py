# Copyright (c) 2023 liujing04
# Copyright (c) 2023 源文雨
# Copyright (c) 2023 Ftps
# MIT License, see models/rvc/LICENSE.
# RMVPE's network (src/deepunet.py, src/seq.py), its log-mel input (src/spec.py) and its salience decoding
# with the cents mapping (src/utils.py) come from Dream-High/RMVPE (https://github.com/Dream-High/RMVPE,
# a6db1cd7), Apache License 2.0, see models/rvc/LICENSE-rmvpe. This file is changed: see below.
"""RMVPE, the pitch estimator RVC uses by default, vendored from
RVC-Project/Retrieval-based-Voice-Conversion-WebUI (81eed5e8, infer/rmvpe.py), which took it from
Dream-High/RMVPE: the E2E network (parameter names upstream's, so rmvpe.pt's tensors load as they are), its
log-mel input and the salience decoding. Changed: librosa's HTK mel filter bank comes from libs/mel.py
instead of librosa, and the DirectML / ONNX paths are left out."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...libs.mel import mel_filters

# the network's input: 128 log-mel bands of 16 kHz audio, 1024-point frames every 160 samples (10 ms),
# 30 Hz to 8 kHz; RVC decodes the salience with threshold 0.03
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP = 160
MEL_FMIN = 30
MEL_FMAX = 8000
THRESHOLD = 0.03


class BiGRU(nn.Module):
    def __init__(self, input_features, hidden_features, num_layers):
        super(BiGRU, self).__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True,
                          bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels, out_channels, momentum=0.01):
        super(ConvBlockRes, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(3, 3), stride=(1, 1),
                      padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=(3, 3), stride=(1, 1),
                      padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))

    def forward(self, x):
        if not hasattr(self, "shortcut"):
            return self.conv(x) + x
        return self.conv(x) + self.shortcut(x)


class Encoder(nn.Module):
    def __init__(self, in_channels, in_size, n_encoders, kernel_size, n_blocks, out_channels=16, momentum=0.01):
        super(Encoder, self).__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []
        for i in range(self.n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum=momentum))
            self.latent_channels.append([out_channels, in_size])
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x):
        concat_tensors = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class ResEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, n_blocks=1, momentum=0.01):
        super(ResEncoderBlock, self).__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if self.kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x):
        for conv in self.conv:
            x = conv(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class Intermediate(nn.Module):
    def __init__(self, in_channels, out_channels, n_inters, n_blocks, momentum=0.01):
        super(Intermediate, self).__init__()
        self.n_inters = n_inters
        self.layers = nn.ModuleList()
        self.layers.append(ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(self.n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, n_blocks=1, momentum=0.01):
        super(ResDecoderBlock, self).__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.n_blocks = n_blocks
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(3, 3),
                               stride=stride, padding=(1, 1), output_padding=out_padding, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x, concat_tensor):
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for conv2 in self.conv2:
            x = conv2(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels, n_decoders, stride, n_blocks, momentum=0.01):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.n_decoders = n_decoders
        for _ in range(self.n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x, concat_tensors):
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(self, kernel_size, n_blocks, en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super(DeepUnet, self).__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers,
                                         n_blocks)
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x):
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class E2E(nn.Module):
    """The RMVPE network: log-mel [batch, 128, frames] (frames a multiple of 32) -> pitch salience
    [batch, frames, 360] over 20-cent bins. rmvpe.safetensors (upstream's rmvpe.pt) is E2E(4, 1, (2, 2))."""

    def __init__(self, n_blocks=4, n_gru=1, kernel_size=(2, 2), en_de_layers=5, inter_layers=4, in_channels=1,
                 en_out_channels=16):
        super(E2E, self).__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        self.fc = nn.Sequential(
            BiGRU(3 * 128, 256, n_gru),
            nn.Linear(512, 360),
            nn.Dropout(0.25),
            nn.Sigmoid(),
        )

    def forward(self, mel):
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        x = self.fc(x)
        return x


class MelSpectrogram(torch.nn.Module):
    """RMVPE's input: the natural-log mel magnitude of 16 kHz audio (centred frames)."""

    # the buffers __init__ registers
    mel_basis: torch.Tensor
    hann_window: torch.Tensor

    def __init__(self, n_mel_channels=N_MELS, sampling_rate=SAMPLE_RATE, win_length=N_FFT, hop_length=HOP,
                 mel_fmin=MEL_FMIN, mel_fmax=MEL_FMAX, clamp=1e-5):
        super().__init__()
        self.register_buffer("mel_basis", torch.from_numpy(
            mel_filters(sampling_rate, win_length, n_mel_channels, mel_fmin, mel_fmax, htk=True)), persistent=False)
        self.register_buffer("hann_window", torch.hann_window(win_length), persistent=False)
        self.n_fft = win_length
        self.hop_length = hop_length
        self.win_length = win_length
        self.clamp = clamp

    def forward(self, audio):
        fft = torch.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                         window=self.hann_window, center=True, return_complex=True)
        magnitude = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2))
        mel_output = torch.matmul(self.mel_basis, magnitude)
        return torch.log(torch.clamp(mel_output, min=self.clamp))


# the 360 salience bins in cents, padded by 4 on each side (368)
CENTS_MAPPING = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))


def to_local_average_cents(salience, threshold=THRESHOLD):
    """[frames, 360] salience -> [frames] cents: the salience-weighted mean of the 9 bins around each
    frame's peak; 0 where the peak is at or below `threshold`."""
    center = np.argmax(salience, axis=1) + 4
    padded = np.pad(salience, ((0, 0), (4, 4)))
    window = center[:, None] + np.arange(-4, 5)[None, :]
    rows = np.arange(salience.shape[0])[:, None]
    todo_salience = padded[rows, window]
    todo_cents = CENTS_MAPPING[window]
    devided = np.sum(todo_salience * todo_cents, 1) / np.sum(todo_salience, 1)
    devided[np.max(padded, axis=1) <= threshold] = 0
    return devided


def decode(salience, threshold=THRESHOLD):
    """[frames, 360] salience -> f0 in Hz per frame, 0 where unvoiced."""
    f0 = 10 * (2 ** (to_local_average_cents(salience, threshold) / 1200))
    f0[f0 == 10] = 0
    return f0


def infer_from_audio(model, mel_extractor, audio, dtype, threshold=THRESHOLD):
    """f0 in Hz of 16 kHz mono `audio` (a 1-D float tensor on the model's device), one value per 10 ms
    frame (len // 160 + 1 frames), 0 where unvoiced: the mel in float32, the network in `dtype`."""
    with torch.no_grad():
        mel = mel_extractor(audio.float().unsqueeze(0))
        n_frames = mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = F.pad(mel, (0, n_pad), mode="constant")
        hidden = model(mel.to(dtype))[:, :n_frames]
    return decode(hidden.squeeze(0).float().cpu().numpy(), threshold)
