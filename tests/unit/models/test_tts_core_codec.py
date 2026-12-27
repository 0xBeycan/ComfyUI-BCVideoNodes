"""models/common/tts/codec.py: the windowed decode of a whole line.

- Qwen3-TTS's (QwenLM/Qwen3-TTS main, qwen-tts 0.1.1, tokenizer_12hz Qwen3TTSTokenizerV2Decoder.chunked_decode, chunk
  300, left context 25, written out here as its code reads) on a toy decoder whose output depends on its whole
  window: the same windows, the same samples kept.
- A causal decoder (each frame's samples from that frame and the R - 1 before it) decoded in windows with R - 1 frames
  of left context gives its whole-line decode exactly; with less it does not.
- A decoder that also looks ahead (ZONOS3's ZAC: its iSTFT overlap-add, mixer and resampler are centred; its stream
  holds back 1470 samples at 44.1 kHz, half a frame) needs right context too: with one frame of it the windows give
  the whole-line decode.

The toy decoders compute in small integers, so every sum is exact whatever the order.
"""
import pytest
import torch
import torch.nn.functional as F

from bcvideonodes.models.common.tts import codec

SPF = 4  # samples per frame
CODEBOOKS = 3


def windowed_qwen3(frames, total_upsample=SPF, chunk_size=300, left_context_size=25):
    """chunked_decode on codes [1, K, T]."""
    codes = frames.T[None]
    wavs = []
    start_index = 0
    while start_index < codes.shape[-1]:
        end_index = min(start_index + chunk_size, codes.shape[-1])
        context_size = left_context_size if start_index - left_context_size > 0 else start_index
        codes_chunk = codes[..., start_index - context_size:end_index]
        wav_chunk = whole_window_decoder(codes_chunk)
        wavs.append(wav_chunk[..., context_size * total_upsample:])
        start_index = end_index
    return torch.cat(wavs, dim=-1)


def whole_window_decoder(codes):
    """[1, K, T] codes -> [1, 1, T * SPF]: every sample shifted by its window's mean, so a window boundary shows."""
    frame = codes.float().mean(1)
    phase = torch.arange(1, SPF + 1, dtype=torch.float32)
    return (frame[..., None] * phase + frame.mean(-1, keepdim=True)[..., None]).flatten(-2)[:, None]


@pytest.mark.parametrize("length", [1, 25, 26, 299, 300, 301, 325, 326, 600, 601, 1000])
def test_qwen3_windows_and_trims_as_its_chunked_decode(length):
    frames = torch.randint(0, 2048, (length, CODEBOOKS), generator=torch.Generator().manual_seed(length))
    wave = codec.decode_windowed(lambda window: whole_window_decoder(window.T[None]), frames, 300, 25, SPF)
    assert wave.shape == (1, 1, length * SPF)
    assert torch.equal(wave, windowed_qwen3(frames))


RECEPTIVE = 5  # the causal toy's frames per output frame
WEIGHTS = torch.randint(-3, 4, (RECEPTIVE, SPF), generator=torch.Generator().manual_seed(0)).float()
LOOKAHEAD = 3  # samples the centred toy reads past each one
TAPS = torch.tensor([1.0, -2.0, 3.0, 1.0, 2.0, -1.0, 1.0])  # 2 * LOOKAHEAD + 1


def causal_decoder(frames):
    """[T] -> [T * SPF]: frame t's samples from frames t - RECEPTIVE + 1 .. t (zeros before the line)."""
    windows = F.pad(frames.float(), (RECEPTIVE - 1, 0)).unfold(0, RECEPTIVE, 1)
    return (windows.flip(-1) @ WEIGHTS).flatten()


def centred_decoder(frames):
    """causal_decoder, then a centred filter over the samples (zeros past both ends of the line)."""
    samples = F.pad(causal_decoder(frames), (LOOKAHEAD, LOOKAHEAD))
    return samples.unfold(0, len(TAPS), 1) @ TAPS


def toy_frames(length=37):
    return torch.randint(-5, 6, (length,), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("window", [1, 7, 36, 37, 100])
def test_a_causal_decoder_gives_its_whole_line_decode_with_enough_left_context(window):
    frames = toy_frames()
    assert torch.equal(codec.decode_windowed(causal_decoder, frames, window, RECEPTIVE - 1, SPF),
                       causal_decoder(frames))


def test_a_causal_decoder_with_too_little_left_context_differs():
    frames = toy_frames()
    assert not torch.equal(codec.decode_windowed(causal_decoder, frames, 7, RECEPTIVE - 2, SPF), causal_decoder(frames))


@pytest.mark.parametrize("window", [1, 7, 36])
def test_a_decoder_that_looks_ahead_gives_its_whole_line_decode_with_right_context(window):
    frames = toy_frames()
    left = RECEPTIVE - 1 + 1  # the causal frames, and the frame the centred filter reads back into
    wave = codec.decode_windowed(centred_decoder, frames, window, left, SPF, right_context=1)
    assert torch.equal(wave, centred_decoder(frames))
    assert not torch.equal(codec.decode_windowed(centred_decoder, frames, window, left, SPF), centred_decoder(frames))


def test_a_decoder_that_returns_the_wrong_length_raises():
    with pytest.raises(ValueError, match="35 samples for 9 frames"):
        codec.decode_windowed(lambda window: causal_decoder(window)[1:], toy_frames(), 9, 0, SPF)


def test_a_line_without_frames_raises():
    with pytest.raises(ValueError, match="no frames"):
        codec.decode_windowed(causal_decoder, torch.zeros(0), 9, 0, SPF)
