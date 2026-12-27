"""IndexTTS-2.5's modules outside the GPT (models/indextts2/): each against its upstream code written out here as it
reads (index-tts/index-tts d9e41aa, and the code it carries), on tiny random weights loaded from the upstream
module's own state dict, so the released parameter names load too:

- campplus.py: 3D-Speaker's CAMPPlus (indextts/s2mel/modules/campplus/DTDNN.py, layers.py) and the fbank input of
  infer_v2_5.py (torchaudio's Kaldi fbank, mean removed);
- codec.py: EnhancedCodec.decode (indextts/codec/models.py) with FactorizedVectorQuantize.vq2emb and the Vocos
  backbone (codec/kmeans/vocos.py), its weight-normalised projection;
- bigvgan.py: NVIDIA's BigVGAN v2 forward (indextts/s2mel/modules/bigvgan/bigvgan.py) on weight-normalised layers,
  bias-free final convolution, clamp;
- emotion.py: transformers' Wav2Vec2BertModel hidden_states[17] with the statistics (IndexTTS2.get_emb); the
  Conformer (indextts/gpt/conformer_encoder.py and conformer/), the Perceiver (indextts/gpt/perceiver.py) and
  UnifiedVoice.get_emovec / merge_emovec (indextts/gpt/model_v2.py) with the masks infer_v2_5.py gives them; the
  emotion-vector mix of infer_v2_5.py;
- text.py: the special tokens and language ids against the released files' sizes, TextNormalizer.normalize
  (indextts/utils/front.py) and the text steps of infer_v2_5.py on stand-in grammars, the Japanese segmentation of
  JapaneseG2PProcessor (g2p_ratio 0), each missing normaliser's install command (Spanish passes through without
  NeMo, as upstream's nemo_tn does).

Each module built with ComfyUI's layer operations from its released config on the meta device has the released
file's tensor count and size (from the files' headers, after the loaders' drops and folds).

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_indextts2_modules.py
"""
from collections import OrderedDict
import math
import re
import sys
from typing import Any

import comfy.ops
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm

import tts_fakes
from names import Names, Ref

ix = Names("indextts2", {name: Ref(f"models.indextts2.{name}") for name in
                         ("campplus", "codec", "bigvgan", "emotion", "text")})

OPS = comfy.ops.disable_weight_init


def randomize(module, seed):
    """Random parameters and floating buffers (variances positive), so a wrongly mapped tensor shows."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in [*module.named_parameters(), *module.named_buffers()]:
            if not tensor.is_floating_point() or name.endswith("filter") or name.endswith(".pe"):
                continue
            values = torch.randn(tensor.shape, generator=generator) * 0.2
            tensor.copy_(values.abs() + 0.5 if name.endswith("running_var") else values)
    return module.eval()


def released_size(module):
    """(tensor count, elements) of a module's state dict."""
    state = module.state_dict()
    return len(state), sum(t.numel() for t in state.values())


# ---- campplus.py: 3D-Speaker's CAMPPlus as index-tts carries it --------------------------------------------------

def ref_nonlinear(config_str, channels):
    nonlinear = nn.Sequential()
    for name in config_str.split("-"):
        if name == "relu":
            nonlinear.add_module("relu", nn.ReLU(inplace=True))
        elif name == "batchnorm":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels))
        elif name == "batchnorm_":
            nonlinear.add_module("batchnorm", nn.BatchNorm1d(channels, affine=False))
    return nonlinear


class RefStatsPool(nn.Module):
    def forward(self, x):
        return torch.cat([x.mean(dim=-1), x.std(dim=-1, unbiased=True)], dim=-1)


class RefTDNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False,
                 config_str="batchnorm-relu"):
        super().__init__()
        if padding < 0:
            padding = (kernel_size - 1) // 2 * dilation
        self.linear = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                dilation=dilation, bias=bias)
        self.nonlinear = ref_nonlinear(config_str, out_channels)

    def forward(self, x):
        return self.nonlinear(self.linear(x))


class RefCAMLayer(nn.Module):
    def __init__(self, bn_channels, out_channels, kernel_size, stride, padding, dilation, bias, reduction=2):
        super().__init__()
        self.linear_local = nn.Conv1d(bn_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                      dilation=dilation, bias=bias)
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1)
        self.relu = nn.ReLU(inplace=True)
        self.linear2 = nn.Conv1d(bn_channels // reduction, out_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.linear_local(x)
        context = x.mean(-1, keepdim=True) + self.seg_pooling(x)
        context = self.relu(self.linear1(context))
        return y * self.sigmoid(self.linear2(context))

    def seg_pooling(self, x, seg_len=100):
        seg = F.avg_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, seg_len).reshape(*shape[:-1], -1)
        return seg[..., :x.shape[-1]]


class RefCAMDenseTDNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, bn_channels, kernel_size, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.nonlinear1 = ref_nonlinear("batchnorm-relu", in_channels)
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=False)
        self.nonlinear2 = ref_nonlinear("batchnorm-relu", bn_channels)
        self.cam_layer = RefCAMLayer(bn_channels, out_channels, kernel_size, stride=1, padding=padding,
                                     dilation=dilation, bias=False)

    def forward(self, x):
        return self.cam_layer(self.nonlinear2(self.linear1(self.nonlinear1(x))))


class RefCAMDenseTDNNBlock(nn.ModuleList):
    def __init__(self, num_layers, in_channels, out_channels, bn_channels, kernel_size, dilation=1):
        super().__init__()
        for i in range(num_layers):
            self.add_module("tdnnd%d" % (i + 1), RefCAMDenseTDNNLayer(in_channels + i * out_channels, out_channels,
                                                                       bn_channels, kernel_size, dilation))

    def forward(self, x):
        for layer in self:
            x = torch.cat([x, layer(x)], dim=1)
        return x


class RefTransitLayer(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True, config_str="batchnorm-relu"):
        super().__init__()
        self.nonlinear = ref_nonlinear(config_str, in_channels)
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x):
        return self.linear(self.nonlinear(x))


class RefDenseLayer(nn.Module):
    def __init__(self, in_channels, out_channels, bias=False, config_str="batchnorm-relu"):
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)
        self.nonlinear = ref_nonlinear(config_str, out_channels)

    def forward(self, x):
        x = self.linear(x.unsqueeze(dim=-1)).squeeze(dim=-1) if len(x.shape) == 2 else self.linear(x)
        return self.nonlinear(x)


class RefBasicResBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=(stride, 1), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, planes, kernel_size=1, stride=(stride, 1), bias=False),
                                          nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class RefFCM(nn.Module):
    def __init__(self, num_blocks=(2, 2), m_channels=32, feat_dim=80):
        super().__init__()
        self.in_planes = m_channels
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, num_blocks[0], stride=2)
        self.layer2 = self._make_layer(m_channels, num_blocks[1], stride=2)
        self.conv2 = nn.Conv2d(m_channels, m_channels, kernel_size=3, stride=(2, 1), padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(m_channels)
        self.out_channels = m_channels * (feat_dim // 8)

    def _make_layer(self, planes, num_blocks, stride):
        layers = []
        for stride in [stride] + [1] * (num_blocks - 1):
            layers.append(RefBasicResBlock(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x.unsqueeze(1))))
        out = F.relu(self.bn2(self.conv2(self.layer2(self.layer1(out)))))
        shape = out.shape
        return out.reshape(shape[0], shape[1] * shape[2], shape[3])


class RefCAMPPlus(nn.Module):
    def __init__(self, feat_dim=80, embedding_size=192, growth_rate=32, bn_size=4, init_channels=128):
        super().__init__()
        self.head = RefFCM(feat_dim=feat_dim)
        channels = self.head.out_channels
        self.xvector = nn.Sequential(OrderedDict([("tdnn", RefTDNNLayer(channels, init_channels, 5, stride=2,
                                                                        padding=-1))]))
        channels = init_channels
        for i, (num_layers, kernel_size, dilation) in enumerate(zip((12, 24, 16), (3, 3, 3), (1, 2, 2))):
            self.xvector.add_module("block%d" % (i + 1), RefCAMDenseTDNNBlock(num_layers, channels, growth_rate,
                                                                              bn_size * growth_rate, kernel_size,
                                                                              dilation))
            channels = channels + num_layers * growth_rate
            self.xvector.add_module("transit%d" % (i + 1), RefTransitLayer(channels, channels // 2, bias=False))
            channels //= 2
        self.xvector.add_module("out_nonlinear", ref_nonlinear("batchnorm-relu", channels))
        self.xvector.add_module("stats", RefStatsPool())
        self.xvector.add_module("dense", RefDenseLayer(channels * 2, embedding_size, config_str="batchnorm_"))

    def forward(self, x):
        return self.xvector(self.head(x.permute(0, 2, 1)))


def test_campplus_is_3d_speakers_campplus_on_its_state_dict():
    reference = randomize(RefCAMPPlus(), 1)
    ours = ix.campplus.build(reference.state_dict(), OPS)
    feats = torch.randn(2, 237, 80, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.equal(ours(feats), reference(feats))


def test_campplus_style_is_the_mean_removed_kaldi_fbank_through_the_model():
    """infer_v2_5.py: torchaudio's Kaldi fbank (80 bins, dither 0, 16 kHz; libs/mel.kaldi_fbank, which computes it) of
    the clip, each bin's mean over the frames removed."""
    from bcvideonodes.libs.mel import kaldi_fbank

    model = randomize(RefCAMPPlus(), 3)
    ours = ix.campplus.build(model.state_dict(), OPS)
    wave = torch.randn(16000, generator=torch.Generator().manual_seed(4)) * 0.1
    feat = kaldi_fbank(wave, 16000, n_mels=80)
    with torch.no_grad():
        expected = model((feat - feat.mean(dim=0, keepdim=True)).unsqueeze(0))
        assert torch.equal(ix.campplus.style(ours, wave), expected)


# ---- codec.py: EnhancedCodec.decode -----------------------------------------------------------------------------

CODEC: dict[str, Any] = {"codebook_size": 40, "hidden_size": 24, "codebook_dim": 4, "vocos_dim": 16,
                         "vocos_intermediate_dim": 32, "vocos_num_layers": 2}


class RefConvNeXtBlock(nn.Module):
    def __init__(self, dim, intermediate_dim, layer_scale_init_value):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x):
        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        return residual + (self.gamma * x).transpose(1, 2)


class RefVocosBackbone(nn.Module):
    def __init__(self, input_channels, dim, intermediate_dim, num_layers):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList(RefConvNeXtBlock(dim, intermediate_dim, 1 / num_layers)
                                      for _ in range(num_layers))
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = self.norm(self.embed(x).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class RefFactorizedVectorQuantize(nn.Module):
    def __init__(self, input_dim, codebook_size, codebook_dim):
        super().__init__()
        self.in_project = weight_norm(nn.Conv1d(input_dim, codebook_dim, kernel_size=1))
        self.out_project = weight_norm(nn.Conv1d(codebook_dim, input_dim, kernel_size=1))
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def vq2emb(self, vq):
        return self.out_project(F.embedding(vq, self.codebook.weight).transpose(1, 2))


class RefResidualVQ(nn.Module):
    def __init__(self, quantizer):
        super().__init__()
        self.quantizers = nn.ModuleList([quantizer])

    def vq2emb(self, vq):
        quantized_out = 0.0
        for idx, quantizer in enumerate(self.quantizers):
            quantized_out += quantizer.vq2emb(vq[idx])  # ty: ignore[not-callable]  a ModuleList item is typed Module; it is the RefFactorizedVectorQuantize __init__ puts there
        return quantized_out


class RefEnhancedCodec(nn.Module):
    """EnhancedCodec's parameters (encoder side included, as codec.pth holds them) and its decode()."""

    def __init__(self, c):
        super().__init__()
        h = c["hidden_size"]
        self.down = nn.Conv1d(h, h, kernel_size=3, stride=2, padding=1)
        self.up = nn.Conv1d(h, h, kernel_size=3, stride=1, padding=1)
        self.encoder = nn.Sequential(RefVocosBackbone(h, c["vocos_dim"], c["vocos_intermediate_dim"],
                                                      c["vocos_num_layers"]), nn.Linear(c["vocos_dim"], h))
        self.decoder = nn.Sequential(RefVocosBackbone(h, c["vocos_dim"], c["vocos_intermediate_dim"],
                                                      c["vocos_num_layers"]), nn.Linear(c["vocos_dim"], h))
        self.quantizer = RefResidualVQ(RefFactorizedVectorQuantize(h, c["codebook_size"], c["codebook_dim"]))

    def decode(self, codes):
        x = self.decoder(self.quantizer.vq2emb(codes.unsqueeze(0))).transpose(1, 2)
        return self.up(F.interpolate(x, scale_factor=2, mode="nearest")).transpose(1, 2)


def test_codec_decodes_as_enhanced_codec_from_its_whole_state_dict():
    reference = randomize(RefEnhancedCodec(CODEC), 5)
    ours = ix.codec.build(reference.state_dict(), CODEC, OPS)
    codes = torch.randint(0, CODEC["codebook_size"], (2, 9), generator=torch.Generator().manual_seed(6))
    with torch.no_grad():
        decoded = ours(codes)
        assert decoded.shape == (2, 18, CODEC["hidden_size"])
        assert torch.equal(decoded, reference.decode(codes))


# ---- bigvgan.py: BigVGAN v2 -------------------------------------------------------------------------------------

BIGVGAN: dict[str, Any] = {"resblock": "1", "upsample_rates": [2, 2], "upsample_kernel_sizes": [4, 4],
                           "upsample_initial_channel": 16, "resblock_kernel_sizes": [3, 5],
                           "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]], "use_tanh_at_final": False,
                           "use_bias_at_final": False, "activation": "snakebeta", "snake_logscale": True, "num_mels": 6}


def ref_bigvgan(config):
    """bigvgan_generator.pt's generator as NVIDIA builds it: every convolution weight-normalised, the final one with
    use_bias_at_final; its layers are the same classes core's BigVGANVocoder has (activations, filters, AMP blocks
    identical to NVIDIA's torch path)."""
    from comfy.ldm.mmaudio.vae.bigvgan import BigVGANVocoder

    model = BigVGANVocoder(config)
    model.conv_post = OPS.Conv1d(model.conv_post.in_channels, 1, 7, 1, padding=3, bias=config["use_bias_at_final"])
    for module in list(model.modules()):
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            weight_norm(module)
    return randomize(model, 7)


def ref_bigvgan_forward(model, x, use_tanh_at_final):
    """BigVGAN.forward (NVIDIA v2)."""
    x = model.conv_pre(x)
    for i in range(model.num_upsamples):
        for i_up in range(len(model.ups[i])):
            x = model.ups[i][i_up](x)
        xs = None
        for j in range(model.num_kernels):
            if xs is None:
                xs = model.resblocks[i * model.num_kernels + j](x)
            else:
                xs += model.resblocks[i * model.num_kernels + j](x)
        x = xs / model.num_kernels
    x = model.conv_post(model.activation_post(x))
    return torch.tanh(x) if use_tanh_at_final else torch.clamp(x, min=-1.0, max=1.0)


@pytest.mark.parametrize("final", [(False, False), (True, True)], ids=["v2_clamp_no_bias", "tanh_bias"])
def test_bigvgan_is_nvidias_forward_on_its_weight_normalised_generator(final):
    config = BIGVGAN | {"use_tanh_at_final": final[0], "use_bias_at_final": final[1]}
    reference = ref_bigvgan(config)
    ours = ix.bigvgan.build(reference.state_dict(), config)
    mel = torch.randn(1, config["num_mels"], 11, generator=torch.Generator().manual_seed(8)) * 3
    with torch.no_grad():
        assert torch.equal(ours(mel), ref_bigvgan_forward(reference, mel, config["use_tanh_at_final"]))


def test_bigvgan_mel_is_the_s2m_mel_function():
    """IndexTTS2's mel_fn (s2mel/modules/audio.py mel_spectrogram, 22.05 kHz, n_fft 1024, hop 256, 80 bands, fmax
    None, center False), its Slaney bank as librosa builds it (libs/mel.mel_filters)."""
    from bcvideonodes.libs.mel import mel_filters

    wave = torch.randn(1, 5000, generator=torch.Generator().manual_seed(9)) * 0.3
    padded = F.pad(wave.unsqueeze(1), (384, 384), mode="reflect").squeeze(1)
    spec = torch.view_as_real(torch.stft(padded, 1024, hop_length=256, win_length=1024, window=torch.hann_window(1024),
                                         center=False, pad_mode="reflect", normalized=False, onesided=True,
                                         return_complex=True))
    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    expected = torch.log(torch.clamp(torch.matmul(torch.from_numpy(mel_filters(22050, 1024, 80)).float(), spec),
                                     min=1e-5))
    torch.testing.assert_close(ix.bigvgan.mel(wave), expected, rtol=1e-5, atol=1e-5)


# ---- emotion.py --------------------------------------------------------------------------------------------------

W2V: dict[str, Any] = {"hidden_size": 32, "num_hidden_layers": 19, "num_attention_heads": 2, "intermediate_size": 48,
                       "feature_projection_input_dim": 160, "conv_depthwise_kernel_size": 3,
                       "position_embeddings_type": "relative_key", "left_max_position_embeddings": 8,
                       "right_max_position_embeddings": 4, "hidden_act": "swish", "layerdrop": 0.1,
                       "mask_time_prob": 0.05, "add_adapter": False, "model_type": "wav2vec2-bert"}
PREPROCESSOR: dict[str, Any] = {"feature_extractor_type": "SeamlessM4TFeatureExtractor", "feature_size": 80,
                                "num_mel_bins": 80, "padding_side": "right", "padding_value": 1,
                                "processor_class": "Wav2Vec2BertProcessor", "return_attention_mask": True,
                                "sampling_rate": 16000, "stride": 2}


def w2v_bert(seed):
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

    return randomize(Wav2Vec2BertModel(Wav2Vec2BertConfig.from_dict(W2V)), seed)


def stats(seed):
    generator = torch.Generator().manual_seed(seed)
    return {"mean": torch.randn(32, generator=generator), "var": torch.rand(32, generator=generator) + 0.5}


def test_semantic_features_are_hidden_states_17_normalised():
    """IndexTTS2.get_emb: the full model's hidden_states[17], (x - mean) / sqrt(var); built from the first 17 layers
    of the full state dict, a padded last frame masked."""
    full, statistics = w2v_bert(10), stats(11)
    ours = ix.emotion.build_semantic(full.state_dict(), statistics, W2V)
    assert len(ours.model.encoder.layers) == 17
    features = torch.randn(1, 13, 160, generator=torch.Generator().manual_seed(12))
    mask = torch.ones(1, 13, dtype=torch.long)
    mask[0, -1] = 0
    with torch.no_grad():
        hidden = full(input_features=features, attention_mask=mask, output_hidden_states=True).hidden_states[17]
        expected = (hidden - statistics["mean"]) / torch.sqrt(statistics["var"])
        assert torch.equal(ours(features, mask), expected)


def test_semantic_features_of_a_wave_are_those_of_upstreams_batch_of_one():
    """infer_v2_5.py hands the extractor the clip as a [1, samples] tensor; here a 1-D array: the same features and
    mask (an odd frame count, so the padded half-frame is masked)."""
    from transformers import SeamlessM4TFeatureExtractor

    full, statistics = w2v_bert(13), stats(14)
    ours = ix.emotion.build_semantic(full.state_dict(), statistics, W2V)
    wave = torch.randn(16450, generator=torch.Generator().manual_seed(15)) * 0.1  # 101 frames of 25 ms every 10 ms
    extract = SeamlessM4TFeatureExtractor(**PREPROCESSOR)
    inputs = extract(wave.unsqueeze(0), sampling_rate=16000, return_tensors="pt")  # ty: ignore[invalid-argument-type]  upstream's tensor on purpose; the extractor takes torch tensors too (its docstring), its annotation lists numpy and lists only
    assert inputs["attention_mask"][0, -1] == 0
    with torch.no_grad():
        expected = ours(inputs["input_features"], inputs["attention_mask"])
        assert torch.equal(ix.emotion.features(ours, ix.emotion.extractor(PREPROCESSOR), wave), expected)


def ref_make_pad_mask(lengths, max_len=0):
    max_len = max_len if max_len > 0 else lengths.max().item()
    seq_range = torch.arange(0, max_len, dtype=torch.int64).unsqueeze(0).expand(lengths.size(0), max_len)
    return seq_range >= lengths.unsqueeze(-1)


class RefRelPositionalEncoding(nn.Module):
    pe: torch.Tensor

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.xscale = math.sqrt(d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x * self.xscale, self.pe[:, :x.size(1)]


class RefConv2dSubsampling2(nn.Module):
    def __init__(self, idim, odim):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, odim, 3, 2), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(odim * ((idim - 1) // 2), odim))
        self.pos_enc = RefRelPositionalEncoding(odim)

    def forward(self, x, x_mask):
        x = self.conv(x.unsqueeze(1))
        b, c, t, f = x.size()
        x = self.out(x.transpose(1, 2).contiguous().view(b, t, c * f))
        x, pos_emb = self.pos_enc(x)
        return x, pos_emb, x_mask[:, :, 2::2]


class RefRelPositionMultiHeadedAttention(nn.Module):
    def __init__(self, n_head, n_feat):
        super().__init__()
        self.d_k, self.h = n_feat // n_head, n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.Tensor(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.Tensor(self.h, self.d_k))

    def forward(self, x, mask, pos_emb):
        n_batch = x.size(0)
        q = self.linear_q(x).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(x).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        q = q.transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, self.h, self.d_k).transpose(1, 2)
        matrix_ac = torch.matmul((q + self.pos_bias_u).transpose(1, 2), k.transpose(-2, -1))
        matrix_bd = torch.matmul((q + self.pos_bias_v).transpose(1, 2), p.transpose(-2, -1))
        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        mask = mask.unsqueeze(1).eq(0)[:, :, :, :scores.size(-1)]
        attn = torch.softmax(scores.masked_fill(mask, -float("inf")), dim=-1).masked_fill(mask, 0.0)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
        return self.linear_out(out)


class RefConvolutionModule(nn.Module):
    def __init__(self, channels, kernel_size=15):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2,
                                        groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.pointwise_conv2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x, mask_pad):
        x = x.transpose(1, 2)
        x.masked_fill_(~mask_pad, 0.0)
        x = self.depthwise_conv(F.glu(self.pointwise_conv1(x), dim=1))
        x = self.pointwise_conv2(F.silu(self.norm(x.transpose(1, 2))).transpose(1, 2))
        x.masked_fill_(~mask_pad, 0.0)
        return x.transpose(1, 2)


class RefPositionwiseFeedForward(nn.Module):
    def __init__(self, idim, hidden_units):
        super().__init__()
        self.w_1 = nn.Linear(idim, hidden_units)
        self.w_2 = nn.Linear(hidden_units, idim)

    def forward(self, xs):
        return self.w_2(F.silu(self.w_1(xs)))


class RefConformerEncoderLayer(nn.Module):
    def __init__(self, size, heads, units):
        super().__init__()
        self.self_attn = RefRelPositionMultiHeadedAttention(heads, size)
        self.feed_forward = RefPositionwiseFeedForward(size, units)
        self.conv_module = RefConvolutionModule(size)
        self.norm_ff = nn.LayerNorm(size, eps=1e-5)
        self.norm_mha = nn.LayerNorm(size, eps=1e-5)
        self.norm_conv = nn.LayerNorm(size, eps=1e-5)
        self.norm_final = nn.LayerNorm(size, eps=1e-5)
        self.ff_scale = 1.0

    def forward(self, x, mask, pos_emb, mask_pad):
        x = x + self.self_attn(self.norm_mha(x), mask, pos_emb)
        x = x + self.conv_module(self.norm_conv(x), mask_pad)
        x = x + self.ff_scale * self.feed_forward(self.norm_ff(x))
        return self.norm_final(x)


class RefConformerEncoder(nn.Module):
    def __init__(self, input_size, output_size, attention_heads, linear_units, num_blocks):
        super().__init__()
        self.embed = RefConv2dSubsampling2(input_size, output_size)
        self.after_norm = nn.LayerNorm(output_size, eps=1e-5)
        self.encoders = nn.ModuleList(RefConformerEncoderLayer(output_size, attention_heads, linear_units)
                                      for _ in range(num_blocks))

    def forward(self, xs, xs_lens):
        masks = ~ref_make_pad_mask(xs_lens, xs.size(1)).unsqueeze(1)
        xs, pos_emb, masks = self.embed(xs, masks)
        for layer in self.encoders:
            xs = layer(xs, masks, pos_emb, masks)
        return self.after_norm(xs), masks


class RefPerceiverAttention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_kv = nn.Linear(dim, dim_head * heads * 2, bias=False)
        self.to_out = nn.Linear(dim_head * heads, dim, bias=False)

    def forward(self, x, context, mask):
        from einops import rearrange

        context = torch.cat((x, context), dim=-2)
        q, k, v = (self.to_q(x), *self.to_kv(context).chunk(2, dim=-1))
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (q, k, v))
        sim = torch.einsum("b h i d, b h j d -> b h i j", q, k) * q.shape[-1] ** -0.5
        sim = sim.masked_fill(~rearrange(mask, "b j -> b 1 1 j"), -torch.finfo(sim.dtype).max)
        out = torch.einsum("b h i j, b h j d -> b h i d", sim.softmax(dim=-1), v)
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class RefGEGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return F.gelu(gate) * x


class RefPerceiverResampler(nn.Module):
    def __init__(self, dim, dim_context, depth=2, num_latents=32, dim_head=64, heads=8, ff_mult=4):
        super().__init__()
        dim_inner = int(dim * ff_mult * 2 / 3)
        self.proj_context = nn.Linear(dim_context, dim)
        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.layers = nn.ModuleList(nn.ModuleList([
            RefPerceiverAttention(dim, dim_head, heads),
            nn.Sequential(nn.Linear(dim, dim_inner * 2), RefGEGLU(), nn.Linear(dim_inner, dim))]) for _ in range(depth))
        self.norm = nn.Module()
        self.norm.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x, mask):
        x = self.proj_context(x)
        latents = self.latents.unsqueeze(0).repeat(x.shape[0], 1, 1)
        for attn, ff in self.layers:  # ty: ignore[not-iterable]  a ModuleList item is typed Module; each is the ModuleList [attention, feed-forward] __init__ builds
            latents = attn(latents, x, mask) + latents
            latents = ff(latents) + latents
        return F.normalize(latents, dim=-1) * latents.shape[-1] ** 0.5 * self.norm.gamma


GPT: dict[str, Any] = {"model_dim": 48, "emo_condition_module": {"output_size": 32, "linear_units": 40,
                                                                 "attention_heads": 4, "num_blocks": 2,
                                                                 "input_layer": "conv2d2", "perceiver_mult": 2}}


class RefEmotion(nn.Module):
    """UnifiedVoice's emotion modules (W2V's 32 channels standing for w2v-BERT's 1024) and its get_emovec /
    merge_emovec, with the lengths infer_v2_5.py passes (the size of the features' last axis)."""

    def __init__(self, semantic=32):
        super().__init__()
        m = GPT["emo_condition_module"]
        self.emo_conditioning_encoder = RefConformerEncoder(semantic, m["output_size"], m["attention_heads"],
                                                            m["linear_units"], m["num_blocks"])
        self.emo_perceiver_encoder = RefPerceiverResampler(semantic, dim_context=m["output_size"],
                                                           ff_mult=m["perceiver_mult"], heads=m["attention_heads"],
                                                           num_latents=1)
        self.emo_cond_mask_pad = nn.ConstantPad1d((1, 0), True)
        self.emovec_layer = nn.Linear(semantic, GPT["model_dim"])
        self.emo_layer = nn.Linear(GPT["model_dim"], GPT["model_dim"])

    def get_emovec(self, latent):
        lengths = torch.tensor([latent.shape[-1]])
        x, mask = self.emo_conditioning_encoder(latent.transpose(1, 2).transpose(1, 2), lengths)
        conds = self.emo_perceiver_encoder(x, self.emo_cond_mask_pad(mask.squeeze(1))).squeeze(1)
        return self.emo_layer(self.emovec_layer(conds))

    def merge_emovec(self, speaker, emotion, alpha):
        emo_vec, base_vec = self.get_emovec(emotion), self.get_emovec(speaker)
        return base_vec + alpha * (emo_vec - base_vec)


def test_emotion_encoder_is_unified_voices_get_emovec_and_merge():
    reference = randomize(RefEmotion(), 16)
    state = reference.state_dict() | {"text_embedding.weight": torch.zeros(3, 4)}  # the rest of a GPT file
    ours = ix.emotion.EmotionEncoder(GPT, OPS, semantic=32)
    ours.load_state_dict({k: v for k, v in state.items() if k.startswith(ix.emotion.PREFIXES)})
    generator = torch.Generator().manual_seed(17)
    speaker, emotion = torch.randn(1, 23, 32, generator=generator), torch.randn(1, 30, 32, generator=generator)
    with torch.no_grad():
        assert torch.equal(ours.eval()(speaker), reference.get_emovec(speaker))
        for alpha in (1.0, 0.6):
            assert torch.equal(ours.mixed(speaker, emotion, alpha), reference.merge_emovec(speaker, emotion, alpha))


def test_emotion_vector_guidance_is_infer_v2_5s_mix():
    """infer_v2_5.py with emo_vector: the vector scaled and truncated by emo_alpha, each emotion's row picked by the
    speaker matrix row nearest the style (find_most_similar_cosine), emovec_mat + (1 - sum(weights)) * emovec."""
    generator = torch.Generator().manual_seed(18)
    counts = [3, 2, 4]
    speakers, emotions = torch.randn(9, 6, generator=generator), torch.randn(9, 5, generator=generator)
    style, emovec = torch.randn(1, 6, generator=generator), torch.randn(1, 5, generator=generator)
    vector = [0.3, 0.25, 0.1]
    for alpha in (1.0, 0.7, 1.4):
        emo_vector = vector
        scale = max(0.0, min(1.0, alpha))
        if scale != 1.0:
            emo_vector = [int(x * scale * 10000) / 10000 for x in emo_vector]
        weight_vector = torch.tensor(emo_vector)
        index = [torch.argmax(F.cosine_similarity(style.float(), tmp.float(), dim=1))
                 for tmp in torch.split(speakers, counts)]
        emo_matrix = torch.cat([tmp[i].unsqueeze(0) for i, tmp in zip(index, torch.split(emotions, counts))], 0)
        emovec_mat = torch.sum(weight_vector.unsqueeze(1) * emo_matrix, 0).unsqueeze(0)
        expected = emovec_mat + (1 - torch.sum(weight_vector)) * emovec
        assert torch.equal(ix.emotion.guided(vector, alpha, style, speakers, emotions, counts, emovec), expected)


# ---- the released files' sizes ---------------------------------------------------------------------------------

def released(name):
    """The modules built on the meta device from the released configs (config.yaml's gpt, semantic_codec, s2mel;
    BigVGAN's config.json)."""
    gpt = {"model_dim": 1280, "emo_condition_module": {"output_size": 512, "linear_units": 1024, "attention_heads": 4,
                                                       "num_blocks": 4, "input_layer": "conv2d2",
                                                       "perceiver_mult": 2}}
    codec = {"codebook_size": 8192, "hidden_size": 1024, "codebook_dim": 8, "vocos_dim": 384,
             "vocos_intermediate_dim": 2048, "vocos_num_layers": 12}
    bigvgan = {"resblock": "1", "upsample_rates": [4, 4, 2, 2, 2, 2], "upsample_kernel_sizes": [8, 8, 4, 4, 4, 4],
               "upsample_initial_channel": 1536, "resblock_kernel_sizes": [3, 7, 11],
               "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "use_tanh_at_final": False,
               "use_bias_at_final": False, "activation": "snakebeta", "snake_logscale": True, "num_mels": 80}
    with torch.device("meta"):
        return {"emotion": lambda: ix.emotion.EmotionEncoder(gpt, OPS),
                "codec": lambda: ix.codec.SemanticCodec(codec, OPS),
                "campplus": lambda: ix.campplus.CAMPPlus(OPS),
                "bigvgan": lambda: ix.bigvgan.BigVGAN(bigvgan)}[name]()


# (tensors, elements) of gpt.pth's emotion tensors, codec.pth's model without its encoding half, campplus_cn_common.bin
# and bigvgan_generator.pt's generator, read from the files' headers, weight-norm pairs counted as one weight
@pytest.mark.parametrize("name, size", [("emotion", (153, 163153236)), ("codec", (121, 25324416)),
                                        ("campplus", (937, 6930842)), ("bigvgan", (667, 112202088))])
def test_released_configs_build_the_released_tensors(name, size):
    module = released(name)
    state = module.state_dict()
    if name == "bigvgan":
        state = {k.removeprefix("generator."): v for k, v in state.items()}
    assert (len(state), sum(t.numel() for t in state.values())) == size


# ---- text.py -----------------------------------------------------------------------------------------------------

def test_special_tokens_and_language_ids_fit_the_released_files(tmp_path):
    """The released vocabulary has 58836 BPE tokens and the GPT 60509 text tokens (text_embedding 60510 rows, one
    more than number_text_tokens): 1673 special tokens; lang_embedding has 107 rows (106 languages and one more).
    Whisper's language order: en 0, zh 1, es 3, ja 7, ar 13."""
    import base64

    path = tmp_path / "toy.tiktoken"
    path.write_text("".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)), encoding="utf-8")
    ranks, specials = ix.text.vocabulary(str(path))
    assert ranks[b"!"] == 33 and len(ranks) == 256
    assert len(specials) == 60509 - 58836 and len(ix.text.LANGUAGE_CODES) == 107 - 1
    n = len(ranks)
    assert [specials[t] for t in ("<|endoftext|>", "<|en|>", "<|su|>", "<|ASR|>", "<|translate|>",
                                  "<|SPECIAL_TOKEN_1|>", "<|TTS/B|>", "<|0.00|>", "<|30.00|>")] == \
        [n, n + 2, n + 100, n + 101, n + 116, n + 122, n + 152, n + 172, n + 1672]
    assert "<|yue|>" not in specials and "<|common|>" not in specials
    assert [ix.text.language_id(lang) for lang in ix.text.LANGUAGES] == [1, 0, 7, 3, 13]


def test_tokens_tag_the_line_and_allow_every_special_token():
    calls = []

    class Encoder:
        def encode(self, text, **kwargs):
            calls.append((text, kwargs))
            return [1, 2]

    assert ix.text.tokens(Encoder(), "ni hao", "zh") == [1, 2]
    assert calls == [("<|zh|> ni hao", {"allowed_special": "all"})]


CHAR_REP = {"：": ",", "；": ",", ";": ",", "，": ",", "。": ".", "！": "!", "？": "?", "\n": " ", "·": "-", "、": ",",
            "...": "…", ",,,": "…", "，，，": "…", "……": "…", "“": "'", "”": "'", '"': "'", "‘": "'", "’": "'",
            "（": "'", "）": "'", "(": "'", ")": "'", "《": "'", "》": "'", "【": "'", "】": "'", "[": "'", "]": "'",
            "—": "-", "～": "-", "~": "-", "「": "'", "」": "'", ":": ","}


class RefTextNormalizer:
    """front.py's TextNormalizer.normalize and its helpers (no glossary), on the grammars `zh` and `en`."""

    PINYIN_TONE_PATTERN = (r"(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|"
                           r"[uüv]e|[uvü]ang?|uai|[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)([1-5])")
    NAME_PATTERN = r"[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}"
    TECH_TERM_PATTERN = r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+"
    ENGLISH_CONTRACTION_PATTERN = r"(what|where|who|which|how|t?here|it|s?he|that|this)'s"
    G2P = re.compile(r"<([^|>\n]+)\|([^>\n]+)>")

    def __init__(self, zh, en):
        self.zh_normalizer, self.en_normalizer = zh, en
        self.char_rep_map = CHAR_REP
        self.zh_char_rep_map = {"$": ".", **CHAR_REP}

    def use_chinese(self, s):
        has_chinese = bool(re.search(r"[\u4e00-\u9fff]", s))
        has_alpha = bool(re.search(r"[a-zA-Z]", s))
        is_email = re.match(r"^[a-zA-Z0-9]+@[a-zA-Z0-9]+\.[a-zA-Z]+$", s) is not None
        if has_chinese or not has_alpha or is_email:
            return True
        return bool(re.search(self.PINYIN_TONE_PATTERN, s, re.IGNORECASE))

    def protect(self, text):
        placeholders = {}

        def idx_to_alpha(n):
            s = ""
            while True:
                s = chr(ord("a") + n % 26) + s
                n = n // 26 - 1
                if n < 0:
                    break
            return s

        def replacer(m):
            key = f"PRONPLACEHOLDER{idx_to_alpha(len(placeholders))}PRONPLACEHOLDER"
            placeholders[key] = m.group(0)
            return key

        return self.G2P.sub(replacer, text), placeholders

    def normalize(self, text):
        text, placeholders = self.protect(text)
        if self.use_chinese(text):
            text = re.sub(self.ENGLISH_CONTRACTION_PATTERN, r"\1 is", text, flags=re.IGNORECASE)
            replaced_text, tech_list = self.save_tech_terms(text.rstrip())
            replaced_text, pinyin_list = self.save_pinyin_tones(replaced_text)
            replaced_text, original_name_list = self.save_names(replaced_text)
            result = self.zh_normalizer.normalize(replaced_text)
            result = self.restore_names(result, original_name_list)
            result = self.restore_pinyin_tones(result, pinyin_list)
            result = self.restore_tech_terms(result, tech_list)
            pattern = re.compile("|".join(re.escape(p) for p in self.zh_char_rep_map.keys()))
            result = pattern.sub(lambda x: self.zh_char_rep_map[x.group()], result)
        else:
            text = re.sub(self.ENGLISH_CONTRACTION_PATTERN, r"\1 is", text, flags=re.IGNORECASE)
            replaced_text, tech_list = self.save_tech_terms(text)
            result = self.restore_tech_terms(self.en_normalizer.normalize(replaced_text), tech_list)
            pattern = re.compile("|".join(re.escape(p) for p in self.char_rep_map.keys()))
            result = pattern.sub(lambda x: self.char_rep_map[x.group()], result)
        for key, val in placeholders.items():
            result = result.replace(key, val)
        return result

    def correct_pinyin(self, pinyin):
        if pinyin[0] not in "jqxJQX":
            return pinyin
        return re.sub(r"([jqx])[uü](n|e|an)*(\d)", r"\g<1>v\g<2>\g<3>", pinyin, flags=re.IGNORECASE).upper()

    def save_names(self, original_text):
        original_name_list = re.findall(re.compile(self.NAME_PATTERN, re.IGNORECASE), original_text)
        if len(original_name_list) == 0:
            return original_text, None
        original_name_list = list(set("".join(n) for n in original_name_list))
        for i, name in enumerate(original_name_list):
            original_text = original_text.replace(name, f"<n_{chr(ord('a') + i)}>")
        return original_text, original_name_list

    def restore_names(self, normalized_text, original_name_list):
        for i, name in enumerate(original_name_list or []):
            normalized_text = normalized_text.replace(f"<n_{chr(ord('a') + i)}>", name)
        return normalized_text

    def save_tech_terms(self, original_text):
        original_tech_list = re.compile(self.TECH_TERM_PATTERN).findall(original_text)
        if len(original_tech_list) == 0:
            return original_text, None
        for term in sorted(set(original_tech_list), key=len, reverse=True):
            original_text = original_text.replace(term, term.replace("-", "<H>"))
        return original_text, original_tech_list

    def restore_tech_terms(self, normalized_text, original_tech_list):
        if not original_tech_list:
            return normalized_text
        return re.sub(r"\s*<H>\s*", "-", normalized_text)

    def save_pinyin_tones(self, original_text):
        original_pinyin_list = re.findall(re.compile(self.PINYIN_TONE_PATTERN, re.IGNORECASE), original_text)
        if len(original_pinyin_list) == 0:
            return original_text, None
        original_pinyin_list = list(set("".join(p) for p in original_pinyin_list))
        for i, pinyin in enumerate(original_pinyin_list):
            original_text = original_text.replace(pinyin, f"<pinyin_{chr(ord('a') + i)}>")
        return original_text, original_pinyin_list

    def restore_pinyin_tones(self, normalized_text, original_pinyin_list):
        for i, pinyin in enumerate(original_pinyin_list or []):
            normalized_text = normalized_text.replace(f"<pinyin_{chr(ord('a') + i)}>", self.correct_pinyin(pinyin))
        return normalized_text


def ref_apply_pronunciation_annotations(text):
    def is_kana(s):
        return bool(re.fullmatch(r"^[\u3040-\u309F]+$", s) or re.fullmatch(r"^[\u30A0-\u30FF]+$", s))

    def _replace(match):
        word, pronunciation = match.group(1), match.group(2).upper()
        if is_kana(pronunciation):
            return f" {pronunciation} "
        token = "SPECIAL_TOKEN_2" if re.search(r"[\u4e00-\u9fff]", word) else "SPECIAL_TOKEN_1"
        return f"<|{token}|>{pronunciation}<|{token}|>"

    return re.compile(r"<([^|>\n]+)\|([^>\n]+)>").sub(_replace, text)


class Grammar:
    """A stand-in wetext / NeMo normaliser: digits spelled out, everything else (placeholders included) kept."""

    def __init__(self, digits):
        self.digits = digits

    def normalize(self, text, verbose=None):
        return "".join(self.digits[int(c)] if c.isdigit() else c for c in text)


ZH = Grammar("零一二三四五六七八九")
EN = Grammar([" zero", " one", " two", " three", " four", " five", " six", " seven", " eight", " nine"])
ES = Grammar([" cero", " uno", " dos", " tres", " cuatro", " cinco", " seis", " siete", " ocho", " nueve"])


class Word:
    def __init__(self, surface):
        self.surface = surface
        self.feature = type("Feature", (), {"kana": surface})()


def tagger(text):
    """A stand-in MeCab: runs of the same script (kanji, hiragana, katakana, other) as words."""
    def script(c):
        return 0 if "\u4e00" <= c <= "\u9fff" else 1 if "\u3040" <= c <= "\u309f" else 2 if "\u30a0" <= c <= "\u30ff" \
            else 3
    words, current = [], ""
    for c in text:
        if current and script(c) != script(current[-1]):
            words.append(Word(current))
            current = ""
        current += c
    return words + ([Word(current)] if current else [])


def ref_process_ja_text(text):
    """JapaneseG2PProcessor(g2p_ratio=0).process_ja_text: no kanji is replaced, the words are joined by spaces."""
    def segment(part):
        tokens = [(t.surface, t.feature.kana) for t in tagger(part)]
        return " ".join(surface for surface, _ in tokens)

    return "".join(segment(p) if p.strip() else p for p in re.split(r"( +)", text))


def ref_text(text, lang):
    """infer_v2_5.py's text steps (text_normalization on) for one segment."""
    normalizer = RefTextNormalizer(ZH, EN)
    text = re.compile("|".join(re.escape(p) for p in CHAR_REP)).sub(lambda x: CHAR_REP[x.group()], text)
    if lang in ["zh", "zhen", "en"]:
        text = normalizer.normalize(text)
    elif lang == "es":
        text = ES.normalize(text, verbose=False)
    if lang in ["ja", "zh", "zhen", "en"]:
        text = text.lower()
    if lang == "es":
        text = text.upper()
    text = ref_apply_pronunciation_annotations(text)
    if lang == "ja":
        text = ref_process_ja_text(text)
    return re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", text)


@pytest.fixture
def grammars(monkeypatch):
    monkeypatch.setattr(ix.text, "_wetext", lambda: (ZH, EN))
    monkeypatch.setattr(ix.text, "_nemo_es", lambda: ES)
    monkeypatch.setattr(ix.text, "_tagger", lambda: tagger)


# lines from tokenizer.py's own test list and infer_v2_5.py's docstrings, plus annotations and the languages' cases
LINES = [
    ("zh", "IndexTTS 正式发布1.0版本了，效果666"), ("zh", "晕XUAN4是一种GAN3觉"), ("zh", "“我爱你”的英语是“I love you”"),
    ("zh", "2.5平方电线"), ("zh", "电话：135-4567-8900"), ("zh", "受不liao3你了"),
    ("zh", "“衣裳”不读衣chang2，而是读衣shang5"), ("zh", "最zhong4要的是：不要chong2蹈覆辙"),
    ("zh", "用beta1测试"), ("zh", "约瑟夫·高登-莱维特（Joseph Gordon-Levitt is an American actor）"),
    ("zh", "这酒...里...有毒..."), ("zh", "只有,,,才是最好的"), ("zh", "今天是个好日子 it's a good day"),
    ("zh", "这个<行|XING2>不行"), ("zh", "苹果于2030/1/2发布新 iPhone 2X 系列手机，最低售价仅 ¥12999"),
    ("en", "See you at 8:00 AM"), ("en", "Couting down 3, 2, 1, go!"), ("en", "where's the money?"),
    ("en", "such as XTTS, CosyVoice2, Fish-Speech, and F5-TTS"), ("en", "This sales for 2.5% off, only $12.5."),
    ("en", "I am <going|G OW1 . IH0 NG> home (now)"), ("en", "mail me at abc@example.com"),
    ("en", "have you ever been to beta2?"), ("en", "Use <|special_token_3|> here"),
    ("ja", "実は昨年、11kgの減量にも成功していたという。"), ("ja", "ちょうど 探しに行こうかなって 思っていたんだ。"),
    ("ja", "<行|ギョウ>の数"), ("es", "Tengo 25 años; ¿y tú?"), ("es", "<hola|O L A> amigo"),
    ("ar", "مرحبا بالعالم 123"), ("ar", "اسمي «سارة» (2)"),
]


@pytest.mark.parametrize("lang, line", LINES)
def test_text_is_infer_v2_5s_text_steps(grammars, lang, line):
    assert ix.text.normalize(line, lang) == ref_text(line, lang)


def test_spanish_passes_through_unnormalised_without_nemo_said_once(monkeypatch, caplog):
    """nemo_tn.normalize_text returns the text as it is when NeMo is missing (upstream's default install): the rest of
    the steps still run, and the log says it once."""
    monkeypatch.setitem(sys.modules, "nemo_text_processing", None)
    ix.text._nemo_es.cache_clear()
    with caplog.at_level("INFO", logger="BCVideoNodes"):
        assert ix.text.normalize("Tengo 25 años; ¿y tú?", "es") == "TENGO 25 AÑOS, ¿Y TÚ?"
        assert ix.text.normalize("Hola", "es") == "HOLA"
    said = [r.getMessage() for r in caplog.records if "not normalised" in r.getMessage()]
    assert len(said) == 1 and ix.text.NEMO_INSTALL in said[0]
    ix.text._nemo_es.cache_clear()


@pytest.mark.parametrize("loader, package, install", [("_wetext", "wetext", "WETEXT_INSTALL"),
                                                      ("_tagger", "fugashi", "FUGASHI_INSTALL"),
                                                      ("encoding", "tiktoken", "TIKTOKEN_INSTALL")])
def test_a_missing_normaliser_names_its_install_command(monkeypatch, tmp_path, loader, package, install):
    tts_fakes.remove(monkeypatch, package)
    load = getattr(ix.text, loader)
    if hasattr(load, "cache_clear"):
        load.cache_clear()
    with pytest.raises(ImportError, match=re.escape(getattr(ix.text, install))):
        load(str(tmp_path / "missing.tiktoken")) if loader == "encoding" else load()
    if hasattr(load, "cache_clear"):
        load.cache_clear()
