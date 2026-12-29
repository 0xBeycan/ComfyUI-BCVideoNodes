# Derived from NVIDIA/BigVGAN bigvgan.py (BigVGAN.forward, the use_tanh_at_final / use_bias_at_final options of v2),
# as index-tts/index-tts (d9e41aa) carries it in indextts/s2mel/modules/bigvgan/ (and Plachtaa/seed-vc in
# modules/bigvgan/), MIT.
# Modified: ported onto this pack's layers; the layers are ComfyUI core's BigVGANVocoder.
"""IndexTTS-2.5's and Seed-VC's vocoder, BigVGAN v2 22 kHz 80-band 256x (nvidia/bigvgan_v2_22khz_80band_256x): the
S2M's mel -> 22.05 kHz audio, and the mel it takes (`mel`). Its files are beycanai/tts-models' copies in IndexTTS-2.5's
folder (tts/indextts2/nvidia--bigvgan_v2_22khz_80band_256x/: FOLDER, REPO, FILES), which both engines read.

ComfyUI core's BigVGANVocoder (comfy/ldm/mmaudio/vae/bigvgan.py, MMAudio's) has this model's layers: the AMP blocks,
anti-aliased Snake / SnakeBeta activations, the same filters, as NVIDIA's torch path computes them. It does not fit
the v2 options this release sets (use_bias_at_final and use_tanh_at_final both false): its final convolution always
has a bias and its output always goes through tanh. So the generator here is core's, its final convolution made
without a bias, and the forward is BigVGAN v2's, which clamps to [-1, 1] instead. NVIDIA's fused CUDA activation
kernel (an option upstream) is not used: core's torch path computes the same activation.

The released checkpoint (bigvgan_generator.pt's `generator`) is weight-normalised; fold_weight_norm makes its plain
weights, as BigVGAN.remove_weight_norm does before inference."""
import torch

# the engine folder its files are downloaded into (models/common/engine.fetch), its repository, its generator and config
FOLDER, REPO = "indextts2", "nvidia/bigvgan_v2_22khz_80band_256x"
FILES = ("bigvgan_generator_fp32.safetensors", "config.json")
# the mel BigVGAN and the S2M share (libs/mel.hifigan_mel; seed-vc's modules/audio.py mel_spectrogram): 22.05 kHz,
# n_fft 1024, hop 256, window 1024, 80 bands from 0 Hz to Nyquist, 1e-9 under the square root, the log floor 1e-5
MEL = (22050, 1024, 256, 1024, 80, 0, None, 1e-9, 1e-5)


def mel(wave):
    """[batch, samples] at 22.05 kHz -> [batch, 80, frames]: the log-mel BigVGAN was trained on."""
    from ....libs.mel import hifigan_mel

    return hifigan_mel(wave, *MEL)


def frames(samples):
    """The frames `mel` gives for `samples` samples: the wave reflect-padded by (n_fft - hop) // 2 on each side, frames
    of n_fft every hop that fit whole."""
    _, n_fft, hop = MEL[:3]
    return (samples + 2 * ((n_fft - hop) // 2) - n_fft) // hop + 1


def fold_weight_norm(state):
    """`state` with each weight-normalised weight (torch.nn.utils.weight_norm's `.weight_g`, `.weight_v`, dim 0)
    folded into `.weight` as remove_weight_norm computes it, every other tensor as it is."""
    folded = {}
    for key, tensor in state.items():
        if key.endswith(".weight_g"):
            folded[key[:-2]] = torch._weight_norm(state[key[:-1] + "v"], tensor, 0)
        elif not key.endswith(".weight_v"):
            folded[key] = tensor
    return folded


class BigVGAN(torch.nn.Module):
    """[batch, num_mels, frames] mel -> [batch, 1, frames * prod(upsample_rates)] audio in [-1, 1]; `config` is the
    release's config.json."""

    def __init__(self, config):
        super().__init__()
        import comfy.ops
        from comfy.ldm.mmaudio.vae.bigvgan import BigVGANVocoder

        self.generator = BigVGANVocoder(config)
        post = self.generator.conv_post
        if not config.get("use_bias_at_final", True):
            self.generator.conv_post = comfy.ops.disable_weight_init.Conv1d(post.in_channels, 1, 7, 1, padding=3,
                                                                            bias=False)
        self.tanh = config.get("use_tanh_at_final", True)

    def forward(self, mel):
        g = self.generator
        x = g.conv_pre(mel)
        for i, up in enumerate(g.ups):
            for layer in up.children():  # the transposed convolution
                x = layer(x)
            blocks = g.resblocks[i * g.num_kernels:(i + 1) * g.num_kernels]
            xs = blocks[0](x)
            for block in blocks[1:]:
                xs += block(x)
            x = xs / g.num_kernels
        x = g.conv_post(g.activation_post(x))
        return torch.tanh(x) if self.tanh else torch.clamp(x, min=-1.0, max=1.0)


def build(state, config):
    """BigVGAN holding bigvgan_generator.pt's generator state dict `state` (weight norm folded), in eval mode."""
    from . import weights

    return weights.build(lambda: BigVGAN(config), fold_weight_norm(state), rename=lambda key: f"generator.{key}").eval()
