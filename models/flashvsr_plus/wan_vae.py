"""The Wan 2.1 VAE decode of FlashVSR+'s `vae` decoder, run piece by piece: core's Wan 2.1 VAE module
(comfy.ldm.wan.vae, reached only here) decodes one latent frame per call, carrying its causal feature cache from one
call to the next, as the official FlashVSR+ stream decode does (models/vae/wan.py _stream_decode_untiled; core's
whole-clip WanVAE.decode takes the frames after the first in pairs, which gives other frames). This keeps that cache
between our calls, so a clip decoded chunk by chunk gives the official whole-clip frames without holding them all.
Untiled: the VRAM grows with the frame (models the plan's VAE_BYTES_PER_PIXEL)."""
import torch


class WanStreamDecoder:
    """Decodes FlashVSR+ latents (model space: Wan 2.1's normalised latents) with core's Wan 2.1 VAE `vae`
    (comfy.sd.VAE), chunk by chunk. `reset` before a clip; `decode(latents, last)` returns the frames [B, 3, F, H, W]
    in -1..1 of those latent frames (`last` is kept for the caller's sake: nothing waits)."""

    def __init__(self, vae):
        import comfy.latent_formats

        self.vae = vae
        self.module = vae.first_stage_model
        self._format = comfy.latent_formats.Wan21()
        self.reset()

    def reset(self):
        from comfy.ldm.wan.vae import count_cache_layers

        self._cache = [None] * count_cache_layers(self.module.decoder)

    def _call(self, x):
        return torch.cat(self.module.decoder(x, feat_cache=self._cache, feat_idx=[0]), dim=2)

    def decode(self, latents, last):
        device, dtype = self.vae.device, self.vae.vae_dtype
        del last
        x = self.module.conv2(self._format.process_out(latents.to(device=device, dtype=torch.float32)).to(dtype))
        outputs = [self._call(x[:, :, index:index + 1]) for index in range(x.shape[2])]
        return torch.cat(outputs, dim=2).float().clamp_(-1.0, 1.0)
