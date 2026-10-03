# Ported from Tencent HunyuanVideo-Foley (https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley:
# hunyuanvideo_foley/utils/feature_utils.py, utils/model_utils.py denoise_process,
# utils/schedulers/scheduling_flow_match_discrete.py), Copyright (C) 2025 Tencent. All rights reserved.
# Tencent Hunyuan is licensed under the Tencent Hunyuan Community License Agreement (LICENSE in this
# directory). Changed by ComfyUI-BCVideoNodes: the models run under ComfyUI's model management, the
# features are encoded from frames the pipeline hands in, the Euler flow sampler is written out (the
# reference's scheduler at shift 1, reversed, euler), the noise comes from a seeded CPU generator, the
# transformer runs in its compute dtype instead of under autocast.
"""HunyuanVideo-Foley as the V2A pipeline runs it: its five models, each an EngineModel
(models/common/engine.py) under ComfyUI's model management (kept on the offload device, brought to the
compute device before it runs, moved out when another model needs the room), and the steps that run them: the text features (CLAP), the frame features (SigLIP2,
Synchformer), the denoising (Euler on the flow from sigma 1 to 0, classifier-free guidance against the
negative prompt and the learned "no video" features) and the decode (the DAC VAE)."""
import torch

from ...libs import log
from ..common.engine import managed
from . import features
from .synchformer import segments


def on_device(model):
    """(the model, the compute device it is on): an EngineModel (models/common/engine.py) brought to the
    compute device by ComfyUI's model management, whole."""
    return model.load(), model.patcher.load_device


def flow_sigmas(steps):
    """The reference scheduler's sigmas at shift 1: 1 down to 0 in `steps` equal steps; the model's
    timestep is 1000 * sigma."""
    return torch.linspace(1.0, 0.0, steps + 1)


def guided(velocity, cfg):
    """The classifier-free guided velocity of a [unconditional, conditional] batch."""
    uncond, cond = velocity.chunk(2)
    return uncond + cfg * (cond - uncond)


class HunyuanFoley:
    """The loaded models (models/hunyuan_foley/loader.py builds it): `dit` the diffusion transformer,
    `dac` the VAE decoder, `synchformer` the sync encoder, `siglip` the SigLIP2 vision model, `clap` the
    CLAP text model and its `tokenizer`; `dtype` the transformer's compute dtype. `names` names the
    five models' files, for log lines and the full clear's report."""

    sample_rate = features.SAMPLE_RATE

    def __init__(self, dit, dac, synchformer, siglip, clap, tokenizer, dtype, names):
        self.dit, self.dac, self.synchformer, self.siglip, self.clap = (
            managed(name, module) for name, module in zip(names, (dit, dac, synchformer, siglip, clap)))
        self.tokenizer = tokenizer
        self.dtype = dtype

    def held(self):
        """{model name: bytes of its weights} of the five models."""
        held = {}
        for model in (self.dit, self.dac, self.synchformer, self.siglip, self.clap):
            held.update(model.held())
        return held

    @torch.inference_mode()
    def encode_text(self, prompt, negative):
        """(the prompt's CLAP features, the negative prompt's) [1, L, 768] float32 on the CPU, tokenized
        together (padded to the longer) and cut to the model's 77 tokens, as the reference encodes them."""
        clap, device = on_device(self.clap)
        tokens = self.tokenizer([negative, prompt], padding=True, return_tensors="pt")
        out = clap(input_ids=tokens["input_ids"].to(device),
                               attention_mask=tokens["attention_mask"].to(device)).last_hidden_state
        out = out[:, :features.TEXT_LENGTH].float().cpu()
        return out[1:], out[:1]

    @torch.inference_mode()
    def encode_siglip(self, frames):
        """SigLIP2's pooled features [1, K, 768] (float32, CPU) of `frames` [K, 3, 512, 512] (siglip_input)."""
        siglip, device = on_device(self.siglip)
        out = siglip(pixel_values=frames.to(device)).pooler_output
        return out.float().cpu()[None]

    @torch.inference_mode()
    def encode_sync(self, frames):
        """Synchformer's features [1, 8 * S, 768] (float32, CPU) of `frames` [K, 3, 224, 224] (sync_input) read
        in S segments of 16 frames every 8; float16 autocast on CUDA, as the reference runs it."""
        synchformer, device = on_device(self.synchformer)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = synchformer(segments(frames.to(device)))
        return out.float().cpu().reshape(1, -1, out.shape[-1])

    @torch.inference_mode()
    def sample(self, noise, clip_feat, sync_feat, cond, uncond, steps, cfg, label):
        """The audio latents [1, 128, L] (float32, CPU) denoised from `noise` [1, 128, L] in `steps` Euler
        steps, guided at `cfg` (no unconditional pass at cfg 1) by the window's SigLIP2 and Synchformer
        features and the text features. The transformer runs in its compute dtype, its weights cast to it
        per layer (the reference runs under bfloat16 autocast, which keeps its layer norms' outputs in
        float32: rounding-level differences); the latents stay float32, as the reference's scheduler keeps
        them."""
        import comfy.model_management as mm
        import comfy.utils

        net, device = on_device(self.dit)
        dtype = self.dtype
        with_cfg = cfg > 1.0
        clip_feat, sync_feat, text = (t.to(device, dtype) for t in (clip_feat, sync_feat, cond))
        if with_cfg:
            empty_clip, empty_sync = net.empty_features(clip_feat.shape[1], sync_feat.shape[1], dtype)
            clip_feat = torch.cat((empty_clip.to(device), clip_feat))
            sync_feat = torch.cat((empty_sync.to(device), sync_feat))
            text = torch.cat((uncond.to(device, dtype), text))
        sigmas = flow_sigmas(steps)
        x = noise.to(device, torch.float32)
        bar = comfy.utils.ProgressBar(steps)
        log.info(f"HunyuanVideo-Foley {label}: {x.shape[-1]} latents, {steps} steps, cfg {cfg}")
        for i in range(steps):
            mm.throw_exception_if_processing_interrupted()
            batch = torch.cat((x, x)) if with_cfg else x
            t = (sigmas[i] * 1000).to(device).expand(batch.shape[0])
            velocity = net(batch.to(dtype), t, clip_feat, text, sync_feat).float()
            if with_cfg:
                velocity = guided(velocity, cfg)
            x = x + velocity * (sigmas[i + 1] - sigmas[i])
            bar.update(1)
        return x.cpu()

    @torch.inference_mode()
    def decode(self, latents):
        """The DAC VAE's mono audio [1, 1, 960 L] (float32, CPU) of `latents` [1, 128, L]."""
        dac, device = on_device(self.dac)
        return dac(latents.to(device, torch.float32)).float().cpu()
