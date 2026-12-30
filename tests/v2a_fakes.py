"""The `v2a` Names the video-to-audio tests read pack names through (tests/names.py): the V2A pipeline,
the HunyuanVideo-Foley port and the LTX Foley adapter, the V2A nodes; and the fakes they run on: a
HunyuanVideo-Foley model that records what the pipeline hands it, and a core-node dispatcher for the LTX
Foley adapter's call_node. Standard library only at module level."""
import types

from names import Names, Ref, refs, seams

v2a = Names("v2a", {
    **refs("pipelines.v2a", "HunyuanFoleyConfig", "LTXFoleyConfig", "FILL", "BLUR", "MOUTH_MASK_MODES", "windows",
           "crossfade_into", "window_plan", "read_count", "read_times", "frame_at", "checked_mouth_mask",
           "gaussian_blur", "mouth_masked", "model_frames", "conditioning_size", "conditioning_frames"),
    **seams("pipelines.v2a", "hunyuan_foley", "ltx_foley"),
    **refs("models.hunyuan_foley.net", "HunyuanVideoFoley", "config_from_state_dict", "rope", "apply_rope",
           "interleave", "deinterleave", "timestep_embedding", "attention", "FinalLayer", "SingleStreamBlock",
           "TripleStreamBlock", "QKNorm", "ConvMLP", "HEAD_DIM", "VARIANTS", "UNUSED_KEYS", "LATENT_CHANNELS"),
    **refs("models.hunyuan_foley.synchformer", "SynchformerVisual", "DividedAttention", "segments", "segment_count",
           "visual_state_dict", "TOKENS_PER_FRAME", "TIME_TOKENS"),
    **refs("models.hunyuan_foley.dac", "DacDecoder", "decoder_state_dict", "fold_weight_norm", "HOP", "SAMPLE_RATE",
           "snake"),
    **refs("models.hunyuan_foley.features", "siglip_input", "sync_input", "sync_size", "latent_length", "SIGLIP_FPS",
           "SYNC_FPS", "SIGLIP_SIZE", "SYNC_SIZE", "LATENT_RATE", "TEXT_LENGTH", "NEGATIVE_PROMPT", "STEPS", "CFG",
           "MAX_SECONDS"),
    **refs("models.hunyuan_foley.wrapper", "HunyuanFoley", "flow_sigmas", "guided"),
    "clap_tokenizer": Ref("models.hunyuan_foley.clap_text", "tokenizer"),
    "clap_config": Ref("models.hunyuan_foley.clap_text", "config"),
    "siglip_config": Ref("models.hunyuan_foley.siglip_vision", "config"),
    **refs("models.hunyuan_foley.loader", "weight_files", "encoder_folders", "load_siglip", "load_clap", "unload",
           "MODEL", "VAE", "SYNCHFORMER", "_loaded_module", "load_transformer", "DOWNLOADS", "DOWNLOAD_FOLDERS", "_file",
           "_folder"),
    # the pack's downloader, which the beycanai files go through
    **seams("models.common.download", "download"),
    "hvf_family": Ref("models.hunyuan_foley.loader", "FAMILY"),
    "center": Ref("models.shared.center"),
    **seams("models.hunyuan_foley.loader", "load"),
    **refs("models.ltx_foley.adapter", "frozen_video", "conditioning", "guided_model", "guider", "generate",
           "audio_rate", "decoded_seconds", "AUDIO_CFG", "VIDEO_CFG", "STG_SCALE", "STG_BLOCKS", "MODALITY_SCALE", "STEPS", "MODEL_FPS",
           "PROMPT_SUFFIX", "NEGATIVE_PROMPT", "MAX_SECONDS", "LONG_SIDE"),
    "ltx_call_node": Ref("models.ltx_foley.adapter", "call_node"),
    **seams("models.ltx_foley.adapter", "call_node"),
    **refs("nodes.v2a", "BCVHunyuanFoleyLoader", "BCVHunyuanFoley", "BCVLTXFoley", "HUNYUAN_FOLEY_TYPE", "_fps"),
    **refs("nodes.common", "AUDIO", "KeptSteps"),
    **refs("libs.av_timing", "make_clock", "ltx_padded_frames", "resampled_length"),
    **refs("libs.av_types", "CLOCK_TYPE"),
})


class FakeHunyuanFoley:
    """A HunyuanVideo-Foley model for the pipeline: records the frames and features handed in; the
    features say how many frames they came from; the latents are the noise; decode gives `level`
    (one value per window, in order) for every sample of the latents' audio."""

    sample_rate = 48000

    def __init__(self, levels=(1.0,)):
        self.calls = []
        self.levels = list(levels)

    def encode_text(self, prompt, negative):
        import torch

        self.calls.append(("text", prompt, negative))
        return torch.ones(1, 5, 768), torch.zeros(1, 5, 768)

    def encode_siglip(self, frames):
        import torch

        self.calls.append(("siglip", frames))
        return torch.full((1, frames.shape[0], 768), float(frames.shape[0]))

    def encode_sync(self, frames):
        import torch

        self.calls.append(("sync", frames))
        segments = (frames.shape[0] - 16) // 8 + 1
        return torch.full((1, 8 * segments, 768), float(frames.shape[0]))

    def sample(self, noise, clip_feat, sync_feat, cond, uncond, steps, cfg, label):
        self.calls.append(("sample", noise.clone(), clip_feat.shape, sync_feat.shape, steps, cfg, label))
        return noise

    def decode(self, latents):
        import torch

        level = self.levels[len([c for c in self.calls if c[0] == "decode"])]
        self.calls.append(("decode", latents.shape))
        return torch.full((1, 1, 960 * latents.shape[-1]), level)

    def of(self, kind):
        return [call for call in self.calls if call[0] == kind]


class FakeGuided:
    """A core guidance node's clone of `parent`: its post-CFG functions (each named by the node that added
    it) in core's order, appended as core's set_model_sampler_post_cfg_function does."""

    def __init__(self, parent, functions):
        self.parent = parent
        self.model_options = {"sampler_post_cfg_function": functions}

    def set_model_sampler_post_cfg_function(self, function):
        self.model_options["sampler_post_cfg_function"] = self.model_options["sampler_post_cfg_function"] + [function]


class FakeCore:
    """call_node for models/ltx_foley/adapter.py: each core node the adapter runs, recorded with its
    inputs, returning stand-ins; LTXVEmptyLatentAudio and LTXVAudioVAEDecode size the audio by core's own
    rules on the audio VAE (fake_audio_vae): the latents for the frames, 4 L - 3 mel frames decoded of L
    latents, `levels[i]` (window i) in every sample, stereo at the VAE's output rate, `short` samples
    fewer when asked, on the GPU (on_gpu) as under --gpu-only."""

    def __init__(self, levels=(1.0,), short=0, on_gpu=False):
        self.calls = []
        self.levels = list(levels)
        self.short = short
        self.on_gpu = on_gpu

    def __call__(self, node_id, **inputs):
        import torch

        self.calls.append((node_id, inputs))
        if node_id == "CLIPTextEncode":
            return ([[inputs["text"], {}]],)
        if node_id == "LTXVConditioning":
            return ([[inputs["positive"][0][0], {"frame_rate": inputs["frame_rate"]}]],
                    [[inputs["negative"][0][0], {"frame_rate": inputs["frame_rate"]}]])
        if node_id in ("LTXVSpatioTemporalGuidance", "LTXVModalityGuidance"):
            model = inputs["model"]
            functions = list(getattr(model, "model_options", {}).get("sampler_post_cfg_function", [])) + [node_id]
            return (FakeGuided(model, functions),)
        if node_id == "LTXVDualCFGGuider":
            return (types.SimpleNamespace(**inputs),)
        if node_id == "KSamplerSelect":
            return (types.SimpleNamespace(sample=None, name=inputs["sampler_name"]),)
        if node_id == "VAEEncode":
            frames = inputs["pixels"].shape[0]
            return ({"samples": torch.zeros(1, 4, (frames - 1) // 8 + 1, 2, 2)},)
        if node_id == "LTXVEmptyLatentAudio":
            vae = inputs["audio_vae"].first_stage_model
            latents = vae.num_of_latents_from_frames(inputs["frames_number"], inputs["frame_rate"])
            return ({"samples": torch.zeros(1, vae.latent_channels, latents, vae.latent_frequency_bins),
                     "type": "audio"},)
        if node_id == "LTXVConcatAVLatent":
            return ({"video": inputs["video_latent"], "audio": inputs["audio_latent"], "samples": inputs["video_latent"]["samples"]},)
        if node_id == "LTXVScheduler":
            return (torch.linspace(1, 0, inputs["steps"] + 1),)
        if node_id == "RandomNoise":
            return (types.SimpleNamespace(seed=inputs["noise_seed"]),)
        if node_id == "SamplerCustomAdvanced":
            return (inputs["latent_image"], inputs["latent_image"])
        if node_id == "LTXVSeparateAVLatent":
            return (inputs["av_latent"]["video"], inputs["av_latent"]["audio"])
        if node_id == "LTXVAudioVAEDecode":
            vae = inputs["audio_vae"].first_stage_model
            mel_frames = vae.target_shape_from_latents(inputs["samples"]["samples"].shape)[2]
            samples = mel_frames * vae.mel_hop_length * vae.output_sample_rate // vae.sample_rate - self.short
            level = self.levels[len(self.of("LTXVAudioVAEDecode")) - 1]
            waveform = torch.full((1, 2, samples), level)
            return ({"waveform": on_gpu(waveform) if self.on_gpu else waveform, "sample_rate": vae.output_sample_rate},)
        raise AssertionError(f"the adapter called an unexpected core node {node_id}")

    def of(self, node_id):
        return [inputs for name, inputs in self.calls if name == node_id]


def on_gpu(waveform):
    """`waveform` as LTXVAudioVAEDecode returns it under --gpu-only (on the latent's device, the GPU): torch
    refuses arithmetic between it and a CPU tensor, so this one allows only reading its shape, slicing it and
    .cpu(), which gives a plain CPU tensor."""
    import torch

    class OnGpu(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args: tuple = (), kwargs=None):
            name = getattr(func, "__name__", "")
            if name == "cpu":
                with torch._C.DisableTorchFunctionSubclass():
                    return args[0].as_subclass(torch.Tensor)
            if name in ("__getitem__", "__get__", "size", "dim"):
                return super().__torch_function__(func, types, args, kwargs)
            raise RuntimeError(f"{name} on the GPU waveform: the pack computes with it before moving it to the CPU "
                               f"(torch: expected all tensors to be on the same device)")

    return waveform.as_subclass(OnGpu)


def fake_audio_vae():
    """The LTX-2.3 audio VAE as core's nodes read it, without weights: core's own AudioVAE class (its length
    rules: num_of_latents_from_frames, target_shape_from_latents, latents_per_second, output_sample_rate) on
    LTX-2.3's settings: 16 kHz, a 160-sample mel hop, 64 mel bins, 8 latent channels, stereo, causal, the
    vocoder's bandwidth extension to 48 kHz (comfy/ldm/lightricks/vae/causal_audio_autoencoder.py defaults)."""
    import torch
    from comfy.ldm.lightricks.vae.audio_vae import AudioVAE
    from comfy.ldm.lightricks.vae.causal_audio_autoencoder import CausalityAxis

    vae = AudioVAE.__new__(AudioVAE)
    torch.nn.Module.__init__(vae)
    vae.autoencoder = types.SimpleNamespace(sampling_rate=16000, mel_hop_length=160, mel_bins=64,  # ty: ignore[invalid-assignment]  a stand-in on purpose: the length rules read only these settings; the real autoencoder needs its weights
                                            causality_axis=CausalityAxis.HEIGHT,
                                            decoder=types.SimpleNamespace(out_ch=2, z_channels=8))
    vae.vocoder = types.SimpleNamespace(output_sample_rate=48000)  # ty: ignore[invalid-assignment]  a stand-in on purpose: output_sample_rate reads only this; the real vocoder needs its weights
    return types.SimpleNamespace(first_stage_model=vae)
