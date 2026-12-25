"""Kandinsky Video Upscale. It keeps its last KVAE encode and its last denoised latents (the pipeline's
`kept`), so a decode setting, or a widget that changes no input of the encode, does not redo them."""

from .common import VIDEO, LastResult

# chunk_frames' default and maximum: the official per-pass budget (361 frames, 15 s at 24 fps)
CHUNK_FRAMES = 361
# chunk_overlap's default (2 latent frames), measured on an RTX 5090 (361 frames, 2x, windows of 121 frames, overlaps
# 8 / 16 / 24 / 32): every join within the frame-to-frame noise, no detail lost at the joins, the most detail kept
# between them and the fastest of the four
CHUNK_OVERLAP = 8


class BCVKandinskyVideoUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        from ..models.kandinsky6_vsr import geometry, loader
        from ..pipelines import kandinsky_vsr as vsr

        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The video frames. Their count and frame rate never change: every frame is upscaled, none is dropped or added."}),
                "model": (loader.choices(loader.DIT_FOLDER, loader.DEFAULT_DIT), {"default": loader.DEFAULT_DIT, "tooltip": f"The SR DiT, from ComfyUI's models/diffusion_models folder. {loader.DEFAULT_DIT} (the default) is downloaded from {loader.REPO} when it is missing. A file must carry the Kandinsky 6.0 VSR 2.0 transformer and scheduler configs in its metadata, as the files of {loader.REPO} do; a bf16 file loads too."}),
                "vae": (loader.choices(loader.VAE_FOLDER, loader.DEFAULT_VAE), {"default": loader.DEFAULT_VAE, "tooltip": f"The KVAE, from ComfyUI's models/vae folder. {loader.DEFAULT_VAE} (the default) is downloaded from {loader.REPO} when it is missing."}),
                "scale": (list(geometry.SCALES), {"default": "2.25x", "tooltip": "The upscale factor. 2x and 4x tile at that scale with their latent upscaler; 2.25x pre-upscales the frames by 1.125 (bilinear, each side on a multiple of 16) and tiles at 2x, so its result is 2.25x within a few pixels. The latent upscaler of the scale (x2 for 2x and 2.25x, x4 for 4x) is downloaded into models/latent_upscale_models when it is missing."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Seed of the noise the sampler starts from: a batch of tiles is seeded with seed + its first tile's index. In a clip longer than chunk_frames each tile draws its noise once for its whole length, seeded with seed + its index, so a frame's noise depends only on its place in the clip."}),
                "tiles_batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Tiles denoised together in one DiT call (in a clip longer than chunk_frames: windows of one tile). More is faster where the VRAM allows; the result is the same."}),
                "overlap": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 0.95, "step": 0.01, "tooltip": "The least overlap between neighbouring tiles, as a fraction of the tile. The tiles are spread evenly over the frame and blended with a Hann window."}),
                "target_resolution": ([geometry.NO_TARGET, *geometry.TARGET_RESOLUTIONS], {"default": geometry.NO_TARGET, "tooltip": "none: the result at the upscaled size. hd (720p), fullhd (1080p), 2k (1440p): the result scaled down, one factor for both sides (antialiased bilinear), to fit inside the tier's landscape, square or portrait size closest to its aspect ratio, each side even. A result already inside it is kept; it is never scaled up."}),
                "use_nabla": ("BOOLEAN", {"default": False, "tooltip": "On: the DiT's attention is NABLA, the sparse attention the model was trained with (PyTorch flex attention; its kernels compile on first use, which takes a while). CUDA only; elsewhere core's attention runs. Off: the attention widget's."}),
                "chunk_frames": ("INT", {"default": CHUNK_FRAMES, "min": 9, "max": CHUNK_FRAMES, "tooltip": f"The most frames the DiT sees at once. A clip of at most this many frames is one pass of the official model, padded at its end to 1 + 8k by repeating its last frame, then cut back. A longer clip is encoded and decoded once per tile over its whole length, and its DiT runs in windows of this many frames (in latent frames: (chunk_frames - 1) // 4 + 1) that share one encode and one noise and are joined in latent space, so no frame is blended from separate decodes. {CHUNK_FRAMES} (15 s at 24 fps, 91 latent frames) is the most the model takes in one pass."}),
                "chunk_overlap": ("INT", {"default": CHUNK_OVERLAP, "min": 0, "max": CHUNK_FRAMES - 1, "tooltip": "Frames two DiT windows of a long clip share, rounded to whole latent frames (4 frames each); the windows' latents are joined over them with linear weights. Must be below chunk_frames; ignored when the clip fits in chunk_frames."}),
                "decode_segment": (list(vsr.DECODE_SEGMENTS), {"default": vsr.AUTO, "tooltip": "Latent frames per KVAE decode segment, the decode's VRAM: 1 about 18 GiB, 2 about 24.5 GiB, 4 (the official segments, 5 then 4) about 32 GiB, for a 512x768 tile (less for 512x512). auto: the most that fit the VRAM free once the KVAE is loaded. 4 gives the official decode exactly; 1 and 2 match it to about 60 dB PSNR."}),
                "attention": (list(vsr.ATTENTIONS), {"default": vsr.COMFYUI, "tooltip": "The DiT's attention when use_nabla is off. comfyui: core's attention as ComfyUI was launched (--use-sage-attention included). sage: the SageAttention 2.2 kernel (sageattention.sageattn) on this model only, whatever ComfyUI was launched with; needs the sageattention package and a CUDA GPU."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "upscale"
    CATEGORY = VIDEO
    DESCRIPTION = "Upscales a video by 2x, 2.25x or 4x with Kandinsky 6.0 VSR 2.0 (kandinskylab, the 2-step distilled model): the clip is encoded by its KVAE, cut into overlapping tiles, each tile upscaled in latent space, denoised in two steps by the SR DiT from its upscaled latent, decoded and blended back. Every frame is kept, at the input's frame rate. A clip longer than chunk_frames is encoded and decoded once per tile over its whole length, its DiT run in overlapping windows of chunk_frames joined in latent space. The output is allocated once and is float16 for a float16 input (Load Video's fp16; bfloat16 for a bfloat16 one), else float32; at 4x it is large (361 frames of 720p: about 32 GB in float16). The models are downloaded into models/diffusion_models, models/vae and models/latent_upscale_models on first use."

    def upscale(self, images, model, vae, scale, seed, tiles_batch_size, overlap, target_resolution, use_nabla,
                chunk_frames, chunk_overlap, decode_segment, attention):
        from ..pipelines import kandinsky_vsr as vsr

        return (vsr.upscale(images, model, vae, scale, seed, tiles_batch_size, overlap, target_resolution, use_nabla,
                            chunk_frames, chunk_overlap, decode_segment, attention, kept=_KEPT),)


# The last KVAE encode and the last denoised latents: decode_segment and target_resolution re-run the node and reuse
# both; the DiT's widgets (seed, model, tiles_batch_size, overlap, use_nabla, attention, the windows) reuse the encode.
_KEPT = (LastResult(), LastResult())
