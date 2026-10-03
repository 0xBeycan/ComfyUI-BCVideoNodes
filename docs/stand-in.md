# Stand-In

Stand-In (WeChatCV, arXiv 2508.07901, Apache-2.0) keeps one person's identity
across a Wan 2.2 T2V generation from a single reference face image, with no
face embedding: the reference runs through the model beside the video and the
video attends to it. Its weights exist for the T2V A14B experts only; there are
no I2V weights, so Stand-In Apply refuses an I2V model.

Wiring: Load Image -> BCNodes' BiRefNet background removal (`mask`) ->
**Stand-In Preprocess** -> **Stand-In Apply** on the high-noise expert (its
`HIGH` weights) and again on the low-noise expert (its `LOW` weights, the same
reference) -> the two-expert sampling as usual.

Status: written and tested against the official code on a toy model; not yet
run with the real weights.

## Stand-In Preprocess

The reference image, made as the official preprocessor makes it.

- in: `image` (the photo; a batch gives one reference per photo), `mask` (1 on
  the person, 0 on the background)
- widgets: `crop_scale` 1.5, `size` 512
- out: `reference` (IMAGE, `size` x `size`)

The background (mask 0) is painted white; a soft mask blends over white. Hair,
neck and clothes stay, the official preprocessor's and the paper's policy (its
ComfyUI node's default whitens the neck and clothes too). The face is the
largest person's (YOLOv10x) face box from the ViTPose-H face keypoints, the box
Face Crop cuts; the official preprocessor runs a face detector instead. A
square of `crop_scale` times the box's longer side is cut around its centre,
cut again at the photo's edges and padded to a square with white, centred, then
area-resized to `size`. A face box within 10 px of all four borders means the
face fills the photo, which is then padded whole; a photo without a person is
used whole, padded, with a warning. The detection models are downloaded on
first use ([Models](models.md)).

## Stand-In Apply

- in: `model` (one Wan 2.2 T2V A14B expert), `vae` (the Wan 2.1 VAE),
  `reference` (one image, from Stand-In Preprocess)
- widgets: `weights` (from `models/loras`: that expert's Stand-In file),
  `strength` 1.0 (multiplies Stand-In's LoRA; 1.0 is the official setting)
- out: `model`

What runs, per block, as in the official code: the reference, encoded as one
latent frame and patchified by the model's own patch embedding, gets the
timestep-0 modulation, Stand-In's rank-128 LoRA on its q, k and v, attention to
the reference keys only, and the FFN, and never the text. The video's queries
attend to the video keys and the reference keys. RoPE: the reference sits one
frame before the video's first and at a spatial block right after the video
grid (the official positions; Kijai's `freq_offset` 0).

The reference's keys and values depend on neither the video, the text nor the
timestep, so they are computed once per sampling run, when the model is first
called (and again only if the latent size changes), and reused for every step
and for the uncond pass; they are dropped when the run ends. Each expert's run
computes its own. They hold about 0.84 GB of VRAM per expert during its run at
512 px (40 blocks x keys and values of 1024 tokens x 5120, bf16); the reference
adds 1024 tokens to every self-attention.

Weights: Kijai's fp16 safetensors (`Stand-In_wan2.2_T2V_A14B_HIGH_fp16`,
`..._LOW_fp16`, from `Kijai/WanVideo_comfy`, `LoRAs/Stand-In/`) or the official
`.ckpt` files (`BowenXue/Stand-In`), which are read with torch's weights-only
reader: a checkpoint it refuses (one that would run code) is refused with an
error, and the safetensors conversion is the file to use. To convert such a
checkpoint yourself once, from a source you trust (this load runs the
checkpoint's pickle code):

    python -c "import torch, safetensors.torch as st; sd = torch.load('in.ckpt', weights_only=False); sd = sd.get('state_dict', sd); st.save_file({k: v.contiguous() for k, v in sd.items()}, 'out.safetensors')"

The node takes the files from `models/loras/`; it does not download them. Stand-In is a patch of
the model, not a ComfyUI LoRA: do not load these files with a LoRA loader.
