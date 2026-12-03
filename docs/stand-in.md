# Stand-In

Stand-In (WeChatCV, arXiv 2508.07901, Apache-2.0) keeps one person's identity
across a Wan 2.2 T2V generation from a single reference face image, with no
face embedding: the reference runs through the model beside the video and the
video attends to it. Its weights exist for the T2V A14B experts only; there are
no I2V weights, so an I2V model is refused.

Wiring: Load Image -> BCNodes' BiRefNet background removal (`mask`) ->
**Stand-In Preprocess** -> `stand_in` of the [Wan T2V Sampler](wan.md#bcvwant2vsampler--wan-t2v-sampler),
which then runs Stand-In on both experts, each with its own weights.

Status: written and tested against the official code on a toy model; not yet
run with the real weights.

Sampling: Stand-In's official Wan 2.2 run is the base T2V A14B experts with no
distill LoRA, euler, scheduler simple, shift 5, 20 steps, `split_step` 9 (the
expert switch at timestep 875), cfg 5.0 on both experts, 832x480, 81 frames
(5.33 s on a 16 -> x2 -> 30 clock, 5.0 s at 16 fps saved at 16), with Wan's
default negative prompt. The Wan T2V Sampler's defaults are the lightx2v 4-step
preset (shift 5, simple, 4 steps, split 2, euler, cfg 1), which a widget default
cannot change when `stand_in` is connected: set the official values by hand.
Stand-In with the lightx2v preset is untested by its authors on Wan 2.2 (their
only distill example is Wan 2.1).

## `BCVStandInPreprocess` — Stand-In Preprocess

The reference image, made as the official preprocessor makes it, and the
strength Stand-In runs with.

- in: `image` (the photo; a batch gives one reference per photo, and the
  sampler takes one), `mask` (1 on the person, 0 on the background)
- widgets: `crop_scale` 1.5, `size` 512, `strength` 1.0 (multiplies Stand-In's
  LoRA on the reference tokens; 1.0 is the official setting)
- out: `stand_in` (BCV_STAND_IN: the reference and the strength, for the Wan
  T2V Sampler), `reference` (IMAGE, `size` x `size`, for a preview)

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

## Stand-In in the Wan T2V Sampler

With `stand_in` connected, the sampler patches both experts (its own clone of
each, the one ModelSamplingSD3 makes; the models connected stay as they are),
the reference encoded once by the VAE as one latent frame. What runs, per
block, as in the official code: the
reference, patchified by the model's own patch embedding, gets the timestep-0
modulation, Stand-In's rank-128 LoRA on its q, k and v (times `strength`),
attention to the reference keys only, and the FFN, and never the text. The
video's queries attend to the video keys and the reference keys. RoPE: the
reference sits one frame before the video's first and at a spatial block right
after the video grid (the official positions; Kijai's `freq_offset` 0).

The reference's keys and values depend on neither the video, the text nor the
timestep, so they are computed once per sampling run, when the model is first
called (and again only if the latent size changes), and reused for every step
and for the uncond pass; they are dropped when the run ends. Each expert's run
computes its own. They hold about 0.84 GB of VRAM per expert during its run at
512 px (40 blocks x keys and values of 1024 tokens x 5120, bf16); the reference
adds 1024 tokens to every self-attention.

Weights: the official `Stand-In_wan2.2_T2V_A14B_high.ckpt` (the high-noise
expert) and `..._low.ckpt` (the low-noise one) of `BowenXue/Stand-In` (fp32,
629 MB each), downloaded from the copies in
[beycanai/video-models](https://huggingface.co/beycanai/video-models) (`stand_in/`)
into `ComfyUI/models/stand_in/` the first time a
sampler runs Stand-In (a file already there, or in a `stand_in` path of
ComfyUI's extra model paths, is used as it is). No core loader loads them:
Stand-In is a patch of the model, not a ComfyUI LoRA. They are read with
torch's weights-only reader; a checkpoint it refuses (one that would run code)
is refused with an error. To turn such a checkpoint into one of tensors only,
once, from a source you trust (this load runs the checkpoint's pickle code):

    python -c "import torch; sd = torch.load('in.ckpt', weights_only=False); sd = sd.get('state_dict', sd); torch.save({k: v.contiguous() for k, v in sd.items()}, 'out.ckpt')"
