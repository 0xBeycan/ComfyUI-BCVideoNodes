# Wan video

Wan 2.2 generation nodes for the silent video path of an audio-video generation: image-to-video
conditioning with any number of start and end frames, SVI 2.0 Pro's chunk conditioning, and a
sampler that chains SVI Pro chunks into a video of any length. Category `BCVideoNodes/Wan`. Their
keys, names and widgets are provisional.

## Wan Image To Video

Wan image-to-video conditioning, built as core's First-Last-Frame node builds it: a clip of
`length` frames (gray, or `ref_pad_image`), the start images first and the end images last,
VAE-encoded, with a mask that marks the given frames known.

- in: `positive`, `negative`, `vae`, `width` 832, `height` 480, `length` 81 (rounded down to
  4k+1), `batch_size` 1; optional `start_images`, `end_images`, `ref_pad_image` (IMAGE),
  `clip_vision_output`
- out: `positive`, `negative` (with `concat_latent_image` and `concat_mask`), `latent` (empty)

Every start frame is known on its own row of the mask, for any count (the pixel-row layout of
core's First-Last-Frame node and of the official Wan `get_i2v_mask`). Core's Wan Image To Video
marks whole latents instead, so a start of 2, 3, 4, 6, ... frames leaves the frames of its last,
partial latent unknown although they are in the encoded clip. For 1, 5, 9, ... start frames the
two are equal, and with one start and one end frame this node equals core's First-Last-Frame node.

`ref_pad_image` fills the frames between the start and the end with its first frame instead of
gray, unpinned (SVI 2.0's anti-drift padding; core's `ref_pad_image`). `clip_vision_output` is
set as it is: Wan 2.1 I2V and FLF models read it, Wan 2.2 A14B has no image branch and ignores it.

## Wan SVI Pro Conditioning

One chunk of SVI 2.0 Pro (the SVI 2.0 Pro LoRAs on Wan 2.2 I2V A14B).

- in: `positive`, `negative`, `anchor_samples` (LATENT: the start image encoded alone; its first
  latent is used), `length` 81, `motion_latents` 1; optional `prev_samples` (the previous chunk's
  sampled latent)
- out: `positive`, `negative`, `latent` (empty)

`concat_latent_image` is the anchor latent, the previous chunk's last `motion_latents` latents
(none for the first chunk) and padding; `concat_mask` marks the anchor latent known, the motion
latents not, as the official SVI 2.0 Pro pipeline does. The padding is zero in the model's
normalised latent space (Wan 2.1's latent mean as a raw latent), not an encoded image: core
normalises the concat latent before the model reads it. Every chunk after the first adds
`length` - 1 - 4 x `motion_latents` new frames (76 for 81 and 1): its first latents decode the
anchor and the previous chunk's motion and are dropped.

## Wan Long Video Sampler

An arbitrarily long Wan 2.2 video from SVI 2.0 Pro chunks.

- in: `high_model`, `low_model` (the I2V A14B experts with the SVI 2.0 Pro LoRAs), `positive`,
  `negative`, `vae`, `width` 832, `height` 480, `frames_per_chunk` 81, `chunks` 3, `total_frames`
  0, `motion_latents` 1, `shift` 5, `sampler_name` euler, `scheduler` simple, `steps` 4,
  `split_step` 2, `cfg` 1, `seed`, `seed_mode` increment; optional `start_image`,
  `t2v_high_model`, `t2v_low_model`, `color_anchor_strength` 0
- out: `images`, `latent` (the latent of the whole video)

Each chunk is conditioned as Wan SVI Pro Conditioning does it, on the anchor latent and the
previous chunk's last latents, and the chunks hand their latents on: nothing is decoded and encoded
between chunks. The output latent is the first chunk's latents and every later chunk's latents
after its anchor and motion latents; it is decoded once, at the end. `total_frames` above 0 runs
as many full chunks as it needs and cuts the output to it; 0 runs `chunks` chunks and keeps every
frame (`frames_per_chunk` + (`chunks` - 1) x new frames: 81, 157, 233, ... for 81 and 1).

The first chunk starts from `start_image` (its first frame, encoded alone, is the anchor of every
chunk), or, with no start image, is a T2V clip from the T2V experts: its first latent, frame 0
encoded alone (the Wan VAE is causal), is then the anchor of the SVI Pro chunks after it.
Connect one of the two.

Every chunk samples with both experts, as a pair of core KSamplerAdvanced: the high expert for
steps 0 to `split_step` - 1 with the noise added, the low expert from `split_step` on its leftover
noise. `split_step` 0 runs the low expert alone, `steps` or more the high expert alone. The
schedule is read from the high expert after ModelSamplingSD3 at `shift`. The defaults are the
lightx2v 4-step preset: shift 5, simple, 4 steps, split 2, euler, cfg 1, sigmas 1, 0.9375, 0.8333,
0.625 (timesteps 1000, 750, 500, 250); split 2 is also Wan 2.2 I2V's own expert boundary (timestep
900). `seed_mode` increment seeds chunk i with `seed` + i.

`color_anchor_strength` above 0 moves the frames of every chunk after the first toward the first
chunk's colours after the decode, one Lab mean and std transform per chunk (Segment Color Match's
`reinhard`). For MKL or another reference, use Segment Color Match on `images` with
`first_segment_frames` = `frames_per_chunk` and `segment_frames` = the new frames per chunk.

When `images` is not connected the chunks are sampled and the decode is skipped (see
[Unused outputs](unused-outputs.md)).
