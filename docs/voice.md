# Voice conversion and separation

RVC voice conversion and training, and speech separation, in `BCVideoNodes/Audio`. The node keys,
names and widgets are provisional until the owner confirms them.

Two flows:

- **Identity pass on generated speech**: speech (BCV_SPEECH) -> RVC Convert -> the converted speech,
  on the same timeline, into the mix.
- **Voice conversion of a driving video** (Animate / SCAIL): the video's audio -> Separate Speech ->
  `speech` into RVC Convert's `audio` -> the converted speech and `background` into the mix. The stems
  add up to the input, so the background mixes back exactly as it was.

The model files live in ComfyUI's models folder and are never downloaded by the nodes (see
[Models](models.md#voice-conversion-and-separation)). The optional Python packages are imported only by the node that
needs them; a missing one stops that node with the `pip install` command:

| Package | Needed for |
|---------|------------|
| `faiss-cpu` | an RVC retrieval index (convert with an index, training) |
| `pyworld` | `f0_method` `harvest` |
| `praat-parselmouth` | `f0_method` `pm` (GPL-3.0) |
| `demucs` | Separate Speech with `htdemucs_ft` |
| `scikit-learn` | training on more than 200000 feature rows (about 66 min of audio) |

ContentVec runs through `transformers`, which comes with ComfyUI.

## RVC Loader

- widgets: `model` (a `.pth` voice in `models/rvc`, subfolders included), `index` (`none` or an
  `.index` in `models/rvc`: the voice's `added_` index)
- out: `rvc_model` (BCV_RVC_MODEL)

Loads any RVC voice: v1 (256-dim) or v2 (768-dim) features, with or without pitch, 32, 40 or 48 kHz.
The weights stay in the loader's cache under ComfyUI's model management (Wan evicts them when it
needs the room; ComfyUI-BCNodes' full clear drops them).

## RVC Convert

- in: `rvc_model`; `speech` (BCV_SPEECH) or `audio` (AUDIO), exactly one
- widgets: `pitch_shift` 0 (semitones), `f0_method` `rmvpe` (`harvest`, `pm`), `index_rate` 0.75,
  `protect` 0.33, `rms_mix_rate` 0.25, `out_sample_rate` 0 (the input's rate), `speaker_id` 0,
  `unvoiced_f0` `interpolate` (`zero`), `seed` 0
- out: `speech` (BCV_SPEECH, the input's line timings), `audio` (AUDIO, mono)

The timeline is kept to the sample:

- the output has exactly `round(samples_in x out_rate / in_rate)` samples;
- every line converts in one call (one segment for a line under 65 s) and lands on the samples its
  `start_s` - `end_s` span maps to; the gaps between the lines stay digital silence; an AUDIO
  converts whole (split at its quietest points past 65 s, every segment on its own samples).

Upstream RVC returns up to 25 ms less than it was given (its HuBERT frame count is
floor((n - 400) / 320) + 1 and it crops the padding off both ends), and its split segments of long
inputs shift what follows by 10 ms at about half of the splits. Here each segment is cut from its
start to exactly the samples it maps to; the 3 s of padding around it covers the shortfall.

What the widgets do, as upstream RVC WebUI (its single-inference defaults):

- `index_rate`: each content frame is replaced by this share of the mean of its 8 nearest
  training-set frames in the index, weighted 1 / distance^2. The index swaps in the training voice's
  sounds, so a language missing from the training set leaks the others' accent; lower it for such a
  language.
- `protect`: unvoiced frames take only this share of the retrieved features (0.5: off).
- `rms_mix_rate`: the output loudness envelope, 0 the input's, 1 the voice's own.
- `unvoiced_f0`: RVC main (2026-07) fills unvoiced frames by interpolation in training and
  conversion, which leaves `protect` without effect; RVC up to 2.2, the pretrained_v2 base and most
  shared voices keep them at 0 (`zero`). Convert with the setting the voice was trained with.

ContentVec features: layer 12 (`last_hidden_state`) for v2 voices, layer 9 through the final
projection for v1, as upstream. The whole output is scaled down only if its peak would pass 0.99.

## RVC Dataset Prep

- in (optional): `audio` (each batch item a clip), `speech` (each line a clip)
- widgets: `name`, `folder` (a folder of audio or video files; empty: only the inputs),
  `sample_rate` `40k` (`32k`, `48k`), `f0_method` `rmvpe`, `slice_seconds` 3.7, `unvoiced_f0`
  `interpolate`
- out: `dataset` (BCV_RVC_DATASET)

Writes the training set to `output/rvc/<name>/` as RVC does: each source mono at the model rate
through a 48 Hz high-pass, cut at its silences, then into `slice_seconds` pieces 0.3 s apart (every
chunk's tail kept), normalised; no denoise. Then the pitch and the ContentVec features of every
piece, the file list (with two 3 s silence entries) and `config.json`. Lossless sources at or above
the model rate: a 24 kHz TTS gives a 48k model nothing above 12 kHz. For a voice across languages,
give every language a similar share (30-50 min in all, RVC's FAQ: 10-50 min).

## RVC Train

- in: `dataset`
- widgets: `epochs` 300, `batch_size` 8, `save_every` 25, `cache_in_gpu` on, `fp16` on, `resume` on
- out: `rvc_model` (the final voice, for RVC Convert)

Trains a v2 pitch-guided voice from the pretrained_v2 HiFi-GAN base at the dataset's rate:
`models/rvc_base/pretrained_v2/f0G<rate>.pth` and `f0D<rate>.pth` must be there (a missing one is an
error, never a silent start from scratch). The retrieval index is built first; the voice is saved
every `save_every` epochs as `models/rvc/<name>/<name>_e<epoch>_s<step>.pth` and at the end as
`<name>.pth`, beside the index. The training checkpoints (`G_latest.pth`, `D_latest.pth` in the
experiment folder) let a stopped run resume. Interrupting the queue stops training at the next
step. Pick the checkpoint by listening and speaker similarity, not by the loss.

The training loop is upstream's (AdamW 1e-4, betas 0.8 / 0.99, lr decay 0.999875 per epoch, mel loss
x 45, KL x 1, the v2 multi-period discriminator, length buckets of 1-9 s), in one process on one GPU.

## Separate Speech

- in: `audio`
- widgets: `separator` `mel_band_roformer_kim` (`htdemucs_ft`), `overlap` 2
- out: `speech`, `background` (AUDIO, each with the input's rate, channels and length)

`mel_band_roformer_kim` is Kim's vocal Mel-Band-RoFormer (vocals SDR 10.98 in ZFTurbo's table), run
on 8 s chunks at 44.1 kHz stereo, faded over a tenth of a chunk and averaged where `overlap` chunks
cover a sample. `htdemucs_ft` is Demucs v4 fine-tuned, through demucs' own split (25 % overlap, one
shift). The speech is resampled back to the input's rate and length; `background` is the input minus
the speech, so `speech + background` is the input sample for sample.
