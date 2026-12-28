# Step-Audio-EditX leaves the pack

## Status

Accepted

## Context

Step-Audio-EditX Edit re-synthesised a generated line to change its emotion, speaking style or pace, to add
non-verbal sounds (laughter, breathing, sighs), to denoise it or to take its silences out, before the video was
generated on the speech. It came with the speech nodes from `alpha` and was out of the TTS core's scope: it ran
in a worker process of its own venv (vLLM 0.14, transformers 4.57, its own torch) that the user built by hand,
on Linux x86_64 with an NVIDIA GPU only, in about 12 to 15 GB of VRAM. Its files on the Hub were the released
ones, pickles (`flow.pt`, `hift.pt`, the Paraformer's `model.pt`) and ONNX models among them.

It speaks Mandarin, English, Sichuanese, Cantonese, Japanese and Korean: in the maintainer's listening, Turkish
lines came out broken, and its emotion edits were weak. The engines on the TTS core set emotion when they
generate a line (ZONOS3-Mini's steering, IndexTTS-2.5's emotion vectors and text), and ZONOS3-Mini Speech Edit
edits a line's words in 43 languages, Turkish included.

## Decision

Step-Audio-EditX is removed: its node, pipeline, worker, tests and docs from the pack (on `tts` and on `alpha`),
and `tts/step_audio_editx/` from beycanai/tts-models in the moving commit (`scripts/upload_tts_models.py`,
`DELETES`). It is not ported onto the TTS core.

What the speech edit nodes share stays in `pipelines/speech_edit.py`: the rows of `target_text` and the timeline
rebuilt around the edited lines, which ZONOS3-Mini Speech Edit uses.

## Consequences

- An existing line's emotion or style is no longer changed after the fact: the line is generated again with the
  emotion set.
- Every speech model the pack runs runs in ComfyUI's process; none needs a venv of its own, and the Hub holds no
  pickle the pack downloads.
