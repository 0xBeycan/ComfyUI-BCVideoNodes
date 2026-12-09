# Kandinsky Video Upscale keeps every frame at the input's rate

## Status

Accepted (2026-12-01)

## Context

The official ComfyUI node of Kandinsky 6.0 VSR 2.0 resamples the clip to 24 fps (dropping frames),
cuts it to at most 361 frames, and cuts a clip down to 1 + 8k frames. An upscaler that changes the
frame count or the frame rate breaks every node after it that expects the clip it gave.

## Decision

Kandinsky Video Upscale keeps every frame at the input's rate: the frame count and the frame rate
never change. The tail is padded with the last frame to 1 + 8k and cut back after the pass. A clip
longer than `chunk_frames` runs over its whole length ([2026-12-01-kandinsky-latent-join](2026-12-01-kandinsky-latent-join.md)).
Rejected: porting the official 24 fps resampling, its frame dropping and its 361-frame cut.

## Consequences

- A clip of at most `chunk_frames` frames is one official pass, bit-identical to the official
  node.
- Any length and any frame rate go through; memory grows with the clip
  ([Video upscale](../../guide/video-upscale.md)).
