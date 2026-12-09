# ADR-0004: Kandinsky long clips are joined in latent space, never blended in pixels

## Status

Accepted (2026-12-01)

## Context

The first version ran a clip longer than `chunk_frames` as separate passes crossfaded in pixels.
Each pass encoded, drew its noise and decoded on its own, so the frames of an overlap blended two
different detail realisations: doubled text, and detail energy 0.56-0.87 of a single pass there.

## Decision

A long clip is encoded once; per tile the latent upscaler runs over the whole latent sequence, one
degraded start is drawn for the whole sequence, the DiT runs in windows that share that input and
noise, the windows are joined in latent space, and the tile is decoded once
([Video upscale](../../guide/video-upscale.md)). Rejected: passes crossfaded in pixel space.

## Consequences

- Measured on an RTX 5090 (361 frames, 640x360, 2x, windows of 121 frames): 29.5 dB against one
  361-frame pass (the crossfade gave 26.8 dB), detail at the joins 1.0 of a single pass, every join
  within the frame-to-frame noise at `chunk_overlap` 8, 34 % faster than one pass.
- No frame is ever blended from two decodes.
