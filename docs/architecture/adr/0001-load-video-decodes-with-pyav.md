# ADR-0001: Load Video decodes with PyAV, in the stream's own colours

## Status

Accepted

## Context

A video stream is tagged with its colour matrix and range (BT.601 or BT.709, limited or full).
cv2's decoder ignores those tags, so a clip converted from YUV to RGB through it can come out with
shifted colours. PyAV comes with ComfyUI and exposes the tags.

## Decision

Load Video decodes with PyAV and converts YUV to RGB with the stream's own colour matrix and
range; an untagged stream is read as BT.601 limited range, FFmpeg's default
([Video nodes](../../guide/video-nodes.md)). Rejected: decoding with cv2.

## Consequences

- The loaded frames have the colours the file declares.
- The video nodes depend on PyAV (`av`), which ComfyUI already ships.
