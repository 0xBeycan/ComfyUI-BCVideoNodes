# SCAIL-2 runs its end-to-end mode, not the pose-driven mode

## Status

Accepted (2026-09-25)

## Context

SCAIL-2 has two modes. End-to-end takes the raw driving video as the pose input; pose-driven drives
the model with a rendered 3D skeleton (NLF 3D pose) instead.
[zai-org/SCAIL-Pose](https://github.com/zai-org/SCAIL-Pose/tree/519c7f54cb972e7f92684213b7ef6c3e05a8f3b2)
marks end-to-end "(Recommended)", "More accurate and easier than pose-driven for most cases", and
keeps pose-driven for extremely challenging inputs.

## Decision

The pack runs the end-to-end mode. The pose-driven mode is not planned; it is added only if a need
for it appears.

## Consequences

- No NLF model, no skeleton render and no preprocess nodes for them.
- Added later, it follows the layers: the NLF model as its own `models/` package, the render in
  `pipelines/`, new preprocess nodes, and no change to the SCAIL-2 sampler (it takes any pose
  video and colored mask).
