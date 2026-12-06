# ADR-0002: ViTPose flip test, SAM 3.1 Multiplex A/B switches and M4 options not adopted

## Status

Accepted (2026-09-24)

## Context

The preprocess was built with several optional behaviours to compare against its defaults: the
ViTPose flip test, SAM 3.1 Multiplex A/B switches (`anchor_memory`, `anchor_output`,
`conditioning_frames`, `memory_selection`, `anchor_score_gate`, `seed_cleaning`, `anchor_matching`,
`unmatched_counting`) and the M4 mask-threshold options (`uniform_mask_threshold`,
`m4_anchor_frames`).

## Decision

The maintainer did not adopt them: the flip test, the six switches other than `anchor_matching`
and `unmatched_counting`, and the M4 options were removed with their code and tests. `anchor_matching` and `unmatched_counting` stay, defaulting to the pack's own behaviour
(bit-identical there), for the multi-person work ([Roadmap](../../product/roadmap.md)).
`mask_threshold` stays as `box_keypoint`'s prompted-frame cut.

## Consequences

- The defaults did not change: every output stayed as it was.
- Bringing one of them back is a new decision, made on new evidence.
