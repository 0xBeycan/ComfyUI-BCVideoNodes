# Vision

## Problem

ComfyUI's Wan Animate, Wan Animate 2 and SCAIL-2 conditioning nodes generate one fixed-size
chunk. A whole video takes the chunks chained by hand, a preprocess (pose, person mask, face crops)
built from many nodes, and a pose or mask that fails is seen only after the expensive sampling.
Whole-clip tensors held in ComfyUI's cache cost RAM.

## Solution

Small nodes that work in any video pipeline: load a video at the model's size, pose, the SAM 3.1
Multiplex person mask, face crops, guards that check the pose and the mask before sampling, and
long-video samplers that chain fixed-size chunks into a video of the frame count set, through
core's own conditioning and sampling nodes. Video upscaling, saving and comparing close the loop.

## Target users

ComfyUI users who animate a character from a driving video or replace a person in one, and who
wire their own workflows.

## Differentiation

Every node is measured for correctness, speed and RAM / VRAM; the pack stays in step with core by
calling core's own nodes; a bug found in core or an upstream model is fixed here and reported
upstream.

## Market

<!-- Living form — starts empty. Competitor research happens
during development (spec lane) to diversify and decide features; give each
row a source + date. -->

| Alternative | What they do well | Gap / weakness | Our angle |
| ----------- | ----------------- | -------------- | --------- |

## Scope

**In scope:** the node groups in `README.md` §Documentation.

**Out of scope (for now):** what [Roadmap](roadmap.md) lists as later or not planned.
