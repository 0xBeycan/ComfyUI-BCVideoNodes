# The TTS settings a user rarely changes are on one Options node per engine

## Status

Accepted (the split onto Options nodes is the maintainer's decision; the split rule and the surface are built for
his review)

## Context

The TTS voice nodes grew to carry every upstream control: sampling, guidance, caps, retries, text normalisation,
precision, and for ZONOS3-Mini and IndexTTS-2.5 a dozen more. Most are set once and never touched, and they bury the
few a user sets per voice. ComfyUI's frontend (1.61) can also hide an input behind its "advanced" toggle (the input
option `advanced: True`), which keeps every setting on the node itself.

## Decision

Each engine gets one Options node (Qwen3-TTS, VoxCPM2, ZONOS3-Mini, IndexTTS-2.5 Options) whose output plugs into an
optional `options` input of every node of that engine, as FlashVSR+ Options does; not connected, upstream's
defaults, so the same settings reach the engine as before. The rule (pipelines/tts.py): the voice node keeps what
defines the voice and what a user sets per voice; what tunes how the engine draws and bounds a line is on the
Options node. ComfyUI's `advanced` input flag is not used: it is a per-node view setting of one frontend version, it
leaves the settings on every voice node (one Options node feeds several voices), and the pack already has the
Options node pattern.

## Consequences

- A voice node shows only its own settings; one Options node can tune several voices of an engine.
- Moving a widget between a voice node and its Options node changes saved workflows' widget values; it is done
  before the first release, and later only with the node-surface rules.
- A setting a user does change often on some voice must be argued back onto the voice node by the rule, not hidden
  there by habit.
