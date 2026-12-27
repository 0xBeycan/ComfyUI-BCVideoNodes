# The TTS pod run measures through ai-gauge's queue on each pack's ComfyUI, and changes nothing in the pack

## Status

Accepted (the run's shape is the lead's brief; these choices are made where the evidence settles them)

## Context

The TTS core needs one GPU session (docs/process/tts-pod-run.md) to measure every engine against alpha's upstream
runtimes and ZONOS3-Mini's and IndexTTS-2.5's own, to time them, to decide whether the CUDA-graph step stays on under
ComfyUI's cudaMallocAsync, and to make and upload the models job's files.

## Decision

- Every engine runs as ComfyUI prompts on its pack's own node surface (alpha's ComfyUI in its own venv, this pack's in
  the image's), queued, run, pulled and gated by ai-gauge; speed is read from the same jobs (the runner's node
  timings, the pack's per-line step log, its VRAM samples). Rejected: an in-process benchmark script calling the
  engines: scripts import only models/ and libs/ (tests/unit/test_layers.py), so it would restate pipelines/tts.py's
  settings, and alpha would need a second harness, so the two sides would not be timed the same way.
- The graphs verdict reaches the pack from outside it: a `.pth` line in the ComfyUI venv installs
  scripts/tts_pod_switch.py, which sets `decode.ASYNC_ALLOCATOR_GRAPHS` when the pack imports decode.py; the
  graphs-off speed run is a run of its own (another setup hook, so another config hash). Rejected: an environment
  variable read by decode.py: a test switch in the product, and one the config hash would not see.
- The upload only adds; the old pickles stay until the tts branch reaches main, then go in a commit of their own
  (`upload_tts_models.py --delete-old`, with the release check). Rejected: one commit that adds and deletes: alpha and
  the released versions still download the pickles until then.

## Consequences

- A recipe that does not fit a pack's surface fails on this machine (ai-gauge's job build and ComfyUI's validation),
  not on the pod; the local trial runs the whole automation on tiny files first.
- The ZONOS3-Mini and IndexTTS-2.5 upstream runs are not queue jobs: their speech is measured by queue jobs, their
  timings and logs come back by the session's copy of the pod's work folder, not by ai-gauge's pull.
