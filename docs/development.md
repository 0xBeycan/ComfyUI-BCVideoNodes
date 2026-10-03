# Development

## Tests

```
python -m pytest tests
```

`tests/libs/test_chunking.py` covers the length math and
`tests/test_package.py` the node contract of all twenty-eight nodes, both without
torch or ComfyUI:
`python -m pytest tests/test_package.py tests/libs/test_chunking.py`.
`tests/pipelines/test_long_video*.py` run the samplers' chunk loop against
stubbed core nodes with real CPU tensors; it is skipped when torch is not
installed. The preprocess tests (`tests/nodes/test_nodes_*.py`,
`tests/pipelines/test_pose.py`, `tests/pipelines/test_sam3_1_multiplex_*.py`,
`tests/pipelines/test_guard*.py`, `tests/models/test_models_*.py`, ...) need
torch and, for most, ComfyUI on the path:
`PYTHONPATH=/path/to/ComfyUI python -m pytest tests`. The video node tests
(`tests/libs/test_video_*.py`, `tests/libs/test_resize.py`,
`tests/pipelines/test_video_input.py`, `tests/nodes/test_video_*.py`) write
small synthetic clips with PyAV; none reads a real clip.
`tests/libs/test_av_timing.py` states the AV timing math (the clock in both retime chains, the
Wan latent grid, S2V chunks and audio buckets, the mask rows, the FramePack positions,
interpolation and resampling counts, the stems' lengths) against core ComfyUI called directly
and the official formulas written out; `tests/libs/test_audio.py` the audio helpers against
core's resampler and audio encoder input. No model runs.
The speech tests (`tests/libs/test_script.py`, `tests/models/test_tts_*.py`,
`tests/pipelines/test_speech_router.py`, `tests/nodes/test_tts_nodes.py`) run the TTS engines
against fake engine libraries (`tests/tts_fakes.py`, put in `sys.modules`: chatterbox, qwen_tts,
faster_qwen3_tts, voxcpm, BreezyVoice's cosyvoice and their helpers), with the signatures of the
sources the engines were written from; they state the API calls each engine makes, and compare the
Chatterbox V3 Space's reference preparation and BreezyVoice's text functions with the originals
written out in the tests. No engine is installed and no model runs.
