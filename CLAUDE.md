# ComfyUI-BCVideoNodes

## What this is

ComfyUI custom nodes for Wan Animate and SCAIL-2: the preprocess (pose, SAM 3.1 Multiplex person
mask, face crops, pose and mask guards, SCAIL-2 colored masks and their guard), three
long-video samplers, the video nodes (Load Video, Get Video Info, Load Reference Image, Conform
Video, Save Video, Video Comparer, with their player in `web/js/`) and Kandinsky Video Upscale
(Kandinsky 6.0 VSR 2.0, kandinskylab's 2-step distilled video super-resolution). The 22 node keys are locked,
and so is everything ComfyUI reads from a node (inputs, types, order, defaults, ranges, return
types, categories, display names), because saved workflows depend on it: a change to it needs
the owner. `tests/test_package.py` and the gate's
`NODE_KEYS` pin the keys, their order, display names and categories.

The audio-video (AV) layer is being added on top: the AV contract (the types and timing every AV
node shares, Contracts below), its first node, AV Clock (`BCVAVClock`, the 23rd key), the audio
nodes after the speech: Audio Mix, Speech Segments and Speech QA (`BCVAudioMix`,
`BCVSpeechSegments`, `BCVSpeechQA`, keys 24 to 26), the silent Wan video path (Wan T2V Sampler,
Wan I2V Long Video Sampler, Frame Interpolate, Frame Resample, Segment Color Match, keys 27 to
31), the speech nodes (keys 32 to 39): Script Parse, the voice and design nodes (Qwen3-TTS Voice
Design, Clone and Custom Voice, VoxCPM2 Voice Design and Clone, BreezyVoice Voice) and the Speech
Router, and the audio-driven Wan (S2V) nodes (keys 40 to 42): Wan S2V Model Loader, Wan S2V Long Video Sampler (the segment planner inside) and
Bernini Config (`BCVBerniniConfig`), and Stand-In Preprocess and Prompt Timeline
(`BCVStandInPreprocess`, `BCVPromptTimeline`, keys 43 and 44), and the voice conversion and separation
nodes (`nodes/voice.py`, keys 45 to 50): RVC Loader, RVC Convert, RVC Golden Pack, RVC Dataset
Prep, RVC Train and Separate Audio, the video-to-audio nodes (`nodes/v2a.py`, keys 51 to 53):
HunyuanVideo-Foley Loader, HunyuanVideo-Foley and LTX Foley, and Step-Audio-EditX Edit
(`BCVStepAudioEdit`, key 54), the speech's edit pass before it is locked, run by a worker in
Step-Audio-EditX's own venv, and CoInteract Long Video Sampler and CoInteract Config
(`BCVCoInteractLongVideoSampler`, `BCVCoInteractConfig`, keys 55 and 56), and Speech Preview, Save
Speech and Load Speech (`BCVSpeechPreview`, `BCVSaveSpeech`, `BCVLoadSpeech`, keys 57 to 59): a
speech shown in the node, kept as one FLAC file with its lines, loaded back. The AV nodes are
pre-release: their keys, display names and widgets are provisional until the owner confirms them.

SAM naming: the SAM nodes and their code are named after the one model they run, SAM 3.1
Multiplex. Display names read "SAM 3.1 Multiplex ...", modules `sam3_1_multiplex`, constants
`SAM3_1_MULTIPLEX_*`, classes `SAM3_1Multiplex*` (in identifiers the dot of 3.1 is an underscore).
The node keys `BCVSAM3*`, the `SAM3_CONFIG` type and the input names keep the old spelling,
because saved workflows use them.

## Layout

Four layers, `nodes -> pipelines -> models -> libs`:

- `nodes/`: the ComfyUI surface only (INPUT_TYPES, tooltips, DESCRIPTION, ComfyUI types in and
  out, one pipeline call). One file per domain.
- `pipelines/`: flows that combine models and libs, and their config dataclasses.
- `models/`: one package per model (architecture, wrapper, model-specific pre/post-processing,
  adapters over ComfyUI core models), plus `models/common/`.
- `libs/`: model-independent code.

`web/js/` is the frontend, outside the layers: plain ES modules ComfyUI serves from the root
`WEB_DIRECTORY`, no build step.

```
__init__.py          registration only: the 59 node classes, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS,
                     WEB_DIRECTORY = "./web", the link stamp of the unused heavy outputs (register_link_stamp,
                     which also hooks stamps_last to the server's startup), Load Video's plan route
                     (register_plan_route), the Prompt Timeline's token, image list and thumbnail routes
                     (register_timeline_routes), the full-clear hook (register_full_clear_hook)
nodes/               common (the PREPROCESS and VIDEO categories, the AV nodes' WAN, WAN_AUDIO, AUDIO and WAN_STAND_IN,
                     the widget specs the samplers share: CHUNK_SEED, DENOISE, SIGMAS_OVERRIDE(_MODELS);
                     SPEECH_SOURCES, where a speech input's speech comes from (the RVC, S2V and CoInteract
                     tooltips); _config, _ConfigNode; the loaders' file helpers
                     _input_files, _missing_file, _annotated_path (a request's file, kept inside its folder),
                     _file_changed, and the savers' _workflow_metadata),
                     unused_outputs (the
                     unused-heavy-outputs helper: LinkStamp, register_link_stamp, stamps_last, heavy_wanted, wants,
                     drop_unwanted, drop_unlinked_heavy), sampler, pose (Pose Detection, Pose Config, the
                     pose_model widget's POSE_MODELS), sam3_1_multiplex (and track_reference: the character on
                     a reference image), face, guard,
                     preprocess (the two WanAnimate wrappers, composed of the nodes above),
                     scail2 (SCAIL-2 Colored Mask, the SCAIL-2 Preprocess wrapper, SCAIL-2 Preprocess Guard),
                     video_input (Load Video, Get Video Info, Load Reference Image, Conform Video),
                     video_output (Save Video, Video Comparer), kandinsky_vsr (Kandinsky Video Upscale),
                     full_clear (drop_cached_models: the hook ComfyUI-BCNodes' full clear calls, and its
                     registration), av (AV Clock), audio (Audio
                     Mix, Speech Segments, Speech QA), wan (Wan T2V Sampler, Wan I2V Long Video
                     Sampler), interpolation (Frame Interpolate, Frame Resample), color
                     (Segment Color Match), tts (Script Parse, the voice and design nodes, the Speech Router),
                     wan_audio (the S2V nodes: Wan S2V Model Loader, Wan S2V Long Video Sampler, Bernini
                     Config),
                     stand_in (Stand-In Preprocess), prompt_timeline (Prompt Timeline, its IS_CHANGED on the
                     keyframe files; the token meter's route, the image list and thumbnail routes of the
                     keyframe gallery and lane),
                     voice (RVC Loader, RVC Convert, RVC Golden Pack, RVC Dataset Prep, RVC Train, Separate Audio),
                     v2a (HunyuanVideo-Foley Loader, HunyuanVideo-Foley, LTX Foley; the BCV_HUNYUAN_FOLEY type),
                     speech_edit (Step-Audio-EditX Edit), cointeract (CoInteract Long Video Sampler,
                     CoInteract Config), ab (ab_switches: the pod A/B experiment switches, below),
                     speech_io (Speech Preview, Save Speech, Load Speech)
pipelines/           long_video (the chunk loop), sampling (the schedule, sampler, their combos, step logger,
                     chunk seed and two-expert split the Wan samplers share), wan_conditioning (the I2V / FLF and
                     SVI 2.0 Pro conditioning, the end-locked SVI Pro chunk's in-sequence end latent),
                     wan_chunk_loop (the Wan I2V chunk loop: svi_pro chained in latent space and decoded chunk
                     by chunk as the official SVI run, standard chained on the decoded frames, both from the
                     Prompt Timeline's keyframe at frame 0 (the start image) or a given clip, on the
                     end-locked plan with the other keyframes (a chunk ending on each); the two shifted
                     experts and their schedule, the decode; the pod experiments it takes, the Well-Made
                     method's arms among them), wan_t2v (the Wan T2V clip),
                     frame_resample (Frame Interpolate and Frame Resample on the clock), pose, sapiens2_pose (Pose Detection with a Sapiens2 pose_model:
                     Sapiens2 body, feet and hands, ViTPose-H face), face, scail2 (the colored masks, the driving video
                     on black, face_crop's face close-up: the face box, the window of the generation's size
                     over face_crop_upscale (lowered so the box is never cut; black past the source's edges),
                     the extra reference's mask on black), guard/ (config, common, pose, mask, reference, report, timeline, combine,
                     scail2), sam3_1_multiplex/ (config, prompt, pose, prompt_pose, refine, track: the entry
                     the node calls), video_input (Load Video, read_image (an image file as core's Load Image
                     reads it), Load Reference Image (fitted and at the source size), Conform Video),
                     kandinsky_vsr (Kandinsky Video Upscale: the one-pass flow (the official's) and the long
                     clip's, tile by tile over the whole clip with the DiT in latent windows joined in latent
                     space; the frames as the encoder takes them, the encode, the latent upscaler (in pieces
                     with temporal context), the degraded start, π-Flow, the decode in segments, the cell
                     stitch, the output; the stages' VRAM), mix
                     (Audio Mix: MixConfig, StemConfig, the ducking depth, the stems' gain, the true peak, the
                     loudness and the one master gain), speech_qa (Speech Segments and Speech QA:
                     SegmentsConfig, the auto engine table, the per-line clips, the report and metrics), tts
                     (the voice and design nodes' configs, make_voice, design_sample), speech_router (a script's speech: route, speak, join),
                     audio_video (the S2V conditioning: the audio buckets of a whole plan, the trunk's
                     channels and the role they give the keyframe at frame 0, the reference image (an I2V
                     trunk's start frame, else the reference; reference_only), an I2V trunk's other keyframes
                     (s2v_keyframes: the first-last-frame concat of the chunk that ends on each), the inject
                     scale's audio gate, Bernini's
                     context latents by core's node, a chunk's conditioning at its place in the clip; the
                     official continuation's motion buffer and decode and the pose window, which CoInteract
                     shares), segment_planner (the S2V chunks, seams in the speech's pauses, the locks'
                     forced chunk ends, the last chunk as last_chunk says, the plan as chunk_plan text), s2v_long_video (the S2V chunk loop: the official pixel
                     continuation),
                     stand_in (the Stand-In reference image; the two T2V experts patched with it), prompt_timeline
                     (the timeline's blocks fitted to the duration, the one encode, each block's token spans,
                     the note on the positive; the keyframes: the timeline's image files, the enabled ones
                     snapped to 4 frames, held to KEYFRAME_MIN_GAP (from both keyframe samplers' shortest
                     lock) and read as core's Load Image reads an image, the BCV_KEYFRAMES
                     output, their files' hash; the image files of a folder, newest first, and a file's
                     thumbnail; TimelineRun, the samplers' side: the blocks at each chunk's
                     place on every model they sample with, the seams sent to the editor; the token
                     count off a Wan text encoder file's tokenizer), rvc (a speech
                     converted line by line on its own samples), golden_pack (a script spoken into an RVC
                     corpus, per-language held-out split), rvc_train (dataset prep, index, training),
                     separation (the vocals and background stems, the overlap-add),
                     v2a (video to audio: the configs, the windows and their equal-power crossfade, the
                     frames each model reads, the mouth mask, the HunyuanVideo-Foley and LTX Foley flows),
                     speech_edit (Step-Audio-EditX Edit: StepAudioEditConfig, the lines it selects, a
                     paralinguistic edit's texts, the timeline rebuilt around the edited lines),
                     cointeract (CoInteractConfig: every adjustable CoInteract setting, the checkpoint on the
                     model (the pose one with a pose video), the product pad, a chunk's conditioning, the
                     chunk loop decoded chunk by chunk behind the person or motion latents), speech_io
                     (the speech file: one FLAC at 24 bits, the lines in its bcv_speech tag, written and
                     read with PyAV; the speech view's payload)
models/              __init__ (imports the model packages in registration order),
                     common/ (registry, interfaces, checkpoint, download (and model_path: a file of a model
                     folder, downloaded from its URL on first use; model_file and model_dir: a file and a model
                     folder's missing files, from their path in a beycanai repository laid out as ComfyUI's
                     models folder, TTS_MODELS or VIDEO_MODELS), loader, wrapper, blocks, pose_input,
                     core_nodes, animate, while_sampling: set_while_sampling, the one way a model's method is
                     replaced (set only while the patcher samples, never core's object patch; replacements,
                     model_object), engine: the optional engines' weights (fetch, through
                     download.model_dir), their models under ComfyUI's model management (EngineModel; container_patcher: one
                     ModelPatcher over a container of modules, never on a module itself (a Hugging Face model's `device` is
                     read-only), the RVC loader's too; managed: one module as its own runtime; on_evict, drop_when_evicted: what a runtime keeps on the
                     device outside its weights, freed when ComfyUI evicts it), the multi-slot cache of
                     everything they build and its unload;
                     vad: Silero VAD, an optional engine on the CPU, for Speech Segments; attention: an attention override scoped to one module's forward, set by
                     set_while_sampling (patch_blocks); folders: model folders a loader registers on first use; quant: the operations core builds a quantized diffusion model with
                     (an int8 convrot file's .comfy_quant layers), for the pack's own model builders:
                     Sapiens2, the HunyuanVideo-Foley transformer), vitpose/, yolo/, sapiens2/ (net, wrapper, decode, keypoints),
                     sam3_1_multiplex/ (adapter, loader,
                     postprocess), wan_animate/, wan_animate2/, scail2/ (adapter, rope),
                     kandinsky6_vsr/ (config: the model files' metadata; keys: the DiT's Diffusers names;
                     geometry: the run's sizes; piflow: the sampler; nabla; dit: the SR DiT on core's
                     Kandinsky 5 layers; kvae/ and latent_upscaler/: vendored, with the package's LICENSE;
                     loader: the three models in ModelPatchers, their downloads, unload), asr/ (engine: the
                     ASR interface,
                     Transcript, weights_dir; qwen3_asr; whisper: Whisper large-v3 and Breeze-ASR-25 on one
                     code path; loader: ENGINES, load_engine); it is
                     not registered: the speech_qa pipeline imports it; the TTS engines (the `tts_engine` family):
                     qwen3_tts/ (the CustomVoice speakers' labels too), voxcpm2/, breezyvoice/ (engine, frontend: its script's text side, ported); wan_s2v/
                     (loader: the S2V module (bf16 or int8 convrot), downloaded on first use, or another
                     conversion of it from diffusion_models, attached to a trunk, core's loading; patches: the per-model
                     S2V patches, the I2V flag, the audio gate, the FramePack RoPE fix, Bernini's context
                     tokens, the per-token timesteps, the official audio history; in_context: those tokens
                     joined at core's S2V blocks (Bernini's source ids), the timestep layout and where core's
                     misplaces a token; guidance: Bernini's v2v_apg, a pod A/B arm; not registered:
                     the S2V nodes and pipelines import it); stand_in/ (weights: the official files, downloaded on
                     first use, and their two layouts; patch: the reference stream, its keys per sampling run), prompt_relay/ (relay: the token spans and the penalty;
                     patch: the cond-only cross-attention mask over the window's segments, set per chunk,
                     the latent grid from the model's input), not
                     registered either: their pipelines
                     import them; the voice packages, not registered either: rvc/ (vendored RVC:
                     synthesizer, rmvpe, hubert, slicer, convert, training; loader), mel_roformer/ (vendored
                     Mel-Band-RoFormer; loader), demucs/ (loader of the optional demucs package);
                     hunyuan_foley/ (net, synchformer, dac: ported from Tencent HunyuanVideo-Foley under its
                     licence; features: rates and the encoders' frame preprocessing; wrapper: the five models
                     as EngineModels, the Euler flow sampler; loader: models/foley (beycanai/video-models' foley/
                     files listed before they are there, the one picked downloaded), the transformer
                     with core's casting operations or, an int8 convrot file, its mixed-precision ones,
                     unload) and ltx_foley/
                     (adapter: the Foley V2A recipe on core's LTXV nodes), not registered: pipelines/v2a.py
                     imports them;
                     step_audio_editx/ (worker: the script the Step-Audio-EditX venv's Python runs, its
                     JSON-line protocol, the WAV reader and writer both processes use; session: the worker
                     process seen from ComfyUI, its pipes, timeouts and shutdown; engine: the edit types,
                     the worker settings, the kept worker, edit, unload; not registered: the speech_edit
                     pipeline imports it); cointeract/ (checkpoint: the variants' files, downloaded into
                     models/cointeract on first use, the official keys renamed to core's, the MoE's tensors;
                     audio_encoder: CoInteract's zh-cn wav2vec2, the only encoder the official code loads,
                     downloaded into models/audio_encoders on first use, built as core's Load Audio Encoder
                     builds it, kept, unload;
                     patch: the LoRA through core's loader, the Human-Aware MoE per block), not registered:
                     the CoInteract pipeline imports it
libs/                log, bbox, keypoints, mask (and the final mask: FinalMaskConfig, final_blocks, the one
                     grow + blockify the preprocess and the guards call, final_mask, painted_black; block_size 0
                     cuts no blocks, the Mask Guard's raw-mask mode), chunking (and the Wan I2V sampler's
                     placed chunks and end-locked plan, its locks on keyframes (keyframe_locks: the start
                     image at frame 0 and the locks, Lock, the
                     chunks after the last one, SA-END's cut), which the S2V planner shares; format_plan,
                     the long-video samplers' chunk_plan text), sigmas, video (tail padding;
                     Load Video's precision values; requantized and HalfFrames, a half clip read as float32),
                     color (the Lab mean / std and Monge-Kantorovich transfers, the segment match),
                     config_widgets (config_inputs, and the fields that carry a widget's range and
                     tooltip: number, choice, widget), tensor_bytes (module_bytes: the bytes of a model's weights),
                     pose_data, draw_rules (the Pose Config draw rules: parts left out of the pose images),
                     video_sizes (the model table: sizes, frame rule, grid, NO_MODEL; the orientation rule; the Conform
                     Video ladder), video_info (the VideoInfo TypedDict, its audio an Audio), resize (the one
                     fit function: crop, pad (at a scale), cut or stretch, a frame into a
                     preallocated output; center_crop, core's center-crop rule; resized, the samplers'
                     resize with each model's official kernel),
                     video_decode (PyAV decode, frame
                     selection, audio), video_encode (the codec table, the writer), video_compare (the
                     Video Comparer's side by side), av_types (the AV contract's TypedDicts and type names),
                     av_timing (the AV timing math: the clock, the Wan latent grid, a video's end frame and a
                     keyframe's 4-frame grid and end line, S2V chunks and audio buckets, the mask rows, interpolation and resampling counts, the stems' lengths, a
                     speech's line spans; resampled_length is also Save Video's audio cut), audio (the AUDIO helpers: check,
                     one clip, its seconds (a speech's whole length, everywhere), mono, resample to the exact length, the S2V 16 kHz copy, pad and cut,
                     silence, a 1-D clip resampled), error_rate (Speech QA's CER and WER: the normalisation, Levenshtein),
                     script (the script format, the routing table, the voice handle TtsVoice, NAMES: the one language-code table),
                     voice_types (BCV_RVC_MODEL, BCV_RVC_DATASET), mel (librosa's mel banks written out),
                     optional (missing_package: the one error of a missing optional library),
                     server (prompt_server: ComfyUI's PromptServer, read from sys.modules; temp_file: a
                     preview's file in the temp folder under a name of its own, never a counter),
                     pose_utils/ (vendored, with its LICENSE)
web/js/              player.js (the player the previews share, and the helpers the modules share: viewUrl,
                     storedOutput, widget, shortNumber, changeTracker, the text drawing), file_input.js (a loader's file combo: upload,
                     drop, a file dragged from the queue; Load Video's and Load Speech's; the upload into input/ and
                     the queue drag the keyframe lane shares), image_gallery.js (the image gallery the keyframe
                     lane picks in: a folder's images by the pack's route, their thumbnails), load_video.js,
                     save_video.js, video_comparer.js, get_video_info.js (the output groups' colours and
                     dividers), speech_view.js (the speech view: waveform, line bands, playback), speech_io.js
                     (the Speech Preview, Save Speech and Load Speech previews), prompt_timeline.js (the
                     Prompt Timeline's editor: the blocks, their drag to another place, the keyframe lane:
                     its spacing rule from frame 0, the start image at 0 s, the one end line (the duration:
                     a keyframe stored there lands on the end frame), boxes that never overlap, the drag
                     that swaps; a preview dragged from the queue copied into input/keyframes; the linked AV Clock's
                     rate before a run)
scripts/             offline model conversion and upload: convert_models, onnx_extract and upload_models run
                     without ComfyUI; convert_sapiens2 needs ComfyUI on PYTHONPATH (it loads the file back
                     through models/sapiens2/wrapper, which builds on comfy.ops), except for --print-quant
tests/               tests/{nodes,pipelines,models,libs}/ mirror the layers; the gate, the layer test
docs/                the user documentation, linked from README.md (one line per page): a page per topic
                     (pose and Face Crop, SAM 3.1 Multiplex, the guards, the WanAnimate and the SCAIL-2
                     preprocess, the samplers, the video nodes, the video upscale, the Wan video path, Stand-In, the Prompt
                     Timeline, the audio-driven Wan, CoInteract, the audio mix and speech QA, the speech
                     nodes, voice conversion and separation, video to audio), each node under a heading of its own
                     (`BCVKey` — Display Name), and the reference pages (models, unused outputs, development).
                     A new node gets its section on its topic page under that heading: what it does, its
                     inputs and widgets with their defaults, its outputs. A new page gets one line in
                     README's Documentation list. README lists no nodes.
```

## The layer rule

- Imports go one way: `nodes -> pipelines -> models -> libs`, and within a layer. `nodes -> nodes`
  is allowed (`nodes/common.py`, the WanAnimate and SCAIL-2 wrappers composing the other nodes,
  and the Mask Guard and the WanAnimate Preprocess Guard calling
  `nodes/sam3_1_multiplex.track_reference` for their reference check, as SCAIL-2 Preprocess does
  for its reference mask and its face close-up).
- A model package imports only itself, `models/common/` and `libs/`. Model packages never import
  each other, and `models/common/` never imports a model package. Inside `models/`, only
  `models/__init__.py` imports the model packages: that is the registration list.
- The layers above `models/`, and `scripts/`, may import a model package directly: the SAM 3.1
  Multiplex pipeline and the full-clear hook (`nodes/full_clear.py`) import
  `models/sam3_1_multiplex/` (SAM is not registered), the Kandinsky Video Upscale pipeline
  (`pipelines/kandinsky_vsr.py`), its node (for the widget choices) and the full-clear hook import
  `models/kandinsky6_vsr/` (not registered either), the Sapiens2 pose pipeline
  (`pipelines/sapiens2_pose.py`) imports `crop_input` and `FACE` of `models/sapiens2/`, the S2V
  nodes and pipelines import `models/wan_s2v/` (not registered either), the CoInteract pipeline
  `models/cointeract/` (and CoInteract Long Video Sampler and the full-clear hook its
  `audio_encoder`), `scripts/convert_models.py` imports the ViTPose decoder and
  `scripts/convert_sapiens2.py` the Sapiens2 wrapper. No pipeline imports an animate adapter
  package but the SCAIL-2 guard (`pipelines/guard/scail2.py`), which reads the colored-mask
  conventions (`ON`, `REPLACEMENT`, `mask_convention`) of `models/scail2/adapter.py`; the sampler
  pipeline reaches the adapters through the registry.
- From the pack, `scripts/` import only `models/` and `libs/`.
- All imports between pack modules are relative. There are exactly two absolute `import nodes`,
  in `nodes/sampler.py` and `models/common/core_nodes.py`, and both mean ComfyUI core.
- `tests/test_layers.py` walks every import, lazy ones included, and fails on a forbidden edge, a
  sideways model import, an absolute import of `pipelines`, `models` or `libs`, an absolute
  `nodes` outside the two core sites, an import through a test alias (`bcvideonodes`, `walong`)
  outside `scripts/`, an import by string, or a module-level import cycle.

Underscore names are package-private: a sibling module of the same package may import them (for
example `_config` and `_ConfigNode` from `nodes/common.py`, or `_thresholds` and `_finish` inside
`pipelines/guard/`). A name that another package imports has no underscore. Tests may still read
and patch underscore names through the `Names` tables.

## Where things go

| what | where |
|---|---|
| node surface: inputs, tooltips, DESCRIPTION, type conversion | `nodes/<domain>.py` |
| a flow that combines models | `pipelines/` |
| an nn.Module, its wrapper, its pre/post-processing | `models/<name>/` |
| model-independent code | `libs/` |
| a config dataclass | next to its pipeline; the node generates its widgets from it (`libs/config_widgets.py`) |
| a node's frontend: its preview, widgets that follow another widget | `web/js/<node>.js`, on `web/js/player.js` |

## Unused heavy outputs

A whole-clip IMAGE or MASK output that no node consumes is not kept in ComfyUI's output cache.
ComfyUI's cache key holds a node's own inputs and its ancestors only, so an on_prompt handler
(`LinkStamp` in `nodes/unused_outputs.py`, registered by the root `__init__`) writes the linked
heavy outputs of each heavy node into its inputs as `bcv_linked_heavy` before validation; every
input key is part of the cache key, and an undeclared one never reaches the function. No stamp (no
server, a direct executor call, a node a wrapper calls): every output full. A link the stamp
missed: full, with a warning. The stamping handlers (marked `bc_link_stamp`: ours and
ComfyUI-BCNodes') run last: once every custom node has loaded, a startup hook on the aiohttp app
(`app.on_startup`, `stamps_last` in `nodes/unused_outputs.py`) moves them to the end of
`on_prompt_handlers`, each group in its order; idempotent, BCNodes does the same. A handler another
pack adds after that still turns the saving off for that prompt, with a console line.

- A whole-clip IMAGE or MASK output the node makes, among two or more outputs (or on an output
  node), is a heavy output: list it in `HEAVY_OUTPUTS` (names from `RETURN_NAMES`), add
  `"hidden": dict(LINK_INPUTS)` to `INPUT_TYPES` (`prompt_graph`, `unique_id`; not `prompt`, which
  the preprocess wrappers' SAM widget is called), read `wanted = heavy_wanted(type(self),
  prompt_graph, unique_id)` and return through `drop_unwanted(type(self), outputs, wanted)`.
- When the output is a step of its own that no other output reads, pass `wants(wanted, name)` down
  so the step does not run (the pose images, the face crops, the driving colored mask, the driving
  video on black, the WanAnimate SAM track and final mask, the WanAnimate `bg_images` painting, the
  Wan T2V decode, the whole Wan S2V generation: its `frame_count`, `chunk_plan` and `av_plan` come
  from the plan, made before any sampling);
  when another output needs the step (SCAIL-2 Preprocess `mask`, WanAnimate Preprocess `mask`
  under a linked `final_mask` or `bg_images` and `final_mask` under a linked `bg_images`, Load
  Video `images`, the samplers' `images`), it is dropped once nothing reads it any more: at return,
  or as soon as its readers are done (WanAnimate Preprocess `mask`, emptied (`emptied`) right after
  the final mask is made, before the face crops and `bg_images`).
- A pass-through (the input tensor itself, the guards' masks), a one- or two-frame output (the
  references and reference masks, Load Reference Image's source image, a timeline) and the output of a single-output node that is not an output node (it runs
  only when that output is linked) are not heavy.
- A wrapper passes its own `wanted` to the nodes it calls, as the keyword-only `wanted=` of their
  methods (its outputs carry their names); ComfyUI never passes it. A wrapper also asks for none of
  an inner output it discards (SCAIL-2 Preprocess: `wanted=set()` to Pose Detection, so no pose
  images are drawn).
- Tests: `tests/nodes/test_unused_outputs.py` (its `HEAVY` table, the dropped output empty with the
  full one's dtype and trailing shape, the linked ones equal, the skipped step not run).

## Pod A/B experiment switches

A setting that only brings back core's old behaviour, or picks one of our own candidate variants
until a pod run decides, is not a widget. The pod harness sets it per job in the node's own entry of
the API prompt, as the input `bcv_ab` ({switch: value}): undeclared, so ComfyUI never passes it, but
part of the node's cache key like every input key. The node takes the hidden `LINK_INPUTS`, reads
`ab_switches(prompt_graph, unique_id, pipeline.AB_DEFAULTS)` (`nodes/ab.py`: unknown switches and
wrong value types raise naming the allowed ones; every non-default switch is logged as a warning) and
hands them to its pipeline as keyword-only arguments of the same names (`**switches`; no globals, no
environment variables). Each pipeline's `AB_DEFAULTS` holds its switches at their defaults, the
official behaviour (the two-expert samplers' include `pipelines/sampling.AB_DEFAULTS`,
`solver_carry`); real user knobs stay widgets. The switches are listed in docs/development.md.

## How to add a model

- Which models download themselves: a model that only the pack's nodes load or apply (their own
  loader, no core loader node in between, and the files it needs: a pose, detection, TTS, ASR,
  separation, voice-conversion or foley model, an audio encoder only a node of the pack reads) is
  downloaded automatically when its file is missing, from the owner's `beycanai/*` Hugging Face
  repositories, into its ComfyUI model folder, and the node's model widget lists its default file
  before the first download (`choices` in `models/kandinsky6_vsr/loader.py`). A model published
  upstream is copied into a beycanai repository and the code's download URL points there, never
  upstream. A model the user loads with
  core's loader nodes (diffusion models, VAEs, text encoders, CLIP vision, LoRAs through Load LoRA)
  is never downloaded: `docs/models.md` names where to get it.

- Create `models/<name>/` with `net.py` (the nn.Module), `wrapper.py` (a `NativeModel` subclass
  implementing `PoseEstimator` or `PersonDetector` of `models/common/interfaces.py`) and
  `decode.py` if it needs one.
- Register it in its `__init__.py`, after all of its imports: its architecture
  (`registry.register("architecture", ...)`) and its entry in the `pose_estimator` or
  `person_detector` family with its model file (see `models/vitpose/__init__.py`).
- Where its file is downloaded from: an entry without `repo` (`Entry.repo` None) from `MODEL_URL`
  (`models/common/download.py`: the `detection/` folder of `beycanai/utility-models`), where
  `scripts/convert_models.py` (its `MODELS`) writes the file and `scripts/upload_models.py`
  (`REPO_ID`, `FOLDER`) uploads it; an entry registered with `repo=` from the top level of that
  repository (Sapiens2: `REPO`, `beycanai/sapiens2-convrot`, in `models/sapiens2/__init__.py`).
  Either way it lands in ComfyUI's `models/detection/`. Add its row to `docs/models.md`. A model
  outside the registry keeps its own loader: Kandinsky 6.0 VSR, the Wan S2V module, Stand-In,
  CoInteract (its checkpoints and audio encoder), HunyuanVideo-Foley's files, RMVPE and
  Mel-Band-RoFormer get their files through `models/common/download.model_path` (a file missing from
  its ComfyUI model folder is fetched into models/<folder>; `model_file` when the file's path in its
  beycanai repository is `<folder>/<file>`); a model that is a folder (the TTS and ASR
  engines', Step-Audio-EditX's, ContentVec, the pretrained_v2 pair, htdemucs_ft, HunyuanVideo-Foley's
  SigLIP2 and CLAP) through `download.model_dir` (its missing files, from the folder's path in a
  beycanai repository laid out as ComfyUI's models folder: `TTS_MODELS`, `VIDEO_MODELS`; the engines
  through `models/common/engine.fetch` and `models/asr/engine.weights_dir`); SAM 3.1 Multiplex its
  default file through `download` into the first `checkpoints` folder.
- Add the package to the import list in `models/__init__.py`. The loader loads the pose
  estimator and the person detector by their registry names (`models/common/loader.py`:
  `POSE_ESTIMATOR`, `DETECTOR`), and another pose estimator by the name Pose Detection's
  `pose_model` widget picks (`load_pose_estimator`; `POSE_MODELS` in `nodes/pose.py`, which the
  tests tie to the registry). A new choice there changes the node surface and needs the owner's
  word.
- Keep its module-level imports to torch, numpy and the standard library.
- List its modules in `CHECK3_MODULES` of `tests/test_import_time.py` (with an `ALLOWED` row if
  one may pull in a heavy module): the gate fails on a layer module that is not listed there.
- Add seeded tiny-config tests (see `tests/models/`).
- A new Animate conditioning node means an `AnimateAdapter` subclass (`models/common/animate.py`)
  in its own model package, registered in the `animate` family under its core node id (and the
  package added to `models/__init__.py`), plus a `_LongVideoSampler` subclass in
  `nodes/sampler.py`, registered in the root `__init__.py`. A new node key changes the surface,
  so it needs the owner's word, and a row in `tests/test_package.py` and in the gate's
  `NODE_KEYS`.
- The chunk loop (`pipelines/long_video.py`) knows the core node only through the adapter. The
  base class is the Wan Animate contract; a node with another contract overrides what differs
  (`models/scail2/adapter.py` overrides all of them but `SEEKED_VIDEOS`, `PAINTED`, `chunk_inputs`
  and `after_animate`, whose defaults it keeps):
  - `OUTPUTS` / `UPDATE_HINT`: the fewest outputs the core node must return, and the error hint;
  - `HELD_VIDEOS`: the videos the core node seeks by offset, extended past their end up to the
    plan's reach as the samplers' `tail_padding` widget says (below), but never as a whole: a
    chunk that reads past the end of one gets the window it reads, the held videos extended
    there, and the core node the offset into that window;
  - `SEEKED_VIDEOS`: the other videos the core node seeks by offset, never extended: on such a
    chunk they are cut to the same window, never padded (Wan Animate's `character_mask`; a
    single frame is not seeked, core repeats it over the chunk);
  - `PAINTED`: (a held video, a mask the core node gets too) or None (the default; Wan Animate 2,
    SCAIL-2): with both connected every chunk is windowed and the loop paints the video's window
    black wherever the mask is above 0 (`libs/mask.painted_black`, the selection WanAnimate
    Preprocess's `bg_images` is made with), the mask's window taken as the video's (held alike,
    a single frame repeated over it), so it equals the window of the video painted whole. Wan
    Animate: (`background_video`, `character_mask`), replacement mode, so the sampler takes Load
    Video's frames as its background (a painted background stays as it is); its `check_videos`
    wants the mask the background's size;
  - the per-chunk hooks below (`continuation`, `chunk_inputs`, `after_animate`, `anchor_region`)
    get the chunk's inputs and its offset as the core node gets them: on a windowed chunk the
    window and the offset into it, so a hook indexes what it is handed;
  - `prepare(animate_cls, animate_inputs, reference_image, width, height, frames_per_chunk)`:
    validate, rename or pop the node's own inputs, encode what is encoded once per run (the
    reference's CLIP vision as official encodes it, `core_nodes.clip_vision_encode_official` on the
    VAE reference as core crops and resizes it, `animate.core_frame`, from the samplers' required
    `clip_vision`, which the base node lists after `vae` and hands over in `animate_inputs`; no
    sampler takes an encoded CLIP_VISION_OUTPUT. Both Wan Animate samplers through
    `AnimateAdapter.encode_reference_clip`; Wan Animate 2 also encodes the pose CLIP vision per
    chunk the same way, in `chunk_inputs`); returns
    how many frames of the anchor the core node keeps, its last ones (Wan Animate's
    `continue_motion_max_frames`, Wan Animate 2's `CONTINUE_MOTION_FRAMES`, SCAIL-2's
    `previous_frame_count`): the loop seeds every chained chunk with just those output frames, so
    the first chained chunk's window reaches back by no more than them, and the overlap is what
    they decode to (`libs/chunking.overlap_for_motion_frames`);
  - `check_videos(pose_video, animate_inputs)`: checks between the videos, before any is held;
  - `patch_model`: model patches, once per run, on the run's own clone (ModelSamplingSD3's), in
    place, never cloned again: ComfyUI's record of the loaded model follows a dead sampling
    patcher to its parent, and after an interrupt (the patcher freed by the garbage collector) a
    second clone's parent dies with it, so every later model load warns of a memory leak and runs
    a full collection (`tests/models/test_animate_model_record.py`) (Wan Animate 2: the
    seed-frame attention bias, and with `fused_self_attention` every block's `self_attn.forward_gen`
    replaced, both on key groups combined by their LSE: the bias on Patch Sage Attention's
    `attend_with_lse` else core's masked SDPA, a fused block on it else flash else core's loop
    (`models/wan_animate2/attention.py`);
    SCAIL-2: an APPLY_MODEL wrapper that feeds the model a chained chunk's history as official
    SCAIL-2 does, the encoded previous frames clean at every step and the 4 mask channels
    (core's `c_concat`) 1 on their latent frames, 0 elsewhere, where core's noise mask alone
    re-noises them and leaves the channels 0; the history is read in `unpack` from the latent
    frames core's noise mask marks known, and a first chunk passes through untouched; and the
    diffusion model's `rope_encode` replaced, `models/scail2/rope.py`: the pose tokens' RoPE as
    official builds it, the 2 x 2 average of the full grid's rotary values with positions in
    float32, where core takes one unit-magnitude midpoint rotation built in the inference dtype).
    A method is replaced on the model only while the clone samples
    (`while_sampling.set_while_sampling`; Coding style);
  - `continuation(anchor, offset)`: the core call's chaining inputs (default `continue_motion`,
    `video_frame_offset`; `offset` is the chunk's video_frame_offset), spliced before
    `chunk_inputs`;
  - `chunk_inputs`: per-chunk inputs; `after_animate`: conditioning repairs before sampling;
  - `unpack(outputs, anchor)`: the outputs as (positive, negative, latent, trim_latent,
    trim_image, video_frame_offset);
  - `anchor_region(first, length, height, width, animate_inputs)`: where the colour anchor
    measures and corrects a chunk whose decoded frames show driving frames `first` onwards,
    [length, height, width] weights, or None (the default) for the whole frame; the character
    only where core re-feeds the background every chunk (replacement mode);
  - `after_chunk(index)`: called once per chunk after it is sampled and decoded (no-op default;
    Wan Animate 2 and SCAIL-2 log how many model calls their patch reached).
  A change to a default is a change to both Wan Animate samplers.
- The chunk length policy is not the adapter's: it is the samplers' `last_chunk` widget,
  `libs/chunking.LAST_CHUNK` (`fit`: the last chunk fitted to what is left; `full`: every chunk
  full length, the output cut to `total_frames`; `min29`: `fit`, but the last chunk never under 29
  frames, capped at `frames_per_chunk`, the official Wan-Animate-2 tail rule), with the reason the hold log line gives. The node's default is its `DEFAULT_LAST_CHUNK` (`fit` for both Wan
  Animate samplers, `full` for SCAIL-2). The adapter gets the value (`self.last_chunk`) for its
  log lines only.
- How `HELD_VIDEOS` are extended is not the adapter's either: it is the samplers'
  `tail_padding` widget (the last required widget, after `last_chunk`), `libs/video.TAIL_PADDING`
  (`last_frame`: `hold_last`, the default of all three; `ping_pong`: the official Wan Animate
  padding, backwards from the end), with the words the hold log line names it by. The functions
  take `(video, start, stop)` and give frames `start` to `stop` of the video extended past its
  end: a view when they lie inside it, else one gather of just those frames. The Wan Animate
  `character_mask` is never extended.
- The loop writes each chunk's frames into one output on the CPU, allocated once at
  `total_frames` (no list joined at the end), and seeds the next chunk with that output's last
  frames the core node keeps: a view of the output, or, when the output is stored in another
  dtype (a half pose video), a copy of just those frames as decoded (a view would keep the whole
  decoded chunk). The last chunk decodes only the latent frames `total_frames` needs: the Wan VAE
  decodes causally, so the latent frames that decode only to frames past it are left out
  instead of decoded and cut.
- The loop runs `gc.collect()` right after each core conditioning call: core's
  `WanAnimateToVideo` leaves the Wan VAE encoder's features in a reference cycle (GiBs of VRAM at
  720p until Python's own collector runs).
- The colour anchor is not the adapter's either, beyond its region: it is the samplers'
  `color_anchor_strength` widget (optional, the last shared widget, after the `sigmas_override`
  link, followed only by a node's own `_last_inputs` (Wan Animate 2's `fused_self_attention`);
  default 0 = off, and 0 skips the code path), `libs/color.py`.

## Coding style

- A MODEL the pack samples with is one clone below a model ComfyUI keeps alive (the node's
  input, a cached output): clone once and patch that clone in place, never a clone of a clone
  the pack made itself. ComfyUI's record of a loaded model (`model_management.LoadedModel`)
  follows a dead patcher to its parent only while the parent lives; an interrupt frees the
  patcher through the garbage collector, a temporary parent dies in the same collection, and
  every later model load then warns "memory leak with model ..." and runs a full collection
  (~0.35 s each on a 5090). Test it with core's own ModelPatcher and LoadedModel, as
  `tests/models/test_animate_model_record.py` does.
- A method of a model the pack samples with is replaced only while the patcher samples
  (`models/common/while_sampling.set_while_sampling`, a SAMPLER_SAMPLE wrapper that leaves each
  module as it found it; a later call replaces or takes off a replacement on its own patcher, and a
  replacement that wraps the method wraps `model_object`), never as core's object patch: that
  leaves the module in a reference cycle (a replacement that holds it while set; core's restore
  sets its own bound method on it), so a model ComfyUI drops keeps that module's weights in VRAM or
  RAM past ComfyUI's record of it until Python's collector runs. An object patch of a value that
  holds nothing of its module (a flag, a module added as a new attribute) stays one. Every family
  is tested by `tests/models/test_while_sampling.py` (the Animate adapters by
  `test_animate_model_record.py`): a dropped model is freed with the collector off.
- Before writing new code, search the pack for code that already does the same work (grep for
  the operation, not only the name). If it exists, call it. If the same code would end up in
  two places, move it into one function and call that from both. Never write a second copy.
- No spaghetti, no duplication; clean, readable, debuggable. Small functions with one job.
- Explicit data contracts as TypedDict annotations (`libs/pose_data.py`, the guard rows and
  reference records in `pipelines/guard/common.py`, the SAM counts in
  `pipelines/sam3_1_multiplex/{prompt,pose,prompt_pose,refine}.py`, `libs/video_info.py`); the
  values stay plain dicts.
- The owner's extraction rule: a new function only if (a) identical code already lives in 2+
  places (reduce it to one) or (b) it is likely (~70-80%) to be reused by future nodes of this
  repo's kind. Otherwise keep it inline. Near-copies that differ in any detail stay separate.
- Errors say what to do. No silent defaults.
- A widget whose special value means automatic (from the source: the speech's length, the input's
  rate, the clip's size) takes -1 for it, never 0, and its tooltip says what -1 does. An INT one
  steps by 1: ComfyUI's frontend snaps an INT widget to min + k * step (a step of 32 from -1 turns
  960 into 959); the code rounds to the grid itself. The 22 locked nodes keep their values.
- A socket's name says what it carries, and a node's name what it takes and does. A socket named after
  a pack type (`speech` for BCV_SPEECH, `script`, `voice`, `rvc_model`, `av_plan`, ...) carries exactly
  that type, never another (an AUDIO is never called `speech`); `tests/nodes/test_socket_names.py`
  checks every AV node.
- Behaviour changes need the owner.

## Optimization principles

- Speed and RAM are equal priorities. No RAM saving that makes generation slower.
- Bit-exact output is not required, but the output never drifts from the origin. A departure
  from the origin is a widget setting, never hidden behaviour.
- A port of a third-party node does the same job in our style: preallocated outputs, no
  list -> stack/cat, no clones of read-only inputs, no leaks. Read the original first and never
  reproduce its bugs. Take the logic only: no import of, dependency on or reference to the
  original.
- Three sources, never mixed up in code, docs, reports or commit messages:
  - **Core**: ComfyUI itself (`comfy/`, `comfy_extras/` and its built-in nodes). It is a port of each
    model, with its own bugs; it is never the reference for how a model behaves.
  - **Official**: the code and configs of the team that made the model (e.g. `Wan-Video/Wan2.2`,
    `vita-epfl/Stable-Video-Infinity`). The reference: defaults reproduce it, and where core departs
    from it, core is the bug.
  - **Community**: third-party custom nodes and workflows (e.g. Kijai, rzgar). Read for logic only.
- Precision is decided per tensor, by measurement, never globally.
- Unused heavy outputs are not kept: see Unused heavy outputs above.
- A half-precision clip (Load Video's `precision` fp16, its default) is read through `libs/video.requantized`
  (or `as_numpy`'s HalfFrames for numpy): every value back to the float32 8-bit level an fp32 load
  holds, a frame at a time, or a chunk's window in the samplers, never the whole clip at once (that
  holds both copies). A loop over the frames iterates HalfFrames: the next frame is converted on a
  worker thread into one of two reused float32 frames while the loop's model runs, so the loop
  keeps fp32's speed; a frame is valid until the next is read. A worker thread that touches
  tensors runs in the caller's `torch.inference_mode`: ComfyUI runs every node under it, it holds
  per thread, and only inference mode may write into the inference tensors the node made. Core resizes and scales in the dtype it gets, and cv2 refuses float16. No
  float16 arithmetic on the CPU (selections and comparisons are not arithmetic). The clips the pack
  makes from a half clip keep its dtype (pose images, the SAM mask, the final mask, bg_images, the
  colored driving mask, the sampler output, whose chunks are still seeded as decoded); Face Crop's
  crops stay float32 (resized: not 8-bit levels).
- A node never resizes itself to its content; previews and widgets scale to the node.
- Values that can differ between uses are widgets, not constants.

## Imports

- The lazy rule: module level imports only torch, numpy and the standard library. cv2, scipy, PIL,
  safetensors, torchvision, tqdm, `av` (PyAV), `folder_paths`, `node_helpers`, `comfy_api` and
  `comfy.*` are imported inside the function that uses them. Node modules import their pipeline
  or model module inside the method.
- Exactly three exceptions:
  - E1: `models/common/download.py` imports `folder_paths` and registers ComfyUI's `detection`
    model folder at import. The two loaders (`models/common/loader.py`,
    `models/sam3_1_multiplex/loader.py`) import it at module level, so the registration happens
    when a SAM node's INPUT_TYPES or Pose Detection first runs.
  - E2: the vendored `libs/pose_utils/*` import cv2 at module level. Every consumer imports them
    inside functions.
  - E3: `pipelines/sam3_1_multiplex/track.py` imports core's SAM 3.1 tracker names at module level,
    above every relative import, so the SAM nodes' INPUT_TYPES fail on a ComfyUI without the
    tracker, before the detection folder is registered.
  - `pipelines/sam3_1_multiplex/__init__.py` and `models/sam3_1_multiplex/__init__.py` stay empty,
    so importing either package triggers neither E1 nor E3.
- The optional engines (Silero VAD, pyloudnorm; the transformers ASR models; the TTS libraries:
  librosa, soundfile, qwen_tts, faster_qwen3_tts, voxcpm, BreezyVoice's cosyvoice,
  hyperpyyaml, g2pw) are imported inside the function that runs
  them, never at module level; their top-level names are in the gate's `HEAVY`; a missing one
  raises at run time with its install command (`pip install --no-deps ...`, the lines run in the
  pods' image; a TTS engine's after the line every engine needs,
  `models/common/engine.SHARED_INSTALL`; through `libs/optional.missing_package`)
  and never breaks the pack's import. Their tests put fake modules into `sys.modules`, never
  `importorskip`.
- Step-Audio-EditX is never imported into ComfyUI's process: its dependencies cannot share ComfyUI's
  environment, so `models/step_audio_editx/worker.py` runs under the Python of its own venv, with
  its checkout on that process's own path (ComfyUI's `sys.path` is never touched), started without
  PYTHONPATH. The worker is standard library only at module level; the pack imports it only for its
  WAV reader and writer. `vllm` is in the gate's `HEAVY`. Its tests run the real worker in a
  subprocess on a fake checkout (`tests/step_audio_editx_fakes.py`).
- The gate, with the ComfyUI venv's Python: `PYTHONPATH=/path/to/ComfyUI python
  tests/test_import_time.py`. A standalone script (pytest does not collect it). It checks the
  package import (under 0.1 s, no heavy module, the 59 keys in order), each node module, each
  module against its allowed heavy set, and the ComfyUI-free set.
- Code outside the pack binds the repo root as a package and imports through it: tests and
  `scripts/` as `bcvideonodes` (`tests/conftest.py` runs the root `__init__` as ComfyUI does; the
  scripts do not), the sampler tests' `node_module` fixture as `walong`, and the owner's A/B test
  scripts the same way. Nobody puts the repo root on `sys.path` to import pack modules.

## Tests and gates

- A change runs the tests it can affect, not the whole suite: the test files of the modules it
  touches and of the modules that import them (grep for the import), plus the gate when an
  import changes. The whole suite runs only for a change to shared code (`libs/`,
  `models/common/`, `nodes/common.py`, `pipelines/long_video.py`, `pipelines/sampling.py`) or
  one that spans many modules. A docs-only change runs nothing.
- The suite, with the ComfyUI venv's Python: `PYTHONPATH=/path/to/ComfyUI python -m pytest tests`.
  Expect every test to pass with 0 skipped; a skip means ComfyUI or a dependency is not on the
  path. A bare `pytest` from the repo root fails by design: `tests/pytest.ini` anchors pytest's
  rootdir at `tests/`, so pytest never imports the root `__init__`.
- Without torch or ComfyUI: `python -m pytest tests/test_package.py tests/libs/test_chunking.py`.
- The tests start ComfyUI as `main.py --cpu` (`tests/conftest.py`, `tests/unused_outputs_runtime.py`,
  the gate's probes), as ComfyUI-BCNodes' runtime tests do: the same results on any machine, and on
  one without a GPU `comfy.model_management` does not import otherwise.
- Every test is light and runs on the CPU: tiny configs with seeded random weights, synthetic
  inputs, no real model file, no GPU, no download. The same suite runs on the owner's machine and in
  CI (a runner without a GPU), so a test that needs a GPU, a real checkpoint or a download does not
  belong in it. Real-model and GPU checks run on a pod during development, outside the suite
  (`tests/compare_wan_animate2_attention.py` is one).
- Then the gate (above). The layer test, `tests/test_layers.py`, runs in the suite.
- The tests state behaviour: hand-written expected values, and comparisons with an external
  reference (the vendored or official implementation, core ComfyUI, a formula written out in the
  test). None compares the pack with a recorded fingerprint of its own earlier output, so an
  intended behaviour change updates the tests that state the old behaviour, in the same commit.
- Test bodies reach pack names through the `Names` tables (`tests/names.py`, each domain's in
  `tests/*_fakes.py`). Moving code changes table rows, never test bodies.
- `tests/conftest.py` imports PyAV before anything imports cv2, as ComfyUI does (its `nodes.py`
  imports `comfy_api`, which imports `av`, before any custom node). The opencv-python of the
  ComfyUI venv bundles its own FFmpeg; loaded first, it makes PyAV's x265 segfault at the slow
  presets.
- `tests/video_input_fakes.py` and `tests/video_output_fakes.py` write small synthetic clips with
  PyAV into the test's tmp dir (lossless FFV1 with PCM audio for the loader, so a decoded pixel is
  the pixel written; colour patches on a gradient that shifts a pixel per frame, for the
  encoder). No test reads a real clip.
- `tests/nodes/test_unused_outputs_runtime.py` runs ComfyUI's PromptServer, validate_prompt and
  PromptExecutor in a process of its own (`tests/unused_outputs_runtime.py`): under `python -m
  pytest` the repo root is on sys.path and the pack's `nodes/` hides ComfyUI's `nodes.py`, which
  the executor imports. The pack is bound there from its `__init__` after the server exists, as
  ComfyUI loads it, so its root registers the link stamp.

- `tests/compare_wan_animate2_attention.py` measures Wan Animate 2's attention on a CUDA GPU (the
  biased call and one fused block against core's path and a float32 reference, in time and
  peak VRAM; SKIP without CUDA); it is not part of the suite.
- `tests/nodes/test_video_input_route.py` states Load Video's plan route: its answer equals what
  `load_video` loads and raises, and the file stays inside the input folder, or the output or temp
  folder its annotation names (`name [output]`, `name [temp]`: a video dragged from the queue or
  the media assets panel).

## Contracts at the boundary

- POSEDATA is a plain dict at runtime everywhere. Its TypedDicts (`PoseData`, `PoseMeta`,
  `Detection`) are annotations only, and `tests/pipelines/test_pose_data.py` ties them to the keys
  the pose pipeline writes. The guard rows and the SAM counts work the same way
  (`test_guard_rows.py`, `test_sam3_1_multiplex_counts.py`).
- The AV types, BCV_CLOCK, BCV_SCRIPT, BCV_SPEECH, BCV_AV_PLAN, BCV_STAND_IN and BCV_KEYFRAMES, are
  plain dicts at runtime; `libs/av_types.py` holds their annotations (Clock, Script and ScriptLine,
  Speech and SpeechLine, AvPlan and AvChunk, StandIn, Keyframes), which fix their keys, and their type
  names (CLOCK_TYPE, SCRIPT_TYPE, SPEECH_TYPE, AV_PLAN_TYPE, STAND_IN_TYPE, KEYFRAMES_TYPE). A clock is built only by
  `libs/av_timing.make_clock` and a plan only by `av_plan`; `tests/libs/test_av_timing.py` ties the
  annotations to the keys they write (Stand-In Preprocess's test ties StandIn to its output). The
  AV nodes import the types and `libs/av_timing.py` and never redefine them. The clock's
  `audio_map_fps` is the generated frames' wall-clock rate: `out_fps / multiplier` when they are
  interpolated and relabelled (`retime` interpolate), `gen_fps` when they are resampled to
  `out_fps` (`retime` resample). The S2V convention: displayed frame d is driven by audio bucket d:
  global latent g shows frames 4g-3..4g and its audio ends at bucket 4g. The official loop (the
  default) decodes each chunk behind the latents it continues (its 19 motion latents, the last 73
  frames encoded; chunk 0 behind the reference) and keeps its last frames, exactly those groups;
  the official audio history starts a chunk's audio window 3 buckets before 4 x its first latent
  (`pipelines/audio_video.py`, `models/wan_s2v/patches.py`); one decode of the concatenated
  latents is the pod's latent-continuation experiment. BCV_BERNINI (Bernini
  Config's output, `Bernini`, BERNINI_TYPE in `libs/av_types.py`) is a plain dict of core
  BerniniConditioning's own inputs (the videos, the reference images by core's slot names,
  ref_max_size); the S2V sampler hands them to core's node at its own size and its plan's frames.
- The speech stem is never retimed, cut or levelled on its own. Audio Mix resamples it to the
  master rate at its exact length and adds it as it is; only the other stems get gains, fades and
  ducking; the whole mix then gets one uniform gain (loudness target, peak ceiling), so wherever no
  other stem sounds the mix is the speech times that gain (`tests/pipelines/test_mix.py` states
  it). A mix length shorter than the speech is an error. Speech Segments' lines are on the
  recording's own sample grid.
- The speech file (`pipelines/speech_io.py`): Save Speech writes one FLAC,
  `output/speech/<prefix>_<counter>.flac`, the audio at 24 bits (round(x * 2^23), clipped at full
  scale with a warning) with its sample count and rate, the lines as JSON in the tag `bcv_speech`
  (`{"version": 1, "lines": [...]}`, the SpeechLine keys), and a SEEKTABLE, a point per second (FFmpeg's
  muxer writes none, and Chromium then fails some seeks in it); Load Speech reads it back (the tag's name
  in any case), so every line falls on the same samples; a file without the tag raises "no speech
  lines in this file: load it with Load Audio and run Speech Segments". The speech view's ui
  payload, `bcv_speech` (`UI_KEY` in `nodes/speech_io.py`): a list of one entry {audio {filename,
  subfolder, type}, duration (s), sample_rate, lines}, from `speech_view_payload(speech, prefix)`
  (a temp speech file, `<prefix>.<8 hex digits>.flac` from `libs/server.temp_file`: never a name
  from before a restart; Speech Preview, the Prompt Timeline) or `view_payload` of a saved or
  loaded file (Save Speech, Load Speech: the file itself).
- BCV_TTS_VOICE, a voice node's output, is a plain dict at runtime: `libs/script.TtsVoice` is its
  annotation (engine, model, load, lang, params, seed, prompt). `engine` is the voice's
  `tts_engine` registry name; the Speech Router reaches the engine through the registry, and the
  engine alone reads `params`, `load` and `prompt` (the speaker prompt it computed). Every engine
  has `make_voice(settings, reference)`, `language(voice, lang)` (raises when the voice cannot
  speak `lang`; the router asks it for every line before speaking any) and `speak(voice, text,
  lang, style, seed)` -> (1-D float32 samples, rate). The speech is never edited: a line is generated whole, then only resampled and
  laid end to end with silence. The one deliberate edit is Step-Audio-EditX Edit, before a video is
  generated on the speech (after that the stem must not change): it re-synthesises the selected
  lines and rebuilds the timeline around them (everything else kept sample for sample, later lines
  moved; every line keeps its line_id, speaker, lang and text, its start_s and end_s sample-exact).
- The S2V audio gate (the inject scale, [batch, latents, token rows, token columns]) travels as
  the model cond `bcv_audio_gate` in a conditioning's `model_conds`, which
  core hands to the model as it is; `models/wan_s2v/patches.py` (`GATE`) takes it off the model
  call and gives it to core's audio injector as its per-token `scale`. The S2V patches are per
  model (the methods they replace set while the model samples, `set_while_sampling`, the
  image_to_video flag an object patch, and a DIFFUSION_MODEL wrapper, in place on the sampler's
  one clone, or on the model the S2V loader just loaded; a sampler's call on its clone of the
  loader's model replaces or takes off the switches' replacements on that clone only) and resolve
  the module they run on at call time, since core may apply them to a reloaded copy of the model. BerniniConditioning's
  `context_latents` (the S2V sampler calls core's node with a BCV_BERNINI, the videos holding their
  last frame up to the plan's frames) ride in the conditioning as core puts them; the S2V chunk
  conditioning cuts a
  stream of one latent per plan latent to each chunk's window and keeps any other whole, core's
  context-window rule (`context_window`), and the S2V
  forward_orig patch runs core's own forward on them: a dit replace patch on every block, for that
  call only, joins their tokens at the first block and runs each block (and a block's own dit
  replace patch) on the joined sequence, and the head's replacement gives the head the joined
  sequence's timesteps (`models/wan_s2v/in_context.py`).
- CoInteract's MoE (`models/cointeract/patch.py`) is per model the same way: each block's router
  and experts are an object patch that adds the attribute `cointeract_moe` to the block (core's
  model management loads them with the model; the clone's size counts them), each block's
  `ffn.forward` replaced while the model samples, and a DIFFUSION_MODEL wrapper (`bcvideonodes_cointeract`) hands
  the call's model, target token count and routing to the FFN patches. Its LoRA goes through
  core's own loader on core's generic keys.
- BCV_VIDEO_INFO is a plain dict at runtime too: `libs/video_info.VideoInfo` is its annotation
  and fixes its key order, which is Get Video Info's output order. Its first key, `audio`, is Load
  Video's audio output itself (core's AUDIO dict or None, never a copy): Save Video and the Video
  Comparer run last, and a link to Load Video would keep all its outputs, the frames included,
  until they have run (ComfyUI keeps a node's outputs while any consumer is pending).
- What the frontend reads from the node definitions: Load Video's `resolution` input carries
  `bcv_sizes` (model -> label -> [width, height], portrait; null for `source`, the video's own
  size), from `libs/video_sizes.MODELS`, so
  the table has no second copy in JS;
  Load Video's `seconds` (the last widget, after `precision`) is frame_count as a duration: the
  frontend keeps the two in sync from the plan answer's `frame_range` (a count snapped to the
  nearest of the frame rule, a tie to the smaller, clamped to `maximum`, set on commit; a loaded
  workflow's frame_count is never changed; what an answer sets goes into the change tracker's
  current state, never an undo step or a modified mark of its own); the loader ignores its value
  (`SECONDS`), so it is not one of `PLAN_PARAMS`;
  Save Video's `codec` input carries `bcv_codecs` (codec -> the values of its crf, preset and
  pix_fmt, `libs/video_encode.widget_values`); the Prompt Timeline's `timeline` input carries
  `bcv_keyframe_min_gap` (`pipelines/prompt_timeline.KEYFRAME_MIN_GAP`), the editor's keyframe spacing.
- The Prompt Timeline's note (`pipelines/prompt_timeline.py`): every conditioning entry of its
  `positive` carries `bcv_prompt_timeline` ({node_id, duration, epsilon, blocks: [{start, end, spans}]},
  seconds and token spans, the blocks with no text left out); the Wan T2V, I2V, S2V and CoInteract
  samplers read it off their positive (TimelineRun) and, after sampling, send
  `bcvideonodes.timeline_chunks` ({node: the timeline's id, seconds: where each chunk's own frames
  start}). Its token route, `POST /bcvideonodes/prompt_timeline/tokens` (`nodes/prompt_timeline.py`):
  {"text"} in, {"count" (the words' tokens and the end token), "limit": 512} out; 400 for another
  body; with no Wan text encoder file to read the tokenizer from, a 200 with "count": null and its "reason".
  Its keyframes, no socket: the `timeline` value is {"version": 1, "blocks": [{"end", "text"}],
  "keyframes": [{"image": a name as core's Load Image takes it (input/ bare, "name [output]" a file of
  output/ read where it is), "time": seconds, "enabled": a boolean}]}; the enabled ones are read as core's
  Load Image reads an image (PIL, EXIF orientation, RGB, [1, H, W, 3] float32; a missing or unreadable
  file raises naming it), and IS_CHANGED hashes their files. Its output BCV_KEYFRAMES is {fps: the clock's
  audio_map_fps, keys: [(frame: a multiple of 4, KEYFRAME_MIN_GAP (8) after the key before it counting the
  start at frame 0, image [1, H, W, C])]} sorted by frame: `keys[0]` on frame 0 is the start image (the Wan
  I2V sampler's first frame, the S2V sampler's reference image), a key stored on the end line (the duration,
  `libs/av_timing.keyframe_frame`) lands on the video's end frame; both keyframe samplers require it
  (`libs/chunking.keyframe_locks` reads it on the samplers' side). Its ui payloads: `bcv_timeline` ({duration,
  frame_rate, end_frame: the frame a keyframe on the end lands on}), and with a speech `bcv_speech`. Its
  image routes (`nodes/prompt_timeline.py`): `GET /bcvideonodes/images?type=output|input` -> {"type",
  "images": [{"name": the name the timeline stores, "mtime"}] (recursive, newest first, hidden files and
  links out of the folder skipped), "total", "capped": only the newest 1000 listed}, 400 for another
  type; `GET /bcvideonodes/images/thumb?name=&size=` (16 to 512, default 256) -> WebP at most `size` on
  its long edge, EXIF orientation applied, kept in memory by (path, mtime, size), an ETag on the same
  (304), 400 for a bad size, a name outside its folder or a file that is not an image, 404 for a missing
  file.
- Load Video's plan route, `GET /bcvideonodes/load_video/plan` (`nodes/video_input.py`): the eight
  widget values the loader reads in (`PLAN_PARAMS`), `pipelines/video_input.LoadPreview` out ({source {fps, frames, width,
  height, start, audio}, info (VideoInfo, what the loader would output, without `audio`: no
  sample goes into the JSON), available, frame_range {fps, step, maximum} (the loaded rate, the
  model's frame step, what an empty frame_count loads), error (the
  loader's own message or null)}). It answers from the loader's own functions, so the preview
  and the loader cannot drift; the file is resolved only inside ComfyUI's input folder, or the
  output or temp folder its annotation names.
- The codec names (`h264-mp4`, `h265-mp4`, `av1-webm`, `vp9-webm`) are stored in saved
  workflows: add codecs, never rename or remove one.
- The ui payload the players read, `bcv_video` (`UI_KEY` in `nodes/video_output.py`): a list of
  one entry {filename, subfolder, type, fps, frames, audio, then `format` for Save Video or
  `sides` for the Video Comparer, whose `frames` is per side}.
- Locked, because code outside the repo reads them: the guard metrics JSON (the SCAIL-2 guard
  writes a record of its own, `"guard": "scail2"`, beside the pose and mask records; with a
  `reference_image` connected, the mask record and the combined record also carry `"reference"`,
  before `"frames"` (area, cropped, iou_first_frame, scale_first_frame, flags), and
  `min_reference_iou` in their thresholds: the Mask Guard's default 0.4 on the raw mask, the
  WanAnimate Preprocess Guard's 0.5 on the final mask; the SCAIL-2 record's `"reference"` is the
  primary reference, and with extra references (a reference mask of more than one frame) it also
  carries `"extra_references"` after it (index, area, fragments, flags); added keys, nothing renamed); the log
  format the owner's A/B test scripts parse (the `BCVideoNodes` logger, its `[BCVideoNodes]`
  prefix and the " done in " / " failed after " step lines in `libs/log.py`); the model file format
  (`models/common/checkpoint.py`); and `LOGITS_SINK` in `pipelines/sam3_1_multiplex/track.py`,
  where the A/B dump node installs its sink. The A/B test scripts and the A/B dump node are both
  outside the repo.
- Locked for the unused heavy outputs: the stamp key `bcv_linked_heavy` (part of every heavy node's
  cache key) and the `bc_link_stamp` marker on the stamping handler, which ComfyUI-BCNodes' handler
  reads to leave ours out of "another pack" and `stamps_last` reads to move it last (and ours reads
  on its).
- Locked for ComfyUI-BCNodes' full clear (its Process Monitor brings ComfyUI back to its startup
  state): `bc_full_clear_hooks`, a list attribute on `PromptServer.instance`, created by whichever
  pack registers first (`getattr(server, "bc_full_clear_hooks", None)`, a new list when None). Each
  entry is a zero-argument callable that drops that pack's cached models and returns {model name:
  bytes it held} (counted from the tensors it dropped, `libs/tensor_bytes.module_bytes`; {} when
  nothing was loaded); idempotent, and the next node call loads the model again. Ours is
  `drop_cached_models` (`nodes/full_clear.py`, registered by the root `__init__` when a PromptServer
  exists): the `unload()` of `models/common/loader.py` (every detector and pose model `_loaded`
  holds), of `models/sam3_1_multiplex/loader.py`, of `models/kandinsky6_vsr/loader.py` (its SR
  DiT, KVAE and latent upscaler slots), of `models/common/engine.py` (what the optional
  engines built: the TTS and ASR engines' models, Silero VAD), of `models/rvc/loader.py`,
  `models/mel_roformer/loader.py` and `models/demucs/loader.py` (the RVC models and the speech
  separators), of `models/hunyuan_foley/loader.py` (the HunyuanVideo-Foley models) and of
  `models/step_audio_editx/engine.py` (the Step-Audio-EditX worker, stopped; its weight files'
  bytes) and of `models/cointeract/audio_encoder.py` (CoInteract's audio encoder). A loader that keeps a model between runs gets an `unload()` and is called from it.

## Closed decisions

Do not reopen or "improve" them. They live in the owner's closed-decision documents (outside the
repo: the plan, the guard, pose-process and mask-process specs, and the review report whose open
items are decided elsewhere). In short: the guard judges pose and mask only and counts at
`draw_threshold`; the guard's warning set (the owner reopened both once, for one warning:
`reference_misaligned` of the Mask Guard and the WanAnimate Preprocess Guard, with their
optional `reference_image`); the pose models are ViTPose-H and Sapiens2; the two remaining SAM A/B switches (`anchor_matching`, `unmatched_counting`, for
multi-person) default to "ours" and are bit-identical there; features the owner did not adopt
(the ViTPose flip test, the other SAM A/B switches, the M4 mask-threshold options) are removed;
multi-person is phase 2; a failed download keeps its `.part` file; Load Video decodes with PyAV,
YUV -> RGB with the stream's own colour tags (cv2 ignores them); `force_fps` is the loaded frame
rate exactly as typed (empty: the source's rate as it is): the source's real frames on its time
grid (output m = the first source frame at or after m / force_fps), dropped below the source rate,
repeated above it, never blended or interpolated, the reference loader's indices; the audio is the
source's over the loaded span (owner, 2026-10-03); the video player is not a node (it lives
in the Load Video, Save Video and Video Comparer previews); Kandinsky Video Upscale keeps every
frame at the input's rate: the official 24 fps resampling and frame dropping are not ported, nor
its cut to 361 frames (owner, 2026-12-01); a longer clip is never blended in pixel space: one encode and
one decode per tile over the whole clip, the DiT in latent windows sharing one start and joined in
latent space (owner, 2026-12-01).

## Roadmap

- SCAIL-2 pose-driven mode: not planned. The pack runs end-to-end mode only (the raw driving
  video as the pose input), which SCAIL-Pose
  (https://github.com/zai-org/SCAIL-Pose/tree/519c7f54cb972e7f92684213b7ef6c3e05a8f3b2) marks
  "(Recommended) ... More accurate and easier than pose-driven for most cases"; it keeps
  pose-driven (NLF 3D pose rendered as a skeleton) for extremely challenging inputs. Added only if
  a need appears; then it follows the layers: the NLF model as its own `models/` package, the
  render in `pipelines/`, new preprocess nodes, and no change to the SCAIL-2 sampler (it takes any
  pose video and colored mask).
- Multi-person: phase 2 (see Closed decisions), multi-speaker S2V with it (the README's Roadmap).
- CI on main: `.github/workflows/tests.yml` is on alpha and reaches main with the alpha -> main pull
  request, which runs it. Once it is on main: add its `tests` check to main's ruleset as a required
  status check (ComfyUI-BCNodes' ruleset has it), and run it once by hand there (`workflow_dispatch`
  needs the workflow on the default branch).

## Git and process

- The owner's global rules (user-level Claude configuration) apply: work and commit on the
  checked-out branch, no new branches or worktrees unless the owner asks, push only when the
  owner says so.
- Work happens on `alpha`. `main` takes `alpha` only through a pull request (main's ruleset: no
  direct or force push, no deletion, merge commits), only when the owner says so, and only once the
  PR's `tests` check has passed. A release is cut from `main`.
- `.github/workflows/tests.yml` runs every gate of "Tests and gates" (the import-time gate, then the
  suite, where a skip is red) on CPU against ComfyUI `v0.44.0`, the minimum the README names, on each
  pull request to main and on demand (`workflow_dispatch`, once the workflow is on main). Raising that ComfyUI version is its own
  change: `COMFYUI_REF` in the workflow and the README's minimum together.
- The A/B test scripts are outside the repo and not under git: back them up before editing them.

## Licences

- The code is MIT (`LICENSE`).
- The files vendored from the Alibaba Wan team's WanAnimate preprocess are Apache-2.0
  (`libs/pose_utils/LICENSE`) and keep `# Copyright 2024-2025 The Alibaba Wan Team Authors. All
  rights reserved.` as their first line: `libs/pose_utils/pose2d_utils.py`,
  `libs/pose_utils/human_visualization.py`, `pipelines/face.py`, `models/common/wrapper.py`,
  `models/{vitpose,yolo}/wrapper.py`, `models/vitpose/decode.py`.
- The files vendored from kandinskylab's Kandinsky 6.0 video-sr (its MIT `src/kandinsky_sr`,
  commit 2c9f25d) are MIT under kandinskylab's copyright (`models/kandinsky6_vsr/LICENSE`) and keep
  `# Copyright (c) 2026 kandinskylab` as their first line: `models/kandinsky6_vsr/geometry.py`,
  `piflow.py`, `nabla.py`, `kvae/{layers,enc_dec,model}.py`, `latent_upscaler/{blocks,model}.py`.
- Code ported from the same repo's official ComfyUI node (its `comfyui/` folder) is Apache-2.0 (a
  copy in `models/kandinsky6_vsr/LICENSE-APACHE`). Each file holding it carries a header comment,
  right after any copyright line, naming the source file (kandinskylab/kandinsky-video-sr, commit
  2c9f25d), the licence and "Modified: ported onto this pack's layers": `models/kandinsky6_vsr/dit.py`
  (from `ldm/model.py`), `keys.py` (`checkpoint_keys.py`), `loader.py` (`_patcher`, `_codec_dtype`,
  from `nodes.py`), `piflow.py` (`degraded_start`, `sample`, from `sampling.py`), `nabla.py`
  (`validate_shape`, the fractal flatten helpers, `attention`, `warmup`, from `nabla.py`),
  `geometry.py` (`closest_base`, `tile_size`, `tile_grid`, `latent_grid`, from `nodes.py`) and
  `pipelines/kandinsky_vsr.py` (the flow, from `nodes.py`). `piflow.py`, `nabla.py` and
  `geometry.py` carry both notices.
- `models/breezyvoice/frontend.py` ports logic of mtkresearch/BreezyVoice's `single_inference.py`
  (Apache-2.0): its header names the source and the changes, `models/breezyvoice/LICENSE` is the
  licence. The TTS engines themselves are not vendored: they are installed separately.
- Stand-In (models/stand_in/, pipelines/stand_in.py) and Prompt Relay (models/prompt_relay/) port the
  logic of WeChatCV/Stand-In and of the GordonChen19/Wan2.2 fork (both Apache-2.0); no code is
  vendored, so they are MIT like the rest. So does CoInteract (models/cointeract/,
  pipelines/cointeract.py: luoxyhappy/CoInteract, Apache-2.0).
- The files vendored from RVC-Project/Retrieval-based-Voice-Conversion-WebUI (81eed5e8) are MIT
  (`models/rvc/LICENSE`) and keep its copyright lines (liujing04, 源文雨, Ftps) as their header:
  `models/rvc/{commons,modules,attentions,synthesizer,rmvpe,hubert,slicer,convert,training}.py`.
  RMVPE's code in `models/rvc/rmvpe.py` (the network, its log-mel input, the salience decoding) comes
  from Dream-High/RMVPE through RVC and is Apache-2.0 as well (`models/rvc/LICENSE-rmvpe`): its header
  names both.
  The Mel-Band-RoFormer from ZFTurbo/Music-Source-Separation-Training (84b1eac0) is MIT
  (`models/mel_roformer/LICENSE`): `models/mel_roformer/net.py`. Each file says what was changed.
- `models/hunyuan_foley/` is ported from Tencent HunyuanVideo-Foley and stays under the Tencent
  Hunyuan Community License (`models/hunyuan_foley/LICENSE`): every file's header names its source,
  the licence and what was changed (the licence's Section 3(b)); the parts taken from Synchformer
  (MIT), Motionformer (Apache-2.0) and descript-audio-codec (MIT) keep their licence files beside it
  (`LICENSE-synchformer`, `LICENSE-motionformer`, `LICENSE-dac`). The top-level `NOTICE` carries the
  notice the licence's Section 3(d) requires and quotes the model licences' conditions (the
  HunyuanVideo-Foley territory and MAU terms, LTX-2.x's revenue threshold, the Foley LoRA's
  FoleyBench portion); a model with conditions of its own adds its section there.
- Step-Audio-EditX's code (Apache-2.0) is not vendored: the user clones it and builds its
  venv; `models/step_audio_editx/worker.py` is our own code calling its API. Its weights are
  Apache-2.0 (the Hugging Face model repo's README, "License Agreement").
- The model weights keep their own licences, listed in the README.
