# Adding a model

How a model, or an Animate conditioning node and its sampler, joins the pack, and what the chunk
loop asks of it. The layer and import rules are in [`AGENTS.md`](../../AGENTS.md); the layout in
[Architecture](overview.md).

## The model a sampler patches

A MODEL the pack samples with is one clone below a model ComfyUI keeps alive (the node's input, a
cached output): clone once and patch that clone in place, never a clone of a clone the pack made
itself. ComfyUI's record of a loaded model (`model_management.LoadedModel`) follows a dead patcher
to its parent only while the parent lives; an interrupt frees the patcher through the garbage
collector, a temporary parent dies in the same collection, and every later model load then warns
"memory leak with model ..." and runs a full collection (~0.35 s each on a 5090). Test it with
core's own ModelPatcher and LoadedModel, as `tests/models/test_animate_model_record.py` does.

## Steps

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
  outside the registry (SAM 3.1 Multiplex, Kandinsky 6.0 VSR) keeps its own loader; its files come
  through `models/common/download.model_path` (a file missing from its ComfyUI model folder is
  fetched into it).
- Add the package to the import list in `models/__init__.py`. The loader loads the pose
  estimator and the person detector by their registry names (`models/common/loader.py`:
  `POSE_ESTIMATOR`, `DETECTOR`), and another pose estimator by the name Pose Detection's
  `pose_model` widget picks (`load_pose_estimator`; `POSE_MODELS` in `nodes/pose.py`, which the
  tests tie to the registry). A new choice there changes the node surface and needs the
  maintainer's word.
- Keep its module-level imports to torch, numpy and the standard library.
- List its modules in `CHECK3_MODULES` of `tests/test_import_time.py` (with an `ALLOWED` row if
  one may pull in a heavy module): the gate fails on a layer module that is not listed there.
- Add seeded tiny-config tests (see `tests/models/`).
- A new Animate conditioning node means an `AnimateAdapter` subclass (`models/common/animate.py`)
  in its own model package, registered in the `animate` family under its core node id (and the
  package added to `models/__init__.py`), plus a `_LongVideoSampler` subclass in
  `nodes/sampler.py`, registered in the root `__init__.py`. A new node key changes the surface,
  so it needs the maintainer's word, and a row in `tests/test_package.py` and in the gate's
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
    A method is replaced on the model only while the clone samples (`animate.set_while_sampling`,
    a SAMPLER_SAMPLE wrapper that leaves the module as it found it), never as core's object
    patch: that leaves the module in a reference cycle (the replacement holds it, and core's
    restore sets its own bound method on it), so a model ComfyUI drops keeps that module's weights
    in VRAM or RAM past ComfyUI's record of it until Python's collector runs
    (`tests/models/test_animate_model_record.py`);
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
  `color_anchor_strength` widget (optional, the last widget, after the `sigmas_override` link;
  default 0 = off, and 0 skips the code path), `libs/color.py`.
