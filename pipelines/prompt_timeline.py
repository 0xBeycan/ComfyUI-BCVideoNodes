"""Prompt Timeline (nodes/prompt_timeline.py): prompts laid out on the video's timeline in seconds, a
global prompt over the whole video and a block's prompt over each stretch of it, on Prompt Relay's
penalty (models/prompt_relay/; Chen, Huang, Liu, arXiv 2604.10030).

The node's side (`timeline`): the `timeline` widget's blocks (the editor's JSON, contiguous from 0,
block i ending at its `end` seconds) fitted to the duration (the widget's, or the speech's whole
length), the global prompt and every block's text
encoded as ONE prompt (Prompt Relay's construction), each block's token span found in it, and the
note (NOTE) every conditioning entry of the positive carries: {node_id, duration, epsilon, blocks:
[{start, end, spans}]}, the blocks with no text left out (only the global prompt holds there).

The keyframes (`keyframes`): image files placed on the timeline in seconds, the `timeline` widget's
`keyframes` list ({"image": a name as core's Load Image takes it, "time": seconds, "enabled": a boolean};
"name [output]" is a file of the output folder, referenced where it is), each enabled one snapped to the
4-frame grid of the generated frames (libs/av_timing.keyframe_frame: a keyframe ends a latent, where a
chunk can end; one on the timeline's end line, its duration, on the frame the video ends on), at least
KEYFRAME_MIN_GAP frames apart counting the start at frame 0, read as core's Load Image reads an image
(keyframe_image) and handed to the Wan I2V and S2V samplers as a BCV_KEYFRAMES ({fps, keys: [(frame,
image)]}): the keyframe at frame 0 is their start image (the I2V first frame, the S2V reference image), a
chunk ends on each other one; a disabled one is skipped (logged). keyframes_fingerprint hashes the enabled ones' files (the node's IS_CHANGED), so a
file changed under the same name runs the node again. The editor lists the image files of the output and
input folders (image_files) and shows their thumbnails (thumbnail).

The samplers' side (TimelineRun): a sampler whose positive carries the note runs Prompt Relay on every
model it samples with (both Wan 2.2 experts), patched once per run, the segments set per chunk. A
block's start and end become generated frames on the sampler's clock (generated frame n sits at
n / audio_map_fps s, libs/av_timing.frame_time: the first frame at or after the time), snapped to the
nearest latent boundary of the run's latent grid (boundary_latent), a global latent; a chunk's
segments are those minus the global latent of its first latent. The segments are never cut to a
chunk: a block that spans a seam keeps its middle where it is in the video, so no seam makes a prompt
boundary of its own, and a block a chunk does not reach costs that chunk's frames the penalty of
their distance from it (gone within a latent of its reach). Past the last block (a last chunk run
past the duration) only the global prompt holds. After sampling the sampler sends the editor the
times its chunks' own frames start at (CHUNKS_EVENT).

The token meter (token_count): the tokens Wan's text encoder gives a text, counted by the umt5-xxl
tokenizer a Wan text encoder file in ComfyUI's text_encoders folder carries (its `spiece_model`
tensor, read alone; no weights loaded).

comfy.*, node_helpers, folder_paths and safetensors are imported inside the functions that use them.
"""
import json
import math
import os

from ..libs import log
from ..libs.audio import audio_seconds
from ..libs.av_timing import KEYFRAME_TOLERANCE, end_frame, frame_time, frames_to_cover, keyframe_frame
from ..libs.chunking import MIN_LOCK_NEW
from ..libs.server import prompt_server
from ..models.common.core_nodes import call_node
from ..models.prompt_relay import patch, relay
from .segment_planner import MIN_LOCK_LATENTS

# the key of the note on every conditioning entry of the timeline's positive
NOTE = "bcv_prompt_timeline"
# the message a sampler sends the timeline's editor after sampling: where its chunks start
CHUNKS_EVENT = "bcvideonodes.timeline_chunks"
# the text context Wan is trained on (the official text_len), the token meter's limit
TOKEN_LIMIT = 512
# what marks a Wan text encoder file: umt5's tokenizer, and a relative attention bias in every block
# (T5's is in block 0 only)
UMT5_KEYS = ("spiece_model", "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight")
# the fewest generated frames between two keyframes: the shortest chunk both keyframe samplers end on a keyframe
# after another, the Wan I2V sampler's (libs/chunking.MIN_LOCK_NEW frames) and the S2V sampler's
# (pipelines/segment_planner.MIN_LOCK_LATENTS latents of 4 frames); the start (frame 0) counts as one.
# The editor reads it off the `timeline` input's options (nodes/prompt_timeline.py)
KEYFRAME_MIN_GAP = max(MIN_LOCK_NEW, 4 * MIN_LOCK_LATENTS)
# the image files the editor lists (image_files), and how many of the newest it lists at most
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
IMAGE_LIST_CAP = 1000


# --- the node ----------------------------------------------------------------------------------------

def parse_blocks(text):
    """The `timeline` widget's blocks, [(end in seconds, text stripped)]. Empty, not JSON, or not an
    object with a `blocks` list: no blocks (logged unless empty). A block that is not {"end": a number,
    "text": a string}, or that does not end after the one before it, raises."""
    if not text.strip():
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        log.warning(f"Prompt Timeline: the timeline value is not JSON ({error}): one empty block over the duration")
        return []
    blocks = value.get("blocks") if isinstance(value, dict) else None
    if not isinstance(blocks, list):
        log.warning("Prompt Timeline: the timeline value has no blocks list: one empty block over the duration")
        return []
    parsed = []
    for index, block in enumerate(blocks, 1):
        end = block.get("end") if isinstance(block, dict) else None
        text = block.get("text", "") if isinstance(block, dict) else None
        if isinstance(end, bool) or not isinstance(end, (int, float)) or not math.isfinite(end) or not isinstance(text, str):
            raise ValueError(f"Prompt Timeline: block {index} is {block!r}; a block is {{\"end\": seconds, \"text\": its "
                             f"prompt}}. Edit the timeline in the editor.")
        if end <= (parsed[-1][0] if parsed else 0.0):
            raise ValueError(f"Prompt Timeline: block {index} ends at {end:g} s, not after the block before it; the blocks "
                             f"are contiguous from 0, each ending after the last. Edit the timeline in the editor.")
        parsed.append((float(end), text.strip()))
    return parsed


def parse_keyframes(text):
    """The `timeline` widget's keyframes, [(image name, seconds, enabled)] as stored, from its `keyframes`
    list ({"image": a name as core's Load Image takes it, "time": seconds, "enabled": a boolean} each).
    Empty, not JSON (parse_blocks logs it) or no list: none. An entry that is not one raises."""
    try:
        value = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        return []
    entries = value.get("keyframes") if isinstance(value, dict) else None
    parsed = []
    for index, entry in enumerate(entries if isinstance(entries, list) else [], 1):
        image, time, enabled = (entry.get(key) if isinstance(entry, dict) else None for key in ("image", "time", "enabled"))
        if (not isinstance(image, str) or not image.strip() or isinstance(time, bool) or not isinstance(time, (int, float))
                or not math.isfinite(time) or not isinstance(enabled, bool)):
            raise ValueError(f"Prompt Timeline: keyframe entry {index} is {entry!r}; an entry is {{\"image\": a file name, "
                             f"\"time\": seconds, \"enabled\": true or false}}. Place the keyframes in the editor.")
        parsed.append((image, float(time), enabled))
    return parsed


def keyframes(entries, clock, seconds):
    """The BCV_KEYFRAMES of the enabled `entries` (parse_keyframes') on a timeline `seconds` long on `clock`:
    each time snapped to its generated frame (libs/av_timing.keyframe_frame at the clock's audio_map_fps: one
    on the end line, `seconds`, is the frame the video ends on, libs/av_timing.end_frame; a move logged),
    sorted by frame, each image read by keyframe_image. The keyframe at frame 0 is the start image (the
    samplers' first frame or reference). A disabled entry is skipped (logged). Raises, before any file is
    read, on two keyframes fewer than KEYFRAME_MIN_GAP frames apart, counting the start at frame 0 (one at
    frame 1 to KEYFRAME_MIN_GAP - 1 is too close to it), and on one past the video's end frame."""
    fps = clock["audio_map_fps"]
    end = end_frame(frames_to_cover(seconds, clock))
    keys = []
    for image, time, enabled in entries:
        if not enabled:
            log.info(f"Prompt Timeline: keyframe {image} at {time:g} s is disabled: skipped")
            continue
        frame = keyframe_frame(time, fps, seconds, end)
        if abs(frame / fps - time) > KEYFRAME_TOLERANCE and abs(seconds - time) > KEYFRAME_TOLERANCE:  # off its frame, off the end line
            log.info(f"Prompt Timeline: keyframe {image} at {time:g} s is snapped to frame {frame} ({frame / fps:g} s), on "
                     f"the 4-frame grid")
        if 0 < frame < KEYFRAME_MIN_GAP:
            raise ValueError(f"Prompt Timeline: keyframe {image} at {time:g} s (frame {frame}) is closer than "
                             f"{KEYFRAME_MIN_GAP} frames to the start (frame 0): keyframes are {KEYFRAME_MIN_GAP} frames "
                             f"apart, counting the start at 0. Move it to 0 s (the start image) or to frame "
                             f"{KEYFRAME_MIN_GAP} ({KEYFRAME_MIN_GAP / fps:g} s) or later.")
        if frame > end:
            raise ValueError(f"Prompt Timeline: keyframe {image} at {time:g} s (frame {frame}) is past the timeline's end "
                             f"(frame {end}, {seconds:g} s): move it to the end or before.")
        keys.append((frame, image))
    keys.sort(key=lambda key: key[0])
    for (frame, first), (other, second) in zip(keys, keys[1:]):
        if other - frame < KEYFRAME_MIN_GAP:
            raise ValueError(f"Prompt Timeline: keyframes {first} (frame {frame}, {frame / fps:g} s) and {second} (frame "
                             f"{other}, {other / fps:g} s) are {other - frame} frames apart; keyframes are at least "
                             f"{KEYFRAME_MIN_GAP} frames apart: move one.")
    if keys:
        log.info("Prompt Timeline: keyframes " + ", ".join(f"{image} at frame {frame} ({frame / fps:g} s)"
                                                           for frame, image in keys))
    return {"fps": fps, "keys": [(frame, keyframe_image(image)) for frame, image in keys]}


def keyframe_image(name):
    """The keyframe image file `name` (core's annotated name: a file of the input folder, or of the folder
    its annotation names) as core's Load Image reads an image: an IMAGE [1, H, W, 3] float32
    (pipelines/video_input.read_image). Raises naming it when it is missing or unreadable."""
    import folder_paths

    from .video_input import read_image

    try:
        path = folder_paths.get_annotated_filepath(name)
    except ValueError as error:  # a name that leaves its folder
        raise ValueError(f"Prompt Timeline: the keyframe image {name} is not a file of ComfyUI's input, output or temp "
                         f"folder ({error}): re-pick it in the timeline.") from error
    if not os.path.isfile(path):
        raise ValueError(f"Prompt Timeline: the keyframe image {name} is missing ({path}): re-pick it in the timeline.")
    try:
        return read_image(path)[2]
    except (OSError, ValueError) as error:  # PIL's UnidentifiedImageError is an OSError
        raise ValueError(f"Prompt Timeline: the keyframe image {name} cannot be read ({error}): re-pick it in the "
                         f"timeline.") from error


def keyframes_fingerprint(text):
    """The sha256 of the files of the enabled keyframes of the `timeline` widget value `text`, in their
    order (core's Load Image's IS_CHANGED, over every file): the widget value names the files, this their
    content. Raises on a malformed entry, a missing file, a name outside its folder."""
    import hashlib

    import folder_paths

    digest = hashlib.sha256()
    for image, _, enabled in parse_keyframes(text):
        if enabled:
            with open(folder_paths.get_annotated_filepath(image), "rb") as file:
                digest.update(file.read())
    return digest.hexdigest()


def image_files(folder, annotation=""):
    """(the newest IMAGE_LIST_CAP image files (IMAGE_EXTENSIONS) under `folder`, recursively, [{"name": the
    path relative to it with "/" and `annotation` after a space ("output": "t2i/a.png [output]"; "": bare,
    the input folder's), "mtime": seconds}] newest first, how many there are). Hidden files and folders
    (a name starting with ".") are skipped, and so is a link that resolves outside `folder`; a linked
    folder is not entered."""
    root = os.path.realpath(folder)
    found = []
    for directory, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(".")]
        for name in files:
            if name.startswith(".") or not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            path = os.path.join(directory, name)
            if os.path.islink(path) and os.path.commonpath((root, os.path.realpath(path))) != root:
                continue
            try:
                found.append((os.stat(path).st_mtime, os.path.relpath(path, folder).replace(os.sep, "/")))
            except OSError:  # gone or a broken link
                continue
    found.sort(key=lambda entry: (-entry[0], entry[1]))
    suffix = f" [{annotation}]" if annotation else ""
    return [{"name": name + suffix, "mtime": mtime} for mtime, name in found[:IMAGE_LIST_CAP]], len(found)


def thumbnail(path, size):
    """The image file at `path` (its EXIF orientation applied, its first frame) at most `size` pixels on its
    long edge, as WebP bytes: the editor's thumbnails."""
    import io

    import node_helpers
    from PIL import Image, ImageOps

    with node_helpers.pillow(Image.open, path) as source:
        image = node_helpers.pillow(ImageOps.exif_transpose, source)
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        image.thumbnail((size, size))
        out = io.BytesIO()
        image.save(out, format="WEBP", quality=80)
    return out.getvalue()


def fitted_blocks(blocks, duration):
    """[(start, end, text)] of `blocks` (parse_blocks') on a timeline `duration` seconds long: block i
    starts where block i - 1 ends (the first at 0); the blocks that start at or past the duration are
    left out (logged), the last one left runs to it (extended or cut). No blocks: one empty block over
    the whole duration."""
    kept, start = [], 0.0
    for end, text in blocks:
        if start < duration:
            kept.append((start, end, text))
        start = end
    if len(kept) < len(blocks):
        log.info(f"Prompt Timeline: {len(blocks) - len(kept)} of {len(blocks)} blocks start at or past the duration "
                 f"({duration:g} s): left out")
    if not kept:
        return [(0.0, duration, "")]
    if kept[-1][1] != duration:
        log.info(f"Prompt Timeline: the blocks end at {kept[-1][1]:g} s and the duration is {duration:g} s: the last "
                 f"block runs to the duration")
    kept[-1] = (kept[-1][0], duration, kept[-1][2])
    return kept


def timeline_duration(duration, use_speech_length, speech):
    """The timeline's length in seconds: the speech's whole audio (its trailing silence included) with
    `use_speech_length`, else `duration`."""
    if not use_speech_length:
        if not duration > 0:
            raise ValueError(f"duration must be above 0 seconds, got {duration!r}.")
        return float(duration)
    if speech is None:
        raise ValueError("use_speech_length is on and no speech is connected: connect the speech, or turn "
                         "use_speech_length off to use duration.")
    return audio_seconds(speech["audio"])


def text_tokens(tokenize, text):
    """[(context position, token id)] of the tokens `tokenize` (a CLIP's tokenize, or a tokenizer's
    tokenize_with_weights) gives `text`'s own words (word id above 0: no start, end or padding
    token)."""
    tokens = tokenize(text, return_word_ids=True)
    if len(tokens) != 1:
        raise ValueError(f"Prompt Timeline needs a CLIP with one text encoder (Wan's umt5-xxl); this one has "
                         f"{', '.join(sorted(tokens))}")
    (batches,) = tokens.values()
    if len(batches) != 1:
        raise ValueError(f"Prompt Timeline: the prompt fills {len(batches)} contexts of the text encoder; shorten it "
                         f"to one")
    return [(position, token[0]) for position, token in enumerate(batches[0]) if token[2] > 0]


def with_note(conditioning, note):
    """`conditioning` with `note` on every entry (core's conditioning_set_values: new entry dicts)."""
    import node_helpers

    return node_helpers.conditioning_set_values(conditioning, {NOTE: note})


def timeline(clip, global_prompt, duration, use_speech_length, timeline_text, epsilon, speech=None, node_id=None):
    """(the positive, the timeline's seconds: timeline_duration): the global prompt and the texts of the
    blocks of `timeline_text` (the widget's JSON, fitted_blocks) encoded by `clip` as one prompt
    (CLIPTextEncode), every entry carrying the note (NOTE) with `node_id`, the timeline node's id."""
    sigma = relay.sigma(epsilon)
    seconds = timeline_duration(duration, use_speech_length, speech)
    blocks = fitted_blocks(parse_blocks(timeline_text), seconds)
    texts = [text for _, _, text in blocks if text]
    spans = iter(relay.token_spans(global_prompt, texts, lambda text: text_tokens(clip.tokenize, text)) if texts else [])
    positive = call_node("CLIPTextEncode", clip=clip, text=relay.full_prompt(global_prompt, texts))[0]
    note = {"node_id": node_id, "duration": seconds, "epsilon": epsilon,
            "blocks": [{"start": start, "end": end, "spans": [list(next(spans))]} for start, end, text in blocks if text]}
    log.info("Prompt Timeline: {:g} s, {} blocks ({} with a prompt){}, sigma {:.4f} (epsilon {:g})".format(
        seconds, len(blocks), len(texts), "".join(f"; {block['start']:g}-{block['end']:g} s tokens {block['spans']}"
                                                   for block in note["blocks"]), sigma, epsilon))
    return with_note(positive, note), seconds


# --- the token meter ---------------------------------------------------------------------------------

# a text encoder file -> (its modification time, its tokenizer or None: not a Wan text encoder)
_TOKENIZERS = {}


def _file_tokenizer(path):
    """Core's Wan tokenizer (WanT5Tokenizer) on the umt5-xxl tokenizer the text encoder file at `path`
    carries, or None when it is not a Wan text encoder (UMT5_KEYS); only that tensor is read."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as weights:
        if not set(UMT5_KEYS) <= set(weights.keys()):
            return None
        spiece_model = weights.get_tensor(UMT5_KEYS[0])
    from comfy.text_encoders.wan import WanT5Tokenizer

    return WanT5Tokenizer(tokenizer_data={"spiece_model": spiece_model})


def wan_tokenizer():
    """The Wan tokenizer of the first Wan text encoder file in ComfyUI's text_encoders folder (each
    file's answer kept until it changes); LookupError when there is none."""
    import folder_paths

    for name in folder_paths.get_filename_list("text_encoders"):
        if not name.endswith(".safetensors"):
            continue
        path = folder_paths.get_full_path_or_raise("text_encoders", name)
        changed = os.path.getmtime(path)
        if _TOKENIZERS.get(path, (None,))[0] != changed:
            _TOKENIZERS[path] = (changed, _file_tokenizer(path))
        if _TOKENIZERS[path][1] is not None:
            return _TOKENIZERS[path][1]
    raise LookupError("no Wan text encoder (umt5-xxl, with its tokenizer) in models/text_encoders: the token count needs "
                      "its tokenizer")


def token_count(text):
    """The tokens Wan's text encoder reads for `text`: its words' and the end token (TOKEN_LIMIT is the
    official context); LookupError when no Wan text encoder file is there (wan_tokenizer)."""
    return len(text_tokens(wan_tokenizer().tokenize_with_weights, text)) + 1


# --- the samplers ------------------------------------------------------------------------------------

def timeline_note(conditioning):
    """The note (NOTE) of a positive, or None when it carries none. Raises when its entries carry
    different ones: Prompt Relay puts one timeline on every cond row."""
    notes = [entry[1].get(NOTE) for entry in conditioning]
    if not notes or all(note is None for note in notes):
        return None
    if any(note != notes[0] for note in notes):
        raise ValueError("The positive joins conditionings of different Prompt Timelines (or one with a timeline and one "
                         "without): a sampler runs one timeline on the whole positive. Connect one Prompt Timeline's "
                         "positive.")
    return notes[0]


def first_frame(seconds, fps):
    """The first generated frame at or after `seconds` (generated frame n sits at n / fps seconds)."""
    return math.ceil(round(seconds * fps, 6))


def boundary_latent(frame, causal=True):
    """The global latent a block boundary at generated frame `frame` (the first frame after it) is
    snapped to: the latent boundary nearest it, a tie to the later one. `causal`: the Wan VAE's grid,
    latent 0 frame 0 alone and latent g frames 4g-3..4g (the T2V, I2V and S2V samplers), so latent g
    starts at frame 4g - 3; else a chunk decoded behind a prefix latent, latent g frames 4g..4g+3
    (CoInteract)."""
    if not causal:
        return (frame + 2) // 4
    return 0 if frame == 0 else (frame + 5) // 4


class TimelineRun:
    """A sampler run under the Prompt Timeline its positive carries (timeline_note), on `clock`, on the
    latent grid `causal` says (boundary_latent). Without a note every method leaves the run as it is:
    the models unpatched, nothing sent."""

    def __init__(self, positive, clock, causal=True):
        self.note = timeline_note(positive)
        self.clock = clock
        self.relay = None
        self.segments = []  # per token span: its block's global latents [start, end)
        if self.note is None or not self.note["blocks"]:
            return
        fps = clock["audio_map_fps"]
        spans = []
        for block in self.note["blocks"]:
            segment = tuple(boundary_latent(first_frame(block[edge], fps), causal) for edge in ("start", "end"))
            for span in block["spans"]:
                spans.append(tuple(span))
                self.segments.append(segment)
        self.relay = patch.PromptRelay(spans, relay.sigma(self.note["epsilon"]))

    def patched(self, *models):
        """`models` (None kept as None) each patched in place with Prompt Relay on its text cross-attention,
        all sharing this run's segments (models/prompt_relay/patch.apply); as they are without a timeline."""
        if self.relay is None:
            return models
        return tuple(None if model is None else patch.apply(model, self.relay) for model in models)

    def at_chunk(self, first_latent, latents, label):
        """Sets the segments of the chunk whose latent 0 is global latent `first_latent`, `latents` long,
        before it is sampled, and logs the blocks it reaches; `label` names it in the log."""
        if self.relay is None:
            return
        self.relay.bounds = [(start - first_latent, end - first_latent) for start, end in self.segments]
        reached = sorted({(start, end) for start, end in self.relay.bounds if start < latents and end > 0})
        log.info(f"{label}: Prompt Timeline segments in its {latents} latents: "
                 + (", ".join(f"[{start}, {end})" for start, end in reached) or "none, the global prompt only"))

    def send(self, seams):
        """Sends the timeline's editor the times of `seams`, the generated frames the chunks after the
        first start their own frames at (CHUNKS_EVENT); nothing without a timeline or a server."""
        server = prompt_server()
        if self.note is None or server is None:
            return
        server.send_sync(CHUNKS_EVENT, {"node": self.note["node_id"],
                                        "seconds": [frame_time(frame, self.clock) for frame in seams]})
