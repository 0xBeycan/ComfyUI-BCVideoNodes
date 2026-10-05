"""Prompt Timeline (nodes/prompt_timeline.py): prompts laid out on the video's timeline in seconds, a
global prompt over the whole video and a block's prompt over each stretch of it, on Prompt Relay's
penalty (models/prompt_relay/; Chen, Huang, Liu, arXiv 2604.10030).

The node's side (`timeline`): the `timeline` widget's blocks (the editor's JSON, contiguous from 0,
block i ending at its `end` seconds) fitted to the duration (the widget's, or the speech's whole
length), the global prompt and every block's text
encoded as ONE prompt (Prompt Relay's construction), each block's token span found in it, and the
note (NOTE) every conditioning entry of the positive carries: {node_id, duration, epsilon, blocks:
[{start, end, spans}]}, the blocks with no text left out (only the global prompt holds there).

The keyframes (`keyframes`): images connected to the node's keyframe sockets (keyframe_1, ...), each
placed on the timeline in seconds (the `timeline` widget's `keyframes` list, {"input": the socket,
"time": seconds}), snapped to the 4-frame grid of the generated frames (libs/av_timing.keyframe_frame:
a keyframe ends a latent, where a chunk can end) and handed to the Wan I2V and S2V samplers as a
BCV_KEYFRAMES ({fps, keys: [(frame, image)]}), a chunk ending on each; their thumbnails go to the
editor after a run (keyframe_thumbnails).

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
from ..libs.av_timing import end_frame, frame_time, frames_to_cover, keyframe_frame
from ..libs.server import prompt_server
from ..models.common.core_nodes import call_node
from ..models.prompt_relay import patch, relay

# the key of the note on every conditioning entry of the timeline's positive
NOTE = "bcv_prompt_timeline"
# the message a sampler sends the timeline's editor after sampling: where its chunks start
CHUNKS_EVENT = "bcvideonodes.timeline_chunks"
# the text context Wan is trained on (the official text_len), the token meter's limit
TOKEN_LIMIT = 512
# what marks a Wan text encoder file: umt5's tokenizer, and a relative attention bias in every block
# (T5's is in block 0 only)
UMT5_KEYS = ("spiece_model", "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight")
# the node's keyframe sockets: keyframe_1 to keyframe_<KEYFRAME_SLOTS> (the editor shows the connected ones and one more)
KEYFRAME_SOCKET = "keyframe_"
KEYFRAME_SLOTS = 16
# a stored keyframe time this far from its grid frame's time is logged as moved (the editor stores 6 decimals)
SNAP_TOLERANCE = 1e-6
# the long edge of a keyframe's thumbnail in the editor's lane, in pixels
THUMBNAIL_EDGE = 128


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
    """The `timeline` widget's keyframe times, {socket name: seconds}, from its `keyframes` list ({"input":
    "keyframe_N", "time": seconds} each). Empty, not JSON (parse_blocks logs it) or no list: none. An entry
    that is not one, or a socket placed twice, raises."""
    try:
        value = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        return {}
    entries = value.get("keyframes") if isinstance(value, dict) else None
    times = {}
    for index, entry in enumerate(entries if isinstance(entries, list) else [], 1):
        name = entry.get("input") if isinstance(entry, dict) else None
        time = entry.get("time") if isinstance(entry, dict) else None
        if not isinstance(name, str) or isinstance(time, bool) or not isinstance(time, (int, float)) or not math.isfinite(time):
            raise ValueError(f"Prompt Timeline: keyframe entry {index} is {entry!r}; an entry is {{\"input\": \"keyframe_N\", "
                             f"\"time\": seconds}}. Place the keyframes in the editor.")
        if name in times:
            raise ValueError(f"Prompt Timeline: {name} is placed twice on the timeline; place it once in the editor.")
        times[name] = float(time)
    return times


def keyframe_slot(name):
    """The number of the keyframe socket `name` (keyframe_N: N)."""
    return int(name[len(KEYFRAME_SOCKET):])


def keyframes(images, times, clock, seconds):
    """(the BCV_KEYFRAMES, the socket of each of its keys) of the connected keyframe sockets `images`
    ({socket name: IMAGE}) at their `times` (parse_keyframes) on a timeline `seconds` long on `clock`:
    each time snapped to its generated frame (libs/av_timing.keyframe_frame at the clock's audio_map_fps;
    a move logged), sorted by frame, each image's first frame. A time for a socket nothing is connected to
    is ignored (logged). Raises on a connected socket with no time, a keyframe on frame 0 (the start
    image), two on one frame, and one past the timeline's end (the frame its video ends on,
    libs/av_timing.end_frame: a keyframe there ends it)."""
    fps = clock["audio_map_fps"]
    end = end_frame(frames_to_cover(seconds, clock))
    for name in sorted(set(times) - set(images)):
        log.info(f"Prompt Timeline: {name} is placed at {times[name]:g} s but nothing is connected to it: ignored")
    keys = []
    for name in sorted(images, key=keyframe_slot):
        if name not in times:
            raise ValueError(f"Prompt Timeline: {name} is connected but not on the timeline: place {name} on the timeline "
                             f"(the editor's keyframe lane).")
        frame = keyframe_frame(times[name], fps)
        if abs(frame / fps - times[name]) > SNAP_TOLERANCE:
            log.info(f"Prompt Timeline: {name} at {times[name]:g} s is snapped to frame {frame} ({frame / fps:g} s), on the "
                     f"4-frame grid")
        if frame <= 0:
            raise ValueError(f"Prompt Timeline: {name}: a keyframe at 0 s is the start image: connect it to the sampler's "
                             f"start_image / ref_image")
        if frame > end:
            raise ValueError(f"Prompt Timeline: {name} at {times[name]:g} s (frame {frame}) is past the timeline's end (frame "
                             f"{end}, {end / fps:g} s): move it to the end or before.")
        keys.append((frame, name, images[name][:1]))
    keys.sort(key=lambda key: key[0])
    for (frame, first, _), (other, second, _) in zip(keys, keys[1:]):
        if frame == other:
            raise ValueError(f"Prompt Timeline: {first} and {second} are both on frame {frame} ({frame / fps:g} s): two "
                             f"keyframes cannot share a frame; move one.")
    if keys:
        log.info("Prompt Timeline: keyframes " + ", ".join(f"{name} at frame {frame} ({frame / fps:g} s)"
                                                           for frame, name, _ in keys))
    return {"fps": fps, "keys": [(frame, image) for frame, _, image in keys]}, [name for _, name, _ in keys]


def keyframe_thumbnails(value, sockets, prefix):
    """The editor's keyframe payload after a run: per key of `value` (keyframes'), its socket (`sockets`),
    frame and time, and its thumbnail (the image at most THUMBNAIL_EDGE pixels on its long edge, a PNG in
    ComfyUI's temp folder named by libs/server.temp_file with `prefix`): filename, subfolder, type."""
    import torch
    from PIL import Image

    from ..libs.server import temp_file
    from ..libs.video import requantized

    payload = []
    for (frame, image), name in zip(value["keys"], sockets):
        pixels = (requantized(image[0, :, :, :3]).clamp(0, 1) * 255).round().to("cpu", torch.uint8).numpy()
        thumbnail = Image.fromarray(pixels)
        thumbnail.thumbnail((THUMBNAIL_EDGE, THUMBNAIL_EDGE))
        path, filename = temp_file(prefix, "png")
        thumbnail.save(path)
        payload.append({"input": name, "frame": frame, "time": frame / value["fps"], "filename": filename, "subfolder": "",
                        "type": "temp"})
    return payload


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
        path = folder_paths.get_full_path("text_encoders", name)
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
        """`models` (None kept as None) each a clone with Prompt Relay on its text cross-attention, all
        sharing this run's segments (models/prompt_relay/patch.apply); as they are without a timeline."""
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
