"""Prompt Timeline: a global prompt and prompts placed on the video's timeline in seconds, applied by the
Wan samplers with Prompt Relay (pipelines/prompt_timeline.py), keyframe image files placed on it, every
image on the Wan I2V and S2V samplers' time axis (the one at 0 s their start or reference image, a chunk
ending on each other one), and the routes web/js/prompt_timeline.js calls: the token
meter's (TOKENS_ROUTE, as the text changes), the image files of the output and input folders
(IMAGES_ROUTE, the keyframe gallery) and their thumbnails (THUMB_ROUTE, the gallery and the keyframe
lane)."""
from functools import lru_cache

from ..libs import log
from ..libs.av_types import CLOCK_TYPE, KEYFRAMES_TYPE, SPEECH_TYPE
from ..libs.server import prompt_server
from .common import WAN, _annotated_path
from .speech_io import UI_KEY as SPEECH_UI_KEY
from .unused_outputs import LINK_INPUTS

# POST {"text": str} -> {"count": tokens, "limit": the official context}: the editor's token meter
TOKENS_ROUTE = "/bcvideonodes/prompt_timeline/tokens"
# GET ?type=output|input -> {"type", "images": [{"name": the annotated name, "mtime"}], "total", "capped"}: the
# keyframe gallery
IMAGES_ROUTE = "/bcvideonodes/images"
IMAGE_FOLDERS = ("output", "input")
# GET ?name=<annotated name>&size=<px> -> the image's thumbnail (WebP): the gallery and the keyframe lane
THUMB_ROUTE = "/bcvideonodes/images/thumb"
THUMB_SIZE = 256
THUMB_SIZES = (16, 512)
# the thumbnails kept in memory, by (path, modification time, size)
THUMB_CACHE = 256
# the ui payload the editor reads after a run: the timeline's length and the generated frames' rate
UI_KEY = "bcv_timeline"
# the `timeline` input's option the editor reads the keyframes' minimum gap from
# (pipelines/prompt_timeline.KEYFRAME_MIN_GAP, in generated frames)
KEYFRAME_GAP_OPTION = "bcv_keyframe_min_gap"
# the speech view's temp file (pipelines/speech_io.speech_view_payload)
SPEECH_PREFIX = "bcv.timeline_speech"


class BCVPromptTimeline:
    @classmethod
    def INPUT_TYPES(cls):
        from ..pipelines.prompt_timeline import KEYFRAME_MIN_GAP

        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Wan's text encoder (umt5-xxl)."}),
                "clock": (CLOCK_TYPE, {"tooltip": "The video's timing (AV Clock), the sampler's: the editor shows and snaps the blocks and the keyframes in its generated frames (at its audio_map_fps)."}),
                "global_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Conditions the whole video: the characters, objects and scene every block shares. Past the last block only this prompt holds."}),
                "duration": ("FLOAT", {"default": 5.0, "min": 0.25, "max": 3600.0, "step": 0.01, "tooltip": "The timeline's length in seconds (on the clock, as the samplers' duration). Link the duration output into the sampler's duration."}),
                "use_speech_length": ("BOOLEAN", {"default": False, "tooltip": "With speech connected: the timeline is the speech's whole length (its trailing silence included) instead of duration."}),
                "timeline": ("STRING", {"default": "", "tooltip": f"The blocks and the keyframes, edited in the timeline editor: the blocks contiguous from 0 s, each with its prompt (empty: only the global prompt there); the last block runs to the duration, blocks that start past it are left out. The keyframes: image files of the input or output folder at their times, each enabled or not, {KEYFRAME_MIN_GAP} generated frames apart counting the start at 0; the one at 0 s is the samplers' start image (I2V) or reference image (S2V), one on the end line ends the video on it.",
                                     KEYFRAME_GAP_OPTION: KEYFRAME_MIN_GAP}),
                "epsilon": ("FLOAT", {"default": 0.001, "min": 0.000001, "max": 0.99, "step": 0.0001, "tooltip": "How far a block's prompt fades outside its block: sigma = 1 / ln(1 / epsilon) (Prompt Relay's default 0.001: sharp boundaries)."}),
            },
            "optional": {
                "speech": (SPEECH_TYPE, {"tooltip": "A speech to lay the blocks out on: the editor shows its waveform and lines under the blocks (after a run)."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("CONDITIONING", "FLOAT", KEYFRAMES_TYPE)
    RETURN_NAMES = ("positive", "duration", "keyframes")
    # the editor shows the speech and the timeline's frame rate after a run: TTS -> Prompt Timeline runs alone
    OUTPUT_NODE = True
    FUNCTION = "encode"
    CATEGORY = WAN
    DESCRIPTION = ("Prompts on the video's timeline: a global prompt over the whole video and a prompt per block of seconds, "
                   "encoded as one prompt (positive). The Wan T2V, I2V, S2V and CoInteract samplers read the blocks off the "
                   "positive and apply them with Prompt Relay (training-free temporal prompts) to every model they sample with, "
                   "chunk by chunk: on the positive pass each block's prompt is lowered for the frames away from its block. Other "
                   "samplers see the plain prompt. duration (or the speech's length) is the timeline's length: link it into "
                   "the sampler's duration. Use a plain text encode for the negative. Keyframes: image files placed on the "
                   "editor's keyframe lane (picked from the output or input folder, or uploaded; snapped to 4 generated "
                   "frames): every image on the time axis of the Wan I2V and S2V samplers, which require the keyframes "
                   "output. The one at 0 s is their start image (the I2V first frame, the S2V reference image); the Wan I2V "
                   "sampler and the S2V sampler on an I2V trunk end a chunk on each other enabled one, and one on the end "
                   "line ends the video on it.")

    def encode(self, clip, clock, global_prompt, duration, use_speech_length, timeline, epsilon, speech=None,
               prompt_graph=None, unique_id=None):
        from ..libs.av_timing import end_frame, frames_to_cover
        from ..pipelines import prompt_timeline

        positive, seconds = prompt_timeline.timeline(clip, global_prompt, duration, use_speech_length, timeline, epsilon,
                                                     speech, unique_id)
        keyframes = prompt_timeline.keyframes(prompt_timeline.parse_keyframes(timeline), clock, seconds)
        ui = {UI_KEY: [{"duration": seconds, "frame_rate": clock["audio_map_fps"],
                        "end_frame": end_frame(frames_to_cover(seconds, clock))}]}
        if speech is not None:
            from ..pipelines.speech_io import speech_view_payload

            ui[SPEECH_UI_KEY] = [speech_view_payload(speech, SPEECH_PREFIX)]
        return {"ui": ui, "result": (positive, seconds, keyframes)}

    @classmethod
    def IS_CHANGED(cls, timeline, **kwargs):
        """The enabled keyframes' files hashed (core's Load Image's rule): one changed under the same name runs
        the node again; the timeline value itself is part of the cache key."""
        from ..pipelines import prompt_timeline

        return prompt_timeline.keyframes_fingerprint(timeline)


def register_timeline_routes():
    """Adds TOKENS_ROUTE, IMAGES_ROUTE and THUMB_ROUTE to ComfyUI's server and returns their handlers; None
    outside ComfyUI, where the editor's token meter shows no count and its keyframe gallery lists nothing."""
    server = prompt_server()
    if server is None:
        log.info("no ComfyUI server: the Prompt Timeline's token meter gets no count, its keyframe gallery no images")
        return None
    server.routes.post(TOKENS_ROUTE)(token_route)
    server.routes.get(IMAGES_ROUTE)(images_route)
    server.routes.get(THUMB_ROUTE)(thumb_route)
    return token_route, images_route, thumb_route


async def token_route(request):
    """TOKENS_ROUTE: {"count": the tokens Wan's text encoder reads for the body's `text`, "limit": its
    official context}. 400 for a body that is not {"text": a string}. With no Wan text encoder file
    to take the tokenizer from, "count" is null and "reason" says why (a 200, so a model-less install
    logs no error on every load)."""
    import asyncio
    import json

    from aiohttp import web

    from ..pipelines import prompt_timeline

    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("text"), str):
        return web.Response(status=400, text='the body must be {"text": a string}')
    try:
        # the first count reads the tokenizer off the text encoder file: off the event loop
        count = await asyncio.get_running_loop().run_in_executor(None, prompt_timeline.token_count, body["text"])
    except LookupError as error:
        return web.json_response({"count": None, "limit": prompt_timeline.TOKEN_LIMIT, "reason": str(error)})
    return web.json_response({"count": count, "limit": prompt_timeline.TOKEN_LIMIT})


async def images_route(request):
    """IMAGES_ROUTE: the image files of ComfyUI's output or input folder (`type`), recursively, newest first
    (pipelines/prompt_timeline.image_files): {"type", "images": [{"name": the name the timeline stores (an
    output file's annotated "path [output]", an input file's bare path), "mtime": seconds}], "total": how many
    there are, "capped": whether only the newest IMAGE_LIST_CAP are listed}. 400 for another type."""
    import asyncio

    import folder_paths
    from aiohttp import web

    from ..pipelines import prompt_timeline

    kind = request.rel_url.query.get("type", "")
    if kind not in IMAGE_FOLDERS:
        return web.Response(status=400, text=f"type must be one of {', '.join(IMAGE_FOLDERS)}")
    annotation = "" if kind == "input" else kind
    # a large output folder: off the event loop
    images, total = await asyncio.get_running_loop().run_in_executor(
        None, prompt_timeline.image_files, folder_paths.get_directory_by_type(kind), annotation)
    return web.json_response({"type": kind, "images": images, "total": total, "capped": total > len(images)})


async def thumb_route(request):
    """THUMB_ROUTE: the thumbnail of the image file `name` (an annotated name, resolved inside its folder,
    _annotated_path) at most `size` pixels (THUMB_SIZE by default, THUMB_SIZES) on its long edge, WebP,
    made once per file version (_thumbnail). The browser revalidates it (no-cache) on its ETag, the file
    version and the size: 304 while they stay. 400 for a missing or bad parameter, a name outside its
    folder or a file that is not an image; 404 for a missing file."""
    import asyncio
    import os

    from aiohttp import web

    query = request.rel_url.query
    try:
        size = int(query.get("size", THUMB_SIZE))
    except ValueError:
        size = None
    if size is None or not THUMB_SIZES[0] <= size <= THUMB_SIZES[1]:
        return web.Response(status=400, text=f"size must be a whole number from {THUMB_SIZES[0]} to {THUMB_SIZES[1]}")
    path = _annotated_path(query.get("name", ""))
    if path is None:
        return web.Response(status=400, text="name must be a file of ComfyUI's input, output or temp folder")
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        return web.Response(status=404, text=f"no file {query['name']}")
    headers = {"Cache-Control": "no-cache", "ETag": f'"{mtime}-{size}"'}
    if request.headers.get("If-None-Match") == headers["ETag"]:
        return web.Response(status=304, headers=headers)
    try:
        # the decode and the resize: off the event loop
        body = await asyncio.get_running_loop().run_in_executor(None, _thumbnail, path, mtime, size)
    except (OSError, ValueError) as error:  # PIL's UnidentifiedImageError is an OSError
        return web.Response(status=400, text=f"{query['name']} is not an image: {error}")
    return web.Response(body=body, content_type="image/webp", headers=headers)


@lru_cache(maxsize=THUMB_CACHE)
def _thumbnail(path, mtime, size):
    """pipelines/prompt_timeline.thumbnail of `path` at `size`, kept while the file's modification time
    (`mtime`) stays."""
    from ..pipelines import prompt_timeline

    return prompt_timeline.thumbnail(path, size)
