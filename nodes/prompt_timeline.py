"""Prompt Timeline: a global prompt and prompts placed on the video's timeline in seconds, applied by the
Wan samplers with Prompt Relay (pipelines/prompt_timeline.py), and its token meter's route
(TOKENS_ROUTE), which web/js/prompt_timeline.js calls as the text changes."""

from ..libs import log
from ..libs.av_types import CLOCK_TYPE, SPEECH_TYPE
from ..libs.server import prompt_server
from .common import WAN
from .speech_io import UI_KEY as SPEECH_UI_KEY
from .unused_outputs import LINK_INPUTS

# POST {"text": str} -> {"count": tokens, "limit": the official context}: the editor's token meter
TOKENS_ROUTE = "/bcvideonodes/prompt_timeline/tokens"
# the ui payload the editor reads after a run: the timeline's length and the generated frames' rate
UI_KEY = "bcv_timeline"
# the speech view's temp file (pipelines/speech_io.speech_view_payload)
SPEECH_PREFIX = "bcv.timeline_speech"


class BCVPromptTimeline:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Wan's text encoder (umt5-xxl)."}),
                "clock": (CLOCK_TYPE, {"tooltip": "The video's timing (AV Clock), the sampler's: the editor shows and snaps the blocks in its generated frames (at its audio_map_fps)."}),
                "global_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Conditions the whole video: the characters, objects and scene every block shares. Past the last block only this prompt holds."}),
                "duration": ("FLOAT", {"default": 5.0, "min": 0.25, "max": 3600.0, "step": 0.01, "tooltip": "The timeline's length in seconds (on the clock, as the samplers' duration). Link the duration output into the sampler's duration."}),
                "use_speech_length": ("BOOLEAN", {"default": False, "tooltip": "With speech connected: the timeline is the speech's whole length (its trailing silence included) instead of duration."}),
                "timeline": ("STRING", {"default": "", "tooltip": "The blocks, edited in the timeline editor: contiguous from 0 s, each with its prompt (empty: only the global prompt there). The last block runs to the duration; blocks that start past it are left out."}),
                "epsilon": ("FLOAT", {"default": 0.001, "min": 0.000001, "max": 0.99, "step": 0.0001, "tooltip": "How far a block's prompt fades outside its block: sigma = 1 / ln(1 / epsilon) (Prompt Relay's default 0.001: sharp boundaries)."}),
            },
            "optional": {
                "speech": (SPEECH_TYPE, {"tooltip": "A speech to lay the blocks out on: the editor shows its waveform and lines under the blocks (after a run)."}),
            },
            "hidden": dict(LINK_INPUTS),
        }

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("positive", "duration")
    # the editor shows the speech and the timeline's frame rate after a run: TTS -> Prompt Timeline runs alone
    OUTPUT_NODE = True
    FUNCTION = "encode"
    CATEGORY = WAN
    DESCRIPTION = ("Prompts on the video's timeline: a global prompt over the whole video and a prompt per block of seconds, "
                   "encoded as one prompt (positive). The Wan T2V, I2V, S2V and CoInteract samplers read the blocks off the "
                   "positive and apply them with Prompt Relay (training-free temporal prompts) to every model they sample with, "
                   "chunk by chunk: on the positive pass each block's prompt is lowered for the frames away from its block. Other "
                   "samplers see the plain prompt. duration (or the speech's length) is the timeline's length: link it into "
                   "the sampler's duration. Use a plain text encode for the negative.")

    def encode(self, clip, clock, global_prompt, duration, use_speech_length, timeline, epsilon, speech=None,
               prompt_graph=None, unique_id=None):
        from ..pipelines import prompt_timeline

        positive, seconds = prompt_timeline.timeline(clip, global_prompt, duration, use_speech_length, timeline, epsilon,
                                                     speech, unique_id)
        ui = {UI_KEY: [{"duration": seconds, "frame_rate": clock["audio_map_fps"]}]}
        if speech is not None:
            from ..pipelines.speech_io import speech_view_payload

            ui[SPEECH_UI_KEY] = [speech_view_payload(speech, SPEECH_PREFIX)]
        return {"ui": ui, "result": (positive, seconds)}


def register_token_route():
    """Adds POST TOKENS_ROUTE to ComfyUI's server and returns its handler; None outside ComfyUI, where
    the editor's token meter shows no count."""
    server = prompt_server()
    if server is None:
        log.info("no ComfyUI server: the Prompt Timeline's token meter gets no count")
        return None
    server.routes.post(TOKENS_ROUTE)(token_route)
    return token_route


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
