"""The `timeline` Names the Prompt Timeline test bodies read pack names through (tests/names.py), and what
its tests share: the widget's JSON (widget), ComfyUI's input, output and temp folders in a test's tmp dir
(`folders`) and a small PNG written there (png), a speech (speech), a CLIP whose tokenizer gives one token a
word (FakeClip) with core's CLIPTextEncode stubbed (`encode`), a positive carrying a note (positive_with), the `timeline_calls`
fixture (every Prompt Relay a sampler puts on a model, and every chunk's segments recorded in the core
stubs' call list, so their order against the sampling calls shows), the `server` fixture (a
PromptServer stand-in that records what is sent) and a tiny umt5-like text encoder file (a sentencepiece
model trained on a few sentences, written as a text encoder carries its tokenizer). Standard library only
at module level, but pytest."""
import json
import sys
import types

import pytest

from names import Names, refs, seams

timeline = Names("timeline", {
    **refs("pipelines.prompt_timeline", "NOTE", "CHUNKS_EVENT", "TOKEN_LIMIT", "UMT5_KEYS", "parse_blocks", "fitted_blocks",
           "timeline_duration", "text_tokens", "timeline", "token_count", "timeline_note", "first_frame", "boundary_latent",
           "TimelineRun", "parse_keyframes", "keyframes", "keyframe_image", "keyframes_fingerprint", "image_files",
           "thumbnail", "IMAGE_EXTENSIONS", "KEYFRAME_MIN_GAP"),
    **refs("libs.chunking", "end_locked", "Lock", "MIN_LOCK_NEW"),
    **refs("pipelines.segment_planner", "plan_segments", "MIN_LOCK_LATENTS"),
    **seams("pipelines.prompt_timeline", "_TOKENIZERS", "IMAGE_LIST_CAP"),
    **seams("models.prompt_relay.patch", "apply"),
    **refs("models.prompt_relay.patch", "PromptRelay", "KEY"),
    **refs("models.prompt_relay.relay", "token_spans", "full_prompt"),
    **refs("nodes.prompt_timeline", "BCVPromptTimeline", "TOKENS_ROUTE", "UI_KEY", "SPEECH_UI_KEY", "SPEECH_PREFIX",
           "token_route", "IMAGES_ROUTE", "images_route", "THUMB_ROUTE", "THUMB_SIZE", "thumb_route", "_thumbnail",
           "register_timeline_routes", "KEYFRAME_GAP_OPTION"),
    **seams("pipelines.speech_io", "speech_view_payload"),
    **refs("pipelines.speech_io", "view_payload"),
    **refs("pipelines.audio_video", "clip_speech", "SPEECH_LENGTH"),
    **refs("nodes.common", "WAN"),
    **refs("libs.av_types", "CLOCK_TYPE", "SPEECH_TYPE", "KEYFRAMES_TYPE"),
    **refs("libs.av_timing", "make_clock", "frame_time", "RESAMPLE"),
})


def widget(*blocks, keyframes=()):
    """The timeline widget's JSON of `blocks`, (end, text) each, and its `keyframes`, (image name, seconds,
    enabled) each."""
    return json.dumps({"version": 1, "blocks": [{"end": end, "text": text} for end, text in blocks],
                       "keyframes": [{"image": image, "time": time, "enabled": enabled} for image, time, enabled in keyframes]})


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """ComfyUI's input, output and temp folders moved into tmp_path (tmp_path / "input", ...)."""
    import folder_paths

    for name in ("input", "output", "temp"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(folder_paths, f"{name}_directory", str(tmp_path / name))
    return tmp_path


def png(path, pixels, mode="RGB"):
    """A PNG at `path` (its folders made) of `pixels`, rows of pixel tuples, in `mode`. Returns the path."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new(mode, (len(pixels[0]), len(pixels)))
    image.putdata([pixel for row in pixels for pixel in row])
    image.save(path)
    return path


def speech(seconds, rate=16000):
    """A BCV_SPEECH of `seconds` of silence, no lines."""
    import torch

    return {"audio": {"waveform": torch.zeros(1, 1, round(seconds * rate)), "sample_rate": rate}, "lines": []}


class FakeClip:
    """CLIP.tokenize with word ids as ComfyUI's SDTokenizer returns them: one token per space-separated word
    with ids from 1, then the end token and padding with word id 0; `encoders` keys, `batches` contexts."""

    def __init__(self, encoders=("umt5xxl",), batches=1, start=False):
        self.encoders, self.batches, self.start = encoders, batches, start

    def tokenize(self, text, return_word_ids=False):
        assert return_word_ids
        words = [(sum(map(ord, word)) + 2, 1.0, i + 1) for i, word in enumerate(w for w in text.split() if w)]
        batch = ([(49406, 1.0, 0)] if self.start else []) + words + [(1, 1.0, 0)] + [(0, 1.0, 0)] * 4
        return {name: [batch] * self.batches for name in self.encoders}


@pytest.fixture
def encode(core):
    """Core CLIPTextEncode stubbed: the text it encoded, as an entry's tensor."""
    core.mappings["CLIPTextEncode"] = core.node("CLIPTextEncode", lambda clip, text: ([[text, {"pooled_output": None}]],))
    return core


def note(*blocks, node_id="7", epsilon=0.001):
    """A note of `blocks` ((start, end, [span, ...]) each), its duration the last block's end."""
    return {"node_id": node_id, "duration": blocks[-1][1] if blocks else 0.0, "epsilon": epsilon,
            "blocks": [{"start": start, "end": end, "spans": [list(span) for span in spans]} for start, end, spans in blocks]}


def positive_with(the_note, tensor="pos"):
    """A one-entry positive whose entry carries `the_note`."""
    return [[tensor, {timeline.NOTE: the_note}]]


@pytest.fixture
def timeline_calls(monkeypatch, core):
    """Every model a sampler patches with Prompt Relay, [(the model, its PromptRelay)] (a ModelPatcher patched
    for real, a stand-in model tagged ("relay", model)), and every chunk's segments, recorded into the core
    stubs' calls as ("at_chunk", {"first": its global latent, "latents", "bounds"}) at the moment they are set."""
    patched = []
    apply = timeline.apply

    def recorded_apply(model, prompt_relay):
        patched.append((model, prompt_relay))
        return apply(model, prompt_relay) if hasattr(model, "clone") else ("relay", model)

    at_chunk = timeline.TimelineRun.at_chunk

    def recorded_at_chunk(self, first_latent, latents, label):
        at_chunk(self, first_latent, latents, label)
        if self.relay is not None:
            core.calls.append(("at_chunk", {"first": first_latent, "latents": latents, "bounds": list(self.relay.bounds)}))

    monkeypatch.setattr(timeline, "apply", recorded_apply)
    monkeypatch.setattr(timeline.TimelineRun, "at_chunk", recorded_at_chunk)
    return patched


def chunk_bounds(core):
    """The segments of each chunk, in order, each followed by the sampling passes run on them: [(bounds,
    passes)]."""
    out = []
    for name, kwargs in core.calls:
        if name == "at_chunk":
            out.append((kwargs["bounds"], 0))
        elif name == "SamplerCustom" and out:
            out[-1] = (out[-1][0], out[-1][1] + 1)
    return out


@pytest.fixture
def server(monkeypatch):
    """ComfyUI's PromptServer stand-in in sys.modules: `sent` holds every send_sync's (event, data)."""
    instance = types.SimpleNamespace(sent=[])
    instance.send_sync = lambda event, data, sid=None: instance.sent.append((event, data))
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=instance)))
    return instance


SENTENCES = ["a red car drives to the left", "the car stops at the light", "a woman walks in and sits down"]


def spiece_model():
    """A tiny sentencepiece model (umt5's ids: pad 0, end 1, unknown 2), trained on SENTENCES, as bytes."""
    import io

    import sentencepiece

    model = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(sentence_iterator=iter(SENTENCES * 20), model_writer=model, vocab_size=30,
                                             model_type="unigram", minloglevel=2, pad_id=0, eos_id=1, unk_id=2, bos_id=-1)
    return model.getvalue()


def text_encoder_file(path, umt5=True):
    """A text encoder file at `path` carrying the tiny tokenizer: a Wan (umt5) one with a relative attention
    bias in block 1, else a T5 one (block 0 only). Returns the tokenizer's bytes."""
    import torch
    from safetensors.torch import save_file

    model = spiece_model()
    block = 1 if umt5 else 0
    save_file({"spiece_model": torch.frombuffer(bytearray(model), dtype=torch.uint8),
               f"encoder.block.{block}.layer.0.SelfAttention.relative_attention_bias.weight": torch.zeros(32, 2)}, str(path))
    return model
