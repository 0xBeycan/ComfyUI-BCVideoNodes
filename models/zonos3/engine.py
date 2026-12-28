"""ZONOS3-Mini (Zyphra; weights Apache-2.0, code MIT) on the pack's TTS core (models/common/tts/): 43 languages read
through the line's language (its text normalisation; the model takes no language token), 44.1 kHz out.

Two voices, each in either of Zyphra's speaker modes (`speaker_mode`):
- clone (ZONOS3-Mini Clone) of a reference clip: `embedding` (the default here) puts the clip's 192-d speaker
  embedding (mect.py, 16 kHz in) in the prompt's speaker row; `reference` (Zyphra's default for an uploaded clip)
  encodes the clip with the ZAC-1 encoder (encoder.py) and puts its first REFERENCE_MAX_FRAMES codec frames, delayed,
  before the text (the raw reference prefix); `blend` slerps the embedding towards a second clip's or voice's.
- voice (ZONOS3-Mini Voice): one of Zyphra's released voices (text.VOICES): `reference` (the default, Zyphra's) its
  precomputed codec codes as the prefix, `embedding` its stored embedding in the speaker row.

What Zyphra's runtime adds to a line, each optional (VoiceSettings, defaults Zyphra's): steering controls
(steering.py: the studio's sliders `design` and `accent`, raw `controls` doses, `control_spans`, steer then hold;
raw-space controls need the speaker row), controls CFG, the loudness / fmax condition rows, min-p, the start marker
(`start_immediately`) and the silence rows, text normalisation on or off, the decode context of a reference prefix,
the output headroom and fade. A voice's LoRAs come from the TTS LoRA nodes (voice["loras"]): a Zyphra adapter
(adapter.py: a converted `zonos-accent-lora`) runs beside the layers for its lines, one per line, as Zyphra's runtime
serves it; a LoRA in another format (models/common/tts/lora.py) is patched into the weights. Text markers
(pronunciation groups, the start and pause markers) read Zyphra's release text rows, loaded the first time a line
carries one. Speech editing (`edit`, edit.py): regions of recorded speech regenerated on the speech-edit LoRA.
Zyphra's reading-position runtime, on the line's language's alignment heads (laci.py, read the first time a line of
the language needs them; every language has them): `laci` (a line read back while it is generated, a skipped,
hallucinated or cut part generated again; R14: without CFG), short texts (`short_text` "auto": a line of one or two
words generated with a filler sentence and cut where the filler starts, short_text.py; R17: only without CFG or
control spans) and control spans that follow the reading position (`control_span_follow` "reading", span_follow.py;
R11).

The files are beycanai/tts-models' copies, as released, each weight file's name with its precision added:
Zyphra/ZONOS3-Mini-hf's model.safetensors (model_bf16_fp32.safetensors: the LM in bf16, the MECT speaker encoder and the
keep2_plain decoder in float32), Zyphra/ZONOS3-Mini's SuperBPE tokenizer and voices, Zyphra/ZAC-1's full_mr decoder when
DECODER picks it and its encoder for the reference mode and editing; converted to safetensors from Zyphra's pickles and
JSON: the text rows, the speech-edit LoRA and the steering bundle (the models job). The voice's `precision` picks
ZAC-1's files (PRECISIONS): INT8 ConvRot their int8 ConvRot files (the Linears of their transformer layers, and of the
encoder's teacher, in int8 ConvRot; every other tensor as released), BF16 the released ones; the bundle is the same in
both (the LM's weights are mostly 3-D MoE expert tensors, which the job's int8 ConvRot does not make).

A line is normalised (text.normalize: zyphra-textnorm, an optional dependency), tokenised and laid out as Zyphra's
prompt (text.prompt) and generated (line.generate): the rows end 10 after the first EOA; the frames before the
earliest EOA, from the silence rows on, are decoded whole (the decoder's receptive field as left context beyond each
window of WINDOW frames), then Zyphra's output stage: headroom_db of headroom and a soft limiter above -1 dBFS. Every
draw of a line comes from one torch.Generator seeded with its seed, and a voice, a line, an edit and a LoRA load
compute at torch's default float32 precision (engine.default_precision), so a seed gives the same audio whatever ran
before in the process (the Gated DeltaNet's float32 products, the MECT and ZAC-1 encoders and the decoder's float32
layers would otherwise follow the process's TF32 switches, which other nodes turn on).

The KV caches (CAPACITY positions per branch), the GDN state and the steering buffers are outside ComfyUI's view:
freed when ComfyUI evicts the model, allocated again when it loads it back; on CUDA the one-row step runs as a CUDA
graph (one per kind of line), captured again after an eviction; elsewhere it runs eager, with the same output."""
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

from ...libs import log
from ...libs.audio import resample_samples
from ..common import engine
from ..common.operations import speech_operations
from ..common.tts import sampling, weights
from . import adapter, edit, laci, line, lm, mect, probe, short_text, span_follow, steering, text, w2vbert, zac
from . import encoder as zac_encoder

ENGINE = "zonos3"
MODEL = "ZONOS3-Mini"
BUNDLE_REPO, BUNDLE = "Zyphra/ZONOS3-Mini-hf", "model_bf16_fp32.safetensors"
MAIN_REPO, TOKENIZER = "Zyphra/ZONOS3-Mini", "lm/zonos3_mini/tokenizer/superbpe8192.json"
TEXT_ROWS = "lm/zonos3_mini/text_rows/pause_tokens_s5000_fp32.safetensors"  # converted from the release .pt
EDIT_LORA = "lm/zonos3_mini/edit_lora/z3m_omni3b_edit_lora_fp32.safetensors"  # converted from the release .pt
STEERING = "assets/steering/studio_bundle_mect60k_x10_fp32.safetensors"  # converted from the GitHub repo's assets
ZAC_REPO = zac_encoder.REPO
# the decoder head (zac.VARIANTS): keep2_plain (in the bundle, ~3x faster) or full_mr (its own file); the pod's
# listening comparison settles which one stays
DECODER = "keep2_plain"
# the voice's `precision`: the ZAC-1 files it loads (the encoder's, and the decoder's when DECODER is not in the bundle)
INT8, BF16 = "INT8 ConvRot", "BF16"
PRECISIONS = (INT8, BF16)
ENCODERS = {INT8: "zac-1-encoder_int8_convrot.safetensors", BF16: zac_encoder.FILE}
DECODER_PRECISIONS = {INT8: "int8_convrot", BF16: "fp32"}
# the sizes of what the files hold (they carry no config): the release's; the tests stand tiny ones in
LM = lm.LMConfig()
DECODERS = {name: zac.ZacConfig(layers=layers) for name, layers in zac.VARIANTS.items()}
SPEAKER_ENCODER = mect.OWNMECT_S2
ENCODER_CONFIG, TEACHER_CONFIG = zac_encoder.EncoderConfig(), w2vbert.TeacherConfig()
CAPACITY = 8192  # positions per branch: the prompt (a voice's reference prefix up to 909 rows) and about 7 min of rows
WINDOW = 2000  # frames decoded at once (about 2 min 13 s); a longer line is decoded in windows, as the whole line
SAMPLE_RATE = 44100
FRAME_RATE = 15  # codec frames (and rows) per second
HOP = SAMPLE_RATE // FRAME_RATE  # samples per codec frame
MIN_LINE_SECONDS = 2.0  # the shortest line the cap is derived for
HEADROOM_DB, LIMIT_DBFS = 3.0, -1.0  # Zyphra's output stage (codec registry headroom_db, generation output_limit_dbfs)
REPETITION_WINDOW = 96  # rows the repetition penalty counts back
DECODE_CONTEXT_FRAMES = 30  # a reference prefix's tail decoded as left context (generation registry)
SILENCE_MAX_FRAMES = 30  # the most silence rows a prompt may end with (generation registry)
EDIT_MAX_SECONDS = 150.0  # the longest clip an edit encodes (generation registry edit_max_seconds)
EMBEDDING, REFERENCE = "embedding", "reference"
SHORT_TEXT_MODES = ("auto", "off")
SPAN_FOLLOW_MODES = ("rate", "reading")
PER_LINE = "per line — each line's own language"
LANGUAGES = tuple(sorted(text.GRAMMARS))
# the speaker widget's choices: "Cillian — English, Irish, male" -> "Cillian"
SPEAKER_LABELS = {f"{name} — {', '.join(part for part in info if part)}": name for name, info in text.VOICES.items()}


@dataclass
class Options:
    """A voice's optional settings (VoiceSettings keys the ZONOS3-Mini configs may carry; Zyphra's defaults)."""
    speaker_mode: str | None = None  # EMBEDDING / REFERENCE; None: embedding for a clone, reference for a voice
    blend: dict | None = None  # {"reference": AUDIO or "speaker": a voice label, "t": 0..1}: slerp the embedding
    design: dict = field(default_factory=dict)  # steering.DESIGN id -> slider value
    accent: tuple | None = None  # (steering.ACCENTS id, strength)
    controls: dict = field(default_factory=dict)  # "<set>.<direction>" -> raw dose
    control_spans: list | None = None  # [{"start", "end", "controls"}] over the line's characters
    control_span_rate: float | None = None  # frames per character (None: 1.0)
    steer_hold: float | None = None
    steer_onset_seconds: float | None = None
    steer_ramp_seconds: float | None = None
    controls_cfg_scale: float = 1.0
    loudness: float | None = None  # LUFS; None: unknown
    fmax: float | None = None  # Hz; None: unknown
    min_p: float = 0.0
    start_immediately: bool = False
    silence_frames: int | None = None  # None: SILENCE_ROWS, 0 with a start marker
    text_normalization: bool = True
    decode_context: bool = False
    decode_context_frames: int = DECODE_CONTEXT_FRAMES
    reference_seconds: float = text.REFERENCE_MAX_FRAMES / FRAME_RATE
    headroom_db: float = HEADROOM_DB
    fade_out_ms: float = 0.0
    laci: bool = False
    short_text: str = "auto"  # SHORT_TEXT_MODES
    control_span_follow: str = "rate"  # SPAN_FOLLOW_MODES
    control_span_lead: float | None = None  # tokens; None: span_follow.FollowConfig's
    control_span_lag: float | None = None

    @classmethod
    def of(cls, settings):
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in settings.items() if k in known and v is not None})


class Runtime(NamedTuple):
    speaker: lm.Speaker
    decoder: zac.Decoder
    encoder: mect.SpeakerEncoder
    tokenizer: Any
    assets: dict  # what is loaded on first use: "text_rows", "edit", "bundle", "laci_heads", "short_text"


def _key(load):
    return (ENGINE, MODEL, load["precision"], DECODER)


def _label(load):
    return f"ZONOS3-Mini ({load['precision']}, {DECODER} decoder)"


def _below(state, prefix):
    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def _main_file(name):
    return os.path.join(engine.fetch(ENGINE, MAIN_REPO, (name,)), name)


def _build(load):
    import comfy.ops

    bundle = os.path.join(engine.fetch(ENGINE, BUNDLE_REPO, (BUNDLE,)), BUNDLE)
    tokenizer = _main_file(TOKENIZER)
    files = [bundle]
    if DECODER != "keep2_plain":
        name = f"zac-1-decoder-{DECODER}_{DECODER_PRECISIONS[load['precision']]}.safetensors"
        files.append(os.path.join(engine.fetch(ENGINE, ZAC_REPO, (name,)), name))
    device = engine.make_room(sum(os.path.getsize(path) for path in files))
    ops = comfy.ops.disable_weight_init
    state, _ = weights.read(bundle)
    model = weights.build(lambda: lm.Zonos3LM(LM, ops), lm.release_state(state, LM)).eval()
    # room for the text rows and the speech-edit rows, zero until a line needs them (filled in place)
    model.extend(text.EDIT_MARKERS, torch.zeros(text.TEXT_ROWS, LM.dim))
    encoder = weights.build(lambda: mect.SpeakerEncoder(SPEAKER_ENCODER, ops), _below(state, "speaker_encoder.")).eval()
    codes = _below(state, "codec.") if len(files) == 1 else zac.release_state(weights.read(files[1])[0])
    # in float32, as released (an int8 file's quantized Linears on core's mixed-precision operations)
    decoder = weights.build(lambda: zac.Decoder(DECODERS[DECODER], speech_operations(codes, torch.float32, device)),
                            codes).eval()
    runtime = Runtime(lm.Speaker(model, device, CAPACITY), decoder, encoder, text.tokenizer(tokenizer), {})
    loaded = engine.EngineModel(_label(load), runtime, {"lm": model, "decoder": decoder, "encoder": encoder},
                                lora_prefixes={"lm": "lm."})
    loaded.on_evict(runtime.speaker.free)
    return loaded


def _kept(load):
    """The EngineModel of `load`, built the first time."""
    return engine.loaded(_key(load), _label(load), lambda: _build(load))


def _model(load, loras=()):
    """(the EngineModel, its runtime), its weights on the compute device patched with the LoRAs `loras` (lora.Lora in
    a format of models/common/tts/lora.py; a Zyphra adapter runs beside the layers instead: _loras)."""
    loaded = _kept(load)
    runtime = loaded.load(loras)
    runtime.speaker.restore()
    return loaded, runtime


def _loras(loaded, voice):
    """(the voice's Zyphra adapter (adapter.py, parsed once per file) and its strength, or (None, 1.0); its other
    LoRAs, which ComfyUI's patches apply) of the voice's LoRAs (a TTS LoRA node's). Zyphra's runtime attaches one
    adapter to a line: two raise."""
    parsed = loaded.extras.setdefault("adapters", {})
    zyphra, patches = [], []
    for item in voice.get("loras", ()):
        if item.path not in parsed:
            state, metadata = weights.read(item.path)
            parsed[item.path] = (adapter.parse(os.path.splitext(os.path.basename(item.path))[0], state, metadata)
                                 if metadata.get("format") in adapter.FORMATS else None)
        (zyphra if parsed[item.path] is not None else patches).append(item)
    if len(zyphra) > 1:
        raise ValueError(f"ZONOS3-Mini attaches one Zyphra adapter to a line, not {len(zyphra)} "
                         f"({', '.join(item.name for item in zyphra)}); keep one TTS LoRA node of them.")
    found = (parsed[zyphra[0].path], float(zyphra[0].strength)) if zyphra else (None, 1.0)
    return found, tuple(patches)


def _text_rows(runtime):
    """Zyphra's release text rows, read and put in the model's room for them the first time a line needs them."""
    if "text_rows" not in runtime.assets:
        rows = text.extra_rows(*weights.read(_main_file(TEXT_ROWS)))
        model = runtime.speaker.model
        with torch.no_grad():
            model.text_extra[text.EDIT_MARKERS:].copy_(rows.rows)
        runtime.assets["text_rows"] = rows
    return runtime.assets["text_rows"]


def _bundle(runtime):
    """The steering bundle, read the first time a voice is steered."""
    if "bundle" not in runtime.assets:
        runtime.assets["bundle"] = steering.bundle(*weights.read(_main_file(STEERING)))
    return runtime.assets["bundle"]


def _laci_heads(runtime, lang):
    """The LACI alignment heads of the language `lang` (its head file), read the first time a line of it needs them."""
    name = laci.heads_file(lang)
    heads = runtime.assets.setdefault("laci_heads", {})
    if name not in heads:
        heads[name] = laci.LaciHeads.load(_main_file(name))
    return heads[name]


def _short_registry(runtime):
    """Zyphra's short-text registry (the fillers, the silence classifier), read the first time a line may be short."""
    if "short_text" not in runtime.assets:
        with open(_main_file(short_text.REGISTRY), encoding="utf-8") as f:
            runtime.assets["short_text"] = short_text.registry(json.load(f))
    return runtime.assets["short_text"]


def _log_laci(record, line_text):
    """A LACI take's rollbacks and ignored failures (its record), in the log; nothing for a clean first take."""
    if record["failures"]:
        kinds = ", ".join(f["kind"] + (" (kept: no retry left)" if f["ignored"] else "") for f in record["failures"])
        log.info(f"ZONOS3-Mini LACI on the line {line_text[:40]!r}: {record['attempts']} retake(s) ({kinds}); the "
                 f"take ends by {record['end']}.")


def _encoder_model(precision):
    """The ZAC-1 encoder (encoder.py) of `precision`'s file under ComfyUI's model management, built the first time a
    clip is encoded: the codec on operations computing in its float32, the teacher on ones computing in its bf16 (an
    int8 file's quantized Linears on core's mixed-precision operations, each part in its own dtype)."""
    label = f"ZAC-1 encoder ({precision})"

    def build():
        name = ENCODERS[precision]
        path = os.path.join(engine.fetch(ENGINE, ZAC_REPO, (name,)), name)
        device = engine.make_room(os.path.getsize(path))
        state = zac_encoder.release_state(weights.read(path)[0])
        codec = speech_operations(_below(state, "codec."), torch.float32, device)
        teacher = speech_operations(_below(state, "teacher."), torch.bfloat16, device)
        model = weights.build(lambda: zac_encoder.ZacEncoder(ENCODER_CONFIG, TEACHER_CONFIG, codec, teacher), state)
        return engine.managed(label, model.eval())

    loaded = engine.loaded((ENGINE, "ZAC-1 encoder", precision), label, build)
    return loaded, loaded.load()


def encode(audio, max_seconds: float, precision: str) -> torch.Tensor:
    """The ZAC-1 codec frames [frames, 10] int32 of the clip AUDIO `audio` (its first max_seconds), by the encoder of
    `precision`."""
    samples, rate = engine.mono_samples(audio)
    loaded, model = _encoder_model(precision)
    wave = zac_encoder.prepare(torch.from_numpy(samples), rate, max_seconds)
    with torch.inference_mode():
        return model.encode(wave.to(loaded.device)).cpu()


def embed(runtime, device, audio) -> torch.Tensor:
    """The MECT speaker embedding [192] float32 of the clip AUDIO `audio`."""
    samples, rate = engine.mono_samples(audio)
    wave = resample_samples(torch.from_numpy(samples), rate, mect.SAMPLE_RATE)
    with torch.inference_mode():
        return runtime.encoder(wave.to(device)).cpu()


def precision_of(settings):
    """The voice's precision (PRECISIONS): settings' `precision` (Options')."""
    if settings["precision"] not in PRECISIONS:
        raise ValueError(f"unknown ZONOS3-Mini precision {settings['precision']!r}; expected one of "
                         f"{', '.join(PRECISIONS)}.")
    return settings["precision"]


def language_code(choice):
    """The language code of a language widget's choice: "" for PER_LINE, else the code of its "code — Name" label
    (libs.script.language_labels), one of LANGUAGES."""
    if choice == PER_LINE:
        return ""
    code = choice.split(" — ")[0]
    if code not in LANGUAGES:
        raise ValueError(f"unknown ZONOS3-Mini language {choice!r}; pick {PER_LINE!r} or a language of: "
                         f"{', '.join(LANGUAGES)}.")
    return code


def speaker_name(choice):
    """The released voice the speaker widget's choice (a label of SPEAKER_LABELS) names."""
    if choice not in SPEAKER_LABELS:
        raise ValueError(f"ZONOS3-Mini has no voice {choice!r}; pick one of: {'; '.join(SPEAKER_LABELS)}.")
    return SPEAKER_LABELS[choice]


def released_voice(choice) -> dict:
    """The released voice's file: `embedding` float32 [192] and `codes` int32 [frames, 10]."""
    state, _ = weights.read(_main_file(f"voices/{speaker_name(choice)}.safetensors"))
    return state


def max_frames(line_text, chars_per_second):
    """The rows a line may take: its length at `chars_per_second` (at least MIN_LINE_SECONDS) at FRAME_RATE, and the
    rows that flush the delay after its end (the EOA row and the 10 after it)."""
    return math.ceil(max(len(line_text) / chars_per_second, MIN_LINE_SECONDS) * FRAME_RATE) + text.CODEBOOKS + 1


def frames_to_decode(silence, rows, eos_frame=None):
    """The codec frames [frames, 10] (int64) of a line: its delayed rows, the prompt's `silence` rows [S, 10] then the
    generated `rows` [N, 10], undelayed from the first silence frame up to the earliest EOA (frame i - j for an EOA at
    generated row i, codebook j), the take's `eos_frame` (a LACI take's end, in generated frames) or the last complete
    frame (zonos3/tts/stream.py's whole-take decode: its overlap of 4 frames covers the 3 silence rows). Raises when
    no frame comes after the silence."""
    buffer = torch.cat((silence.long(), rows.long()))
    end = len(buffer) - (text.CODEBOOKS - 1)
    hits = (rows == text.EOA).nonzero()
    if len(hits):
        end = min(end, len(silence) + int((hits[:, 0] - hits[:, 1]).min()))
    if eos_frame is not None:
        end = min(end, len(silence) + max(0, int(eos_frame)))
    if end <= len(silence):
        raise ValueError("ZONOS3-Mini ended the line before saying anything; speak it with another seed.")
    return text.undelay(buffer, 0, end)


def output_stage(wave, headroom_db=HEADROOM_DB):
    """The decoder's float32 samples (on the CPU) as Zyphra serves them: headroom_db lower, then a soft limiter whose
    knee is LIMIT_DBFS (louder samples bend smoothly towards full scale)."""
    x = wave * torch.tensor(10.0 ** (-headroom_db / 20.0), dtype=torch.float32)
    knee = torch.tensor(10.0 ** (LIMIT_DBFS / 20.0), dtype=torch.float32)
    width = torch.tensor(1.0, dtype=torch.float32) - knee
    return torch.where(x.abs() > knee, torch.sign(x) * (knee + width * torch.tanh((x.abs() - knee) / width)), x)


def _sampling(p, options):
    return sampling.Sampling(p["temperature"], p["top_k"], p["top_p"], min_p=options.min_p,
                             repetition_penalty=p["repetition_penalty"], penalty_window=REPETITION_WINDOW)


def _controls(options) -> dict:
    """The voice's direction doses: the studio sliders' and the accent's, plus the raw controls, summed per id."""
    doses = steering.design_doses(options.design, options.accent)
    for did, dose in options.controls.items():
        doses[did] = doses.get(did, 0.0) + float(dose)
    return {did: dose for did, dose in doses.items() if dose}


def _resolve_steering(runtime, options, controls, spans, line_text, embedding):
    """(the speaker row's embedding after the raw controls, the line's hidden steering or None)."""
    if not controls and not spans:
        return embedding, None
    bundle = _bundle(runtime)
    release = steering.request_release(bundle, options.steer_hold, options.steer_onset_seconds,
                                       options.steer_ramp_seconds)
    resolved = steering.resolve(bundle, controls, spans, text=line_text, embedding=embedding,
                                hidden_size=runtime.speaker.model.config.dim,
                                frames_per_char=options.control_span_rate,
                                exempt=None if release is None else release.exempt)
    frames = None if release is None or resolved.released is None else release.frames(FRAME_RATE)
    return resolved.embedding, steering.Controls(bundle.sources, resolved, frames)


class _Adapted:
    """The voice's LoRA adapter attached for the duration of a line (none: nothing)."""

    def __init__(self, model, loaded, strength, grown=False):
        self.model, self.loaded, self.strength, self.grown = model, loaded, strength, grown

    def __enter__(self):
        if self.loaded is not None:
            adapter.attach(self.model, self.loaded, self.strength, self.grown)

    def __exit__(self, *exc):
        if self.loaded is not None:
            adapter.detach(self.model)


class Zonos3Engine:
    ENGINE = ENGINE
    MODELS = (MODEL,)
    FINE_TUNES: dict = {}

    @engine.default_precision()
    def make_voice(self, settings, reference):
        """The voice of `settings` (the fields of the ZONOS3-Mini configs in pipelines/tts.py: the generation
        settings, `language`, the Voice node's `speaker`, and Options' keys), its model loaded in Options'
        `precision`: a clone's speaker embedding or reference codes are computed from `reference` (AUDIO) here, a
        released voice's read from its file."""
        speaker = settings.get("speaker")
        if (reference is None) == (speaker is None):
            raise ValueError("A ZONOS3-Mini voice is either a clone of reference_audio or one of Zyphra's voices "
                             "(speaker), one of the two.")
        options = Options.of(settings)
        mode = options.speaker_mode or (EMBEDDING if reference is not None else REFERENCE)
        if mode not in (EMBEDDING, REFERENCE):
            raise ValueError(f"speaker_mode is {EMBEDDING!r} or {REFERENCE!r}, not {mode!r}.")
        if options.short_text not in SHORT_TEXT_MODES:
            raise ValueError(f"short_text is 'auto' or 'off', not {options.short_text!r}.")
        if options.control_span_follow not in SPAN_FOLLOW_MODES:
            raise ValueError(f"control_span_follow is 'rate' or 'reading', not {options.control_span_follow!r}.")
        if options.laci and (float(settings["cfg_scale"]) != 1.0 or float(options.controls_cfg_scale) != 1.0):
            raise ValueError("LACI runs without CFG: set cfg_scale and controls_cfg_scale to 1, or turn laci off.")
        lang = language_code(settings["language"])
        load = {"precision": precision_of(settings)}
        loaded, runtime = _model(load)
        prompt = {"embedding": None, "codes": None}
        frames = int(options.reference_seconds * FRAME_RATE)
        if not 0 < frames <= text.REFERENCE_MAX_FRAMES:
            raise ValueError(f"reference_seconds is above 0 and at most {text.REFERENCE_MAX_FRAMES / FRAME_RATE:g}.")
        if reference is not None:
            if mode == EMBEDDING:
                prompt["embedding"] = embed(runtime, loaded.device, reference)
            else:
                prompt["codes"] = encode(reference, frames * HOP / SAMPLE_RATE, load["precision"])[:frames]
        else:
            voice = released_voice(speaker)
            prompt["embedding" if mode == EMBEDDING else "codes"] = (
                voice["embedding"].float() if mode == EMBEDDING else voice["codes"][:frames])
        if options.blend is not None:
            if prompt["embedding"] is None:
                raise ValueError("A blend mixes two speaker embeddings: set speaker_mode to embedding.")
            other = options.blend.get("reference")
            second = (embed(runtime, loaded.device, other) if other is not None
                      else released_voice(options.blend["speaker"])["embedding"].float())
            prompt["embedding"] = line.slerp(prompt["embedding"], second, float(options.blend.get("t", 0.5)))
        controls = _controls(options)
        if controls:  # the doses checked once, before any line (spans are checked on their line)
            _resolve_steering(runtime, options, controls, None, "", prompt["embedding"])
        params = {k: settings[k] for k in ("speaking_rate", "cfg_scale", "temperature", "top_k", "top_p",
                                           "repetition_penalty", "chars_per_second")}
        return {"engine": ENGINE, "model": MODEL, "load": load, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt, "mode": mode, "options": options, "controls": controls}

    def language(self, voice, lang):
        """ZONOS3-Mini speaks `lang` (its normalisation grammar); raises when it cannot."""
        text.grammar(lang)
        return lang

    @engine.default_precision()
    def lora(self, voice):
        """Loads the model with the voice's LoRAs (voice["loras"], models/common/tts/lora.Lora) now, raising for one
        that does not fit it before a line runs: a Zyphra adapter (adapter.py) attached once and taken off (its
        shapes checked), any other LoRA as ComfyUI's patches."""
        (found, strength), patches = _loras(_kept(voice["load"]), voice)
        _, runtime = _model(voice["load"], patches)
        with torch.inference_mode(), _Adapted(runtime.speaker.model, found, strength):
            pass

    @engine.default_precision()
    def speak(self, voice, line_text, lang, style, seed):
        """(the speech of `line_text` in `lang`, a 1-D float32 tensor; 44.1 kHz)."""
        p, options = voice["params"], voice.get("options") or Options()
        if style:
            log.warning(f"ZONOS3-Mini takes no style; the line's style {style!r} is not used")
        if not line_text.strip():
            raise ValueError("ZONOS3-Mini got an empty line to speak.")
        (found, strength), patches = _loras(_kept(voice["load"]), voice)
        _, runtime = _model(voice["load"], patches)
        speaker = runtime.speaker
        start = options.start_immediately or line_text.startswith(text.START_MARKER)
        spoken = text.normalize(line_text, lang, options.text_normalization)
        if start and not spoken.startswith(text.START_MARKER):
            spoken = text.START_MARKER + spoken
        short = None
        unguided = float(p["cfg_scale"]) == 1.0 and float(options.controls_cfg_scale) == 1.0
        if (options.short_text == "auto" and unguided and not options.control_spans
                and short_text.may_be_short(spoken)):  # R17
            short = short_text.prompt(spoken, lang, runtime.tokenizer, _text_rows(runtime), _short_registry(runtime))
            if short is not None:
                spoken = short[0]
        marked = start or text.PAUSE_MARKERS.search(spoken) or text.PHONEME_OPEN in spoken
        rows = _text_rows(runtime) if marked else None
        silence = options.silence_frames if options.silence_frames is not None else (0 if start else
                                                                                       text.SILENCE_ROWS)
        if not 0 <= silence <= SILENCE_MAX_FRAMES:
            raise ValueError(f"silence_frames is 0 to {SILENCE_MAX_FRAMES}, not {silence}.")
        embedding, codes = voice["prompt"]["embedding"], voice["prompt"]["codes"]
        embedding, controls = _resolve_steering(runtime, options, voice.get("controls") or {}, options.control_spans,
                                                line_text, embedding)
        follower = None
        resolved = None if controls is None else controls.resolved
        if (options.control_span_follow == "reading" and controls is not None and resolved is not None
                and resolved.span_chars and resolved.schedule is not None):  # R11
            default = span_follow.FollowConfig()
            gate = span_follow.FollowConfig(
                default.lead if options.control_span_lead is None else float(options.control_span_lead),
                default.lag if options.control_span_lag is None else float(options.control_span_lag))
            tokens = span_follow.span_token_ranges(line_text, spoken, resolved.span_chars, runtime.tokenizer, rows)
            follower = span_follow.SpanFollower(tokens, resolved.schedule[:, 3:], gate)
            controls = span_follow.FollowedControls(controls.sources, controls.resolved, controls.release, follower)
        laid = text.prompt(text.text_ids(runtime.tokenizer, spoken, rows), embedding is not None, codes, silence)
        cap = max_frames(line_text, p["chars_per_second"])
        room = speaker.capacity - len(laid.rows) + 1  # the rows the caches hold after the prompt (none after the last)
        if room < 1:
            raise ValueError(f"ZONOS3-Mini holds {speaker.capacity} positions and this line's prompt takes "
                             f"{len(laid.rows)}: split the line in the script.")
        kind, scale = line.cfg_kind(float(p["cfg_scale"]), float(options.controls_cfg_scale),
                                    embedding is not None or codes is not None,
                                    controls is not None and controls.active, embedding is not None)
        buckets = text.condition_ids(options.loudness, options.fmax, p["speaking_rate"] or None)
        plan = line.Plan(laid.rows, embedding, laid.lead, buckets, kind, scale, controls, cold=silence == 0)
        settings = _sampling(p, options)
        with torch.inference_mode(), _Adapted(speaker.model, found, strength):
            if options.laci or short is not None:
                cut = None if short is None else short_text.ShortCut(short[1], text.CODEBOOKS, _short_registry(runtime))
                session = laci.LaciSession(  # rate_bucket: the speaking-rate condition's (the record's)
                    _laci_heads(runtime, lang), laci.LaciConfig(), laid.rows[len(laid.rows) - silence:], seed,
                    min(cap, room), text.CODEBOOKS, rate_bucket=buckets[2], follower=follower, short=cut)
                made, eos_frame = line.generate_laci(speaker, plan, settings, session)
                record = session.record()
                generated, capped = made[:, :text.CODEBOOKS], record["end"] == "max_tokens"
                _log_laci(record, line_text)
            elif follower is None:
                _, made = line.generate(speaker, plan, settings, seed, min(cap, room))
                generated, capped, eos_frame = made.frames.cpu(), made.capped, None
            else:
                reading = probe.Probe(_laci_heads(runtime, lang).heads, *probe.locate_text_span(laid.rows))
                _, made = line.generate(speaker, plan, settings, seed, min(cap, room), probe=reading,
                                        observer=follower)
                generated, capped, eos_frame = made.frames.cpu(), made.capped, None
            if capped:
                if room < cap:
                    raise ValueError(f"ZONOS3-Mini reached the end of its {speaker.capacity} positions (the prompt "
                                     f"included) on the line {line_text[:40]!r}, so its end may be cut; split the "
                                     "line in the script.")
                raise ValueError(f"ZONOS3-Mini reached its {cap}-row cap ({cap / FRAME_RATE:.1f} s) on the line "
                                 f"{line_text[:40]!r}, so its end may be cut; lower chars_per_second (the slowest "
                                 "rate the voice speaks) to raise the cap.")
            frames = frames_to_decode(laid.rows[len(laid.rows) - silence:, :text.CODEBOOKS], generated, eos_frame)
            context = None
            if options.decode_context and codes is not None:
                k = max(0, min(int(options.decode_context_frames or DECODE_CONTEXT_FRAMES), len(codes)))
                context = codes[len(codes) - k:].long() if k else None
            wave = line.decode_frames(runtime.decoder, frames, WINDOW, context)
        samples = engine.output_samples(wave)
        if not bool(torch.isfinite(samples).all()):
            raise RuntimeError(f"ZONOS3-Mini's decoder returned non-finite samples on the line {line_text[:40]!r}.")
        return line.fade_out(output_stage(samples, options.headroom_db), SAMPLE_RATE, options.fade_out_ms), \
            SAMPLE_RATE

    def edit_voice(self, settings):
        """The voice an edit runs with when no voice node gives one: `settings`' sampling settings and Options keys;
        no speaker (an edit's speaker row is the clip's own embedding), no steering, no LoRA."""
        params = {k: settings[k] for k in ("temperature", "top_k", "top_p", "repetition_penalty")}
        return {"engine": ENGINE, "model": MODEL, "load": {"precision": precision_of(settings)}, "lang": "",
                "params": params, "seed": 0, "prompt": None, "mode": None, "options": Options.of(settings),
                "controls": {}}

    def edit(self, voice, audio, target_text, lang, seed, **request):
        """Speech editing: `audio` (AUDIO, one clip) regenerated where it must change to say `target_text` in `lang`
        (one of LANGUAGES), with the voice's sampling, steering and output settings (make_voice's; its speaker is
        not read: the speaker row is the clip's own embedding). See edit_speech for the request's fields and the
        result."""
        return edit_speech(voice, audio, target_text, lang, seed, **request)


@dataclass
class EditResult:
    """One take of a speech edit: `samples` (1-D float32, SAMPLE_RATE), the regions as frame spans of the original
    `spans` and in seconds of the original (`regions`) and of the edited clip (`edited_regions`), each fill's seconds,
    whether it ended on its own (`stopped`; False: it reached max_span_seconds), each region's expected seconds, the
    windows the model saw (seconds of the original; None: the whole clip), the original's words when they were given
    or read, and the take's seed."""
    samples: torch.Tensor
    sample_rate: int
    regions: list
    edited_regions: list
    fill_seconds: list
    stopped: list
    expected_seconds: list
    windows: list | None
    seed: int
    spans: list = field(default_factory=list)


@engine.default_precision()
def edit_speech(voice, audio, target_text, lang, seed, *, spans=None, words=None, original_text=None, picks=None,
                margin_seconds=edit.MARGIN_SECONDS, max_span_seconds=edit.MAX_SPAN_SECONDS,
                max_context_seconds=edit.MAX_CONTEXT_SECONDS, context_seconds=edit.CONTEXT_SECONDS,
                min_fill_ratio=edit.MIN_FILL_RATIO, speaker_row=True, region_controls=None, takes=1):
    """Zyphra's edit (edit_runtime.EditRuntime.edit, the transcript and alignment given by the caller).

    The regions: `spans` ([start, end] seconds of the clip, ascending, at most text.EDIT_MARKERS), or `picks` (word
    index ranges [first, last] of `words`, each widened by margin_seconds), or else a word diff of `original_text`
    against `target_text` over `words` ([{word, start, end}] in order, e.g. an ASR's forced alignment; they must spell
    original_text). Words are also what windows a clip longer than max_context_seconds and what gives each fill its
    expected length (min_fill_ratio of it before the span-end id may end it); without them a region's own length is
    expected. `speaker_row`: the clip's MECT embedding in the speaker row (Zyphra's default). `region_controls`: one
    {direction: dose} or None per explicit region, added to the voice's controls. `takes` takes with seed, seed + 1,
    ... Returns one EditResult per take."""
    p, options = voice["params"], voice.get("options") or Options()
    target_text = target_text.strip()
    if not target_text:
        raise ValueError("The edit's target text is empty.")
    if text.START_MARKER in target_text or text.PAUSE_MARKERS.search(target_text):
        raise ValueError("Speech editing takes no start or pause markers: remove U+E002 / U+E003-U+E00A from the "
                         "target text.")
    text.grammar(lang)
    if not 1 <= int(takes) <= 4:
        raise ValueError("An edit makes one to four takes.")
    loaded, runtime = _model(voice["load"])
    speaker = runtime.speaker
    samples, rate = engine.mono_samples(audio, "the speech to edit")
    duration = len(samples) / rate
    if duration > EDIT_MAX_SECONDS:
        raise ValueError(f"The clip is {duration:.1f} s long; ZONOS3-Mini edits at most {EDIT_MAX_SECONDS:.0f} s.")
    codes = encode(audio, EDIT_MAX_SECONDS, voice["load"]["precision"]).long()
    embedding = embed(runtime, loaded.device, audio) if speaker_row else None
    aligned = None
    if words is not None:
        original = (original_text or "").strip() or " ".join(str(w["word"]) for w in words)
        aligned = edit.edit_words(words, original, duration)
    if spans is not None:
        regions = edit.seconds_to_spans(spans, len(codes), FRAME_RATE)
    elif picks is not None:
        if aligned is None:
            raise ValueError("Regions picked by word need the original's words.")
        regions = edit.seconds_to_spans([(aligned[a].start - margin_seconds, aligned[b].end + margin_seconds)
                                         for a, b in picks], len(codes), FRAME_RATE)
    else:
        if aligned is None:
            raise ValueError("Without spans the edit finds its regions by a word diff, which needs the original's "
                             "words (an ASR's word times) and its text.")
        regions = edit.diff_spans(aligned, edit.target_tokens(target_text)[0], total_frames=len(codes),
                                  frame_rate=FRAME_RATE, margin_seconds=margin_seconds)
    edit.validate_spans(regions, len(codes))
    windowed = len(codes) / FRAME_RATE > max_context_seconds
    if windowed and aligned is None:
        raise ValueError(f"A clip longer than {max_context_seconds:g} s is edited on word-snapped windows, which need "
                         "the original's words (an ASR's word times).")
    windows = (edit.plan_windows(regions, aligned, target_text, total_frames=len(codes), frame_rate=FRAME_RATE,
                                 context_seconds=context_seconds) if windowed
               else [edit.Window(0, len(codes), list(range(len(regions))), target_text)])
    expected = (edit.expected_seconds(regions, aligned, target_text, FRAME_RATE) if aligned is not None
                else [length / FRAME_RATE for _, length in regions])
    min_frames = [min(int(min_fill_ratio * seconds * FRAME_RATE), int(max_span_seconds * FRAME_RATE))
                  for seconds in expected]
    cap = int(max_span_seconds * FRAME_RATE) + text.CODEBOOKS + 1
    if region_controls is not None and (spans is None and picks is None or len(region_controls) != len(regions)):
        raise ValueError("region_controls takes one entry per explicit region.")
    base_controls = voice.get("controls") or {}
    edit_adapter = _edit_adapter(runtime)
    settings = _sampling(p, options)
    results = []
    for k in range(int(takes)):
        fills: list[torch.Tensor] = [torch.empty(0, text.CODEBOOKS, dtype=torch.long)] * len(regions)
        stopped = [False] * len(regions)
        for window in windows:
            window_codes = codes[window.start:window.end]
            window_spans = window.spans(regions)
            ids = text.text_ids(runtime.tokenizer, text.normalize(window.text, lang, options.text_normalization),
                                _text_rows(runtime) if text.PHONEME_OPEN in window.text else None)
            made_fills = []
            for region in window.regions:
                doses = dict(base_controls)
                for did, dose in ((region_controls or [None] * len(regions))[region] or {}).items():
                    doses[did] = doses.get(did, 0.0) + float(dose)
                row_embedding, controls = _resolve_steering(runtime, options, {d: v for d, v in doses.items() if v},
                                                            None, target_text, embedding)
                body = edit.fill_prompt(text.text_block(ids), window_codes, window_spans, made_fills)
                lead = 1 if row_embedding is not None else 0
                head = text.prompt([], row_embedding is not None, None, 0).rows[:lead + len(text.CONDITIONS)]
                plan = line.Plan(torch.cat((head, body)), row_embedding, lead,
                                 text.condition_ids(options.loudness, options.fmax, None), None, 1.0, controls,
                                 cold=True)
                if len(plan.rows) + cap > speaker.capacity:
                    raise ValueError(f"The edit's prompt ({len(plan.rows)} rows) and its fill do not fit ZONOS3-Mini's "
                                     f"{speaker.capacity} positions: edit a shorter clip.")
                with torch.inference_mode(), _Adapted(speaker.model, edit_adapter, 1.0, grown=True):
                    state, made = line.generate(speaker, plan, settings, seed + k, cap, stop=text.SPAN_END,
                                                min_frames=min_frames[region])
                generated = made.frames.cpu()
                fill, ended = edit.extract_fill(generated[:-1] if len(generated) > 1
                                                else generated[:0], state.eos_frame)
                made_fills.append(fill.to(torch.int32))
                fills[region], stopped[region] = fill, ended
        spliced = edit.splice(codes, regions, fills)
        with torch.inference_mode():
            wave = line.decode_frames(runtime.decoder, spliced, WINDOW)
        out = engine.output_samples(wave)
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError("ZONOS3-Mini's decoder returned non-finite samples on the edited clip.")
        results.append(EditResult(
            line.fade_out(output_stage(out, options.headroom_db), SAMPLE_RATE, options.fade_out_ms), SAMPLE_RATE,
            [(start / FRAME_RATE, (start + length) / FRAME_RATE) for start, length in regions],
            edit.edited_regions(regions, fills, FRAME_RATE), [len(fill) / FRAME_RATE for fill in fills], stopped,
            expected, [(w.start / FRAME_RATE, w.end / FRAME_RATE) for w in windows] if windowed else None, seed + k,
            list(regions)))
    return results


def _edit_adapter(runtime):
    """The speech-edit LoRA, read and its vocabulary rows put in the model the first time an edit runs."""
    if "edit" not in runtime.assets:
        loaded = adapter.load(_main_file(EDIT_LORA))
        if loaded.grown is None:
            raise ValueError(f"{EDIT_LORA} is not a speech-edit adapter (it carries no grown vocabulary)")
        runtime.speaker.model.grow(loaded.grown)
        runtime.assets["edit"] = loaded
    return runtime.assets["edit"]
