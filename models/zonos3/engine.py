"""ZONOS3-Mini (Zyphra; weights Apache-2.0, code MIT) on the pack's TTS core (models/common/tts/): 43 languages read
through the line's language (its text normalisation; the model takes no language token), 44.1 kHz out.

Two voices:
- clone (ZONOS3-Mini Clone): the reference clip's speaker embedding (mect.py, 16 kHz in) in the prompt's speaker row
  (Zyphra's embedding mode); raw-clip cloning (the ZAC encoder) is not offered.
- voice (ZONOS3-Mini Voice): one of Zyphra's released voices (text.VOICES), its precomputed codec codes as the
  prompt's delayed reference prefix (Zyphra's default reference mode for a named voice).

The files are beycanai/tts-models' copies, as released: Zyphra/ZONOS3-Mini-hf's model.safetensors (the LM in bf16,
the MECT speaker encoder and the keep2_plain decoder in float32), Zyphra/ZONOS3-Mini's SuperBPE tokenizer and voices,
and Zyphra/ZAC-1's full_mr decoder when DECODER picks it. The LM is BF16 only: most of its weights are 3-D MoE expert
tensors, which ComfyUI's int8 ConvRot does not hold (the rest would save about 38M of its 886M parameters).

A line is normalised (text.normalize: zyphra-textnorm, an optional dependency), tokenised and laid out as Zyphra's
prompt (text.prompt): the speaker, the condition rows (speaking rate from the voice, loudness and fmax unknown), the
text, three rows of silence. With cfg_scale other than 1 the speaker-CFG twin (the prompt after the speaker, every
condition unknown) runs beside it (lm.Line). The rows end 10 after the first EOA; the frames before the earliest EOA,
from the silence rows on, are decoded whole (one window holds a line of WINDOW frames, the decoder's receptive field
as left context beyond it), then Zyphra's output stage: 3 dB of headroom and a soft limiter above -1 dBFS. Every draw
of a line comes from one torch.Generator seeded with its seed.

The KV caches (CAPACITY positions per branch) and the GDN state are outside ComfyUI's view: freed when ComfyUI evicts
the model, allocated again when it loads it back; on CUDA the one-row step runs as a CUDA graph, captured again after
an eviction; elsewhere it runs eager, with the same output."""
import math
import os
from typing import Any, NamedTuple

import torch

from ...libs import log
from ...libs.audio import resample_samples
from ..common import engine
from ..common.tts import codec, decode, sampling, weights
from . import lm, mect, text, zac

ENGINE = "zonos3"
MODEL = "ZONOS3-Mini"
BUNDLE_REPO, BUNDLE = "Zyphra/ZONOS3-Mini-hf", "model.safetensors"
MAIN_REPO, TOKENIZER = "Zyphra/ZONOS3-Mini", "lm/zonos3_mini/tokenizer/superbpe8192.json"
ZAC_REPO = "Zyphra/ZAC-1"
# the decoder head (zac.VARIANTS): keep2_plain (in the bundle, ~3x faster) or full_mr (its own file); the pod's
# listening comparison settles which one stays
DECODER = "keep2_plain"
BF16 = "BF16"
PRECISIONS = (BF16,)
# the sizes of what the files hold (they carry no config): the release's; the tests stand tiny ones in
LM = lm.LMConfig()
DECODERS = {name: zac.ZacConfig(layers=layers) for name, layers in zac.VARIANTS.items()}
SPEAKER_ENCODER = mect.OWNMECT_S2
CAPACITY = 8192  # positions per branch: the prompt (a voice's reference prefix up to 909 rows) and about 7 min of rows
WINDOW = 2000  # frames decoded at once (about 2 min 13 s); a longer line is decoded in windows, as the whole line
SAMPLE_RATE = 44100
FRAME_RATE = 15  # codec frames (and rows) per second
MIN_LINE_SECONDS = 2.0  # the shortest line the cap is derived for
HEADROOM_DB, LIMIT_DBFS = 3.0, -1.0  # Zyphra's output stage (codec registry headroom_db, generation output_limit_dbfs)
REPETITION_WINDOW = 96  # rows the repetition penalty counts back
PER_LINE = "per line — each line's own language"
LANGUAGES = tuple(sorted(text.GRAMMARS))
# the speaker widget's choices: "Cillian — English, Irish, male" -> "Cillian"
SPEAKER_LABELS = {f"{name} — {', '.join(part for part in info if part)}": name for name, info in text.VOICES.items()}


class Runtime(NamedTuple):
    speaker: lm.Speaker
    decoder: zac.Decoder
    encoder: mect.SpeakerEncoder
    tokenizer: Any


def _key(load):
    return (ENGINE, MODEL, load["precision"], DECODER)


def _label(load):
    return f"ZONOS3-Mini ({load['precision']}, {DECODER} decoder)"


def _below(state, prefix):
    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def _build(load):
    import comfy.ops

    bundle = os.path.join(engine.fetch(ENGINE, BUNDLE_REPO, (BUNDLE,)), BUNDLE)
    tokenizer = os.path.join(engine.fetch(ENGINE, MAIN_REPO, (TOKENIZER,)), TOKENIZER)
    files = [bundle]
    if DECODER != "keep2_plain":
        name = f"zac-1-decoder-{DECODER}.safetensors"
        files.append(os.path.join(engine.fetch(ENGINE, ZAC_REPO, (name,)), name))
    device = engine.make_room(sum(os.path.getsize(path) for path in files))
    ops = comfy.ops.disable_weight_init
    state, _ = weights.read(bundle)
    model = weights.build(lambda: lm.Zonos3LM(LM, ops), lm.release_state(state, LM)).eval()
    encoder = weights.build(lambda: mect.SpeakerEncoder(SPEAKER_ENCODER, ops), _below(state, "speaker_encoder.")).eval()
    codes = _below(state, "codec.") if len(files) == 1 else zac.release_state(weights.read(files[1])[0])
    decoder = weights.build(lambda: zac.Decoder(DECODERS[DECODER], ops), codes).eval()
    runtime = Runtime(lm.Speaker(model, device, CAPACITY), decoder, encoder, text.tokenizer(tokenizer))
    loaded = engine.EngineModel(_label(load), runtime, {"lm": model, "decoder": decoder, "encoder": encoder})
    loaded.on_evict(runtime.speaker.free)
    return loaded


def _model(load):
    loaded = engine.loaded(_key(load), _label(load), lambda: _build(load))
    runtime = loaded.load()
    runtime.speaker.restore()
    return loaded, runtime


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


def max_frames(line, chars_per_second):
    """The rows a line may take: its length at `chars_per_second` (at least MIN_LINE_SECONDS) at FRAME_RATE, and the
    rows that flush the delay after its end (the EOA row and the 10 after it)."""
    return math.ceil(max(len(line) / chars_per_second, MIN_LINE_SECONDS) * FRAME_RATE) + text.CODEBOOKS + 1


def frames_to_decode(silence, rows):
    """The codec frames [frames, 10] (int64) of a line: its delayed rows, the prompt's `silence` rows [S, 10] then the
    generated `rows` [N, 10], undelayed from the first silence frame up to the earliest EOA (frame i - j for an EOA at
    generated row i, codebook j) or the last complete frame (zonos3/tts/stream.py's whole-take decode: its overlap of
    4 frames covers the 3 silence rows). Raises when no frame comes after the silence."""
    buffer = torch.cat((silence.long(), rows.long()))
    end = len(buffer) - (text.CODEBOOKS - 1)
    hits = (rows == text.EOA).nonzero()
    if len(hits):
        end = min(end, len(silence) + int((hits[:, 0] - hits[:, 1]).min()))
    if end <= len(silence):
        raise ValueError("ZONOS3-Mini ended the line before saying anything; speak it with another seed.")
    return text.undelay(buffer, 0, end)


def output_stage(wave):
    """The decoder's float32 samples (on the CPU) as Zyphra serves them: HEADROOM_DB lower, then a soft limiter whose
    knee is LIMIT_DBFS (louder samples bend smoothly towards full scale)."""
    x = wave * torch.tensor(10.0 ** (-HEADROOM_DB / 20.0), dtype=torch.float32)
    knee = torch.tensor(10.0 ** (LIMIT_DBFS / 20.0), dtype=torch.float32)
    width = torch.tensor(1.0, dtype=torch.float32) - knee
    return torch.where(x.abs() > knee, torch.sign(x) * (knee + width * torch.tanh((x.abs() - knee) / width)), x)


class Zonos3Engine:
    ENGINE = ENGINE
    MODELS = (MODEL,)

    def make_voice(self, settings, reference):
        """The voice of `settings` (the fields of the ZONOS3-Mini configs in pipelines/tts.py: the generation
        settings, `language`, `precision`, and the Voice node's `speaker`), its model loaded: a clone's speaker
        embedding is computed from `reference` (AUDIO) here, a released voice's codes read from its file."""
        if settings["precision"] not in PRECISIONS:
            raise ValueError(f"ZONOS3-Mini runs in BF16 only (most of its weights are MoE experts, which int8 ConvRot "
                             f"does not hold), not {settings['precision']!r}: set precision to BF16.")
        speaker = settings.get("speaker")
        if (reference is None) == (speaker is None):
            raise ValueError("A ZONOS3-Mini voice is either a clone of reference_audio or one of Zyphra's voices "
                             "(speaker), one of the two.")
        lang = language_code(settings["language"])
        load = {"precision": settings["precision"]}
        loaded, runtime = _model(load)
        prompt = {"embedding": None, "codes": None}
        if reference is not None:
            samples, rate = engine.mono_samples(reference)
            wave = resample_samples(torch.from_numpy(samples), rate, mect.SAMPLE_RATE)
            with torch.inference_mode():
                prompt["embedding"] = runtime.encoder(wave.to(loaded.device)).cpu()
        else:
            name = f"voices/{speaker_name(speaker)}.safetensors"
            voice, _ = weights.read(os.path.join(engine.fetch(ENGINE, MAIN_REPO, (name,)), name))
            prompt["codes"] = voice["codes"]
        params = {k: settings[k] for k in ("speaking_rate", "cfg_scale", "temperature", "top_k", "top_p",
                                           "repetition_penalty", "chars_per_second")}
        return {"engine": ENGINE, "model": MODEL, "load": load, "lang": lang, "params": params,
                "seed": settings["seed"], "prompt": prompt}

    def language(self, voice, lang):
        """ZONOS3-Mini speaks `lang` (its normalisation grammar); raises when it cannot."""
        text.grammar(lang)
        return lang

    def speak(self, voice, line, lang, style, seed):
        """(the speech of `line` in `lang`, a 1-D float32 tensor; 44.1 kHz)."""
        p = voice["params"]
        if style:
            log.warning(f"ZONOS3-Mini takes no style; the line's style {style!r} is not used")
        if not line.strip():
            raise ValueError("ZONOS3-Mini got an empty line to speak.")
        spoken = text.normalize(line, lang)
        _, runtime = _model(voice["load"])
        speaker = runtime.speaker
        embedding, codes = voice["prompt"]["embedding"], voice["prompt"]["codes"]
        laid = text.prompt(text.text_ids(runtime.tokenizer, spoken), embedding is not None, codes)
        rows = laid.rows.to(speaker.device, torch.long)
        cap = max_frames(line, p["chars_per_second"])
        room = speaker.capacity - len(rows) + 1  # the rows the caches hold after the prompt (no step after the last)
        if room < 1:
            raise ValueError(f"ZONOS3-Mini holds {speaker.capacity} positions and this line's prompt takes {len(rows)}: "
                             "split the line in the script.")
        settings = sampling.Sampling(p["temperature"], p["top_k"], p["top_p"],
                                     repetition_penalty=p["repetition_penalty"], penalty_window=REPETITION_WINDOW)
        with torch.inference_mode():
            model = speaker.model
            buckets = text.condition_ids(speaking_rate=p["speaking_rate"] or None)
            prompt = model.embed(rows, embedding, (laid.lead, buckets))
            twin = None if p["cfg_scale"] == 1 else model.embed(rows[laid.lead:], None, (0, text.condition_ids()))
            generator = torch.Generator(speaker.device).manual_seed(seed)
            line_state = lm.Line(speaker, twin, p["cfg_scale"], settings, generator, min(cap, room))
            made = decode.generate(line_state, prompt, decode.Limits(min(cap, room)),
                                   speaker.graphed(1 if twin is None else 2))
            if made.capped:
                if room < cap:
                    raise ValueError(f"ZONOS3-Mini reached the end of its {speaker.capacity} positions (the prompt "
                                     f"included) on the line {line[:40]!r}, so its end may be cut; split the line in "
                                     "the script.")
                raise ValueError(f"ZONOS3-Mini reached its {cap}-row cap ({cap / FRAME_RATE:.1f} s) on the line "
                                 f"{line[:40]!r}, so its end may be cut; lower chars_per_second (the slowest rate the "
                                 "voice speaks) to raise the cap.")
            frames = frames_to_decode(laid.rows[-text.SILENCE_ROWS:, :text.CODEBOOKS], made.frames.cpu())
            config = runtime.decoder.config
            wave = codec.decode_windowed(runtime.decoder, frames, WINDOW, zac.receptive_field(config), config.hop,
                                         right_context=1)
        samples = engine.output_samples(wave)
        if not bool(torch.isfinite(samples).all()):
            raise RuntimeError(f"ZONOS3-Mini's decoder returned non-finite samples on the line {line[:40]!r}.")
        return output_stage(samples), SAMPLE_RATE
