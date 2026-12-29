"""The speech of a script: each line spoken once, whole, by the voice the routing table gives it,
resampled to the master rate and laid end to end with the script's pauses as digital silence
between them. The speech is never stretched, split, normalised or mixed; the timing of every line
(start_s, end_s) is sample-exact at the master rate (libs/av_types.Speech)."""
import torch

from ..libs import log
from ..libs.audio import audio_dict, resample_samples
from ..libs.script import parse_routes, primary_language, route
from .tts import tts_engine

# the voice inputs of the Speech Router
SLOTS = 4


def spoken_language(line, voice):
    """The language `voice` speaks `line` in: the voice's own when it has one, else the line's."""
    return voice["lang"] or line["lang"]


def tuned(voice, lang, slot):
    """The voice a fine-tune of `voice`'s engine (models/common/fine_tunes.pick) makes from what `voice` was made from
    (its source: settings and reference) to speak a `lang` line its own model does not speak, or None: a voice that
    speaks every line in its own language, carries LoRAs or keeps no source is never moved to a fine-tune."""
    from ..models.common import fine_tunes

    if voice["lang"] or voice.get("loras") or "source" not in voice:
        return None
    engine = tts_engine(voice["engine"])
    name = fine_tunes.pick(engine.FINE_TUNES, voice["model"], voice["params"].get("mode"), lang)
    if name is None:
        return None
    tune = engine.FINE_TUNES[name]
    log.info(f"voice_{slot} ({voice['model']}) speaks its {primary_language(lang)} lines through {name} ({tune.repo})")
    source = voice["source"]
    made = engine.make_voice({**source["settings"], "model": name}, source["reference"])
    made["source"] = {**source, "settings": {**source["settings"], "model": name}}
    return made


def plan(script, voices, routes):
    """[(line, slot, voice)] for the lines of `script`, by the routing table `routes` (text): the slot's voice of
    `voices` ({slot: voice}), or for a line in a language its model does not speak, a fine-tune's voice made from it
    (tuned, once per slot and fine-tune); raises before anything is spoken when a line goes to a slot with nothing
    connected, or to a voice that cannot speak its language."""
    rules = parse_routes(routes, SLOTS)
    planned, made = [], {}
    for line in script["lines"]:
        slot = route(line, rules)
        if slot not in voices:
            raise ValueError(f"Line {line['line_id']} ({line['speaker']}|{line['lang']}) goes to voice_{slot}, which "
                             f"is not connected; connect a voice there or change the routing table.")
        voice = voices[slot]
        lang = spoken_language(line, voice)
        try:
            tts_engine(voice["engine"]).language(voice, lang)
        except ValueError as error:
            key = (slot, primary_language(lang))
            if key not in made:
                made[key] = tuned(voice, lang, slot)
            if made[key] is None:
                raise ValueError(f"Line {line['line_id']} ({line['speaker']}|{line['lang']}), voice_{slot}: "
                                 f"{error}") from error
            voice = made[key]
        planned.append((line, slot, voice))
    return planned


def speak_native(line, voice):
    """The speech of `line` by `voice` as its engine returns it: (1-D float32 samples, the engine's rate),
    with the voice's seed plus the line's id."""
    return tts_engine(voice["engine"]).speak(voice, line["text"], spoken_language(line, voice), line["style"],
                                             voice["seed"] + line["line_id"])


def speak_line(line, voice, sample_rate):
    """The speech of `line` by `voice`, at `sample_rate`: a 1-D float32 tensor."""
    samples, rate = speak_native(line, voice)
    return resample_samples(samples, rate, sample_rate)


def speak(script, voices, routes, sample_rate):
    """The Speech of `script`: {"audio": AUDIO at `sample_rate`, mono, "lines": [SpeechLine]}."""
    planned = plan(script, voices, routes)
    spoken = []
    for line, slot, voice in planned:
        result = {}
        with log.step(f"speech line {line['line_id']} ({line['speaker']}|{spoken_language(line, voice)}) by "
                      f"voice_{slot} ({voice['engine']} {voice['model']})", result):
            samples = speak_line(line, voice, sample_rate)
            result["seconds"] = f"{samples.numel() / sample_rate:.2f}"
        spoken.append(samples)
    # a pause is libs/audio.silence's length: round(seconds * rate) samples
    gaps = [round(line["pause_after_s"] * sample_rate) for line, _, _ in planned]
    waveform = torch.zeros((1, 1, sum(s.numel() for s in spoken) + sum(gaps)))
    lines, at = [], 0
    for (line, _, voice), samples, gap in zip(planned, spoken, gaps):
        waveform[0, 0, at:at + samples.numel()] = samples
        lines.append({"line_id": line["line_id"], "speaker": line["speaker"],
                      "lang": spoken_language(line, voice), "text": line["text"],
                      "start_s": at / sample_rate, "end_s": (at + samples.numel()) / sample_rate})
        at += samples.numel() + gap
    return {"audio": audio_dict(waveform, sample_rate), "lines": lines}
