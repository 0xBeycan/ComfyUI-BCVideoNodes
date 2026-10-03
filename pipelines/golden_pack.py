"""The golden pack: a designed voice's RVC training corpus, spoken from a multi-language script.

Every line of the script is spoken once, whole, by the voice the routing table gives it, through the
Speech Router's own path (pipelines/speech_router: plan, then speak_native per line), and written as
a lossless float32 WAV at the engine's own rate: nothing is resampled, trimmed or normalised. A
share of each language's lines (`held_out`, at least one line of a language with two or more when
it is above 0) goes to a held-out folder for picking the checkpoint by speaker similarity and CER
per language; the rest is the training folder RVC Dataset Prep reads. manifest.json lists every
file with its line, language tags, split, engine, rate and length.

Layout: ComfyUI's output/rvc_datasets/<name>/{train,held_out}/<lang>_<line_id>.wav and
manifest.json (the folders made afresh on every run).
"""
import json
import os
import shutil

from ..libs import log
from .rvc_train import safe_name
from .speech_router import plan, speak_native, spoken_language

FOLDER = "rvc_datasets"
TRAIN, HELD_OUT = "train", "held_out"


def held_out_lines(script, fraction):
    """The line_ids held out: per language (the script's tag), round(n * fraction) of its n lines, at
    least one when fraction > 0 and n >= 2, spread evenly through the language's lines in order."""
    if not 0 <= fraction < 1:
        raise ValueError(f"held_out must be at least 0 and below 1, got {fraction!r}.")
    by_lang = {}
    for line in script["lines"]:
        by_lang.setdefault(line["lang"], []).append(line["line_id"])
    held = set()
    for ids in by_lang.values():
        count = round(len(ids) * fraction)
        if fraction > 0 and len(ids) >= 2:
            count = max(1, count)
        # evenly spaced: the k-th of `count` picks sits in the middle of its share of the lines
        held.update(ids[int((k + 0.5) * len(ids) / count)] for k in range(count))
    return held


def file_name(line):
    """`<lang>_<line_id>.wav`, the language tag made file-safe."""
    lang = "".join(c if c.isalnum() or c in "-_" else "_" for c in line["lang"]) or "und"
    return f"{lang}_{line['line_id']:05d}.wav"


def summary(entries):
    """One line per language (script tag, sorted) with its training and held-out minutes and lines, then
    the totals."""
    rows, totals = {}, {TRAIN: [0.0, 0], HELD_OUT: [0.0, 0]}
    for entry in entries:
        row = rows.setdefault(entry["lang"], {TRAIN: [0.0, 0], HELD_OUT: [0.0, 0]})
        for target in (row[entry["split"]], totals[entry["split"]]):
            target[0] += entry["seconds"] / 60
            target[1] += 1

    def describe(row):
        return (f"{row[TRAIN][0]:.2f} min train ({row[TRAIN][1]} lines), "
                f"{row[HELD_OUT][0]:.2f} min held out ({row[HELD_OUT][1]} lines)")

    return "\n".join([f"{lang}: {describe(row)}" for lang, row in sorted(rows.items())] + [f"total: {describe(totals)}"])


def build_pack(name, script, voices, routes, held_out):
    """Speaks and writes the pack of `script` (see the module docstring); (the training folder, the
    summary). voices: {slot: BCV_TTS_VOICE}; routes: the Speech Router's routing table."""
    import folder_paths
    import numpy as np
    from comfy import model_management as mm
    from comfy.utils import ProgressBar
    from scipy.io import wavfile

    root = os.path.join(folder_paths.get_output_directory(), FOLDER, safe_name(name))
    planned = plan(script, voices, routes)
    if not planned:
        raise ValueError("the script has no line to speak.")
    held = held_out_lines(script, held_out)
    for split in (TRAIN, HELD_OUT):
        shutil.rmtree(os.path.join(root, split), ignore_errors=True)
        os.makedirs(os.path.join(root, split))
    bar = ProgressBar(len(planned))
    entries = []
    for line, slot in planned:
        mm.throw_exception_if_processing_interrupted()
        voice = voices[slot]
        split = HELD_OUT if line["line_id"] in held else TRAIN
        with log.step(f"golden pack line {line['line_id']} ({line['lang']}, {split}) by voice_{slot}"):
            samples, rate = speak_native(line, voice)
        samples = samples.detach().float().cpu().numpy().astype(np.float32)
        path = os.path.join(root, split, file_name(line))
        wavfile.write(path, int(rate), samples)
        entries.append({"file": os.path.join(split, file_name(line)), "line_id": line["line_id"],
                        "speaker": line["speaker"], "lang": line["lang"], "spoken_lang": spoken_language(line, voice),
                        "style": line["style"], "text": line["text"], "split": split, "voice": slot,
                        "engine": voice["engine"], "model": voice["model"], "sample_rate": int(rate),
                        "samples": int(samples.shape[0]), "seconds": samples.shape[0] / rate})
        bar.update(1)
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf8") as f:
        json.dump({"name": safe_name(name), "held_out": held_out, "entries": entries}, f, ensure_ascii=False, indent=2)
    text = summary(entries)
    log.info(f"golden pack {name} in {root}:\n{text}")
    return os.path.join(root, TRAIN), text
