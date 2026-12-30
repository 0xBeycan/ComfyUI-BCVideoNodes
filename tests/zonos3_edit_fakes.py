"""The `edit` Names the ZONOS3-Mini Speech Edit test bodies read pack names through (tests/names.py), and the
stand-ins around its engine and its word timers: a ZONOS3-Mini engine whose edit returns scripted takes and records its
calls (its edit_voice is the real one), registered under the engine's name, and the words FuseAlign or the ASR would
give (FuseAlign: tests/unit/models/test_fusealign.py and tests/unit/pipelines/test_fusealign_words.py).

The engine itself runs its edits end to end in tests/unit/models/test_tts_zonos3_edit.py; here the pipeline around
it is tested: the requests, the words, the takes kept, the rebuilt timeline and the view's payload.

Standard library only at module level; torch is imported inside the helpers."""
import types

from names import Names, Ref, refs, seams

edit = Names("edit", {
    **refs("pipelines.zonos3_edit", "Zonos3EditConfig", "edit", "view_requests", "text_requests", "clip_words",
           "UI_KEY", "PREVIEW_PREFIX", "EDITS_VERSION", "FAR_RATIO"),
    **refs("pipelines.speech_qa", "metrics_words", "timing_engine", "DEFAULT_ENGINE"),
    **seams("pipelines.speech_qa", "line_words"),
    **seams("pipelines.fusealign", "text_words"),
    **refs("nodes.speech_edit", "BCVZonos3SpeechEdit", "_KEPT"),
    **refs("nodes.common", "LastResult", "AUDIO"),
    **refs("models.zonos3.engine", "Zonos3Engine", "EditResult", "SAMPLE_RATE"),
    **refs("pipelines.speech_io", "write_speech", "read_speech"),
    "registry": Ref("models.common.registry"),
})

RATE = 24000
# line_id, speaker, lang, text, start_s, end_s: three lines with pauses between them
LINES = ((0, "A", "en", "the red car is fast", 0.25, 1.25), (1, "B", "en", "it rains today", 1.5, 2.5),
         (2, "A", "tr", "merhaba dünya", 3.0, 4.0))
DURATION = 4.5
# the words FuseAlign places (a line's text in a language ZONOS3-Mini speaks) or the ASR hears (the other lines), in
# the speech's seconds; line 2 has none (a line neither times)
WORDS = {0: [("the", 0.30, 0.40), ("red", 0.45, 0.65), ("car", 0.70, 0.90), ("is", 0.95, 1.00), ("fast", 1.02, 1.20)],
         1: [("it", 1.55, 1.70), ("rains", 1.75, 2.05), ("today", 2.10, 2.45)]}


def speech():
    """A BCV_SPEECH at RATE, two channels of a different constant per line, silence in the pauses."""
    import torch

    wave = torch.zeros(1, 2, round(DURATION * RATE))
    for line_id, _, _, _, start, end in LINES:
        wave[:, :, round(start * RATE):round(end * RATE)] = 0.1 * (line_id + 1)
    lines = [{"line_id": i, "speaker": s, "lang": lang, "text": text, "start_s": a, "end_s": b}
             for i, s, lang, text, a, b in LINES]
    return {"audio": {"waveform": wave, "sample_rate": RATE}, "lines": lines}


def heard(line_ids=(0, 1)):
    """{line_id: [{word, start_s, end_s}]} of WORDS."""
    return {i: [{"word": w, "start_s": a, "end_s": b} for w, a, b in WORDS[i]] for i in line_ids}


def metrics(line_ids=(0, 1)):
    """Speech QA's metrics JSON with WORDS as its word times (the other lines untimed)."""
    import json

    rows = [{"line_id": i, "word_times": [{"word": w, "start_s": a, "end_s": b} for w, a, b in WORDS[i]]
             if i in line_ids else None} for i, *_ in LINES]
    return json.dumps({"engine": "auto", "word_timestamps": True, "lines": rows})


def install(monkeypatch):
    """The fake engine registered as zonos3 and the word timers stood in for; returns a namespace of the calls:
    `edits` (each edit call's arguments), `asr` (each line_words call's positions), `aligned` (each text_words call's
    (positions, languages)) and `precisions` (each text_words call's precision)."""
    import torch

    calls = types.SimpleNamespace(edits=[], asr=[], aligned=[], precisions=[])

    class Engine(edit.Zonos3Engine):
        def edit(self, voice, audio, target_text, lang, seed, **request):
            samples = audio["waveform"][0, 0]
            calls.edits.append(types.SimpleNamespace(voice=voice, audio=audio, target=target_text, lang=lang,
                                                     seed=seed, request=request))
            out = []
            for k in range(request["takes"]):
                # take k: the line 0.2 s longer per take, its samples seed + k
                n = round(len(samples) / audio["sample_rate"] * edit.SAMPLE_RATE) + round((k + 1) * 0.2 *
                                                                                          edit.SAMPLE_RATE)
                out.append(edit.EditResult(torch.full((n,), float(seed + k) / 100), edit.SAMPLE_RATE, [(0.1, 0.4)],
                                           [(0.1, 0.6 + 0.2 * k)], [0.5 + 0.2 * k], [k < 2], [0.3], None, seed + k,
                                           [(1, 5)]))
            return out

    monkeypatch.setitem(edit.registry._entries["tts_engine"], "zonos3", edit.registry.Entry(Engine))

    def timed(speech, positions):
        line_ids = {speech["lines"][p]["line_id"] for p in positions}
        return {i: w for i, w in heard().items() if i in line_ids}

    def line_words(speech, positions, precision):
        calls.asr.append(list(positions))
        calls.precisions.append(precision)
        return timed(speech, positions)

    def text_words(speech, positions, langs, precision):
        calls.aligned.append((list(positions), list(langs)))
        calls.precisions.append(precision)
        return timed(speech, positions)

    monkeypatch.setattr(edit, "line_words", line_words)
    monkeypatch.setattr(edit, "text_words", text_words)
    return calls


def config(**changes):
    return edit.Zonos3EditConfig(**changes)
