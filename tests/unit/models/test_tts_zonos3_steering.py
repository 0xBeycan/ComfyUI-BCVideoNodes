"""ZONOS3-Mini's steering controls (models/zonos3/steering.py) and text markers (models/zonos3/text.py: the release
text rows, payload_ids, normalize) against Zyphra's own code copied below (Zyphra/ZONOS3-Mini 9d9dfaa, MIT:
model/src/zonos3/tts/steering.py resolve_controls / request_release / _duration_factor, tts/superbpe.py payload_ids,
tokenizer/textnorm.py TTSTextNormalizer.normalize, models/text_extra.py TextExtraRows' id layout), on tiny random
bundles built here: the same embedding, deltas and schedule; the same ids. The studio's sliders against the bundle's
own control maps.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_steering.py
"""
import json
import re

import numpy as np
import pytest
import torch

from names import Names, refs, seams

st = Names("zonos3_steering", {
    **refs("models.zonos3.steering", "bundle", "export_bundle", "resolve", "request_release", "design_doses",
           "duration_factor", "Controls", "DESIGN", "ACCENTS", "RAMP_FRAMES"),
    **refs("models.zonos3.text", "extra_rows", "payload_ids", "text_ids", "normalize", "EDIT_MARKERS",
           "TEXT_ROWS"),
    **seams("models.zonos3.text", "_normalizer"),
})


def generator(seed):
    return torch.Generator().manual_seed(seed)


# --- Zyphra's code: tts/steering.py (resolve_controls, request_release, _duration_factor) ---

def _duration_factor(timing, controls):
    factor = 1.0
    for did, table in timing.items():
        dose = float(controls.get(did, 0.0))
        if dose:
            xs, ys = zip(*sorted((float(x), float(y)) for x, y in table))
            factor *= float(np.interp(dose, xs, ys))
    return factor


def resolve_controls(directions, timing, controls, spans, *, text, speaker_embedding, sources, hidden_size,
                     frames_per_char=None, release_exempt=None):
    """resolve_controls; `directions`: id -> (space, vector, source_index)."""
    controls = {k: float(v) for k, v in (controls or {}).items() if float(v) != 0.0}
    spans = list(spans or [])

    def hidden_vector(doses):
        parts = [(directions[d], v) for d, v in doses.items() if float(v) != 0.0 and directions[d][0] != "raw"]
        if not parts:
            return None
        out = torch.zeros(len(sources), hidden_size, dtype=torch.float32)
        for (_, vector, source), v in parts:
            out[list(sources).index(int(source))] += float(v) * vector
        return out.flatten()

    raw = {d: v for d, v in controls.items() if directions[d][0] == "raw"}
    embedding = speaker_embedding
    if raw:
        base = speaker_embedding.detach().to(torch.float32, copy=True).reshape(-1).cpu()
        delta = torch.zeros_like(base)
        for did, v in raw.items():
            delta += v * directions[did][1]
        moved = base + delta
        embedding = (moved * (torch.linalg.vector_norm(base) / torch.linalg.vector_norm(moved).clamp_min(1e-8))
                     ).contiguous()
    release = None
    if release_exempt is None:
        hidden = hidden_vector(controls)
    else:
        hidden = hidden_vector({d: v for d, v in controls.items() if d in release_exempt})
        release = hidden_vector({d: v for d, v in controls.items() if d not in release_exempt})
    schedule = span_chars = None
    if spans:
        n = len(text)
        rate = float(frames_per_char or 1.0) * _duration_factor(timing, controls)
        cleaned = []
        for s in spans:
            start, end = int(s["start"]), int(s["end"])
            doses = {k: float(v) for k, v in s.get("controls", {}).items() if float(v) != 0.0}
            cleaned.append((start, end, doses))
        cleaned.sort()
        per_char = np.full(n, rate)
        for start, end, doses in cleaned:
            per_char[start:end] = rate * _duration_factor(timing, doses)
        frame_at = np.concatenate([[0.0], np.cumsum(per_char)])
        rows, chars = [], []
        for start, end, doses in cleaned:
            vec = hidden_vector(doses)
            if vec is None:
                continue
            head = torch.tensor([round(frame_at[start]), round(frame_at[end]), 3], dtype=torch.float32)
            rows.append(torch.cat([head, vec]))
            chars.append((start, end))
        schedule = torch.stack(rows) if rows else None
        span_chars = chars if rows else None
    return embedding, hidden, schedule, span_chars, release


# --- a tiny bundle: a raw set (embedding dim 8) and two hidden sets (dim 16, sources 3 and 7) ---

RAW_DIM, HIDDEN = 8, 16
TIMING = {"delivery.tempo": [[-2, 2.2], [0, 1.0], [2, 0.63]]}


def tiny_bundle(release=True):
    g = generator(1)
    sets = {
        "identity": ({"dim": RAW_DIM, "space": "raw", "directions": {"gender": {"file": "g.npy", "kind": "axis"},
                                                                     "age": {"file": "a.npy", "kind": "axis"}}},
                     {"gender": torch.randn(RAW_DIM, generator=g).numpy(),
                      "age": torch.randn(RAW_DIM, generator=g).numpy()}, None),
        "delivery": ({"dim": HIDDEN, "space": "attnres_source", "source_index": 7,
                      "directions": {"tempo": {"file": "t.npy"}, "whisper": {"file": "w.npy"}}},
                     {"tempo": torch.randn(HIDDEN, generator=g).numpy(),
                      "whisper": torch.randn(HIDDEN, generator=g).numpy()}, None),
        "mood": ({"dim": HIDDEN, "space": "attnres_source", "source_index": 3,
                  "directions": {"valence": {"file": "v.npy"}, "arousal": {"file": "r.npy"}}},
                 {"valence": torch.randn(HIDDEN, generator=g).numpy(),
                  "arousal": torch.randn(HIDDEN, generator=g).numpy()}, {"default": {"valence": 4}}),
    }
    spec = {"name": "tiny", "sets": {name: name for name in sets}, "timing": TIMING, "ui": {"groups": []}}
    if release:
        spec["steer_release"] = {"onset_seconds": 1.0, "ramp_seconds": 0.4, "hold": 0.35,
                                 "exempt": ["delivery.tempo"]}
    tensors, metadata = st.export_bundle(spec, sets)
    return st.bundle(tensors, metadata), sets


def zyphra_directions(sets):
    out = {}
    for name, (manifest, vectors, _) in sets.items():
        for direction, vector in vectors.items():
            out[f"{name}.{direction}"] = (manifest["space"], torch.from_numpy(np.asarray(vector, np.float32)),
                                          manifest.get("source_index"))
    return out


def test_a_bundle_file_holds_every_set_its_spaces_sources_and_steer_release():
    bundle, _ = tiny_bundle()
    assert set(bundle.directions) == {"identity.gender", "identity.age", "delivery.tempo", "delivery.whisper",
                                      "mood.valence", "mood.arousal"}
    assert bundle.sources == (3, 7)
    assert bundle.steer_release.exempt == ("delivery.tempo",) and bundle.steer_release.frames(15) == (15, 6, 0.35)
    assert bundle.sets["mood"]["calibration"] == {"default": {"valence": 4}}
    assert bundle.sets["mood"]["axes"] == ["valence", "arousal"]  # Zyphra's AXIS_NAMES


@pytest.mark.parametrize("released", [False, True])
def test_controls_and_spans_resolve_as_zyphras_resolve_controls(released):
    bundle, sets = tiny_bundle()
    embedding = torch.randn(RAW_DIM, generator=generator(2))
    controls = {"identity.gender": 1.5, "identity.age": -0.5, "delivery.tempo": 1.0, "mood.valence": 2.0,
                "mood.arousal": 0.0}
    text = "Hello there, how are you doing today?"
    spans = [{"start": 13, "end": 20, "controls": {"delivery.whisper": 2.0, "delivery.tempo": -1.0}},
             {"start": 0, "end": 5, "controls": {"mood.arousal": 3.0}}]
    exempt = ("delivery.tempo",) if released else None
    got = st.resolve(bundle, controls, spans, text=text, embedding=embedding, hidden_size=HIDDEN,
                     frames_per_char=1.2, exempt=exempt)
    want = resolve_controls(zyphra_directions(sets), TIMING, controls, spans, text=text, speaker_embedding=embedding,
                            sources=(3, 7), hidden_size=HIDDEN, frames_per_char=1.2, release_exempt=exempt)
    for ours, theirs in zip((got.embedding, got.hidden, got.schedule, got.released), (want[0], want[1], want[2],
                                                                                       want[4])):
        assert (ours is None) == (theirs is None)
        if ours is not None:
            assert torch.equal(ours, theirs)
    assert got.span_chars == want[3]


def test_raw_controls_without_a_speaker_row_and_unknown_or_overlapping_controls_are_refused():
    bundle, _ = tiny_bundle()
    with pytest.raises(ValueError, match="speaker row"):
        st.resolve(bundle, {"identity.gender": 1.0}, None, text="", embedding=None, hidden_size=HIDDEN)
    with pytest.raises(ValueError, match="Unknown ZONOS3-Mini control"):
        st.resolve(bundle, {"identity.height": 1.0}, None, text="", embedding=None, hidden_size=HIDDEN)
    with pytest.raises(ValueError, match="overlap"):
        st.resolve(bundle, None, [{"start": 0, "end": 4, "controls": {"mood.valence": 1}},
                                  {"start": 2, "end": 6, "controls": {"mood.valence": 1}}],
                   text="abcdefgh", embedding=None, hidden_size=HIDDEN)
    with pytest.raises(ValueError, match="cannot vary inside a line"):
        st.resolve(bundle, None, [{"start": 0, "end": 4, "controls": {"identity.age": 1}}], text="abcdefgh",
                   embedding=torch.ones(RAW_DIM), hidden_size=HIDDEN)


def test_steer_then_hold_takes_the_bundles_defaults_and_the_lines_overrides():
    bundle, _ = tiny_bundle()
    release = st.request_release(bundle, None, None, None)
    assert (release.onset_seconds, release.ramp_seconds, release.hold) == (1.0, 0.4, 0.35)
    assert st.request_release(bundle, 1.0, None, None) is None  # hold 1: the constant push
    assert st.request_release(bundle, 0.5, 2.0, 0.0).frames(15) == (30, 0, 0.5)
    plain, _ = tiny_bundle(release=False)
    assert st.request_release(plain, None, None, None) is None
    with pytest.raises(ValueError, match="steer_release"):
        st.request_release(plain, 0.5, None, None)


def test_the_lines_delta_is_zyphras_steer_fn_frame_by_frame():
    bundle, _ = tiny_bundle()
    release = st.request_release(bundle, None, None, None)
    resolved = st.resolve(bundle, {"delivery.tempo": 1.0, "mood.valence": 2.0},
                          [{"start": 3, "end": 9, "controls": {"mood.arousal": 1.0}}], text="0123456789abcdef",
                          embedding=None, hidden_size=HIDDEN, exempt=release.exempt)
    controls = st.Controls(bundle.sources, resolved, release.frames(15))
    for frame in range(0, 30, 3):
        weight = 1.0 if frame < 15 else (0.35 if frame >= 21 else 1.0 + (0.35 - 1.0) * (frame - 15) / 6)
        base = resolved.hidden + (resolved.released if weight == 1.0 else weight * resolved.released)
        start, end, ramp = resolved.schedule[:, 0], resolved.schedule[:, 1], resolved.schedule[:, 2]
        w = torch.minimum((frame - (start - ramp)) / ramp, ((end + ramp) - frame) / ramp).clamp(0.0, 1.0)
        want = base + (w[:, None] * resolved.schedule[:, 3:]).sum(0) if bool((w > 0).any()) else base
        assert torch.equal(controls.delta(frame), want)


def test_the_studio_sliders_move_their_poles_directions():
    assert st.design_doses({"gender": -2, "projection": -1.5, "pace": 1, "emphasis": 2}) == {
        "identity.gender": -2.0, "delivery.whisper": 1.5, "delivery.tempo": 1.0, "emphasis_nv_nodur.emphasis": 8.0,
        "mood.arousal": 2.0}
    assert st.design_doses({}, ("mandarin", 1.5)) == {"mandarin.cmn": 1.5, "mandarin_hidden.cmn": 0.5}
    assert st.design_doses({"age": 0}) == {}
    with pytest.raises(ValueError, match="unknown ZONOS3-Mini control"):
        st.design_doses({"height": 1})


def test_the_studio_sliders_are_the_release_bundles_controls():
    # Zyphra/ZONOS3-Mini assets/steering/studio_bundle_mect60k_x10.json ui.controls, a few of each kind as released
    assert st.DESIGN["gender"][2] == {"-": {"identity.gender": -1}, "+": {"identity.gender": 1}}
    assert st.DESIGN["projection"][2:] == ({"-": {"delivery.whisper": 1}, "+": {"delivery.loud": 1}}, (-3, 4),
                                           (-1.5, 2))
    assert st.DESIGN["scared"][2:] == ({"+": {"emotions.scared": 1}}, (0, 14), (0, 12))
    assert len(st.DESIGN) == 25 and len(st.ACCENTS) == 15


# --- text markers: tts/superbpe.py payload_ids, tokenizer/textnorm.py, models/text_extra.py ---

START, PAUSE = "\ue002", re.compile("[\ue003-\ue00a]")


def zyphra_payload_ids(text, spec, bpe):
    """superbpe.payload_ids with `bpe` standing in for _bpe."""
    if START in text:
        return [spec["start"]["id"]] + zyphra_payload_ids(text[1:], spec, bpe)
    if PAUSE.search(text):
        ids_of = dict(zip(spec["pauses"]["markers"], spec["pauses"]["ids"]))
        ids, pos = [], 0
        for match in PAUSE.finditer(text):
            if match.start() > pos:
                ids.extend(zyphra_payload_ids(text[pos:match.start()], spec, bpe))
            ids.append(ids_of[match.group()])
            pos = match.end()
        if pos < len(text):
            ids.extend(zyphra_payload_ids(text[pos:], spec, bpe))
        return ids
    phonemes = spec["phonemes"]
    open_, close = phonemes["open_marker"], phonemes["close_marker"]
    if open_ not in text and close not in text:
        return bpe(text)
    phone_ids = {s: phonemes["open_id"] + 2 + i for i, s in enumerate(phonemes["symbols"])}
    ids, pos = [], 0
    while pos < len(text):
        start = text.find(open_, pos)
        stretch = text[pos:] if start < 0 else text[pos:start]
        if stretch:
            ids.extend(bpe(stretch))
        if start < 0:
            break
        end = text.find(close, start + 1)
        ids.append(phonemes["open_id"])
        ids.extend(phone_ids[s] for s in text[start + 1:end])
        ids.append(phonemes["close_id"])
        pos = end + 1
    return ids


SYMBOLS = ["a", "b", "ʃ", "ə", "ː", "͡"]


def rows_file(symbols=SYMBOLS, pauses=4, dim=8):
    """A converted text rows file (the release export's layout: phoneme rows from TEXT_PAD + 1, the start row, the
    pause rows), its rows random."""
    first = 8197
    count = 2 + len(symbols)
    extra = {"format": "zonos-text-extra/1", "text_vocab": 8196,
             "phonemes": {"open_id": first, "close_id": first + 1, "symbols": symbols, "open_marker": "\ue000",
                          "close_marker": "\ue001", "inventory_sha256": "x"},
             "start": {"id": first + count, "marker": START},
             "pauses": {"ids": list(range(first + count + 1, first + count + 1 + pauses)),
                        "markers": [chr(0xE003 + j) for j in range(pauses)],
                        "seconds": [0.2475, 0.495, 0.9899, 1.9799][:pauses]}}
    rows = torch.randn(count + 1 + pauses, dim, generator=generator(3))
    return {"rows": rows}, {"text_extra": json.dumps(extra)}, extra


class WordTokenizer:
    """SuperBPE standing in: each "w<n>" is id n (punctuation and spaces dropped)."""

    class Encoding:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self.Encoding([int(n) for n in re.findall(r"w(\d+)", text)])


def test_the_text_rows_ids_follow_the_edit_marker_rows():
    state, metadata, extra = rows_file()
    rows = st.extra_rows(state, metadata)
    assert rows.phonemes["open_id"] == 8197 + st.EDIT_MARKERS and rows.start["id"] == extra["start"]["id"] + 3
    assert rows.pauses["ids"] == [i + 3 for i in extra["pauses"]["ids"]]
    assert torch.equal(rows.rows, state["rows"])
    assert st.TEXT_ROWS == 143  # the release file's 138 phoneme rows, start and 4 pauses (its JSON's rows_shape)
    bad = json.loads(metadata["text_extra"])
    bad["start"]["id"] += 1
    with pytest.raises(ValueError, match="start row"):
        st.extra_rows(state, {"text_extra": json.dumps(bad)})


@pytest.mark.parametrize("text", ["w5 w6", "\ue002w5 w6", "w5,\ue004 w6 w7\ue003 w8", "say \ue000ʃə͡ː\ue001 now",
                                  "\ue002w1 \ue000ab\ue001\ue005 w2"])
def test_marked_text_encodes_as_zyphras_payload_ids(text):
    rows = st.extra_rows(*rows_file()[:2])
    tokenizer = WordTokenizer()
    spec = {"phonemes": rows.phonemes, "start": rows.start, "pauses": rows.pauses}
    want = zyphra_payload_ids(text.replace("say ", "w9 ").replace("now", "w3"), spec,
                              lambda t: [i + 4 for i in tokenizer.encode(t).ids])
    assert st.payload_ids(tokenizer, text.replace("say ", "w9 ").replace("now", "w3"), rows) == want


@pytest.mark.parametrize("text,match", [("w1 \ue002w2", "first character"), ("\ue000xyz\ue001", "outside the inventory"),
                                        ("\ue000ab", "Unbalanced"), ("w1\ue009", "outside the 4 pause")])
def test_malformed_markers_are_refused(text, match):
    rows = st.extra_rows(*rows_file()[:2])
    with pytest.raises(ValueError, match=match):
        st.payload_ids(WordTokenizer(), text, rows)


def test_markers_without_the_text_rows_are_refused():
    with pytest.raises(ValueError, match="no start token"):
        st.payload_ids(WordTokenizer(), "\ue002w1", None)


def test_normalisation_keeps_the_markers_where_they_were_typed(monkeypatch):
    seen = []

    class Normalizer:
        def normalize(self, text, grammar):  # zyphra_textnorm keeps a pronunciation group verbatim
            seen.append(text)
            return text.replace("5", "five")

    monkeypatch.setattr(st, "_normalizer", lambda: Normalizer())
    assert st.normalize("\ue002I have 5,\ue004 apples\ue000ab\ue001", "en") == "\ue002I have five,\ue004 apples\ue000ab\ue001"
    assert seen == ["\ue000\ue002\ue001I have 5,\ue000\ue004\ue001 apples\ue000ab\ue001"]  # textnorm.py's wrapping
    assert st.normalize("I have 5\napples", "en", enabled=False) == "I have 5 apples"
