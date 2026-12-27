# Derived from Zyphra/ZONOS3-Mini (9d9dfaa, MIT): model/src/zonos3/tts/steering.py (build_bundle, request_release,
# resolve_controls, release_weight, released_delta, schedule_delta, _duration_factor, check_release) and
# model/src/zonos3/tts/directions.py (DirectionSet), assets/steering/studio_bundle_mect60k_x10.json (the studio's
# controls, labels and effect notes), assets/steering/speaker_traits_mect60k/presets.json (the persona presets) and
# the manifests of the sets outside the studio bundle (their names and spaces).
# Modified: ported onto this pack's layers; the bundle read from one safetensors file.
"""ZONOS3-Mini's steering controls: Zyphra's measured direction vectors, which move a voice's identity, accent,
texture, delivery and mood without changing the model.

A bundle (Zyphra's studio bundle, `assets/steering/studio_bundle_mect60k_x10.json` and its sets) holds direction
sets: a `raw` set's directions move the 192-d speaker embedding (every raw dose at once, the sum rescaled to the
embedding's norm), so they need a speaker row (speaker_mode embedding); an `attnres_source` set's directions are added
to one source of the language model's Full AttnRes bank on every generated row (never on the prompt), so they work on
a cloned reference prefix too. A line's `controls` map `<set>.<direction>` to a raw dose; `control_spans` put hidden
doses on character ranges of the line (placed by the character rate, stretched by the pace of the timed controls,
ramped over RAMP_FRAMES at both edges). Steer then hold (the bundle's steer_release, ReleaseSchedule): the
request-level hidden controls at full dose for onset seconds of generated speech, a linear ramp to hold x dose, then
hold; the exempt directions, the spans and the raw directions stay constant.

The file is the bundle written as safetensors (`export_bundle`, the models job's recipe): each direction a float32
tensor `<set>.<direction>`, the bundle's JSON (its sets' space, source, dim, axes, calibration; timing,
rate_extension, steer_release, ui) in the `bundle` metadata. DESIGN is the studio's controls (its sliders: what each
moves and by how much, their ranges and safe ranges, ACCENTS and MOODS), the node surface's source."""
import json
from dataclasses import dataclass, field

import numpy as np
import torch

RAW, HIDDEN = "raw", "attnres_source"
RAMP_FRAMES = 3  # 0.2 s at 15 frames per second
DEFAULT_FRAMES_PER_CHAR = 1.0  # the release LM, embedding mode, unsteered (15 fps, ~15 characters per second)
AXIS_NAMES = ("valence", "arousal")  # named directions Zyphra treats as bipolar axes
BUNDLE_FILE = "steering/studio_bundle_mect60k_x10.safetensors"
# the studio bundle's controls (ui.controls): id -> (group, poles or None for unipolar, {pole: {direction: dose per
# unit}}, range, safe range); a slider at v moves the directions of the pole of v's sign by |v| x their dose
DESIGN = {
    "gender": ("who", ("masculine", "feminine"), {"-": {"identity.gender": -1}, "+": {"identity.gender": 1}},
               (-3, 3), (-2, 2)),
    "age": ("who", ("younger", "older"), {"-": {"identity.age": -1}, "+": {"identity.age": 1}}, (-3, 3), (-2, 2)),
    "pitch": ("who", ("lower", "higher"), {"-": {"pitch.pitch": -1}, "+": {"pitch.pitch": 1}}, (-3, 3), (-2, 2)),
    "range": ("who", ("monotone", "varied"), {"-": {"pitch.pitch_range": -1}, "+": {"pitch.pitch_range": 1}},
              (-3, 3), (-2, 2)),
    "deep": ("texture", None, {"+": {"texture.deep": 1}}, (0, 6), (0, 4)),
    "bright": ("texture", None, {"+": {"texture.shrill": 1}}, (0, 6), (0, 4)),
    "husky": ("texture", None, {"+": {"texture.husky": 1}}, (0, 6), (0, 4)),
    "raspy": ("texture", None, {"+": {"texture.raspy": 1}}, (0, 6), (0, 4)),
    "soft": ("texture", None, {"+": {"texture.soft": 1}}, (0, 6), (0, 4)),
    "authority": ("texture", None, {"+": {"texture.authoritative": 1}}, (0, 6), (0, 4)),
    "room": ("room", ("phone", "studio"), {"-": {"room.clean": -1}, "+": {"room.clean": 1}}, (-4, 6), (-2, 4)),
    "projection": ("delivery", ("whisper", "loud"), {"-": {"delivery.whisper": 1}, "+": {"delivery.loud": 1}},
                   (-3, 4), (-1.5, 2)),
    "pace": ("delivery", ("slower", "faster"), {"-": {"delivery.tempo": -1}, "+": {"delivery.tempo": 1}}, (-3, 3),
             (-2, 2)),
    "chatty": ("delivery", ("read", "chatty"), {"-": {"delivery.conversational": -1},
                                                "+": {"delivery.conversational": 1}}, (-5, 5), (-4, 4)),
    "hesitant": ("delivery", ("fluent", "hesitant"), {"-": {"disfluency.disfluent": -1},
                                                       "+": {"disfluency.disfluent": 1}}, (-8, 20), (-8, 8)),
    "lively": ("delivery", ("flat", "lively"), {"-": {"expressive.expressive": -1}, "+": {"expressive.expressive": 1}},
               (-16, 16), (-8, 8)),
    "emphasis": ("delivery", None, {"+": {"emphasis_nv_nodur.emphasis": 4.0, "mood.arousal": 1.0}}, (0, 6), (0, 6)),
    "valence": ("mood", ("negative", "positive"), {"-": {"mood.valence": -1}, "+": {"mood.valence": 1}}, (-6, 6),
                (-4, 4)),
    "arousal": ("mood", ("calm", "excited"), {"-": {"mood.arousal": -1}, "+": {"mood.arousal": 1}}, (-6, 6),
                (-4, 4)),
    "angry": ("mood", None, {"+": {"emotions.angry": 1}}, (0, 6), (0, 4)),
    "happy": ("mood", None, {"+": {"emotions.happy": 1}}, (0, 6), (0, 4)),
    "sad": ("mood", None, {"+": {"emotions.sad": 1}}, (0, 8), (0, 6)),
    "calm": ("mood", None, {"+": {"emotions.serene": 1}}, (0, 8), (0, 6)),
    "scared": ("mood", None, {"+": {"emotions.scared": 1}}, (0, 14), (0, 12)),
    "confused": ("mood", None, {"+": {"emotions.confused": 1}}, (0, 4), (0, 3)),
}
# ui.accents: id -> (label, {direction: dose per unit}, range, safe range)
ACCENTS = {
    "american": ("North America", {"accents_en.american": 1}, (0, 2), (0, 1.5)),
    "british": ("England", {"accents_en.british": 1}, (0, 2), (0, 1.5)),
    "scottish": ("Scotland", {"accents_en.scottish": 1}, (0, 2), (0, 1.5)),
    "irish": ("Ireland", {"accents_en.irish": 1}, (0, 2), (0, 1.5)),
    "welsh": ("Wales", {"accents_en.welsh": 1}, (0, 2), (0, 1.5)),
    "australian": ("Australia", {"accents_en.australian": 1}, (0, 2), (0, 1.5)),
    "indian": ("India", {"accents_en.indian": 1}, (0, 2), (0, 1.5)),
    "hin": ("Hindi", {"accents_l1.hin": 1}, (0, 2), (0, 1.5)),
    "spa": ("Spanish", {"accents_l1.spa": 1}, (0, 2), (0, 1.5)),
    "fra": ("French", {"accents_l1.fra": 1}, (0, 2), (0, 1.5)),
    "por": ("Portuguese", {"accents_l1.por": 1}, (0, 2), (0, 1.5)),
    "deu": ("German", {"accents_l1.deu": 1}, (0, 2), (0, 1.5)),
    "vie": ("Vietnamese", {"accents_l1.vie": 1}, (0, 2), (0, 1.5)),
    "pol": ("Polish", {"accents_l1.pol": 1}, (0, 2), (0, 1.5)),
    "mandarin": ("Mandarin", {"mandarin.cmn": 1, "mandarin_hidden.cmn": 1 / 3}, (0, 1.5), (0, 1.5)),
}
# the studio's labels and effect notes (ui.controls[].label, .effect; ui.accents[].effect), the node's tooltips
LABELS = {
    "gender": ("Gender", "±2 flips the gender of every release voice; identity drops to ~0.5"),
    "age": ("Age", "±2 moves apparent age by 10-30 years; at −3 male voices start to read female"),
    "pitch": ("Pitch", "±2: about −20 / +40 Hz at the same gender; +3 can flip a female voice"),
    "range": ("Intonation", "±2: F0 spread 2.9 → 2.1 / 4.4 semitones at the same pitch level"),
    "deep": ("Deep", "×4: deeper and huskier, F0 −17 Hz"),
    "bright": ("Bright", "×4: shriller, F0 +40 Hz"),
    "husky": ("Husky", "×4: husky 0.18 → 0.33"),
    "raspy": ("Raspy", "×4: raspy 0.06 → 0.34; changes the voice the most"),
    "soft": ("Soft", "×4: softer and 7.5 dB quieter"),
    "authority": ("Authority", "×4: authoritative 0.54 → 0.78"),
    "room": ("Room", "speech over the noise floor 40 dB → 28 (−2) / 58 (+4)"),
    "projection": ("Projection", "whisper ×2 halves voicing (7% WER); loud ×2 +7 dB, ×4 +16 dB"),
    "pace": ("Pace", "−1: ×1.45 longer, +2: ×0.63; fast is also louder and higher"),
    "chatty": ("Read ↔ chatty", "+4: spontaneous (hesitation 0.10 → 0.26, less enunciated); −4: careful reading"),
    "hesitant": ("Hesitation", "+8: pauses and blocks (0.10 → 0.21), ×1.3 longer; +16 drops words"),
    "lively": ("Liveliness", "+8: F0 spread 2.9 → 4.3 st, higher and slower"),
    "emphasis": ("Emphasis", "×4.5 on one word: +6.0 st F0 peak, +65 ms, +1.6 dB; the most prominent word of the line "
                             "2 → 36% (middle / final words); the word after +0.5 dB, +2.2 st"),
    "valence": ("Valence", "seed dose 4 (emotion axes, L9.attn)"),
    "arousal": ("Arousal", "seed dose 4 (emotion axes, L9.attn)"),
    "angry": ("Angry", "×4: heard as angry on 17% of renders (from 0%; MSP-Podcast); more aroused (+0.35 MSP), WER "
                       "3.6%"),
    "happy": ("Happy", "×4: heard as happy on 62 / 58% of renders (from 21 / 15%; emotion2vec / MSP-Podcast); more "
                       "aroused (+0.17 MSP), WER 2.5%"),
    "sad": ("Sad", "×6: heard as sad on 29 / 12% of renders (from 2 / 0%; MSP-Podcast / emotion2vec); less aroused "
                   "(−0.15 MSP), WER 2.1%"),
    "calm": ("Calm", "×4: heard as calm on 94% of renders (from 77%; ParaSpeechCLAP); less aroused (−0.14 MSP), WER "
                     "0.9%"),
    "scared": ("Scared", "×12: heard as fearful on 8% of renders (from 0%; emotion2vec); more aroused (+0.11 MSP), WER "
                         "1.5%"),
    "confused": ("Confused", "×3: confused ranks 19 → 10 of 21 styles (ParaSpeechCLAP); less aroused (−0.03 MSP), WER "
                             "3.4%"),
}
ACCENT_EFFECTS = {
    "american": "×1: North America 19 → 44% (British voices 75-88%)", "british": "×1.5: English 40 → 69%",
    "scottish": "×1.5: Scottish 0 → 19%", "irish": "×1.5: Irish 0 → 17% (strong on some voices)",
    "welsh": "×1.5: Welsh 19 → 60%; slows speech", "australian": "×1.5: Oceania 8 → 44%",
    "indian": "×1.5: South Asia 0 → 79%", "hin": "×1.5: South Asia 82% (LoRA 58%)", "spa": "×1: Romance 69% (LoRA 70%)",
    "fra": "×1.5: Romance 65% (LoRA 64%)", "por": "×1: Romance 66% (LoRA 64%)", "deu": "×1.5: Germanic 42% (LoRA 24%)",
    "vie": "×1.5: Southeast Asia 21% (LoRA 17%)", "pol": "×1.5: Slavic 20% (LoRA 15%)",
    "mandarin": "embedding ×1.5 + hidden ×0.5: East Asia 58% at 1.8% WER",
}
# the studio's groups whose controls move the speaker embedding (its sets identity, pitch, texture and room are raw;
# its controls there are not spannable), as do every accent but the hidden Hindi one: they need speaker_mode
# embedding; the delivery and mood controls are hidden-space and work in both speaker modes
EMBEDDING_GROUPS = ("who", "texture", "room")
# Zyphra's direction sets outside the studio bundle (assets/steering/ at 9d9dfaa), which the models job adds to the
# converted bundle as sets of these names:
# - speaker_traits (speaker_traits_mect60k, raw): every speaker-embedding axis in one set, with its persona presets
#   (presets.json: raw doses of the set's directions; a persona is a different speaker by design);
# - speaker_emotions (speaker_emotions_mect60k, raw) and ears_emotions (ears_emotions_mect60k, attnres_source L9.attn):
#   six EARS emotions against neutral, in the embedding (they move the perceived emotion most, at a larger identity
#   cost, embedding mode only) or in the hidden space;
# - accent_directions (accent_directions_mect60k, attnres_source L7.attn): Hindi-accented English minus English, the
#   one accent that works as a hidden vector (so with a reference prefix too).
PERSONAS = {
    "elderly Scottish narrator": {"age": 1.5, "scottish": 1.5, "deep": 2.0, "pitch_range": -1.0},
    "young Australian": {"age": -1.5, "australian": 1.5, "pitch_range": 1.0},
    "gravelly old man": {"gender": -1.0, "age": 2.0, "raspy": 3.0, "deep": 2.0},
    "BBC newsreader": {"british": 1.5, "authoritative": 3.0, "clean": 2.0},
    "soft-spoken Irish woman": {"gender": 1.0, "irish": 1.5, "soft": 3.0},
    "Indian English caller": {"indian": 1.5, "clean": -2.0},
}
PERSONA_SET = "speaker_traits"
EMOTIONS = ("angry", "sad", "happy", "fearful", "disgusted", "surprised")
EMOTION_SETS = {"embedding": "speaker_emotions", "hidden": "ears_emotions"}
# id -> (label, {direction: dose per unit}, range, safe range); accent_strength 1 is the measured shift (its manifest)
HIDDEN_ACCENTS = {"hindi_hidden": ("Hindi, hidden space", {"accent_directions.hin": 1}, (0, 2), (0, 1.5))}


def design_doses(values: dict, accent: tuple | None = None) -> dict:
    """The direction doses of the studio's sliders `values` (DESIGN id -> slider value) and `accent` ((ACCENTS id,
    strength) or None), summed per direction, zeros dropped."""
    doses = {}
    for name, value in values.items():
        if name not in DESIGN:
            raise ValueError(f"unknown ZONOS3-Mini control {name!r}; the controls are {', '.join(DESIGN)}")
        if value:
            pole = DESIGN[name][2].get("+" if value > 0 else "-", {})
            for direction, unit in pole.items():
                doses[direction] = doses.get(direction, 0.0) + unit * abs(float(value))
    if accent is not None and accent[1]:
        if accent[0] not in ACCENTS:
            raise ValueError(f"unknown ZONOS3-Mini accent {accent[0]!r}; the accents are {', '.join(ACCENTS)}")
        for direction, unit in ACCENTS[accent[0]][1].items():
            doses[direction] = doses.get(direction, 0.0) + unit * float(accent[1])
    return {direction: dose for direction, dose in doses.items() if dose}


@dataclass(frozen=True)
class Direction:
    id: str
    set: str
    space: str
    vector: torch.Tensor  # float32 [dim]
    source: int | None  # the bank source of a hidden direction


@dataclass(frozen=True)
class ReleaseSchedule:
    """Steer then hold: full dose for `onset_seconds` of generated speech, a linear ramp to `hold` x dose over
    `ramp_seconds`, `hold` after; `exempt` hidden directions stay constant."""
    onset_seconds: float
    ramp_seconds: float
    hold: float
    exempt: tuple = ()

    def frames(self, frame_rate: float) -> tuple[int, int, float]:
        return round(self.onset_seconds * frame_rate), round(self.ramp_seconds * frame_rate), float(self.hold)


@dataclass
class Bundle:
    name: str
    directions: dict  # id -> Direction
    timing: dict = field(default_factory=dict)  # id -> [[dose, duration factor], ...]
    steer_release: ReleaseSchedule | None = None
    sets: dict = field(default_factory=dict)  # set -> its JSON entry

    @property
    def sources(self) -> tuple[int, ...]:
        """The bank sources the bundle's hidden sets steer, ascending (the layout of a hidden delta)."""
        return tuple(sorted({d.source for d in self.directions.values() if d.space == HIDDEN}))


def check_release(onset_seconds: float, ramp_seconds: float, hold: float):
    if not (np.isfinite(hold) and 0.0 <= hold <= 1.0):
        raise ValueError(f"steer_hold must be in [0, 1], got {hold!r}.")
    for name, value in (("steer_onset_seconds", onset_seconds), ("steer_ramp_seconds", ramp_seconds)):
        if not (np.isfinite(value) and value >= 0.0):
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")


def bundle(state: dict, metadata: dict) -> Bundle:
    """The Bundle of the converted file (export_bundle); build_bundle's checks."""
    spec = json.loads(metadata["bundle"])
    directions, raw_dims = {}, set()
    for set_name, entry in spec["sets"].items():
        if "." in set_name:
            raise ValueError(f"set name {set_name!r} must not contain '.'")
        space = entry["space"]
        if space not in (RAW, HIDDEN):
            raise ValueError(f"set {set_name!r}: direction space {space!r} is not {RAW} or {HIDDEN}")
        names = list(entry["named"]) + list(entry["axes"])
        if not names:
            raise ValueError(f"set {set_name!r} has no directions")
        if space == RAW:
            raw_dims.add(int(entry["dim"]))
        for name in names:
            did = f"{set_name}.{name}"
            vector = state[did].float().reshape(-1)
            if vector.numel() != int(entry["dim"]):
                raise ValueError(f"direction {did!r} has dim {vector.numel()}, its set {entry['dim']}")
            directions[did] = Direction(did, set_name, space, vector,
                                        int(entry["source_index"]) if space == HIDDEN else None)
    if len(raw_dims) > 1:
        raise ValueError(f"raw sets disagree on the embedding dim: {sorted(raw_dims)}")
    timing = spec.get("timing", {})
    if set(timing) - set(directions):
        raise ValueError(f"timing for unknown directions {sorted(set(timing) - set(directions))}")
    release = None
    if spec.get("steer_release") is not None:
        r = spec["steer_release"]
        check_release(float(r["onset_seconds"]), float(r["ramp_seconds"]), float(r["hold"]))
        exempt = tuple(r.get("exempt", ()))
        if any(d not in directions or directions[d].space != HIDDEN for d in exempt):
            raise ValueError(f"steer_release exempts {list(exempt)}, which are not all hidden directions")
        release = ReleaseSchedule(float(r["onset_seconds"]), float(r["ramp_seconds"]), float(r["hold"]), exempt)
    return Bundle(spec.get("name", "bundle"), directions, timing, release, spec["sets"])


def export_bundle(spec: dict, sets: dict) -> tuple[dict, dict]:
    """(tensors, metadata) of Zyphra's bundle JSON `spec` and its sets (set name -> (manifest dict, {direction:
    float32 vector}, calibration dict or None)), for safetensors: the models job's recipe (it reads each set's
    manifest.json, .npy vectors with allow_pickle=False and calibration.json)."""
    tensors, entries = {}, {}
    for set_name, (manifest, vectors, calibration) in sets.items():
        named, axes = [], []
        for name, item in manifest.get("directions", {}).items():
            (axes if str(item.get("kind")) == "axis" or name in AXIS_NAMES else named).append(name)
            tensors[f"{set_name}.{name}"] = torch.as_tensor(np.asarray(vectors[name], np.float32).reshape(-1))
        entry = {"space": str(manifest.get("space", RAW)), "dim": int(manifest["dim"]), "named": named, "axes": axes}
        if entry["space"] == HIDDEN:
            entry["source_index"] = int(manifest["source_index"])
        if calibration is not None:
            entry["calibration"] = calibration
        entries[set_name] = entry
    out = {key: spec[key] for key in ("name", "timing", "rate_extension", "steer_release", "ui") if key in spec}
    return tensors, {"bundle": json.dumps({**out, "sets": entries})}


def request_release(bundle: Bundle | None, hold, onset_seconds, ramp_seconds) -> ReleaseSchedule | None:
    """A line's steer-then-hold schedule: its hold / onset / ramp (None: the bundle's default) with the bundle's exempt
    directions; None when the controls stay constant (hold 1, or a bundle without steer_release and no hold asked)."""
    default = None if bundle is None else bundle.steer_release
    if default is None:
        if hold is None or float(hold) == 1.0:
            return None
        raise ValueError("steer_hold below 1 needs a steering bundle with steer_release.")
    release = ReleaseSchedule(default.onset_seconds if onset_seconds is None else float(onset_seconds),
                              default.ramp_seconds if ramp_seconds is None else float(ramp_seconds),
                              default.hold if hold is None else float(hold), default.exempt)
    check_release(release.onset_seconds, release.ramp_seconds, release.hold)
    return None if release.hold == 1.0 else release


def duration_factor(bundle: Bundle, controls: dict) -> float:
    """The expected duration multiplier of `controls` (product over the timed ones, interpolated)."""
    factor = 1.0
    for did, table in bundle.timing.items():
        dose = float(controls.get(did, 0.0))
        if dose:
            xs, ys = zip(*sorted((float(x), float(y)) for x, y in table))
            factor *= float(np.interp(dose, xs, ys))
    return factor


@dataclass
class Resolved:
    """What a line's controls do: the moved speaker embedding (or the given one), the constant hidden delta
    [len(sources) * dim] (None: none), the span schedule [K, 3 + len(sources) * dim] (start frame, end frame, ramp
    frames, delta; None), each schedule row's character range, the released hidden delta (None)."""
    embedding: torch.Tensor | None
    hidden: torch.Tensor | None
    schedule: torch.Tensor | None
    span_chars: list | None
    released: torch.Tensor | None


def check_controls(bundle: Bundle, controls: dict, span_ids=()):
    for did in list(controls) + list(span_ids):
        if did not in bundle.directions:
            raise ValueError(f"Unknown ZONOS3-Mini control {did!r}; the bundle serves {', '.join(bundle.directions)}.")
    for did, value in controls.items():
        if not np.isfinite(value):
            raise ValueError(f"Control {did!r} must be finite, got {value!r}.")


def resolve(bundle: Bundle, controls: dict | None, spans: list | None, *, text: str, embedding, hidden_size: int,
            frames_per_char: float | None = None, exempt=None) -> Resolved:
    """A line's controls and spans resolved (resolve_controls): `exempt` the hidden directions of a release schedule
    that stay constant (None: no schedule, every hidden control constant)."""
    sources = bundle.sources
    controls = {k: float(v) for k, v in (controls or {}).items() if float(v) != 0.0}
    spans = list(spans or [])
    check_controls(bundle, controls, [d for s in spans for d in s.get("controls", {})])

    def hidden_vector(doses):
        parts = [(bundle.directions[d], v) for d, v in doses.items() if float(v) != 0.0
                 and bundle.directions[d].space == HIDDEN]
        if not parts:
            return None
        out = torch.zeros(len(sources), hidden_size, dtype=torch.float32)
        for direction, value in parts:
            if direction.vector.numel() != hidden_size:
                raise ValueError(f"Control {direction.id!r} has dim {direction.vector.numel()}, the model's hidden "
                                 f"size is {hidden_size}.")
            out[sources.index(direction.source)] += float(value) * direction.vector
        return out.flatten()

    raw = {d: v for d, v in controls.items() if bundle.directions[d].space == RAW}
    moved = embedding
    if raw:
        if embedding is None:
            raise ValueError(f"Controls {', '.join(sorted(raw))} move the speaker embedding and need a speaker row "
                             "(speaker_mode embedding).")
        base = embedding.detach().to(torch.float32, copy=True).reshape(-1).cpu()
        delta = torch.zeros_like(base)
        for did, value in raw.items():
            vector = bundle.directions[did].vector
            if vector.numel() != base.numel():
                raise ValueError(f"Control {did!r} has dim {vector.numel()}, the speaker embedding has "
                                 f"{base.numel()}.")
            delta += value * vector
        shifted = base + delta
        moved = (shifted * (torch.linalg.vector_norm(base) / torch.linalg.vector_norm(shifted).clamp_min(1e-8))
                 ).contiguous()
    released = None
    if exempt is None:
        hidden = hidden_vector(controls)
    else:
        hidden = hidden_vector({d: v for d, v in controls.items() if d in exempt})
        released = hidden_vector({d: v for d, v in controls.items() if d not in exempt})
    schedule = span_chars = None
    if spans:
        n = len(text)
        rate = float(frames_per_char or DEFAULT_FRAMES_PER_CHAR) * duration_factor(bundle, controls)
        if rate <= 0:
            raise ValueError("control_span_rate must be positive.")
        cleaned = []
        for s in spans:
            start, end = int(s["start"]), int(s["end"])
            doses = {k: float(v) for k, v in s.get("controls", {}).items() if float(v) != 0.0}
            if not 0 <= start < end <= n:
                raise ValueError(f"control span [{start}, {end}) is outside the text (0..{n}).")
            for did in doses:
                if bundle.directions[did].space != HIDDEN:
                    raise ValueError(f"Control {did!r} moves the speaker embedding and cannot vary inside a line; "
                                     "only hidden-space controls take spans.")
            cleaned.append((start, end, doses))
        cleaned.sort(key=lambda span: (span[0], span[1]))
        for (s0, e0, _), (s1, _, _) in zip(cleaned, cleaned[1:]):
            if s1 < e0:
                raise ValueError(f"control spans [{s0}, {e0}) and [{s1}, ...) overlap.")
        per_char = np.full(n, rate)
        for start, end, doses in cleaned:
            per_char[start:end] = rate * duration_factor(bundle, doses)
        frame_at = np.concatenate([[0.0], np.cumsum(per_char)])
        rows, chars = [], []
        for start, end, doses in cleaned:
            vector = hidden_vector(doses)
            if vector is None:
                continue
            head = torch.tensor([round(frame_at[start]), round(frame_at[end]), RAMP_FRAMES], dtype=torch.float32)
            rows.append(torch.cat([head, vector]))
            chars.append((start, end))
        schedule = torch.stack(rows) if rows else None
        span_chars = chars if rows else None
    return Resolved(moved, hidden, schedule, span_chars, released)


def release_weight(frame: int, onset: int, ramp: int, hold: float) -> float:
    """The released controls' weight at generated frame `frame`: 1 before onset, a linear ramp reaching `hold` `ramp`
    frames after it (a step for ramp 0), `hold` after."""
    if frame < onset:
        return 1.0
    if frame >= onset + ramp:
        return float(hold)
    return 1.0 + (float(hold) - 1.0) * (frame - onset) / ramp


def released_delta(base, release_delta, release, frame: int):
    """`base` plus the released controls at generated frame `frame` (`release`: (onset, ramp, hold) frames)."""
    if release_delta is None:
        return base
    weight = release_weight(frame, *release)
    released = release_delta if weight == 1.0 else weight * release_delta
    return released if base is None else base + released


def schedule_delta(schedule, frame: int):
    """The sum of the span deltas active at generated frame `frame`: weight 1 inside [start, end), ramping to 0 over
    `ramp` frames on both sides; None when none is active."""
    if schedule is None:
        return None
    start, end, ramp = schedule[:, 0], schedule[:, 1], schedule[:, 2].clamp_min(1.0)
    f = float(frame)
    weight = torch.minimum((f - (start - ramp)) / ramp, ((end + ramp) - f) / ramp).clamp(0.0, 1.0)
    if not bool((weight > 0).any()):
        return None
    return (weight[:, None] * schedule[:, 3:]).sum(0)


class Controls:
    """A line's resolved hidden steering as the LM reads it (synth.steer_fn): delta(frame) -> the float32 delta
    [len(sources) * dim] of generated frame `frame` (the constant delta, the released one at its weight, the active
    spans), or None. `offset`: frames already generated before this line's rows (a LACI continuation's kept rows)."""

    def __init__(self, sources, resolved: Resolved, release, offset: int = 0):
        self.sources, self.resolved, self.release, self.offset = tuple(sources), resolved, release, offset

    @property
    def active(self) -> bool:
        r = self.resolved
        return bool(self.sources) and (r.hidden is not None or r.schedule is not None
                                       or (r.released is not None and self.release is not None))

    def delta(self, frame: int):
        r, frame = self.resolved, frame + self.offset
        base = released_delta(r.hidden, r.released if self.release is not None else None, self.release, frame)
        span = schedule_delta(r.schedule, frame)
        return base if span is None else (span if base is None else base + span)
