"""pipelines/speech_gate.py and Speech Gate (nodes/voice.py) on seeded synthetic lines and a CAMPPlus of random weights
(the real architecture, written to a file where the engines fetch it): each gate drops what it measures and nothing else,
the similarity is the cosine of CAMPPlus' embeddings computed here on the same weights, the loudness the RMS level
written out here, the CER read from Speech QA's metrics by line_id; an off gate drops nothing; the kept lines' samples
and entries pass untouched, the dropped lines' samples are silenced, and RVC Dataset Prep reads the output's lines.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/pipelines/test_speech_gate.py
"""
import json
import math

import pytest

import tts_fakes
from voice_fakes import voice

torch = pytest.importorskip("torch")
comfy_ops = pytest.importorskip("comfy.ops")

RATE = 16000  # CAMPPlus' rate: no resampling between the lines and what the test embeds
GAP = 0.25


def talker(seconds, pitch, seed, gain=1.0):
    """A voiced-sounding clip of one synthetic 'speaker': harmonics of `pitch` with a slow vibrato and a little noise."""
    t = torch.arange(round(seconds * RATE), dtype=torch.float32) / RATE
    noise = torch.randn(t.numel(), generator=torch.Generator().manual_seed(seed))
    phase = 2 * math.pi * pitch * t + 3 * torch.sin(2 * math.pi * 3 * t)
    wave = 0.3 * torch.sin(phase) + 0.15 * torch.sin(2 * phase + 1) + 0.1 * torch.sign(torch.sin(3 * phase))
    return gain * (wave + 0.02 * noise).clamp(-1, 1)


REFERENCE = talker(2.0, 140, 1)
# the lines' clips: the reference's voice (its own first second), another speaker, the reference's voice near silence
SAME, OTHER, QUIET = REFERENCE[:RATE], talker(1.0, 230, 7), talker(1.0, 140, 3, gain=0.001)


def speech_of(clips, texts=None):
    """BCV_SPEECH of `clips` one after the other, GAP seconds of low noise before each and after the last: line i at
    its clip's samples."""
    gap = 0.001 * torch.randn(round(GAP * RATE), generator=torch.Generator().manual_seed(99))
    parts, lines, at = [gap], [], gap.numel()
    for i, clip in enumerate(clips):
        lines.append({"line_id": 10 + i, "speaker": "subject_a", "lang": "en", "text": (texts or {}).get(i, f"line {i}"),
                      "start_s": at / RATE, "end_s": (at + clip.numel()) / RATE})
        parts += [clip, gap]
        at += clip.numel() + gap.numel()
    return {"audio": {"waveform": torch.cat(parts).view(1, 1, -1), "sample_rate": RATE}, "lines": lines}


def clip_of(speech, line):
    return speech["audio"]["waveform"][0, 0, round(line["start_s"] * RATE):round(line["end_s"] * RATE)]


def off(**changes):
    """A config with every gate off, then `changes`."""
    values = {"min_similarity": voice.SIMILARITY_OFF, "max_cer": voice.CER_OFF, "min_loudness_db": voice.LOUDNESS_OFF,
              "min_duration_s": voice.DURATION_OFF}
    return voice.SpeechGateConfig(**{**values, **changes})


def qa_metrics(speech, cers):
    """Speech QA's metrics of `speech` as its JSON holds them (the keys Speech Gate reads among its own), line i's CER
    cers[i] (None: not scored) and its WER twice it."""
    rows = [{"line_id": line["line_id"], "speaker": line["speaker"], "lang": line["lang"], "engine": "qwen3-asr",
             "start_s": line["start_s"], "end_s": line["end_s"], "reference": line["text"], "transcript": line["text"],
             "cer": cer, "wer": None if cer is None else 2 * cer}
            for line, cer in zip(speech["lines"], cers)]
    return json.dumps({"engine": "auto", "word_timestamps": False, "overall": {}, "lines": rows}, indent=1)


def gate(speech, config, reference=None, metrics=None):
    gated, report, record = voice.speech_gate(speech, config, reference, metrics)
    return gated, report, json.loads(record)


@pytest.fixture
def campplus(monkeypatch, tmp_path):
    """A CAMPPlus of seeded random weights, its file where the engines fetch it (tests/tts_fakes.py: ComfyUI's load
    recorded, the engines' cache empty); the module itself, for the expected embeddings."""
    from safetensors.torch import save_file

    fake = tts_fakes.install(monkeypatch, tmp_path)
    net = voice.campplus.CAMPPlus(comfy_ops.disable_weight_init)
    generator = torch.Generator().manual_seed(5)
    # each kernel N(0, 1 / fan-in), the batch norms' scales 1 and shifts 0: small uniform weights embed every clip
    # alike (cosine 1 to 7 digits), these keep two voices apart
    with torch.no_grad():
        for name, tensor in net.named_parameters():
            if tensor.dim() > 1:
                tensor.copy_(torch.randn(tensor.shape, generator=generator) / math.sqrt(tensor[0].numel()))
            else:
                tensor.fill_(1.0 if name.endswith("weight") else 0.0)
    folder = tmp_path / "campplus"
    folder.mkdir()
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(folder / voice.campplus.FILE))
    fake.fetches = []

    def fetch(engine, repo, files):
        fake.fetches.append((engine, repo, tuple(files)))
        return str(folder)

    monkeypatch.setattr(voice, "fetch", fetch)
    net.eval()
    net.fake = fake
    return net


def cosine(net, clip, reference):
    with torch.inference_mode():
        a, b = voice.campplus.style(net, clip)[0], voice.campplus.style(net, reference)[0]
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def test_a_quiet_line_is_dropped_by_the_loudness_gate():
    speech = speech_of([SAME, QUIET, OTHER])
    gated, report, record = gate(speech, off(min_loudness_db=-50.0))
    expected = [10 * math.log10(clip.double().square().mean().item()) for clip in (SAME, QUIET, OTHER)]
    assert [row["loudness_db"] for row in record["lines"]] == pytest.approx(expected)
    assert expected[1] < -50 < min(expected[0], expected[2])
    assert [row["kept"] for row in record["lines"]] == [True, False, True]
    assert record["lines"][1]["reasons"] == [f"loudness {expected[1]:.1f} dBFS < -50 dBFS"]
    assert [line["line_id"] for line in gated["lines"]] == [10, 12]
    assert record["overall"] == {"lines": 3, "kept": 2, "dropped": 1, "kept_s": 2.0, "dropped_s": 1.0}
    assert "line 11 " in report and "DROPPED" in report and "dropped: loudness" in report


def test_a_silent_line_has_no_level_and_is_dropped_while_the_gate_is_on():
    speech = speech_of([SAME, torch.zeros(RATE)])
    _, _, record = gate(speech, off(min_loudness_db=-119.0))
    assert record["lines"][1]["loudness_db"] is None and record["lines"][1]["reasons"] == ["silent"]


def test_a_line_shorter_than_the_minimum_is_dropped():
    speech = speech_of([SAME, SAME[:RATE // 5]])
    _, _, record = gate(speech, off(min_duration_s=0.5))
    assert [row["duration_s"] for row in record["lines"]] == [1.0, 0.2]
    assert record["lines"][1]["reasons"] == ["duration 0.200 s < 0.5 s"]


def test_a_line_of_another_speaker_is_dropped_by_the_similarity_gate(campplus):
    speech = speech_of([SAME, OTHER])
    reference = {"waveform": REFERENCE.view(1, 1, -1), "sample_rate": RATE}
    same, other = cosine(campplus, SAME, REFERENCE), cosine(campplus, OTHER, REFERENCE)
    assert same > other
    threshold = round((same + other) / 2, 4)
    gated, _, record = gate(speech, off(min_similarity=threshold), reference)
    assert [row["similarity"] for row in record["lines"]] == pytest.approx([same, other], abs=1e-6)
    assert [row["kept"] for row in record["lines"]] == [True, False]
    assert record["lines"][1]["reasons"] == [f"similarity {other:.3f} < {threshold:g}"]
    assert [line["line_id"] for line in gated["lines"]] == [10]
    assert campplus.fake.fetches == [("indextts2", "funasr/campplus", (voice.campplus.FILE,))]
    assert campplus.fake.loads == [voice.speaker.LABEL]


def test_a_line_too_short_to_embed_has_no_similarity_and_is_dropped_while_the_gate_is_on(campplus):
    speech = speech_of([SAME, SAME[:voice.speaker.MIN_SAMPLES - 1]])
    reference = {"waveform": REFERENCE.view(1, 1, -1), "sample_rate": RATE}
    _, _, record = gate(speech, off(min_similarity=0.01), reference)
    assert record["lines"][1]["similarity"] is None
    assert record["lines"][1]["reasons"] == ["too short for a speaker embedding"]


def test_a_line_over_the_cer_limit_is_dropped_with_the_metrics():
    speech = speech_of([SAME, OTHER, SAME])
    gated, _, record = gate(speech, off(max_cer=0.1), metrics=qa_metrics(speech, [0.05, 0.25, None]))
    assert [(row["cer"], row["wer"]) for row in record["lines"]] == [(0.05, 0.1), (0.25, 0.5), (None, None)]
    assert [row["reasons"] for row in record["lines"]] == [
        [], ["CER 25.00% > 10%"], ["no CER (Speech QA had no reference text for it)"]]
    assert [line["line_id"] for line in gated["lines"]] == [10]


def test_disabled_gates_drop_nothing_and_still_measure(campplus):
    speech = speech_of([SAME, QUIET, OTHER, SAME[:RATE // 10], torch.zeros(RATE)])
    reference = {"waveform": REFERENCE.view(1, 1, -1), "sample_rate": RATE}
    metrics = qa_metrics(speech, [0.0, 3.0, 0.5, None, 1.0])
    gated, _, record = gate(speech, off(), reference, metrics)
    assert all(row["kept"] and row["reasons"] == [] for row in record["lines"])
    assert gated["lines"] == speech["lines"] and gated["audio"] is speech["audio"]
    assert record["gates"] == {"min_similarity": None, "max_cer": None, "min_loudness_db": None, "min_duration_s": None}
    assert record["lines"][2]["similarity"] == pytest.approx(cosine(campplus, OTHER, REFERENCE), abs=1e-6)
    assert record["lines"][1]["cer"] == 3.0


def test_kept_lines_keep_their_samples_bit_for_bit_and_dropped_ones_are_silenced():
    speech = speech_of([SAME, QUIET, OTHER])
    before = speech["audio"]["waveform"].clone()
    gated, _, _ = gate(speech, off(min_loudness_db=-50.0))
    out, line = gated["audio"]["waveform"], speech["lines"][1]
    assert torch.equal(speech["audio"]["waveform"], before)  # the input is not written
    assert out.shape == before.shape and gated["audio"]["sample_rate"] == RATE
    start, end = round(line["start_s"] * RATE), round(line["end_s"] * RATE)
    assert torch.equal(out[..., :start], before[..., :start]) and torch.equal(out[..., end:], before[..., end:])
    assert not out[..., start:end].any()
    assert gated["lines"] == [speech["lines"][0], speech["lines"][2]]
    assert gated["lines"][0] is not speech["lines"][0]


def test_the_gated_speech_plugs_into_the_dataset_preps_line_reading():
    speech = speech_of([SAME, QUIET, OTHER])
    gated, _, _ = gate(speech, off(min_loudness_db=-50.0))
    sources = voice.speech_sources(gated)
    assert [key for key, _ in sources] == ["s10b0", "s12b0"]
    for (_, source), line in zip(sources, (speech["lines"][0], speech["lines"][2])):
        assert source["sample_rate"] == RATE and torch.equal(source["waveform"][0, 0], clip_of(speech, line))


def test_a_speech_without_lines_is_refused():
    speech = speech_of([SAME])
    speech["lines"] = []
    with pytest.raises(ValueError, match="The speech has no lines: nothing to gate"):
        voice.speech_gate(speech, off())


def test_a_gate_without_its_input_is_refused_before_anything_runs():
    speech = speech_of([SAME])
    with pytest.raises(ValueError, match="min_similarity is 0.5 but reference_audio is not connected"):
        voice.speech_gate(speech, off(min_similarity=0.5))
    with pytest.raises(ValueError, match="max_cer is 0.1 but metrics is not connected"):
        voice.speech_gate(speech, off(max_cer=0.1))


def test_metrics_of_another_speech_or_not_speech_qas_are_refused():
    speech = speech_of([SAME, OTHER])
    other = speech_of([OTHER, SAME[:RATE // 2]])
    with pytest.raises(ValueError, match="times differently line 11"):
        voice.speech_gate(speech, off(), metrics=qa_metrics(other, [0.0, 0.0]))
    with pytest.raises(ValueError, match="has no line 11"):
        voice.speech_gate(speech, off(), metrics=qa_metrics(speech_of([SAME]), [0.0]))
    with pytest.raises(ValueError, match="metrics takes Speech QA's metrics output"):
        voice.speech_gate(speech, off(), metrics="not json")


def test_an_interrupt_stops_it_between_lines(campplus):
    import comfy.model_management as mm

    speech = speech_of([SAME, OTHER])
    reference = {"waveform": REFERENCE.view(1, 1, -1), "sample_rate": RATE}
    mm.interrupt_current_processing(True)
    try:
        with pytest.raises(mm.InterruptProcessingException):
            voice.speech_gate(speech, off(), reference)
    finally:
        mm.interrupt_current_processing(False)


def test_the_node_takes_the_widgets_and_the_optional_inputs():
    node = voice.BCVSpeechGate
    types = node.INPUT_TYPES()
    assert list(types["required"]) == ["speech", "min_similarity", "max_cer", "min_loudness_db", "min_duration_s"]
    assert list(types["optional"]) == ["reference_audio", "metrics"]
    assert {name: spec[1]["default"] for name, spec in types["required"].items() if name != "speech"} == {
        "min_similarity": 0.0, "max_cer": 0.0, "min_loudness_db": -50.0, "min_duration_s": 0.5}
    speech = speech_of([SAME, QUIET])
    gated, report, record = node().gate(speech, min_similarity=0.0, max_cer=0.0, min_loudness_db=-50.0,
                                        min_duration_s=0.5)
    assert [line["line_id"] for line in gated["lines"]] == [10]
    assert report.startswith("Speech Gate: 1 of 2 line(s) kept") and json.loads(record)["overall"]["kept"] == 1
