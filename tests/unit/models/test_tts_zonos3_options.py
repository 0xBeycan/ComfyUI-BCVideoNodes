"""The ZONOS3-Mini engine's optional settings and its speech edit (models/zonos3/engine.py, line.py), end to end on
the tiny engine of tests/unit/models/test_tts_zonos3.py (its files written in tmp_path, ComfyUI's load faked): what
each setting puts into the line's plan, as Zyphra's request rules put it (Zyphra/ZONOS3-Mini 9d9dfaa, MIT:
tts/plan.py request_rules / build_prompt, speaker_cfg.speaker_cfg_twin, reference/synth.py slerp, tts/stream.py the
decode context; reference/edit.py and tts/edit_runtime.py for an edit, whose layout, fill and splice
test_tts_zonos3_edit.py checks against Zyphra's code). The generation itself (lm.Line) is checked against Zyphra's
loop in test_tts_zonos3_runtime.py; here the plans and the decode are, and every line speaks.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_tts_zonos3_options.py
"""
import json
import math
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

import test_tts_zonos3 as base
from names import Names, refs, seams

eo = Names("zonos3_options", {
    **refs("models.zonos3.engine", "Zonos3Engine", "output_stage", "EDIT_LORA", "TEXT_ROWS", "STEERING", "MAIN_REPO",
           "HOP"),
    **seams("models.zonos3.engine", "encode", "embed"),
    **refs("models.zonos3.line", "slerp", "fade_out"),
    **seams("models.zonos3.line", "generate", "decode_frames"),
    **refs("models.zonos3.steering", "export_bundle", "design_doses"),
    **refs("models.zonos3.adapter", "export_tensors"),
    **seams("models.zonos3.adapter", "attach", "detach"),
    **refs("models.common.tts.lora", "Lora"),
    **refs("models.zonos3.edit", "fill_prompt", "seconds_to_spans"),
    **refs("models.zonos3.text", "text_block", "condition_ids", "START_MARKER", "SPAN_END"),
})

zyphra_attention = base.zyphra_attention
N, TINY_DIM, TINY_SPEAKER = 10, 32, 8


def generator(seed):
    return torch.Generator().manual_seed(seed)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """The tiny engine (every layer global attention), its plans recorded as line.generate gets them."""
    fake = base.engine_fake(monkeypatch, tmp_path, period=1)
    fake.plans = []
    real = eo.generate

    def generate(speaker, plan, settings, seed, max_frames, **kwargs):
        fake.plans.append((plan, settings, seed, max_frames, kwargs))
        return real(speaker, plan, settings, seed, max_frames, **kwargs)

    monkeypatch.setattr(eo, "generate", generate)
    return fake


def main_file(fake, name):
    return fake.files.root / "Zyphra--ZONOS3-Mini" / name


def write(path, tensors, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)


def write_bundle(fake):
    """A tiny steering bundle: a raw set on the tiny speaker embedding, a hidden set on bank source 3."""
    g = generator(1)
    sets = {
        "identity": ({"dim": TINY_SPEAKER, "space": "raw", "directions": {"gender": {"kind": "axis"},
                                                                          "age": {"kind": "axis"}}},
                     {"gender": torch.randn(TINY_SPEAKER, generator=g).numpy(),
                      "age": torch.randn(TINY_SPEAKER, generator=g).numpy()}, None),
        "mood": ({"dim": TINY_DIM, "space": "attnres_source", "source_index": 3,
                  "directions": {"valence": {}, "arousal": {}}},
                 {"valence": torch.randn(TINY_DIM, generator=g).numpy(),
                  "arousal": torch.randn(TINY_DIM, generator=g).numpy()}, None),
    }
    spec = {"name": "tiny", "sets": {}, "timing": {},
            "steer_release": {"onset_seconds": 1.0, "ramp_seconds": 0.4, "hold": 0.35, "exempt": []}}
    tensors, metadata = eo.export_bundle(spec, sets)
    write(main_file(fake, eo.STEERING), tensors, metadata)
    return {f"{name}.{k}": torch.as_tensor(v) for name, (_, vectors, _) in sets.items() for k, v in vectors.items()}


def write_text_rows(fake, symbols=("a", "b", "ʃ")):
    count = 2 + len(symbols)
    extra = {"format": "zonos-text-extra/1", "text_vocab": 8196,
             "phonemes": {"open_id": 8197, "close_id": 8198, "symbols": list(symbols), "open_marker": "\ue000",
                          "close_marker": "\ue001", "inventory_sha256": "x"},
             "start": {"id": 8197 + count, "marker": "\ue002"},
             "pauses": {"ids": [8198 + count + j for j in range(4)], "markers": [chr(0xE003 + j) for j in range(4)],
                        "seconds": [0.2475, 0.495, 0.9899, 1.9799]}}
    rows = torch.randn(143, TINY_DIM, generator=generator(4))  # the release's row count, the tiny width
    extra["phonemes"]["symbols"] = list(symbols) + [chr(0x100 + i) for i in range(143 - 5 - count)]
    extra["start"]["id"] = 8197 + 138
    extra["pauses"]["ids"] = [8197 + 139 + j for j in range(4)]
    write(main_file(fake, eo.TEXT_ROWS), {"rows": rows}, {"text_extra": json.dumps(extra)})
    return rows


def clone(**changes):
    return base.clone(**changes)


def released(**changes):
    return base.released(**changes)


def speak(voice, line=base.LINE, **kwargs):
    return base.speak(voice, line, **kwargs)


def test_a_voice_with_no_option_plans_its_line_as_before(fake):
    speak(clone())
    plan, settings, seed, _, kwargs = fake.plans[0]
    assert plan.cfg == "speaker" and plan.scale == 1.5 and plan.controls is None and not plan.cold
    assert plan.buckets == (10, 10, 30) and seed == 5 and kwargs == {}
    assert settings.min_p == 0.0


def test_studio_sliders_move_the_speaker_row_and_steer_the_rows_as_zyphras_rules(fake):
    vectors = write_bundle(fake)
    voice = clone(design={"gender": 1.5}, controls={"mood.valence": 2.0}, cfg_scale=1.0)
    speak(voice)
    plan = fake.plans[0][0]
    base_embedding = voice["prompt"]["embedding"]
    moved = base_embedding + 1.5 * vectors["identity.gender"]
    want = moved * (torch.linalg.vector_norm(base_embedding) / torch.linalg.vector_norm(moved))
    assert torch.equal(plan.embedding, want)  # resolve_controls' norm-kept move
    assert plan.controls.sources == (3,) and plan.controls.release == (15, 6, 0.35)  # the bundle's steer_release
    assert torch.equal(plan.controls.delta(0), 2.0 * vectors["mood.valence"])  # full dose before the onset


def test_steer_then_hold_releases_the_hidden_controls_after_the_onset(fake):
    vectors = write_bundle(fake)
    speak(clone(controls={"mood.arousal": 1.0}, cfg_scale=1.0))
    controls = fake.plans[0][0].controls
    assert controls.release == (15, 6, 0.35)
    assert torch.equal(controls.delta(3), vectors["mood.arousal"])
    assert torch.equal(controls.delta(40), 0.35 * vectors["mood.arousal"])


def test_raw_controls_need_the_speaker_row(fake):
    write_bundle(fake)
    with pytest.raises(ValueError, match="speaker row"):
        released(design={"age": 1.0})


def test_controls_cfg_runs_an_unsteered_twin_and_never_beside_speaker_cfg(fake):
    write_bundle(fake)
    speak(clone(controls={"mood.valence": 1.0}, cfg_scale=1.0, controls_cfg_scale=2.0))
    plan = fake.plans[0][0]
    assert plan.cfg == "controls" and plan.scale == 2.0
    with pytest.raises(ValueError, match="cannot be combined"):
        speak(clone(controls={"mood.valence": 1.0}, cfg_scale=1.5, controls_cfg_scale=2.0))


def test_the_start_marker_and_pause_markers_read_the_release_text_rows(fake):
    rows = write_text_rows(fake)
    voice = clone(start_immediately=True, cfg_scale=1.0)
    speak(voice, "w7\ue004 w12")
    plan = fake.plans[0][0]
    text = plan.rows[4:, N].tolist()  # after the speaker row and the 3 condition rows
    assert text == [2, 8197 + 3 + 138, 11, 8197 + 3 + 139 + 1, 16, 3]  # BOS, start, w7, the 0.5 s pause, w12, EOS
    assert plan.cold and len(plan.rows) == 4 + 6  # no silence rows: the cold-start delay
    model = base.kept().weights["lm"]
    assert torch.equal(model.text_extra[3:].float(), rows.to(torch.bfloat16).float())


def test_an_explicit_silence_count_wins_over_the_start_markers_default(fake):
    write_text_rows(fake)
    speak(clone(start_immediately=True, silence_frames=2, cfg_scale=1.0))
    plan = fake.plans[0][0]
    assert not plan.cold and bool((plan.rows[-2:, :N] != 4097).any())


def test_a_silence_count_past_the_registrys_maximum_is_refused(fake):
    with pytest.raises(ValueError, match="silence_frames is 0 to 30"):
        speak(clone(silence_frames=31))


def test_loudness_and_fmax_fill_their_condition_rows(fake):
    speak(clone(loudness=-20.0, fmax=16000.0))
    assert fake.plans[0][0].buckets == eo.condition_ids(-20.0, 16000.0, None)


def test_min_p_reaches_the_sampler(fake):
    speak(clone(min_p=0.1))
    assert fake.plans[0][1].min_p == 0.1


def voice_file(fake):
    """The released voice's file with an embedding of the tiny model's width (the base fixture's is the release's)."""
    path = main_file(fake, "voices/Cillian.safetensors")
    state = load_file(str(path))
    if state["embedding"].numel() != TINY_SPEAKER:
        state["embedding"] = torch.randn(TINY_SPEAKER, generator=generator(7))
        write(path, state)
    return state


def test_a_voice_in_embedding_mode_reads_its_stored_embedding(fake):
    voice_file(fake)
    voice = released(speaker_mode="embedding")
    assert voice["prompt"]["codes"] is None
    assert torch.equal(voice["prompt"]["embedding"], voice_file(fake)["embedding"].float())
    speak(voice)
    assert fake.plans[0][0].embedding is not None and fake.plans[0][0].lead == 1


def test_a_clone_in_reference_mode_encodes_its_clip_and_cuts_it_to_the_reference_limit(fake, monkeypatch):
    codes = torch.randint(0, 4096, (40, N), generator=generator(2), dtype=torch.int32)
    seen = []

    def encode(audio, max_seconds, precision):
        seen.append(max_seconds)
        return codes

    monkeypatch.setattr(eo, "encode", encode)
    voice = clone(speaker_mode="reference", reference_seconds=2.0)
    assert voice["prompt"]["embedding"] is None and torch.equal(voice["prompt"]["codes"], codes[:30])
    assert seen == [2.0]
    speak(voice)
    assert fake.plans[0][0].lead == 30 + N - 1  # the delayed prefix and its flushed tail


def test_a_blend_slerps_towards_the_second_voices_embedding(fake):
    other = voice_file(fake)["embedding"].float()
    voice = clone(blend={"speaker": "Cillian — English, Irish, male", "t": 0.25})
    plain = clone()
    assert torch.equal(voice["prompt"]["embedding"], eo.slerp(plain["prompt"]["embedding"], other, 0.25))


def test_slerp_is_zyphras():
    v0, v1 = torch.randn(8, generator=generator(1)), torch.randn(8, generator=generator(2))
    n0, n1 = v0 / (torch.linalg.vector_norm(v0) + 1e-8), v1 / (torch.linalg.vector_norm(v1) + 1e-8)
    omega = torch.acos(torch.clamp(torch.dot(n0, n1), -1.0, 1.0))
    want = (torch.sin(0.7 * omega) / torch.sin(omega)) * v0 + (torch.sin(0.3 * omega) / torch.sin(omega)) * v1
    assert torch.equal(eo.slerp(v0, v1, 0.3), want)
    assert torch.equal(eo.slerp(v0, v0, 0.5), v0)


def test_the_decode_context_decodes_the_reference_tail_first_and_drops_its_samples(fake, monkeypatch):
    seen = []
    real = eo.decode_frames

    def decode_frames(decoder, frames, window, context=None):
        seen.append(context)
        return real(decoder, frames, window, context)

    monkeypatch.setattr(eo, "decode_frames", decode_frames)
    voice = released(decode_context=True, decode_context_frames=5)
    samples, _ = speak(voice)
    assert torch.equal(seen[0], fake.files.codes[-5:].long())
    decoder = base.kept().weights["decoder"]
    frames = torch.randint(0, 4096, (9, N), generator=generator(3))
    context = fake.files.codes[-5:].long()
    with torch.no_grad():
        whole = decoder(torch.cat((context, frames)))
        assert torch.equal(real(decoder, frames, 2000, context), whole[5 * base.HOP:])


def test_headroom_and_fade_shape_the_output(fake, monkeypatch):
    waves = []
    real = eo.decode_frames
    monkeypatch.setattr(eo, "decode_frames", lambda *a, **k: waves.append(real(*a, **k)) or waves[-1])
    shaped, _ = speak(clone(headroom_db=6.0, fade_out_ms=0.5))
    want = eo.fade_out(eo.output_stage(waves[0].float(), 6.0), 44100, 0.5)
    assert torch.equal(shaped, want)
    assert not torch.equal(shaped, eo.output_stage(waves[0].float()))


def test_a_users_lora_adapter_runs_beside_the_model_for_the_line_only(fake, monkeypatch, tmp_path):
    from test_tts_zonos3_runtime import RefConfig, adapter_export

    export = adapter_export(RefConfig(gdn_period=1))
    tensors, metadata = eo.export_tensors(export)
    path = tmp_path / "accent.safetensors"
    write(path, tensors, metadata)
    calls = []
    real_attach, real_detach = eo.attach, eo.detach
    monkeypatch.setattr(eo, "attach", lambda *a, **k: (calls.append("attach"), real_attach(*a, **k)))
    monkeypatch.setattr(eo, "detach", lambda *a, **k: (calls.append("detach"), real_detach(*a, **k)))
    voice = {**clone(), "loras": (eo.Lora("accent.safetensors", str(path), 0.5),)}  # a TTS LoRA node's
    eo.Zonos3Engine().lora(voice)  # attached once at the node, its shapes checked
    calls.clear()
    adapted, _ = speak(voice)
    plain, _ = speak(clone())
    assert calls[:2] == ["attach", "detach"]
    assert base.kept().weights["lm"].adapter is None
    assert not torch.equal(adapted[:len(plain)], plain[:len(adapted)])


# --- speech editing ---------------------------------------------------------------------------------------------

def write_edit_lora(fake):
    from test_tts_zonos3_runtime import RefConfig, adapter_export, grown_rows

    c = RefConfig(gdn_period=1)
    grown = grown_rows(c)
    with torch.no_grad():  # the span-end row likely enough that a fill ends within the test's cap
        grown["rows"]["multi_output.weight"][0] = fake.files.lm.multi_output.weight.view(N, 4098, -1)[0, 4096].float()
    tensors, metadata = eo.export_tensors(adapter_export(c, grown=grown))
    write(main_file(fake, eo.EDIT_LORA), tensors, metadata)


def edit_codes(frames=45):
    return torch.randint(0, 4096, (frames, N), generator=generator(6), dtype=torch.int32)


@pytest.fixture
def editing(fake, monkeypatch):
    write_edit_lora(fake)
    fake.codes = edit_codes()
    monkeypatch.setattr(eo, "encode", lambda audio, max_seconds, precision: fake.codes)
    return fake


def edit(voice, **request):
    return eo.Zonos3Engine().edit(voice, base.clip(3.0), request.pop("target", "w1 w2 w3"), "en", 9, **request)


def test_an_edit_regenerates_its_regions_on_the_edit_adapter_and_splices_them(editing):
    voice = clone(cfg_scale=1.0)
    takes = edit(voice, spans=[(0.5, 0.9), (2.0, 2.4)], max_span_seconds=2.0)
    assert len(takes) == 1
    take = takes[0]
    spans = eo.seconds_to_spans([(0.5, 0.9), (2.0, 2.4)], 45, 15.0)
    assert take.spans == spans and take.regions == [(s / 15, (s + n) / 15) for s, n in spans]
    fills = [round(seconds * 15) for seconds in take.fill_seconds]
    assert len(take.samples) == (45 + sum(fills) - sum(n for _, n in spans)) * base.HOP
    first, second = editing.plans[-2:]
    for (plan, _, seed, cap, kwargs), region in zip((first, second), range(2)):
        assert kwargs["stop"] == eo.SPAN_END and plan.cold and seed == 9 and cap == 30 + N + 1
        assert kwargs["min_frames"] == min(int(0.7 * spans[region][1]), 30)
    head = 4  # the clip's speaker row and the 3 condition rows
    assert torch.equal(first[0].rows[head:], eo.fill_prompt(eo.text_block([2, 5, 6, 7, 3]), editing.codes.long(),
                                                             spans, []))
    assert base.kept().weights["lm"].adapter is None  # the adapter is off once the edit is done


def test_an_edit_by_words_diffs_the_transcripts_and_picks_by_word_index(editing):
    words = [{"word": w, "start": 0.2 + 0.5 * i, "end": 0.6 + 0.5 * i} for i, w in enumerate(["w1", "w2", "w3"])]
    voice = clone(cfg_scale=1.0)
    diffed = edit(voice, target="w1 w9 w3", words=words, original_text="w1 w2 w3", max_span_seconds=2.0)[0]
    picked = edit(voice, target="w1 w9 w3", words=words, picks=[(1, 1)], max_span_seconds=2.0)[0]
    # the changed word w2 (0.7-1.1 s) widened by the 0.08 s margin, rounded outwards (diff_spans, seconds_to_spans)
    span = (math.floor((0.7 - 0.08) * 15), math.ceil((1.1 + 0.08) * 15) - math.floor((0.7 - 0.08) * 15))
    assert diffed.spans == picked.spans == [span]
    assert diffed.expected_seconds == [span[1] / 15]  # w9 is as long as w2


def test_an_edit_takes_several_seeds_and_refuses_markers_and_long_clips_without_words(editing):
    voice = clone(cfg_scale=1.0)
    takes = edit(voice, spans=[(0.5, 0.9)], takes=2, max_span_seconds=2.0)
    assert [t.seed for t in takes] == [9, 10]
    with pytest.raises(ValueError, match="markers"):
        edit(voice, target="\ue002w1", spans=[(0.5, 0.9)])
    editing.codes = edit_codes(300)  # 20 s: windows need the words
    with pytest.raises(ValueError, match="word-snapped windows"):
        edit(voice, spans=[(0.5, 0.9)])


# --- the process's float32 precision ----------------------------------------------------------------------------

def test_a_voice_its_lines_and_an_edit_compute_at_torchs_default_precision_whatever_ran_before(editing, monkeypatch):
    """Another node turning TF32 on for every CUDA matmul (speechbrain's allow_tf32 quirk when it is imported: the
    pod's speaker-similarity check, in the process before some arms and not others) changes nothing of a voice, a line,
    an edit or a LoRA load: the encoders, the generation, the decode and the model's load run with it off, and the
    process's switch is on again after."""
    seen = []
    engine_module = sys.modules[eo.Zonos3Engine.__module__]
    for owner, name in [(eo, "encode"), (eo, "embed"), (eo, "generate"), (eo, "decode_frames"),
                        (engine_module, "_model")]:
        real = getattr(owner, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, torch.backends.cuda.matmul.allow_tf32))
            return _real(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)
    before = torch.backends.cuda.matmul.allow_tf32  # monkeypatch cannot undo a cuBLASModule setting
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        voice = clone(speaker_mode="reference", cfg_scale=1.0)
        speak(voice)
        edit(voice, spans=[(0.5, 0.9)], max_span_seconds=2.0)
        lora_calls = len(seen)
        eo.Zonos3Engine().lora({**voice, "loras": ()})
        assert torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before
    assert [name for name, _ in seen[lora_calls:]] == ["_model"]  # the LoRA load's
    assert {name for name, _ in seen} == {"encode", "embed", "generate", "decode_frames", "_model"}
    assert [name for name, tf32 in seen if tf32] == []
