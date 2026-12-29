"""nodes/tts_lora.py: TTS LoRA's inputs (a voice, the TTS LoRA list, a strength) and its run, which hands the voice to
pipelines/tts_lora.with_lora (its work is tested in tests/unit/pipelines/test_tts_lora.py)."""
from names import Names, refs, seams, spec
from tts_fakes import tts

ln = Names("tts_lora_node", {
    **refs("nodes.tts_lora", "BCVTTSLoRA"),
    **refs("pipelines.tts_lora", "choices"),
    **seams("pipelines.tts_lora", "with_lora"),
})


def test_its_inputs(monkeypatch, tmp_path):
    import tts_fakes

    tts_fakes.install(monkeypatch, tmp_path)
    required = spec("BCVTTSLoRA")["required"]
    assert list(required) == ["voice", "lora", "strength"]
    assert required["voice"][0] == tts.VOICE_TYPE and required["lora"][0] == ln.choices()
    assert {k: required["strength"][1][k] for k in ("default", "min", "max", "step")} == {
        "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}
    assert ln.BCVTTSLoRA.RETURN_TYPES == (tts.VOICE_TYPE,) and ln.BCVTTSLoRA.RETURN_NAMES == ("voice",)


def test_it_adds_its_lora_to_the_voice(monkeypatch):
    seen = []
    monkeypatch.setattr(ln, "with_lora", lambda voice, lora, strength: seen.append((voice, lora, strength)) or "out")
    assert ln.BCVTTSLoRA().apply({"engine": "x"}, "x/a.safetensors", 0.5) == ("out",)
    assert seen == [({"engine": "x"}, "x/a.safetensors", 0.5)]
