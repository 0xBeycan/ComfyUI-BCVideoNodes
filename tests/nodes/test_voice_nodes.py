"""nodes/voice.py: the voice nodes' surfaces (widgets from the pipelines' configs, the inputs each node
takes) and what each passes to its pipeline; nodes/full_clear.py drops the voice models too."""
import types

import pytest

from voice_fakes import voice

torch = pytest.importorskip("torch")


def test_convert_surface_and_call(monkeypatch):
    spec = voice.BCVRVCConvert.INPUT_TYPES()
    required = spec["required"]
    assert required["rvc_model"][0] == voice.RVC_MODEL_TYPE
    assert required["f0_method"][0] == ["rmvpe", "harvest", "pm"] and required["f0_method"][1]["default"] == "rmvpe"
    defaults = {name: required[name][1]["default"] for name in ("pitch_shift", "index_rate", "protect", "rms_mix_rate",
                                                                "out_sample_rate", "speaker_id", "unvoiced_f0", "seed")}
    assert defaults == {"pitch_shift": 0, "index_rate": 0.75, "protect": 0.33, "rms_mix_rate": 0.25, "out_sample_rate": 0,
                        "speaker_id": 0, "unvoiced_f0": "interpolate", "seed": 0}
    assert set(spec["optional"]) == {"speech", "audio"} and spec["optional"]["speech"][0] == "BCV_SPEECH"
    seen = {}

    def convert_speech(model, config, speech=None, audio=None):
        seen.update(model=model, config=config, speech=speech, audio=audio)
        return "speech", "audio"

    monkeypatch.setattr(voice, "convert_speech", convert_speech)
    values = {name: options[1]["default"] for name, options in required.items() if name != "rvc_model"}
    values["pitch_shift"] = 12
    out = voice.BCVRVCConvert().convert(rvc_model="model", audio="clip", **values)
    assert out == ("speech", "audio")
    assert seen["config"].pitch_shift == 12 and seen["audio"] == "clip" and seen["speech"] is None


def test_loader(monkeypatch):
    monkeypatch.setattr(voice, "voice_files", lambda: ["a.pth", "b/b.pth"])
    monkeypatch.setattr(voice, "index_files", lambda: ["b/added_b.index"])
    spec = voice.BCVRVCLoader.INPUT_TYPES()["required"]
    assert spec["model"][0] == ["a.pth", "b/b.pth"] and spec["index"][0] == ["none", "b/added_b.index"]
    monkeypatch.setattr(voice, "voice_path", lambda name: "/models/rvc/" + name)
    loaded = []

    def load_voice(path, index=None):
        loaded.append((path, index))
        return types.SimpleNamespace(version="v2", f0=True, sample_rate=40000, speakers=109)

    monkeypatch.setattr(voice, "load_voice", load_voice)
    (handle,) = voice.BCVRVCLoader().load("b/b.pth", "b/added_b.index")
    assert loaded == [("/models/rvc/b/b.pth", "/models/rvc/b/added_b.index")]
    assert handle == {"name": "b/b.pth", "path": "/models/rvc/b/b.pth", "index": "b/added_b.index",
                      "index_path": "/models/rvc/b/added_b.index", "version": "v2", "f0": True, "sample_rate": 40000,
                      "speakers": 109}
    assert set(handle) == set(voice.RVCModel.__annotations__)
    (handle,) = voice.BCVRVCLoader().load("a.pth", "none")
    assert handle["index"] is None and handle["index_path"] is None


def test_training_nodes(monkeypatch):
    prep = voice.BCVRVCDatasetPrep.INPUT_TYPES()
    assert prep["required"]["sample_rate"][1]["default"] == "40k" and prep["required"]["slice_seconds"][1]["default"] == 3.7
    train = voice.BCVRVCTrain.INPUT_TYPES()["required"]
    assert {k: train[k][1]["default"] for k in ("epochs", "batch_size", "save_every", "cache_in_gpu", "fp16", "resume")} == \
        {"epochs": 300, "batch_size": 8, "save_every": 25, "cache_in_gpu": True, "fp16": True, "resume": True}
    assert voice.BCVRVCTrain.OUTPUT_NODE is True
    monkeypatch.setattr(voice, "prepare_dataset", lambda name, config, folder="", audio=None, speech=None:
                        (name, config.sample_rate, folder, audio, speech))
    values = {k: v[1]["default"] for k, v in prep["required"].items() if k not in ("name", "folder")}
    assert voice.BCVRVCDatasetPrep().prepare("v", "/data", speech="s", **values) == (("v", "40k", "/data", None, "s"),)
    monkeypatch.setattr(voice, "train_voice", lambda dataset, config: (dataset, config.epochs))
    values = {k: v[1]["default"] for k, v in train.items() if k != "dataset"}
    assert voice.BCVRVCTrain().train("ds", **values) == (("ds", 300),)


def test_separate_speech_node(monkeypatch):
    spec = voice.BCVSeparateSpeech.INPUT_TYPES()["required"]
    assert spec["separator"][0] == ["mel_band_roformer_kim", "htdemucs_ft"]
    assert spec["separator"][1]["default"] == "mel_band_roformer_kim" and spec["overlap"][1]["default"] == 2
    monkeypatch.setattr(voice, "separate_speech", lambda audio, separator, overlap: (audio, separator, overlap))
    assert voice.BCVSeparateSpeech().separate("a", "htdemucs_ft", 3) == ("a", "htdemucs_ft", 3)


def test_full_clear_drops_the_voice_models(monkeypatch):
    rvc = voice.rvc_loaded
    net = torch.nn.Linear(10, 1, bias=False)
    monkeypatch.setitem(rvc, "voices", {("/m/v.pth", None): types.SimpleNamespace(net=net)})
    monkeypatch.setitem(rvc, "hubert", (torch.nn.Linear(5, 1, bias=False), None))
    monkeypatch.setitem(rvc, "rmvpe", (torch.nn.Linear(2, 1, bias=False), None, None))
    monkeypatch.setitem(voice.roformer_loaded, "model", torch.nn.Linear(3, 1, bias=False))
    monkeypatch.setitem(voice.demucs_loaded, "model", torch.nn.Linear(4, 1, bias=False))
    dropped = voice.drop_cached_models()
    assert {k: dropped[k] for k in ("v.pth", "hubert_base", "rmvpe.pt", "MelBandRoformer.ckpt", "htdemucs_ft")} == \
        {"v.pth": 40, "hubert_base": 20, "rmvpe.pt": 8, "MelBandRoformer.ckpt": 12, "htdemucs_ft": 16}
    assert rvc["voices"] == {} and rvc["hubert"] is None and voice.roformer_loaded["model"] is None
    assert voice.drop_cached_models() == {}
