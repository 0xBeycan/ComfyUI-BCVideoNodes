"""nodes/voice.py: the voice nodes' surfaces (widgets from the pipelines' configs, the inputs each node
takes) and what each passes to its pipeline; nodes/full_clear.py drops the voice models too."""
import types

import pytest

from voice_fakes import voice

torch = pytest.importorskip("torch")


def test_convert_surface_and_call(monkeypatch):
    spec = voice.BCVRVCConvert.INPUT_TYPES()
    required = spec["required"]
    assert list(required)[:2] == ["speech", "rvc_model"] and set(spec) == {"required"}
    assert required["speech"][0] == "BCV_SPEECH" and required["rvc_model"][0] == voice.RVC_MODEL_TYPE
    assert "Speech Segments" in required["speech"][1]["tooltip"] and "vocals" in required["speech"][1]["tooltip"]
    assert "f0_method" not in required  # the pitch is RMVPE's alone
    defaults = {name: required[name][1]["default"] for name in ("pitch_shift", "index_rate", "protect", "rms_mix_rate",
                                                                "out_sample_rate", "speaker_id", "unvoiced_f0", "seed")}
    assert defaults == {"pitch_shift": 0, "index_rate": 0.75, "protect": 0.33, "rms_mix_rate": 0.25, "out_sample_rate": -1,
                        "speaker_id": 0, "unvoiced_f0": "interpolate", "seed": 0}
    assert voice.BCVRVCConvert.RETURN_TYPES == ("BCV_SPEECH", "AUDIO")
    seen = {}

    def convert_speech(model, config, speech):
        seen.update(model=model, config=config, speech=speech)
        return "speech", "audio"

    monkeypatch.setattr(voice, "convert_speech", convert_speech)
    values = {name: options[1]["default"] for name, options in required.items() if name not in ("speech", "rvc_model")}
    values["pitch_shift"] = 12
    out = voice.BCVRVCConvert().convert(speech="speech in", rvc_model="model", **values)
    assert out == ("speech", "audio")
    assert seen["model"] == "model" and seen["speech"] == "speech in" and seen["config"].pitch_shift == 12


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
    assert list(prep["required"])[:2] == ["name", "folder"] and prep["required"]["folder"][0] == "STRING"
    assert list(prep["optional"]) == ["speech"] and prep["optional"]["speech"][0] == "BCV_SPEECH"
    assert "dataset_path" in prep["required"]["folder"][1]["tooltip"]
    assert "Speech Segments" in prep["optional"]["speech"][1]["tooltip"]
    assert prep["required"]["sample_rate"][1]["default"] == "40k" and prep["required"]["slice_seconds"][1]["default"] == 3.7
    train = voice.BCVRVCTrain.INPUT_TYPES()["required"]
    assert {k: train[k][1]["default"] for k in ("epochs", "batch_size", "save_every", "cache_in_gpu", "fp16", "resume")} == \
        {"epochs": 300, "batch_size": 8, "save_every": 25, "cache_in_gpu": True, "fp16": True, "resume": True}
    assert voice.BCVRVCTrain.OUTPUT_NODE is True
    monkeypatch.setattr(voice, "prepare_dataset", lambda name, config, folder="", speech=None:
                        (name, config.sample_rate, folder, speech))
    values = {k: v[1]["default"] for k, v in prep["required"].items() if k not in ("name", "folder")}
    assert voice.BCVRVCDatasetPrep().prepare("v", "/data", speech="s", **values) == (("v", "40k", "/data", "s"),)
    assert voice.BCVRVCDatasetPrep().prepare("v", "/data", **values) == (("v", "40k", "/data", None),)
    monkeypatch.setattr(voice, "train_voice", lambda dataset, config: (dataset, config.epochs))
    values = {k: v[1]["default"] for k, v in train.items() if k != "dataset"}
    assert voice.BCVRVCTrain().train("ds", **values) == (("ds", 300),)


def test_separate_audio_node(monkeypatch):
    cls = voice.BCVSeparateAudio
    spec = cls.INPUT_TYPES()["required"]
    assert list(spec) == ["audio", "separator", "overlap"] and spec["audio"][0] == "AUDIO"
    assert spec["separator"][0] == ["mel_band_roformer_kim", "htdemucs_ft"]
    assert spec["separator"][1]["default"] == "mel_band_roformer_kim" and spec["overlap"][1]["default"] == 2
    assert cls.RETURN_TYPES == ("AUDIO", "AUDIO") and cls.RETURN_NAMES == ("vocals", "background")
    monkeypatch.setattr(voice, "separate_audio", lambda audio, separator, overlap: (audio, separator, overlap))
    assert cls().separate("a", "htdemucs_ft", 3) == ("a", "htdemucs_ft", 3)


def test_seedvc_convert_surface_and_call(monkeypatch):
    """Seed-VC Convert: source and reference AUDIO, upstream inference.py's defaults, the call's settings handed to the
    engine, its 22.05 kHz mono samples returned as an AUDIO."""
    cls = voice.BCVSeedVCConvert
    spec = cls.INPUT_TYPES()
    required = spec["required"]
    assert set(spec) == {"required"} and list(required) == ["source", "reference", "diffusion_steps", "length_adjust",
                                                            "inference_cfg_rate", "seed"]
    assert required["source"][0] == "AUDIO" and required["reference"][0] == "AUDIO"
    defaults = {name: options[1]["default"] for name, options in list(required.items())[2:]}
    engine = voice.seedvc_engine
    assert defaults == {"diffusion_steps": engine.STEPS, "length_adjust": engine.LENGTH_ADJUST,
                        "inference_cfg_rate": engine.CFG_RATE, "seed": 0}
    assert (engine.STEPS, engine.LENGTH_ADJUST, engine.CFG_RATE) == (30, 1.0, 0.7)
    assert cls.RETURN_TYPES == ("AUDIO",) and cls.RETURN_NAMES == ("audio",) and "GPL-3.0" in cls.DESCRIPTION
    seen = []

    def convert(source, reference, steps, length_adjust, cfg_rate, seed):
        seen.append((source["sample_rate"], reference["sample_rate"], steps, length_adjust, cfg_rate, seed))
        return torch.zeros(300), 22050

    monkeypatch.setattr(voice, "seedvc_convert", convert)
    clip = {"waveform": torch.zeros(1, 2, 100), "sample_rate": 24000}
    (audio,) = cls().convert(clip, dict(clip, sample_rate=44100), diffusion_steps=10, length_adjust=1.2,
                             inference_cfg_rate=0.0, seed=4)
    assert seen == [(24000, 44100, 10, 1.2, 0.0, 4)]
    assert audio["sample_rate"] == 22050 and audio["waveform"].shape == (1, 1, 300)


def test_full_clear_drops_the_voice_models():
    def held(value):
        return lambda _: value

    net = torch.nn.Linear(10, 1, bias=False)
    voice.center.load(f"{voice.VOICE_FAMILY}:/m/v.safetensors|:1:2|", "/m/v.safetensors",
                      held(types.SimpleNamespace(net=net)))
    voice.center.load(voice.CONTENTVEC_KIND, "/m/hubert_base", held((torch.nn.Linear(5, 1, bias=False), None)))
    voice.center.load(voice.RMVPE_KIND, "/m/rmvpe_fp16.safetensors",
                      held((torch.nn.Linear(2, 1, bias=False), None, None)))
    voice.center.load(voice.roformer_kind, "/m/MelBandRoformer_fp32.safetensors",
                      held((torch.nn.Linear(3, 1, bias=False), None)))
    voice.center.load(voice.demucs_kind, "/m/htdemucs_ft/04573f0d_fp16.safetensors",
                      held((torch.nn.Linear(4, 1, bias=False), None)))
    dropped = voice.drop_cached_models()
    names = ("v.safetensors", "hubert_base", "rmvpe_fp16.safetensors", "MelBandRoformer_fp32.safetensors",
             "04573f0d_fp16.safetensors")
    assert {k: dropped[k] for k in names} == dict(zip(names, (40, 20, 8, 12, 16)))
    assert voice.drop_cached_models() == {}
