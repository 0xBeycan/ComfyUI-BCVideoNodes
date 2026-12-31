"""The V2A nodes: HunyuanVideo-Foley Loader (the files it lists from models/foley, the loader it calls),
HunyuanVideo-Foley and LTX Foley (their widgets and defaults, the clock's out_fps replacing the fps
widget, the config handed to the pipeline), their category and outputs."""
import dataclasses
import os
import types

import pytest
import torch

from names import spec
from v2a_fakes import v2a


def defaults(node_id, section="required"):
    return {name: options[1].get("default") for name, options in spec(node_id)[section].items()
            if len(options) > 1 and isinstance(options[1], dict)}


def test_hunyuan_foley_widgets():
    required, optional = spec("BCVHunyuanFoley")["required"], spec("BCVHunyuanFoley")["optional"]
    assert list(required) == ["hunyuan_foley", "images", "fps", "prompt", "negative_prompt", "steps", "cfg",
                              "window_seconds", "crossfade_seconds", "mouth_mask_mode", "mouth_blur_sigma", "seed"]
    assert list(optional) == ["clock", "mouth_mask"]
    assert required["hunyuan_foley"][0] == v2a.HUNYUAN_FOLEY_TYPE and optional["clock"][0] == v2a.CLOCK_TYPE
    assert optional["mouth_mask"][0] == "MASK" and required["mouth_mask_mode"][0] == ["fill", "blur"]
    values = defaults("BCVHunyuanFoley")
    assert {key: values[key] for key in ("fps", "negative_prompt", "steps", "cfg", "window_seconds",
                                         "crossfade_seconds", "mouth_mask_mode")} == {
        "fps": 30.0, "negative_prompt": "noisy, harsh", "steps": 50, "cfg": 4.5, "window_seconds": 15.0,
        "crossfade_seconds": 1.0, "mouth_mask_mode": "fill"}
    assert required["window_seconds"][1]["max"] == 15.0
    assert required["steps"][1] == {"default": 50, "min": 1, "max": 200, "step": 1, "tooltip": "Euler steps (reference: 50)."}
    assert all(options[1].get("tooltip") for options in required.values() if len(options) > 1)


def test_ltx_foley_widgets():
    required = spec("BCVLTXFoley")["required"]
    assert list(required) == ["model", "clip", "vae", "audio_vae", "images", "fps", "prompt", "prompt_suffix",
                              "negative_prompt", "steps", "audio_cfg", "stg_scale", "stg_blocks",
                              "modality_scale", "model_fps", "long_side", "window_seconds", "crossfade_seconds", "seed"]
    assert [required[name][0] for name in ("model", "clip", "vae", "audio_vae")] == ["MODEL", "CLIP", "VAE", "VAE"]
    assert list(spec("BCVLTXFoley")["optional"]) == ["clock"]
    values = defaults("BCVLTXFoley")
    assert {key: values[key] for key in ("prompt_suffix", "steps", "audio_cfg", "stg_scale", "stg_blocks",
                                         "modality_scale", "model_fps", "long_side", "window_seconds")} == {
        "prompt_suffix": "No speech is present. No music is present.", "steps": 30, "audio_cfg": 6.0,
        "stg_scale": 1.0, "stg_blocks": "29", "modality_scale": 3.0, "model_fps": 24.0,
        "long_side": 960, "window_seconds": 7.0}
    assert values["negative_prompt"].startswith("music, melody") and required["window_seconds"][1]["max"] == 7.0
    assert {key: required["steps"][1][key] for key in ("min", "max", "step")} == {"min": 1, "max": 200, "step": 1}


@pytest.mark.parametrize("node_id, outputs", [("BCVHunyuanFoleyLoader", ("hunyuan_foley",)),
                                              ("BCVHunyuanFoley", ("audio",)), ("BCVLTXFoley", ("audio",))])
def test_category_and_outputs(node_id, outputs):
    cls = getattr(v2a, node_id)
    assert cls.CATEGORY == v2a.AUDIO == "BCVideoNodes/Audio" and cls.RETURN_NAMES == outputs
    assert cls.RETURN_TYPES == ((v2a.HUNYUAN_FOLEY_TYPE,) if node_id == "BCVHunyuanFoleyLoader" else ("AUDIO",))


def widget_values(node_id, **changes):
    values = defaults(node_id)
    values = {key: value for key, value in values.items() if value is not None}
    values.update(changes)
    return values


def test_hunyuan_foley_hands_the_pipeline_its_config(monkeypatch):
    calls = []
    monkeypatch.setattr(v2a, "hunyuan_foley", lambda *args, reuse: calls.append(args) or "audio")
    values = widget_values("BCVHunyuanFoley", prompt="steps on gravel", steps=20, mouth_mask_mode="blur")
    images, mask = torch.zeros(3, 4, 4, 3), torch.zeros(4, 4)
    out = v2a.BCVHunyuanFoley().generate(hunyuan_foley="model", images=images, mouth_mask=mask, **values)
    assert out == ("audio",)
    (model, got_images, fps, prompt, config, seed, got_mask), = calls
    assert (model, got_images, fps, prompt, seed, got_mask) == ("model", images, 30.0, "steps on gravel", 0, mask)
    assert config == dataclasses.replace(v2a.HunyuanFoleyConfig(), steps=20, mouth_mask_mode="blur")


def test_the_clock_sets_the_frame_rate(monkeypatch):
    calls = []
    monkeypatch.setattr(v2a, "ltx_foley", lambda *args, reuse: calls.append(args) or "audio")
    clock = v2a.make_clock(16.0, 2, 30.0)
    values = widget_values("BCVLTXFoley", fps=24.0, prompt="rain")
    v2a.BCVLTXFoley().generate(model="m", clip="c", vae="v", audio_vae="a", images="i", clock=clock, **values)
    (_, _, _, _, _, fps, prompt, config, seed), = calls
    assert (fps, prompt, seed) == (30.0, "rain", 0) and config == v2a.LTXFoleyConfig()
    assert v2a._fps(25.0, None) == 25.0


def test_the_loader_lists_models_foley(monkeypatch, tmp_path):
    import folder_paths

    # a pickle is not listed: the loader reads safetensors only
    for name in ("hunyuanvideo_foley.pth", "hunyuanvideo_foley_xl_fp8_e4m3fn.safetensors", "vae_128d_48k.pth",
                 "synchformer_state_dict_fp16.safetensors", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    for folder in ("siglip2-base-patch16-512", "larger_clap_general", "empty"):
        (tmp_path / folder).mkdir()
    for folder in ("siglip2-base-patch16-512", "larger_clap_general"):
        (tmp_path / folder / "config.json").write_text("{}")
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "foley", ([str(tmp_path)], set()))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    required = spec("BCVHunyuanFoleyLoader")["required"]
    assert list(required) == ["model", "vae", "synchformer", "siglip2", "clap"]
    # beycanai/video-models' foley/ listed before it is there, beside what models/foley holds
    assert required["model"][0] == ["hunyuanvideo_foley_int8_convrot.safetensors",
                                    "hunyuanvideo_foley_xl_fp8_e4m3fn.safetensors",
                                    "hunyuanvideo_foley_xl_int8_convrot.safetensors"]
    assert required["vae"][0] == ["vae_128d_48k_decoder_fp32.safetensors"]
    assert required["synchformer"][0] == ["synchformer_state_dict_fp16.safetensors", "synchformer_visual_fp16_fp32.safetensors"]
    assert required["siglip2"][0] == required["clap"][0] == ["larger_clap_general", "siglip2-base-patch16-512"]
    # the defaults: the XXL transformer (the owner's pick until the two are compared), each other part's one file
    assert defaults("BCVHunyuanFoleyLoader") == {
        "model": "hunyuanvideo_foley_int8_convrot.safetensors", "vae": "vae_128d_48k_decoder_fp32.safetensors",
        "synchformer": "synchformer_visual_fp16_fp32.safetensors", "siglip2": "siglip2-base-patch16-512", "clap": "larger_clap_general"}


def test_before_any_download_the_loader_lists_beycanais_files(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setitem(folder_paths.folder_names_and_paths, "foley", ([str(tmp_path)], set()))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    required = spec("BCVHunyuanFoleyLoader")["required"]
    assert required["model"][0] == ["hunyuanvideo_foley_int8_convrot.safetensors",
                                    "hunyuanvideo_foley_xl_int8_convrot.safetensors"]
    assert (required["vae"][0], required["synchformer"][0]) == (["vae_128d_48k_decoder_fp32.safetensors"],
                                                                ["synchformer_visual_fp16_fp32.safetensors"])
    assert required["siglip2"][0] == required["clap"][0] == ["larger_clap_general", "siglip2-base-patch16-512"]


def test_a_picked_beycanai_file_or_folder_is_downloaded_into_models_foley(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setitem(folder_paths.folder_names_and_paths, "foley", ([str(tmp_path)], set()))
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    fetched = []

    def download(url, path):
        fetched.append((url, path))
        open(path, "wb").close()

    monkeypatch.setattr(v2a, "download", download)
    url = "https://huggingface.co/beycanai/video-models/resolve/main/foley/"
    for name in v2a.DOWNLOADS:
        target = os.path.join(str(tmp_path / "models" / "foley"), name)
        assert v2a._file(name, "x") == target and fetched[-1] == (url + name, target)
    for name, files in v2a.DOWNLOAD_FOLDERS.items():
        fetched.clear()
        folder = str(tmp_path / name)  # the folder path a model folder holds: the first foley folder
        assert v2a._folder(name, "x", "repo") == folder
        assert fetched == [(f"{url}{name}/{file}", os.path.join(folder, file)) for file in files]
    fetched.clear()
    assert v2a._folder("siglip2-base-patch16-512", "x", "repo") == str(tmp_path / "siglip2-base-patch16-512")
    assert fetched == []  # there now: nothing fetched again


def test_the_loader_node_calls_the_loader(monkeypatch):
    calls = []
    monkeypatch.setattr(v2a, "load", lambda *args: calls.append(args) or "loaded")
    out = v2a.BCVHunyuanFoleyLoader().load("m.pth", "vae.pth", "synch.pth", "siglip", "clap")
    assert out == ("loaded",) and calls == [("m.pth", "vae.pth", "synch.pth", "siglip", "clap")]


def test_a_missing_file_says_where_it_goes(monkeypatch, tmp_path):
    import folder_paths

    monkeypatch.setitem(folder_paths.folder_names_and_paths, "foley", ([str(tmp_path)], set()))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    with pytest.raises(FileNotFoundError, match="models/foley"):
        v2a.load("absent.pth", "vae.pth", "synch.pth", "siglip", "clap")


def test_the_full_clear_drops_hunyuan_foley():
    from full_clear_fakes import full_clear

    held = types.SimpleNamespace(held=lambda: {"hunyuanvideo_foley.pth": 10})
    v2a.center.load(f"{v2a.hvf_family}:vae.pth|synch.pth|siglip|clap", "/m/hunyuanvideo_foley.pth", lambda _: held)
    assert full_clear.drop_cached_models()["hunyuanvideo_foley.pth"] == 10
    assert v2a.unload() == {}
