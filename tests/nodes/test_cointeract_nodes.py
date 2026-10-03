"""The CoInteract and HuMo nodes' surface: their widgets and defaults (the official presets: euler / simple,
40 steps, cfg 7, shift 7, routing at sigma 0.9, the product at 1 / 1.25, 20 latents per chunk, the +3
audio phase; HuMo's 97 frames), what each hands its pipeline, and the inputs they refuse. CoInteract
Apply reads a synthetic checkpoint from the loras folder onto the tiny S2V model of tests/s2v_fakes.py.
Runs where ComfyUI is importable.
"""
import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
cli_args.args.disable_xformers = True
folder_paths = pytest.importorskip("folder_paths")

from av_fakes import av  # noqa: E402
from cointeract_fakes import WhisperEncoder, checkpoint, ci  # noqa: E402
from names import spec  # noqa: E402
from s2v_fakes import FrameVAE, TimeEncoder, cpu_options, s2v, tiny_s2v, write_files  # noqa: E402
from wan_fakes import core  # noqa: E402,F401

CONFIG = ["chunk_latents", "audio_offset_frames"]
SHARED = ["audio_encoder", "clock", "person_image", "width", "height", *CONFIG]


def clock():
    return av.make_clock(25.0, 1, 30.0, av.RESAMPLE)


def speech(seconds=1.0):
    torch.manual_seed(0)
    return {"waveform": torch.rand(1, 2, round(seconds * 48000)) - 0.5, "sample_rate": 48000}


def cond():
    return [[torch.zeros(1, 4, 8), {}]]


def defaults(node_id, names):
    required = spec(node_id)["required"]
    return {name: required[name][1]["default"] for name in names}


def test_the_apply_node_reads_the_checkpoint_from_the_loras_folder(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    state = tiny_s2v()
    path = str(tmp_path / "cointeract.safetensors")
    save_file(checkpoint(state), path)
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: ["cointeract.safetensors"] if folder == "loras" else [])
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda folder, name: path)
    required = spec("BCVCoInteractApply")["required"]
    assert list(required) == ["model", "checkpoint", "lora_strength", "routing_sigma"]
    assert required["checkpoint"][0] == ["cointeract.safetensors"]
    assert defaults("BCVCoInteractApply", ["lora_strength", "routing_sigma"]) == {"lora_strength": 1.0, "routing_sigma": 0.9}
    paths = write_files(str(tmp_path), state)
    model = s2v.load_s2v_model(paths["full"], None, dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)
    (patched,) = ci.BCVCoInteractApply().apply(model, "cointeract.safetensors", 1.0, 0.9)
    assert ci.has_moe(patched) and all(ci.FFN_FORWARD.format(i) in patched.object_patches for i in range(2))


def test_the_product_pad_node():
    required = spec("BCVProductPadImage")["required"]
    assert list(required) == ["image", "width", "height", "scale"]
    assert defaults("BCVProductPadImage", ["width", "height", "scale"]) == {"width": 480, "height": 832, "scale": 0.8}
    (image,) = ci.BCVProductPadImage().pad(torch.rand(2, 50, 100, 3), 64, 48, 0.8)
    assert image.shape == (2, 48, 64, 3)


def test_the_conditioning_node(core):
    required = spec("BCVCoInteractConditioning")["required"]
    assert list(required) == ["positive", "negative", "vae", *SHARED, "chunk_index"]
    assert defaults("BCVCoInteractConditioning", CONFIG + ["width", "height"]) == {
        "chunk_latents": 20, "audio_offset_frames": 3, "width": 480, "height": 832}
    assert list(spec("BCVCoInteractConditioning")["optional"]) == ["speech", "audio", "product_image", "pose_video", "motion_images"]
    positive, negative, latent, prefix = ci.BCVCoInteractConditioning().condition(
        cond(), cond(), FrameVAE(), TimeEncoder(feature_rate=25), clock(), torch.rand(1, 64, 64, 3), 64, 64, 0, audio=speech(),
        chunk_latents=2, audio_offset_frames=3)
    assert latent["samples"].shape == (1, 16, 2, 8, 8) and prefix["samples"].shape == (1, 16, 1, 8, 8)
    assert positive[0][1]["audio_embed"].shape[-1] == 9 and not negative[0][1]["audio_embed"].any()


def test_the_sampler_node():
    required = spec("BCVCoInteractLongVideoSampler")["required"]
    assert list(required)[:4] == ["model", "positive", "negative", "vae"] and all(name in required for name in SHARED)
    assert defaults("BCVCoInteractLongVideoSampler", ["shift", "sampler_name", "scheduler", "steps", "denoise", "cfg", "seed",
                                                      "seed_mode", "max_chunks"]) == {
        "shift": 7.0, "sampler_name": "euler", "scheduler": "simple", "steps": 40, "denoise": 1.0, "cfg": 7.0, "seed": 0,
        "seed_mode": "increment", "max_chunks": 0}
    optional = list(spec("BCVCoInteractLongVideoSampler")["optional"])
    assert optional == ["positive_2", "positive_3", "speech", "audio", "product_image", "pose_video", "sigmas_override"]
    with pytest.raises(ValueError, match="positive_3 is connected without positive_2"):
        ci.BCVCoInteractLongVideoSampler().generate(None, cond(), cond(), None, None, clock(), None, 64, 64, 7.0, "euler", "simple",
                                                    40, 1.0, 7.0, 0, "increment", 0, positive_3=cond(), audio=speech())


def test_the_humo_node(core):
    required = spec("BCVHuMoConditioning")["required"]
    assert list(required) == ["positive", "negative", "vae", "audio_encoder", "clock", "width", "height", "length"]
    assert defaults("BCVHuMoConditioning", ["width", "height", "length"]) == {"width": 832, "height": 480, "length": 97}
    assert list(spec("BCVHuMoConditioning")["optional"]) == ["speech", "audio", "ref_image", "ref_image_2", "ref_image_3"]
    vae = FrameVAE()
    positive, negative, latent = ci.BCVHuMoConditioning().condition(cond(), cond(), vae, WhisperEncoder(), clock(), 64, 64, 21,
                                                                   audio=speech(), ref_image=torch.rand(1, 64, 64, 3),
                                                                   ref_image_3=torch.rand(1, 32, 32, 3))
    assert positive[0][1]["reference_latents"][0].shape == (1, 16, 2, 8, 8) and len(vae.encoded) == 2
    assert latent["samples"].shape == (1, 16, 6, 8, 8)
