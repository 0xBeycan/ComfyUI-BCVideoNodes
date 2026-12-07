"""The LTX Foley adapter (models/ltx_foley/adapter.py): core ComfyUI's guidance nodes, composed as the
adapter composes them, give ComfyUI-LTXVideo's MultimodalGuider sum at the Foley card's settings (its
GuiderParameters.calculate written out here); the frozen video's noise mask; the conditioning's frame rate.
Real core nodes on a stub model whose passes come from a stubbed calc_cond_batch."""
import sys
import types

import pytest
import torch

from v2a_fakes import FakeCore, v2a


def core_nodes(monkeypatch, *node_ids):
    """ComfyUI's `nodes` module replaced by one holding core's LTXV nodes `node_ids`: under python -m pytest
    the repo root is on sys.path and `nodes` would be the pack's own."""
    from comfy_extras import nodes_lt

    stub = types.ModuleType("nodes")
    stub.NODE_CLASS_MAPPINGS = {node_id: getattr(nodes_lt, node_id) for node_id in node_ids}
    monkeypatch.setitem(sys.modules, "nodes", stub)


def multimodal(pos, neg, perturbed, modality, cfg, stg, modality_scale):
    """GuiderParameters.calculate (ComfyUI-LTXVideo guiders/parameters.py), rescale 0."""
    return pos + (cfg - 1) * (pos - neg) + stg * (pos - perturbed) + (modality_scale - 1) * (pos - modality)


@pytest.mark.parametrize("audio_cfg, stg, modality_scale", [(6.0, 1.0, 3.0), (7.0, 0.5, 1.0), (6.0, 0.0, 3.0)])
def test_core_guidance_is_the_multimodal_guider(monkeypatch, audio_cfg, stg, modality_scale):
    import comfy.model_patcher
    import comfy.samplers

    class Diffusion(torch.nn.Module):
        # declared on the class: torch types an attribute set on a module from outside as Tensor | Module
        model_sampling = types.SimpleNamespace(percent_to_sigma=lambda percent: 1.0 - percent)

    module = Diffusion()
    model = comfy.model_patcher.ModelPatcher(module, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    video_numel, audio_numel = 12, 8
    generator = torch.Generator().manual_seed(0)
    pos, neg, perturbed, modality = (torch.randn(1, 1, video_numel + audio_numel, generator=generator) for _ in range(4))
    passes = []

    def calc_cond_batch(model, conds, x, timestep, model_options):
        options = model_options.get("transformer_options", {})
        if len(conds) == 2:
            passes.append("cond+uncond")
            return [pos, neg]
        if options.get("stg_self_attn_blocks"):
            assert options["stg_self_attn_blocks"] == frozenset({29})
            passes.append("stg")
            return [perturbed]
        assert options.get("a2v_cross_attn") is False and options.get("v2a_cross_attn") is False
        passes.append("modality")
        return [modality]

    monkeypatch.setattr(comfy.samplers, "calc_cond_batch", calc_cond_batch)
    core_nodes(monkeypatch, "LTXVSpatioTemporalGuidance", "LTXVModalityGuidance", "LTXVDualCFGGuider")
    guided = v2a.guided_model(model, stg, v2a.STG_BLOCKS, modality_scale)
    assert guided.parent is model  # one clone of the handed model, never a clone of a clone (CLAUDE.md, Coding style)
    conds = [[torch.zeros(1, 2, 4), {}]]
    guider = v2a.guider(guided, conds, conds, audio_cfg)
    guider.inner_model = object()
    guider.conds = {"positive": guider.original_conds["positive"], "negative": guider.original_conds["negative"]}
    guider._v_numel = video_numel
    x = torch.zeros(1, 1, video_numel + audio_numel)
    out = guider.predict_noise(x, torch.full((1,), 0.5), model_options=guider.model_options)

    video = multimodal(pos, neg, perturbed, modality, v2a.VIDEO_CFG, stg, modality_scale)[..., :video_numel]
    audio = multimodal(pos, neg, perturbed, modality, audio_cfg, stg, modality_scale)[..., video_numel:]
    assert torch.allclose(out, torch.cat((video, audio), dim=-1), atol=1e-6)
    assert passes == ["cond+uncond"] + (["stg"] if stg else []) + (["modality"] if modality_scale != 1.0 else [])


def test_the_cards_recipe():
    assert (v2a.AUDIO_CFG, v2a.VIDEO_CFG, v2a.STG_SCALE, v2a.STG_BLOCKS, v2a.MODALITY_SCALE, v2a.STEPS) == (
        6.0, 1.0, 1.0, "29", 3.0, 30)
    assert v2a.MODEL_FPS == 24.0 and v2a.PROMPT_SUFFIX == "No speech is present. No music is present."
    config = v2a.LTXFoleyConfig()
    assert (config.audio_cfg, config.stg_scale, config.stg_blocks, config.modality_scale, config.steps,
            config.model_fps, config.window_seconds) == (6.0, 1.0, "29", 3.0, 30, 24.0, 7.0)
    assert not hasattr(config, "video_cfg")  # fixed at the card's VIDEO_CFG: it cannot change the audio


def test_the_frozen_video_keeps_its_latent():
    latent = {"samples": torch.randn(1, 4, 3, 2, 2), "batch_index": [0]}
    frozen = v2a.frozen_video(latent)
    assert torch.equal(frozen["noise_mask"], torch.zeros(1, 4, 3, 2, 2)) and frozen["samples"] is latent["samples"]
    assert "noise_mask" not in latent and frozen["batch_index"] == [0]


def test_core_concat_masks_the_audio_for_denoising():
    """Core's LTXVConcatAVLatent with the frozen video: the video's mask 0, the audio's 1 (the port of
    LTXVSetAudioVideoMaskByTime with mask_video off, mask_audio on, over the whole window)."""
    from comfy_extras.nodes_lt import LTXVConcatAVLatent

    video = v2a.frozen_video({"samples": torch.randn(1, 4, 3, 2, 2)})
    audio = {"samples": torch.zeros(1, 8, 5, 16), "type": "audio"}
    latent = LTXVConcatAVLatent.execute(video, audio).args[0]
    video_mask, audio_mask = latent["noise_mask"].unbind()
    assert torch.equal(video_mask, torch.zeros(1, 4, 3, 2, 2)) and torch.equal(audio_mask, torch.ones(1, 8, 5, 16))


def test_conditioning_carries_the_frame_rate(monkeypatch):
    core = FakeCore()
    monkeypatch.setattr(v2a, "call_node", core)
    positive, negative = v2a.conditioning("clip", "rain", "music", 24.0)
    assert positive[0][1]["frame_rate"] == negative[0][1]["frame_rate"] == 24.0
    assert [inputs["text"] for inputs in core.of("CLIPTextEncode")] == ["rain", "music"]


def test_audio_rate_is_the_vaes():
    vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(output_sample_rate=48000.0))
    assert v2a.audio_rate(vae) == 48000
