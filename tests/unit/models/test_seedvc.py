"""Seed-VC (models/seedvc/) on tiny random weights, on the CPU, against Plachtaa/seed-vc (51383ef) inference.py written
out here as it reads:

- the content features: load_models' whisper semantic_fn (transformers' WhisperModel built from whisper-small's file
  layout, its encoder on WhisperFeatureExtractor's input after _mask_input_features, cut to samples // 320 + 1) and
  main's 30 s windows with a 5 s overlap for a longer source: the same features (torch.equal);
- the conversion: main's steps from the 22.05 kHz source and reference on (the 16 kHz copies, the reference's mel,
  CAMPPlus style, the length regulation to the source's mel length x length_adjust, the chunks of 30 s of context
  minus the reference's frames 16 frames apart, the CFM solve after the prompt from noise drawn chunk after chunk,
  BigVGAN, the crossfade), on the S2M modules of seed-vc (tests/s2m_reference.py) loaded with the same weights: the
  same samples (np.array_equal) in one chunk and in several, with and without guidance, stretched. torchaudio's
  resample and seed-vc's mel_spectrogram are stood in for by core's resampler and libs/mel (each checked against its
  original in its own tests), CAMPPlus and BigVGAN by the pack's (checked in IndexTTS-2.5's tests);
- the checkpoint as the conversion job writes it (no TimestepEmbedder tables: upstream loads it non-strict), built
  with upstream's tables; the released config's size against the checkpoint's header;
- the engine from its files (written in tmp_path where it fetches them): the files and folders it fetches, what it
  keeps, the output's rate and length, one seeded generator per call and torch's global generator untouched, the
  errors.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/models/test_seedvc.py
"""
import json
import math
from typing import Any

import comfy.ops
import numpy as np
import pytest
import torch

import tts_fakes
from names import Names, Ref, seams
from s2m_reference import RefDiT, RefInterpolateRegulator, ref_solve_euler

sv = Names("seedvc", {
    "engine": Ref("models.seedvc.engine"),
    "whisper": Ref("models.seedvc.whisper"),
    "s2m": Ref("models.common.tts.s2m"),
    "bigvgan": Ref("models.common.tts.bigvgan"),
    "campplus": Ref("models.common.tts.campplus"),
    "pipeline": Ref("pipelines.seedvc"),
    "resampled_length": Ref("libs.av_timing", "resampled_length"),
    **seams("models.common.engine", "fetch"),
    **seams("models.seedvc.engine", "convert"),
})

OPS = comfy.ops.disable_weight_init
SR, SR16 = 22050, 16000
# whisper-small's config at a tiny width (the release: d_model 768, 12 layers), its 30 s window kept
WHISPER: dict[str, Any] = {"d_model": 16, "encoder_layers": 1, "decoder_layers": 1, "encoder_attention_heads": 2,
           "decoder_attention_heads": 2, "encoder_ffn_dim": 32, "decoder_ffn_dim": 32, "num_mel_bins": 80,
           "max_source_positions": 1500, "max_target_positions": 32, "vocab_size": 100, "pad_token_id": 1,
           "bos_token_id": 2, "eos_token_id": 3, "decoder_start_token_id": 2}
# the speech model's model_params at a tiny width (content from the tiny Whisper's 16 channels), the real 80 mels
MODEL_PARAMS = {"DiT": {"hidden_dim": 32, "num_heads": 2, "depth": 3, "in_channels": 80, "content_dim": 24,
                        "content_codebook_size": 16},
                "wavenet": {"hidden_dim": 32, "num_layers": 2, "kernel_size": 5, "dilation_rate": 1},
                "style_encoder": {"dim": 192},
                "length_regulator": {"channels": 24, "in_channels": 16, "content_codebook_size": 20,
                                     "sampling_ratios": [1, 1]}}
BIGVGAN = {"resblock": "1", "upsample_rates": [4, 4, 4, 4], "upsample_kernel_sizes": [8, 8, 8, 8],
           "upsample_initial_channel": 32, "resblock_kernel_sizes": [3, 5],
           "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]], "use_tanh_at_final": False, "use_bias_at_final": False,
           "activation": "snakebeta", "snake_logscale": True, "num_mels": 80, "sampling_rate": 22050}


def randomize(module, seed, scale):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in module.named_parameters():
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * scale + (0.5 if name.endswith("_g") else 0))
    return module.eval()


def speech(seconds, rate, seed, channels=1):
    """A voiced-sounding clip: two harmonics with a slow vibrato, a little noise."""
    t = torch.arange(round(seconds * rate), dtype=torch.float32) / rate
    noise = torch.randn((channels, t.numel()), generator=torch.Generator().manual_seed(seed))
    tone = 0.3 * torch.sin(2 * math.pi * (140 + 10 * seed) * t + 3 * torch.sin(2 * math.pi * 3 * t))
    return (tone + 0.1 * torch.sin(4 * math.pi * 150 * t) + 0.02 * noise).clamp(-1, 1)


# --- upstream ------------------------------------------------------------------------------------------------------

def upstream_models(seed=1):
    """seed-vc's speech model at MODEL_PARAMS (its DiT and length regulator, eval mode), the tiny WhisperModel, and the
    pack's CAMPPlus and BigVGAN: the modules inference.py runs."""
    from transformers import WhisperConfig, WhisperModel

    lr = MODEL_PARAMS["length_regulator"]
    dit = randomize(RefDiT(MODEL_PARAMS), seed, 0.2)
    regulator = randomize(RefInterpolateRegulator(lr["channels"], lr["sampling_ratios"], lr["in_channels"],
                                                  lr["content_codebook_size"]), seed + 1, 0.2)
    whisper = randomize(WhisperModel(WhisperConfig(**WHISPER)), seed + 2, 0.1)
    speaker = randomize(sv.campplus.CAMPPlus(OPS), seed + 3, 0.02)
    vocoder = randomize(sv.bigvgan.BigVGAN(BIGVGAN), seed + 4, 0.1)
    return dit, regulator, whisper, speaker, vocoder


def extractor():
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor(feature_size=80)


def ref_semantic_fn(whisper, extract, waves_16k):
    """load_models' whisper semantic_fn."""
    ori_inputs = extract([waves_16k.squeeze(0).cpu().numpy()], return_tensors="pt", return_attention_mask=True,
                         sampling_rate=16000)
    ori_input_features = whisper._mask_input_features(ori_inputs.input_features, attention_mask=ori_inputs.attention_mask)
    with torch.no_grad():
        ori_outputs = whisper.encoder(ori_input_features.to(whisper.encoder.dtype), output_attentions=False,
                                      output_hidden_states=False, return_dict=True)
    S_ori = ori_outputs.last_hidden_state.to(torch.float32)
    return S_ori[:, :waves_16k.size(-1) // 320 + 1]


def ref_content(semantic_fn, converted_waves_16k):
    """main's source features: one window up to 30 s, else 30 s windows overlapping by 5 s."""
    if converted_waves_16k.size(-1) <= 16000 * 30:
        return semantic_fn(converted_waves_16k)
    overlapping_time = 5
    S_alt_list = []
    buffer = None
    traversed_time = 0
    while traversed_time < converted_waves_16k.size(-1):
        if buffer is None:
            chunk = converted_waves_16k[:, traversed_time:traversed_time + 16000 * 30]
        else:
            chunk = torch.cat([buffer, converted_waves_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]],
                              dim=-1)
        S_alt = semantic_fn(chunk)
        if traversed_time == 0:
            S_alt_list.append(S_alt)
        else:
            S_alt_list.append(S_alt[:, 50 * overlapping_time:])
        buffer = chunk[:, -16000 * overlapping_time:]
        traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
    return torch.cat(S_alt_list, dim=1)


def ref_crossfade(chunk1, chunk2, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def ref_main(models, source_audio, ref_audio, diffusion_steps, length_adjust, inference_cfg_rate, generator):
    """main() without f0 condition, from the 22.05 kHz clips (librosa.load's output) on; the noise from `generator`."""
    import comfy.audio

    dit, regulator, whisper, speaker, vocoder = models
    extract = extractor()

    def semantic_fn(waves):
        return ref_semantic_fn(whisper, extract, waves)

    sr, hop_length = 22050, 256
    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length
    source_audio = torch.tensor(source_audio).unsqueeze(0).float()
    ref_audio = torch.tensor(ref_audio[:sr * 25]).unsqueeze(0).float()
    converted_waves_16k = comfy.audio.resample(source_audio, sr, 16000)
    S_alt = ref_content(semantic_fn, converted_waves_16k)
    ori_waves_16k = comfy.audio.resample(ref_audio, sr, 16000)
    S_ori = semantic_fn(ori_waves_16k)
    mel = sv.bigvgan.mel(source_audio)
    mel2 = sv.bigvgan.mel(ref_audio)
    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)])
    target2_lengths = torch.LongTensor([mel2.size(2)])
    style2 = sv.campplus.style(speaker, ori_waves_16k[0])
    cond = regulator(S_alt, target_lengths)
    prompt_condition = regulator(S_ori, target2_lengths)
    max_source_window = max_context_window - mel2.size(2)
    processed_frames = 0
    generated_wave_chunks = []
    previous_chunk = None
    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
        is_last_chunk = processed_frames + max_source_window >= cond.size(1)
        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
        z = torch.randn([1, 80, cat_condition.size(1)], generator=generator)
        vc_target = ref_solve_euler(dit, z, torch.LongTensor([cat_condition.size(1)]), mel2, cat_condition, style2,
                                    diffusion_steps, inference_cfg_rate) if inference_cfg_rate > 0 else None
        if vc_target is None:  # solve_euler without guidance: one estimator call a step
            x, t_span = z.clone(), torch.linspace(0, 1, diffusion_steps + 1)
            prompt_x = torch.zeros_like(x)
            prompt_x[..., :mel2.size(-1)] = mel2
            x[..., :mel2.size(-1)] = 0
            t = t_span[0]
            for step in range(1, len(t_span)):
                dt = t_span[step] - t_span[step - 1]
                x = x + dt * dit(x, prompt_x, torch.LongTensor([cat_condition.size(1)]), t.unsqueeze(0), style2,
                                 cat_condition)
                t = t + dt
                x[:, :, :mel2.size(-1)] = 0
            vc_target = x
        vc_target = vc_target[:, :, mel2.size(-1):]
        vc_wave = vocoder(vc_target.float()).squeeze()[None, :]
        if processed_frames == 0:
            if is_last_chunk:
                generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                break
            generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last_chunk:
            assert previous_chunk is not None
            generated_wave_chunks.append(ref_crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(),
                                                       overlap_wave_len))
            break
        else:
            assert previous_chunk is not None
            generated_wave_chunks.append(ref_crossfade(previous_chunk.cpu().numpy(),
                                                       vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len))
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
    return np.concatenate(generated_wave_chunks)


# --- the pack's side, from the files -------------------------------------------------------------------------------

def checkpoint(dit, regulator):
    """The speech model's file as the conversion job writes it: `cfm.estimator.*` and `length_regulator.*` (the DDP
    `module.` dropped), without the TimestepEmbedder tables the release does not hold."""
    state = ({f"cfm.estimator.{k}": v for k, v in dit.state_dict().items()}
             | {f"length_regulator.{k}": v for k, v in regulator.state_dict().items()})
    return {k: v for k, v in state.items() if not k.endswith(("t_embedder.freqs", "t_embedder2.freqs"))}


def write_files(root, models):
    """The engine's files under `root`/<owner>--<name>/, as beycanai/tts-models holds them: {repo: folder}."""
    from safetensors.torch import save_file

    dit, regulator, whisper, speaker, vocoder = models
    engine = sv.engine
    folders = {}
    for repo in (engine.REPO, engine.WHISPER_REPO, sv.campplus.REPO, sv.bigvgan.REPO):
        folders[repo] = root / repo.replace("/", "--")
        folders[repo].mkdir(parents=True)

    def save(state, path, metadata=None):
        save_file({k: v.contiguous() for k, v in state.items()}, str(path), metadata=metadata)

    save(checkpoint(dit, regulator), folders[engine.REPO] / engine.DIT_FILES[0], {"config": json.dumps(MODEL_PARAMS)})
    small = folders[engine.WHISPER_REPO]
    save({f"model.{k}": v for k, v in whisper.state_dict().items() if k.startswith("encoder.")},
         small / engine.WHISPER_WEIGHTS[0], {"format": "pt"})
    whisper.config.to_json_file(str(small / "config.json"))
    extractor().save_pretrained(str(small))
    save(speaker.state_dict(), folders[sv.campplus.REPO] / sv.campplus.FILE)
    save({k.removeprefix("generator."): v for k, v in vocoder.state_dict().items()},
         folders[sv.bigvgan.REPO] / sv.bigvgan.FILES[0])
    (folders[sv.bigvgan.REPO] / "config.json").write_text(json.dumps(BIGVGAN))
    return folders


@pytest.fixture(scope="module")
def models():
    return upstream_models()


@pytest.fixture
def fake(monkeypatch, tmp_path, models):
    """The engine's files in tmp_path, fetched from there; ComfyUI's load recorded (tests/tts_fakes.py)."""
    fake = tts_fakes.install(monkeypatch, tmp_path)
    fake.fetches = []
    folders = write_files(tmp_path / "files", models)

    def fetch(engine, repo, files):
        fake.fetches.append((engine, repo, tuple(files)))
        return str(folders[repo])

    monkeypatch.setattr(sv, "fetch", fetch)
    return fake


def runtime(fake):
    """The engine's runtime, built from the files (the model kept in the engines' cache)."""
    loaded = tts_fakes.tts.loaded((sv.engine.ENGINE, sv.engine.MODEL), sv.engine.MODEL, sv.engine._build)
    return loaded, loaded.load()


def clip(seconds, seed, rate=SR):
    return speech(seconds, rate, seed)[0].numpy()


# --- the tests -----------------------------------------------------------------------------------------------------

def test_the_released_config_builds_the_checkpoints_tensors():
    """config_dit_mel_seed_uvit_whisper_small_wavenet.yml's model_params builds the release's `cfm` and
    `length_regulator` tensors (from its header: 250 tensors, 101404240 elements, after the unused ones and with each
    weight-norm pair as one weight) and the two TimestepEmbedder tables the release does not hold (2 x 128)."""
    config = {"DiT": {"hidden_dim": 512, "num_heads": 8, "depth": 13, "in_channels": 80, "content_dim": 512},
              "wavenet": {"hidden_dim": 512, "num_layers": 8, "kernel_size": 5, "dilation_rate": 1},
              "style_encoder": {"dim": 192},
              "length_regulator": {"channels": 512, "in_channels": 768, "sampling_ratios": [1, 1, 1, 1]}}
    with torch.device("meta"):
        state = sv.s2m.S2M(config, OPS).state_dict()
    assert (len(state), sum(t.numel() for t in state.values())) == (252, 101404240 + 256)
    assert state["length_regulator.content_in_proj.weight"].shape == (512, 768)


def test_a_checkpoint_without_the_timestep_tables_gets_upstreams_init_values(models):
    dit, regulator, *_ = models
    flow = sv.s2m.build(checkpoint(dit, regulator), MODEL_PARAMS, OPS)
    for name in ("t_embedder", "t_embedder2"):
        assert torch.equal(getattr(flow.estimator, name).freqs, getattr(dit, name).freqs)
    generator = torch.Generator().manual_seed(3)
    x, prompt_x = torch.randn(2, 80, 19, generator=generator), torch.randn(2, 80, 19, generator=generator)
    style, mu = torch.randn(2, 192, generator=generator), torch.randn(2, 19, 24, generator=generator)
    t = torch.tensor([0.4, 0.4])
    with torch.no_grad():
        assert torch.equal(flow.estimator(x, prompt_x, t, style, mu),
                           dit(x, prompt_x, torch.LongTensor([19]), t, style, mu))


@pytest.mark.parametrize("seconds", [3.0, 30.0, 71.3])
def test_the_content_features_are_semantic_fns_in_mains_windows(fake, models, seconds):
    """Up to 30 s one window; past it, 30 s windows each re-reading the last 5 s of the one before."""
    _, run = runtime(fake)
    wave = speech(seconds, SR16, 4)
    with torch.inference_mode():
        ours = sv.whisper.content(run.whisper, run.extract, wave)
    expected = ref_content(lambda w: ref_semantic_fn(models[2], extractor(), w), wave)
    if seconds <= 30:
        assert ours.shape == (1, min(wave.shape[-1] // 320 + 1, 1500), WHISPER["d_model"])
    assert torch.equal(ours, expected)


CASES = {  # (source seconds, reference seconds, steps, length_adjust, cfg rate): one chunk, several, stretched, no CFG
    "one chunk": (2.0, 3.0, 3, 1.0, 0.7),
    "three chunks": (12.0, 25.0, 2, 1.0, 0.7),
    "stretched, unguided": (5.0, 27.0, 2, 1.3, 0.0),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_conversion_is_mains_on_the_same_weights_and_noise(fake, models, case):
    source_s, reference_s, steps, length_adjust, cfg_rate = CASES[case]
    _, run = runtime(fake)
    source, reference = clip(source_s, 1), clip(reference_s, 2)
    with torch.inference_mode():
        expected = ref_main(models, source, reference, steps, length_adjust, cfg_rate, torch.Generator().manual_seed(5))
        prompt = sv.engine.reference_prompt(run, torch.from_numpy(reference[:SR * sv.engine.REFERENCE_SECONDS])[None])
        ours = sv.engine.run(run, prompt, torch.from_numpy(source)[None], steps, length_adjust, cfg_rate,
                             torch.Generator().manual_seed(5))
    frames = int(sv.bigvgan.mel(torch.from_numpy(source)[None]).shape[-1] * length_adjust)
    assert ours.dtype == np.float32 and len(ours) == frames * 256
    assert np.array_equal(ours, expected)


def test_the_mel_frame_count_is_the_mels():
    for samples in (1024, 1025, 1279, 1280, 22050, 22050 * 7 + 13):
        assert sv.bigvgan.frames(samples) == sv.bigvgan.mel(torch.zeros(1, samples)).shape[-1]


def test_convert_fetches_its_files_and_indextts2s_keeps_one_model_and_seeds_its_own_generator(fake):
    """Two sources with one reference: the files fetched once, the reference's prompt computed once, the two sources'
    noise drawn in turn from one generator seeded with the call's seed; torch's global generator untouched."""
    sources = [{"waveform": speech(2.0, 24000, 1, channels=2)[None], "sample_rate": 24000},
               {"waveform": speech(1.3, 16000, 3)[None], "sample_rate": 16000}]
    reference = {"waveform": speech(4.0, 44100, 2)[None], "sample_rate": 44100}
    engine = sv.engine
    prompts = []
    real_prompt = engine.reference_prompt

    def counted(*args):
        prompts.append(args)
        return real_prompt(*args)

    before = torch.get_rng_state()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "reference_prompt", counted)
        waves = engine.convert(sources, reference, steps=2, seed=7)
    assert torch.equal(torch.get_rng_state(), before) and len(prompts) == 1
    assert fake.fetches == [("seedvc", "Plachta/Seed-VC", (engine.DIT_FILES[0],)),
                            ("seedvc", "openai/whisper-small", (engine.WHISPER_WEIGHTS[0], *engine.WHISPER_CONFIGS)),
                            ("indextts2", "funasr/campplus", (sv.campplus.FILE,)),
                            ("indextts2", "nvidia/bigvgan_v2_22khz_80band_256x", sv.bigvgan.FILES)]
    assert engine.DIT_FILES[0] == "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned_inference_fp16_fp32.safetensors"
    assert engine.WHISPER_WEIGHTS[0] == "encoder_fp16.safetensors"
    loaded = tts_fakes.tts._loaded[(engine.ENGINE, engine.MODEL)]
    assert list(loaded.weights) == ["whisper", "campplus", "s2m", "bigvgan"] and not loaded.runtime.half
    assert loaded.runtime.whisper.dtype == torch.float32 and not hasattr(loaded.runtime.whisper, "decoder")
    clips = [engine.at_rate(source, "source") for source in sources]
    assert len(waves) == 2 and all(w.dtype == torch.float32 and w.dim() == 1 for w in waves)
    assert [len(w) for w in waves] == [sv.bigvgan.frames(c.shape[-1]) * 256 for c in clips]
    # the same seed the same speech, built once; another seed other noise
    assert all(torch.equal(a, b) for a, b in zip(engine.convert(sources, reference, steps=2, seed=7), waves))
    assert not torch.equal(engine.convert(sources, reference, steps=2, seed=8)[0], waves[0])
    assert len(fake.fetches) == 4
    # run on each clip at 22.05 kHz, one generator drawn in turn
    generator = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        prompt = engine.reference_prompt(loaded.runtime, engine.at_rate(reference, "reference", 25))
        direct = [engine.run(loaded.runtime, prompt, c, 2, 1.0, 0.7, generator) for c in clips]
    assert all(np.array_equal(d, w.numpy()) for d, w in zip(direct, waves))
    assert set(tts_fakes.tts.unload()) == {"Seed-VC"}


def test_the_reference_is_cut_to_its_first_25_s_at_22_05_khz():
    audio = {"waveform": speech(30.0, 48000, 3, channels=2)[None], "sample_rate": 48000}
    wave = sv.engine.at_rate(audio, "reference", 25)
    assert wave.shape == (1, 25 * SR) and wave.dtype == torch.float32


@pytest.mark.parametrize("changes, message", [({"steps": 0}, "1 diffusion step"), ({"length_adjust": 0.0}, "above 0"),
                                              ({"cfg_rate": -0.1}, "0 \\(no guidance\\)")])
def test_settings_out_of_range_are_refused_before_anything_loads(changes, message):
    audio = {"waveform": speech(1.0, SR, 1)[None], "sample_rate": SR}
    with pytest.raises(ValueError, match=message):
        sv.engine.convert([audio], audio, **changes)


def test_a_reference_too_short_for_a_mel_frame_is_refused():
    audio = {"waveform": speech(1.0, SR, 1)[None], "sample_rate": SR}
    short = {"waveform": speech(0.02, SR, 1)[None], "sample_rate": SR}
    with pytest.raises(ValueError, match="the reference is 0.020 s"):
        sv.engine.convert([audio], short)


def test_a_source_too_short_for_a_mel_frame_is_refused_by_its_number():
    audio = {"waveform": speech(1.0, SR, 1)[None], "sample_rate": SR}
    short = {"waveform": speech(0.005, SR, 1)[None], "sample_rate": SR}
    with pytest.raises(ValueError, match="source 2 is 0.005 s: too short"):
        sv.engine.convert([audio, short], audio)


# --- the speech pipeline (pipelines/seedvc.py), the engine stood in --------------------------------------------------

def speech_of(seconds, rate, spans, batch=1):
    """A BCV_SPEECH of `seconds` at `rate`, a sine everywhere, its lines at `spans` (seconds)."""
    t = torch.arange(round(seconds * rate), dtype=torch.float32) / rate
    wave = (0.3 * torch.sin(2 * math.pi * 200 * t)).repeat(batch, 2, 1)
    lines = [{"line_id": i, "speaker": "a", "lang": "en", "text": f"line {i}", "start_s": a, "end_s": b}
             for i, (a, b) in enumerate(spans)]
    return {"audio": {"waveform": wave, "sample_rate": rate}, "lines": lines}


@pytest.mark.parametrize("rate, out_rate, batch", [(24000, -1, 1), (44100, 48000, 2)])
def test_each_line_lands_on_its_own_samples_and_the_gaps_stay_silent(monkeypatch, rate, out_rate, batch):
    """RVC Convert's timeline: the output's length is the input's at the output rate, each line converted alone
    (mono, its own samples) and fitted to the samples its span maps to, the gaps zero, the lines handed on; one engine
    call for every line of every batch item, upstream's length (no stretch), the node's settings."""
    pipeline, engine, resampled_length = sv.pipeline, sv.engine, sv.resampled_length
    calls = []

    def convert(sources, reference, steps, length_adjust, cfg_rate, seed):
        calls.append((len(sources), [s["waveform"].shape for s in sources], reference, steps, length_adjust,
                      cfg_rate, seed))
        # a constant per line, one mel frame short of the line at 22.05 kHz
        return [torch.full((max(resampled_length(s["waveform"].shape[-1], s["sample_rate"], engine.SAMPLE_RATE)
                                - 256, 1),), 0.1 * (i + 1)) for i, s in enumerate(sources)]

    monkeypatch.setattr(sv, "convert", convert)
    spans = [(0.5, 1.5), (2.0, 2.25), (3.0, 3.9)]
    sp = speech_of(4.0, rate, spans, batch)
    config = pipeline.SeedVCConvertConfig(diffusion_steps=12, inference_cfg_rate=0.0, out_sample_rate=out_rate, seed=9)
    result, audio = pipeline.convert_speech(config, sp, "the reference")
    out = out_rate if out_rate > 0 else rate
    samples = resampled_length(sp["audio"]["waveform"].shape[-1], rate, out)
    assert audio["sample_rate"] == out and audio["waveform"].shape == (batch, 1, samples)
    assert result["audio"] is audio and result["lines"] == sp["lines"] and result["lines"][0] is not sp["lines"][0]
    (n, shapes, reference, steps, length_adjust, cfg, seed), = calls
    assert (n, reference, steps, length_adjust, cfg, seed) == (3 * batch, "the reference", 12, 1.0, 0.0, 9)
    assert shapes == [(1, 1, round(b * rate) - round(a * rate)) for _ in range(batch) for a, b in spans]
    wave = audio["waveform"]
    for b in range(batch):
        edges = [0]
        for i, (a, e) in enumerate(spans):
            first, last = resampled_length(round(a * rate), rate, out), resampled_length(round(e * rate), rate, out)
            assert wave[b, 0, edges[-1]:first].abs().max() == 0
            level = 0.1 * (b * 3 + i + 1)
            n = last - first  # the resampler rings at the line's edges: its middle holds the line's level
            assert torch.allclose(wave[b, 0, first + n // 4:first + n // 2], torch.tensor(level), atol=1e-3)
            edges.append(last)
        assert wave[b, 0, edges[-1]:].abs().max() == 0


def test_a_speech_without_lines_and_rate_zero_are_refused():
    pipeline = sv.pipeline
    sp = speech_of(1.0, 16000, [])
    with pytest.raises(ValueError, match="no lines"):
        pipeline.convert_speech(pipeline.SeedVCConvertConfig(), sp, None)
    sp = speech_of(1.0, 16000, [(0.1, 0.5)])
    with pytest.raises(ValueError, match="out_sample_rate 0"):
        pipeline.convert_speech(pipeline.SeedVCConvertConfig(out_sample_rate=0), sp, None)
