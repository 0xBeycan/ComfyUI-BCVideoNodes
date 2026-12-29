"""The `voice` Names the voice nodes' test bodies read pack names through (tests/names.py): the RVC
model code, the separators, their pipelines and nodes, and the fakes standing in for the models
(no weights, no optional engine). Standard library only at module level."""
import types

from names import Names, Ref, Seam, refs, seams

voice = Names("voice", {
    **refs("libs.mel", "hz_to_mel", "mel_to_hz", "mel_filters"),
    **refs("libs.optional", "missing_package"),
    **refs("libs.voice_types", "RVC_MODEL_TYPE", "RVC_DATASET_TYPE", "RVCModel", "RVCDataset"),
    **refs("libs.av_timing", "resampled_length"),
    **refs("libs.audio", "audio_dict"),
    **refs("models.rvc.synthesizer", "SYNTHESIZERS", "SynthesizerTrnMs768NSFsid", "SynthesizerTrnMs256NSFsid_nono",
           "MultiPeriodDiscriminatorV2"),
    **refs("models.rvc.rmvpe", "E2E", "MelSpectrogram", "CENTS_MAPPING", "decode", "to_local_average_cents"),
    **seams("models.rvc.rmvpe", "infer_from_audio"),
    **refs("models.rvc.hubert", "feature_frames", "extract_features", "FEATURE_DIMS", "V1_LAYER"),
    "HUBERT_WEIGHTS": Ref("models.rvc.hubert", "WEIGHTS"),
    **refs("models.rvc.loader", "RMVPE_FILE"),
    **refs("models.rvc.slicer", "get_rms", "Slicer"),
    **refs("models.rvc.convert", "SAMPLE_RATE", "WINDOW", "X_PAD", "X_MAX", "X_CENTER", "split_points", "output_bounds",
           "fill_unvoiced", "coarse_f0", "retrieve", "protect_blend", "change_rms", "convert", "pitch_track",
           "UNVOICED", "INTERPOLATE", "ZERO"),
    **seams("models.rvc.convert", "pitch_hz"),
    **refs("models.rvc.loader", "Voice", "read_voice", "voice_metadata", "build_synthesizer", "unload",
           "VOICE_FOLDER", "BASE_FOLDER"),
    **seams("models.rvc.loader", "load_voice", "prepare", "base_dir", "voice_files", "index_files", "voice_path"),
    **refs("models.rvc.loader", "load_hubert", "load_rmvpe"),
    **refs("models.mel_roformer.loader", "load_kim"),
    **seams("models.demucs.loader", "load_htdemucs_ft"),
    # the pack's downloader, which every missing base model and separator goes through
    **seams("models.common.download", "download"),
    # the model center the loaders hold their models in (models/shared/center.py), and RVC's kinds there
    "center": Ref("models.shared.center"),
    **refs("models.rvc.loader", "FAMILY", "VOICE_FAMILY", "INDEX_FAMILY", "CONTENTVEC_KIND", "RMVPE_KIND"),
    **refs("models.rvc.training", "CONFIGS", "RATE_TAGS", "BUCKETS", "bucket_of", "bucket_batches", "bucket_length",
           "ivf_lists",
           "voice_checkpoint", "load_generator_weights", "spectrogram", "spec_to_mel", "mel_spectrogram",
           "build_generator", "segment_frames", "kl_loss", "discriminator_loss",
           "generator_loss", "feature_loss"),
    **seams("models.rvc.training", "build_discriminator"),
    **refs("models.mel_roformer.net", "MelBandRoformer", "RotaryEmbedding", "Attention"),
    **refs("models.mel_roformer.loader", "KIM_CONFIG", "CHUNK_SIZE"),
    "roformer_rate": Ref("models.mel_roformer.loader", "SAMPLE_RATE"),
    "roformer_unload": Ref("models.mel_roformer.loader", "unload"),
    "roformer_kind": Ref("models.mel_roformer.loader", "KIND"),
    "demucs_unload": Ref("models.demucs.loader", "unload"),
    "demucs_kind": Ref("models.demucs.loader", "KIND"),
    **refs("pipelines.rvc", "RVCConvertConfig", "peak_guard", "mapped"),
    **seams("pipelines.rvc", "convert_speech"),
    **refs("pipelines.rvc_train", "RVCDatasetConfig", "RVCTrainConfig", "slice_pieces", "normalise_piece",
           "filelist_lines", "complete_pieces", "speech_sources", "load_item", "collate", "train_step", "safe_name",
           "DIRS", "OVERLAP"),
    "write_wav": Ref("pipelines.rvc_train", "_write_wav"),
    **refs("pipelines.separation", "overlap_add", "fade_window", "chunk_starts", "ROFORMER", "HTDEMUCS",
           "SEPARATORS"),
    **seams("pipelines.separation", "_roformer", "_htdemucs", "separate_audio"),
    **seams("pipelines.rvc_train", "prepare_dataset", "train_voice", "pretrained_paths", "build_index",
            "_voice_folder"),
    **refs("pipelines.golden_pack", "held_out_lines", "summary", "file_name"),
    **seams("pipelines.golden_pack", "build_pack"),
    **refs("nodes.voice", "BCVRVCLoader", "BCVRVCConvert", "BCVRVCGoldenPack", "BCVRVCDatasetPrep", "BCVRVCTrain",
           "BCVSeedVCConvert", "BCVSeparateAudio", "BCVSpeechGate"),
    # Speech Gate: its pipeline, CAMPPlus on its own and the engines' fetch its file comes through
    **refs("pipelines.speech_gate", "SpeechGateConfig", "speech_gate", "loudness_db", "SIMILARITY_OFF", "CER_OFF",
           "LOUDNESS_OFF", "DURATION_OFF"),
    "speaker": Ref("models.common.speaker"),
    "campplus": Ref("models.common.tts.campplus"),
    **seams("models.common.engine", "fetch"),
    "seedvc_convert_speech": Seam(Ref("pipelines.seedvc", "convert_speech")),
    "seedvc_engine": Ref("models.seedvc.engine"),
    **seams("nodes.full_clear", "prompt_server"),
    **refs("nodes.full_clear", "drop_cached_models"),
})


def tiny_config(rate_tag="40k"):
    """An RVC training config at `rate_tag` with tiny channels (the rate, hop and upsampling of the real
    one): a generator of a few thousand weights."""
    import copy

    config = copy.deepcopy(voice.CONFIGS[rate_tag])
    config["model"].update(inter_channels=8, hidden_channels=8, filter_channels=16, n_heads=2, n_layers=1,
                           upsample_initial_channel=16, gin_channels=4, spk_embed_dim=3)
    return config


class FakeHubert:
    """ContentVec as extract_features calls it: one frame per 320 samples (feature_frames), each frame
    the RMS of its 400-sample window in every channel; hidden_states[k] filled with k, so a test sees
    which layer was read."""

    def __init__(self, dim=768, layers=12):
        import torch

        self.dim, self.layers = dim, layers
        self.final_proj = lambda x: x[..., :256]
        self.calls = []
        self.torch = torch

    def __call__(self, input_values, output_hidden_states=False, return_dict=True):
        torch = self.torch
        self.calls.append(input_values.shape[-1])
        x = input_values[0].float()
        frames = max(0, (x.shape[0] - 400) // 320 + 1)
        windows = x.unfold(0, 400, 320)[:frames] if frames else x.new_zeros((0, 400))
        rms = windows.pow(2).mean(dim=1).sqrt()
        last = rms[None, :, None].expand(1, frames, self.dim).to(input_values.dtype)
        hidden = [torch.full((1, frames, self.dim), float(k)) for k in range(self.layers + 1)]
        return types.SimpleNamespace(last_hidden_state=last, hidden_states=hidden if output_hidden_states else None)


class FakeSynth:
    """A synthesizer as convert calls net.infer: frame i of the output is feats[i, 0] repeated `upp`
    samples (upp = rate / 100), so the output's envelope is the input's at its own time; the generator each
    call is given in `generators`."""

    def __init__(self, upp=400):
        self.upp = upp
        self.calls = []
        self.generators = []

    def infer(self, phone, lengths, *rest, generator=None):
        self.calls.append((phone.shape[1], int(lengths[0]), len(rest)))
        self.generators.append(generator)
        frames = int(lengths[0])
        return (phone[:, :frames, 0].repeat_interleave(self.upp, dim=1).unsqueeze(1).float(),)


def fake_voice(rate=40000, f0=False, version="v2", speakers=1, index=None, vectors=None):
    import torch

    return types.SimpleNamespace(net=FakeSynth(rate // 100), version=version, f0=f0, sample_rate=rate,
                                 speakers=speakers, index=index, vectors=vectors, device=torch.device("cpu"),
                                 dtype=torch.float32)


SETTINGS = {"pitch_shift": 0, "index_rate": 0.75, "protect": 0.33, "rms_mix_rate": 1.0,
            "speaker_id": 0, "unvoiced_f0": "interpolate", "seed": 0}
