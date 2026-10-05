"""The `tts` Names the speech test bodies read pack names through (tests/names.py), and fake engine
libraries.

`install(monkeypatch, tmp_path)` puts stand-ins for every library the TTS engines import into
sys.modules: chatterbox, perth, silero_vad, librosa, soundfile, safetensors.torch, qwen_tts,
faster_qwen3_tts, voxcpm, the BreezyVoice checkout's cosyvoice (with its utils/word_utils.py on disk),
hyperpyyaml, g2pw, onnxruntime, and huggingface_hub.snapshot_download; ComfyUI's models folder is moved under tmp_path,
the VRAM make_room and the GPU load are recorded instead of run. Each fake records the calls it gets
in `fake.calls` as (name, kwargs) with the arguments by name, so a test states which API calls an
engine makes, with which values. The fakes have the signatures of the sources the engines were
written from (resemble-ai/chatterbox 5de7a54 and the V3 Space, QwenLM/Qwen3-TTS 022e286,
faster-qwen3-tts 0.5.3, voxcpm 2.0.3, mtkresearch/BreezyVoice d592c9d).

Standard library only at module level; torch and numpy are imported inside install().
"""
import sys
import types
import unicodedata

from names import Names, Ref, Seam, refs, seams

tts = Names("tts", {
    **refs("libs.script", "VOICE_TYPE", "TtsVoice", "Route", "ANY", "parse_script", "parse_routes", "route",
           "join_style", "primary_language"),
    **refs("libs.av_types", "Script", "ScriptLine", "Speech", "SpeechLine", "SCRIPT_TYPE", "SPEECH_TYPE"),
    **refs("libs.audio", "audio_dict", "resample", "silence"),
    **refs("models.common.engine", "TTS_FOLDER", "EngineModel", "weights_dir", "fetch", "files_bytes", "loaded", "drop",
           "unload", "mono_samples", "wav_file", "output_samples", "seed_everything"),
    "missing_engine": Ref("libs.optional", "missing_package"),
    **seams("models.common.engine", "make_room", "_loaded"),
    "load_models": Seam(Ref("models.common.wrapper", "load_models")),
    "registry": Ref("models.common.registry"),
    "chatterbox": Ref("models.chatterbox.engine"),
    "reference": Ref("models.chatterbox.reference"),
    "qwen3": Ref("models.qwen3_tts.engine"),
    "voxcpm2": Ref("models.voxcpm2.engine"),
    "breezyvoice": Ref("models.breezyvoice.engine"),
    "frontend": Ref("models.breezyvoice.frontend"),
    **refs("pipelines.tts", "CONFIGS", "ChatterboxVoiceConfig", "Qwen3TTSVoiceConfig", "VoxCPM2VoiceConfig",
           "BreezyVoiceVoiceConfig", "make_voice", "tts_engine"),
    **refs("pipelines.speech_router", "SLOTS", "plan", "speak", "speak_line", "spoken_language"),
    **refs("nodes.tts", "BCVScriptParse", "BCVChatterboxVoice", "BCVQwen3TTSVoice", "BCVVoxCPM2Voice",
           "BCVBreezyVoiceVoice", "BCVSpeechRouter"),
    "drop_cached_models": Ref("nodes.full_clear", "drop_cached_models"),
    "AUDIO_CATEGORY": Ref("nodes.common", "AUDIO"),
})

# the BreezyVoice tables written as its utils/word_utils.py is written: a set, a dict wrapped in a
# defaultdict, a Counter (frequencies: rare < 500, polyphone threshold 10000)
WORD_UTILS = '''from collections import Counter, defaultdict
always_augment_chars = {"長"}
char2phn = {
    "好": ["ㄏㄠ3", "ㄏㄠ4"],
    "長": ["ㄔㄤ2", "ㄓㄤ3"],
    "行": ["ㄒㄧㄥ2", "ㄏㄤ2"],
}
char2phn = defaultdict(list, char2phn)
word_to_dataset_frequency = Counter({"好": 90000, "長": 50000, "行": 5000, "天": 80000, "氣": 40000, "鱻": 3})
'''


def module(name, **attrs):
    """A fake module `name` with `attrs`, with a module spec (transformers looks libraries up by spec)."""
    import importlib.machinery

    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    mod.__dict__.update(attrs)
    return mod


def install(monkeypatch, tmp_path):
    """Installs the fakes; returns the namespace a test drives and reads them through."""
    import numpy as np
    import torch

    # ComfyUI's model management, and the transformers it imports, see the real libraries
    import comfy.model_management  # noqa: F401
    import comfy.model_patcher  # noqa: F401
    import folder_paths

    fake = types.SimpleNamespace(calls=[], wavs={}, lengths={}, timestamps=[], speakers=["vivian", "ryan"],
                                 readings={}, downloads=[], rooms=[], loads=[], device=torch.device("cpu"), prefill=60)

    def record(name, **kwargs):
        fake.calls.append((name, kwargs))

    def named(name):
        return [kwargs for call, kwargs in fake.calls if call == name]

    fake.named = named

    def samples(text, rate, per_char):
        n = fake.lengths.get(text, len(text) * per_char)
        return np.linspace(-0.5, 0.5, n, dtype=np.float32), rate

    # --- ComfyUI's models folder, the downloads, the VRAM and the GPU load -------------------------
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})

    def snapshot_download(repo_id, local_dir, allow_patterns):
        """The files the patterns name (the engines name every file exactly), written into local_dir."""
        import os

        record("snapshot_download", repo_id=repo_id, local_dir=local_dir, allow_patterns=allow_patterns)
        for filename in allow_patterns:
            fake.downloads.append((repo_id, filename))
            path = os.path.join(local_dir, filename)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if filename.endswith(".pt") or filename.endswith(".pth"):
                torch.save({"weight": torch.zeros(4)}, path)
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("{}")
        return local_dir

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    def make_room(nbytes):
        fake.rooms.append(nbytes)
        return fake.device

    monkeypatch.setattr(tts, "make_room", make_room)
    monkeypatch.setattr(tts, "load_models", lambda *models: fake.loads.extend(m.label for m in models))
    monkeypatch.setattr(tts, "_loaded", {})

    # --- soundfile and librosa ----------------------------------------------------------------------
    def sf_write(path, data, samplerate, subtype=None):
        record("soundfile.write", path=path, samplerate=samplerate, subtype=subtype)
        fake.wavs[path] = (np.array(data, dtype=np.float32), samplerate)
        with open(path, "wb") as f:
            f.write(b"RIFF")

    def resample(y, orig_sr, target_sr):
        record("librosa.resample", orig_sr=orig_sr, target_sr=target_sr)
        n = round(len(y) * target_sr / orig_sr)
        return np.interp(np.arange(n) * orig_sr / target_sr, np.arange(len(y)), y).astype(np.float32)

    monkeypatch.setitem(sys.modules, "soundfile", module("soundfile", write=sf_write))
    monkeypatch.setitem(sys.modules, "librosa", module("librosa", resample=resample))
    monkeypatch.setitem(sys.modules, "safetensors.torch", module(
        "safetensors.torch", load_file=lambda path: (record("load_file", path=path), {"weight": torch.zeros(4)})[1]))

    # --- Chatterbox (mtl_tts.py and its models), Perth, Silero VAD -----------------------------------
    class Weights(torch.nn.Module):
        """A model's weights: one tiny layer; load_state_dict records what it got."""

        def __init__(self, name):
            super().__init__()
            self.name = name
            self.layer = torch.nn.Linear(2, 2, bias=False)

        def load_state_dict(self, state, strict=True):
            record(f"{self.name}.load_state_dict", keys=sorted(state), strict=strict)
            return types.SimpleNamespace(missing_keys=["layer.weight"], unexpected_keys=sorted(state))

    class T3Config:
        @classmethod
        def multilingual(cls):
            record("T3Config.multilingual")
            return cls()

    class Conditionals:
        def __init__(self, t3, gen):
            self.t3, self.gen = t3, gen

        @classmethod
        def load(cls, fpath, map_location="cpu"):
            record("Conditionals.load", fpath=fpath, map_location=map_location)
            return cls("builtin_t3", {"builtin": True})

        def to(self, device):
            return self

    class PerthImplicitWatermarker:
        """apply_watermark adds a mark the output keeps (the real one runs PerthNet on the CPU)."""

        def apply_watermark(self, wav, sample_rate):
            record("perth.apply_watermark", sample_rate=sample_rate)
            return wav + np.float32(0.25)

    class ChatterboxMultilingualTTS:
        def __init__(self, t3, s3gen, ve, tokenizer, device, conds=None):
            record("ChatterboxMultilingualTTS", device=device, conds=conds)
            self.t3, self.s3gen, self.ve, self.tokenizer, self.device, self.conds = t3, s3gen, ve, tokenizer, device, conds
            self.sr = 24000
            self.watermarker = PerthImplicitWatermarker()

        def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
            wav, rate = fake.wavs[wav_fpath]
            record("prepare_conditionals", wav=wav, rate=rate, exaggeration=exaggeration)
            self.conds = Conditionals(("t3", exaggeration), {"ref": wav})

        def generate(self, text, language_id, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5,
                     temperature=0.8, repetition_penalty=1.2, min_p=0.05, top_p=1.0):
            # as generate tokenizes (after its punc_norm, which these texts pass unchanged)
            self.tokenizer.text_to_tokens(text, language_id=language_id.lower() if language_id else None)
            record("chatterbox.generate", text=text, language_id=language_id, audio_prompt_path=audio_prompt_path,
                   exaggeration=exaggeration, cfg_weight=cfg_weight, temperature=temperature,
                   repetition_penalty=repetition_penalty, min_p=min_p, top_p=top_p, conds=self.conds,
                   watermarker=type(self.watermarker).__name__, seed=torch.initial_seed())
            self.conds.t3 = ("replaced", exaggeration)  # as generate does when the exaggeration differs
            wav, _ = samples(text, 24000, 960)
            return torch.from_numpy(self.watermarker.apply_watermark(wav, sample_rate=self.sr)).unsqueeze(0)

    class MTLTokenizer:
        """The package's tokenizer (5de7a54 models/tokenizers/tokenizer.py): encode lowercases and NFKD-decomposes by
        default, runs its zh (Cangjie), ja, he, ko and ru processing, prepends [lang] and writes the spaces as [SPACE];
        the ids are the code points of the string it encodes, which "MTLTokenizer.encode" records."""

        def __init__(self, path):
            record("MTLTokenizer", path=path)

        def cangjie_converter(self, text):
            return "".join(f"[cj_{c}]" if unicodedata.category(c) == "Lo" else c for c in text)

        def text_to_tokens(self, text, language_id=None, lowercase=True, nfkd_normalize=True):
            return torch.IntTensor(self.encode(text, language_id, lowercase, nfkd_normalize)).unsqueeze(0)

        def encode(self, txt, language_id=None, lowercase=True, nfkd_normalize=True):
            txt = txt.lower() if lowercase else txt
            txt = unicodedata.normalize("NFKD", txt) if nfkd_normalize else txt
            if language_id == "zh":
                txt = self.cangjie_converter(txt)
            elif language_id in ("ja", "he", "ko", "ru"):
                txt = f"<{language_id} processing:{txt}>"
            txt = (f"[{language_id.lower()}]{txt}" if language_id else txt).replace(" ", "[SPACE]")
            record("MTLTokenizer.encode", text=txt)
            return [ord(c) for c in txt]

    def add_russian_stress(text):
        record("add_russian_stress", text=text)
        return text.replace("о", "о\u0301")

    chatterbox_modules = {
        "chatterbox": module("chatterbox"),
        "chatterbox.models": module("chatterbox.models"),
        "chatterbox.models.s3gen": module("chatterbox.models.s3gen", S3Gen=lambda: Weights("s3gen")),
        "chatterbox.models.t3": module("chatterbox.models.t3", T3=lambda config: Weights("t3")),
        "chatterbox.models.t3.modules": module("chatterbox.models.t3.modules"),
        "chatterbox.models.t3.modules.t3_config": module("chatterbox.models.t3.modules.t3_config", T3Config=T3Config),
        "chatterbox.models.tokenizers": module("chatterbox.models.tokenizers", MTLTokenizer=MTLTokenizer),
        "chatterbox.models.tokenizers.tokenizer": module("chatterbox.models.tokenizers.tokenizer",
                                                         MTLTokenizer=MTLTokenizer, add_russian_stress=add_russian_stress),
        "chatterbox.models.voice_encoder": module("chatterbox.models.voice_encoder", VoiceEncoder=lambda: Weights("ve")),
        "chatterbox.mtl_tts": module("chatterbox.mtl_tts", ChatterboxMultilingualTTS=ChatterboxMultilingualTTS,
                                     Conditionals=Conditionals),
        "perth": module("perth", PerthImplicitWatermarker=PerthImplicitWatermarker),
    }

    def get_speech_timestamps(audio, model, sampling_rate, speech_pad_ms):
        record("get_speech_timestamps", samples=audio.numel(), sampling_rate=sampling_rate, speech_pad_ms=speech_pad_ms)
        return list(fake.timestamps)

    chatterbox_modules["silero_vad"] = module("silero_vad", get_speech_timestamps=get_speech_timestamps,
                                              load_silero_vad=lambda: (record("load_silero_vad"), "vad")[1])

    # --- Qwen3-TTS (qwen_tts.Qwen3TTSModel) and faster-qwen3-tts ---------------------------------------
    class Codec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(2, 2, bias=False)

    class Talker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(2, 2, bias=False)
            self.speech_tokenizer = types.SimpleNamespace(model=Codec())

    class Qwen3TTSModel:
        def __init__(self, path, kwargs):
            self.path, self.kwargs, self.model = path, kwargs, Talker()

        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
            record("Qwen3TTSModel.from_pretrained", path=pretrained_model_name_or_path, **kwargs)
            return cls(pretrained_model_name_or_path, kwargs)

        def get_supported_speakers(self):
            return sorted(fake.speakers)

        def create_voice_clone_prompt(self, ref_audio, ref_text=None, x_vector_only_mode=False):
            wav, rate = ref_audio
            record("create_voice_clone_prompt", wav=wav, rate=rate, ref_text=ref_text,
                   x_vector_only_mode=x_vector_only_mode)
            return [types.SimpleNamespace(ref_code=None if x_vector_only_mode else "codes", ref_spk_embedding="emb",
                                          x_vector_only_mode=x_vector_only_mode, icl_mode=not x_vector_only_mode,
                                          ref_text=ref_text)]

        def _speak(self, name, text, **kwargs):
            record(name, text=text, runtime=type(self).__name__, seed=torch.initial_seed(), **kwargs)
            wav, rate = samples(text, 24000, 1920)
            return [wav], rate

        def generate_voice_clone(self, text, language=None, ref_audio=None, ref_text=None, x_vector_only_mode=False,
                                 voice_clone_prompt=None, non_streaming_mode=False, **kwargs):
            return self._speak("generate_voice_clone", text, language=language, ref_text=ref_text,
                               voice_clone_prompt=voice_clone_prompt, **kwargs)

        def generate_voice_design(self, text, instruct, language=None, non_streaming_mode=True, **kwargs):
            return self._speak("generate_voice_design", text, instruct=instruct, language=language, **kwargs)

        def generate_custom_voice(self, text, speaker, language=None, instruct=None, non_streaming_mode=True,
                                  **kwargs):
            return self._speak("generate_custom_voice", text, speaker=speaker, language=language, instruct=instruct,
                               **kwargs)

    class StaticCache:
        """transformers' StaticCache as the talker graph fills it: get_seq_length is the tokens cached."""

        def __init__(self):
            self.length = 0

        def get_seq_length(self, layer_idx=0):
            return torch.tensor(self.length)

    class FasterQwen3TTS(Qwen3TTSModel):
        def __init__(self, path, kwargs, max_seq_len):
            super().__init__(path, kwargs)
            self.model = Qwen3TTSModel(path, kwargs)
            self.talker_graph = types.SimpleNamespace(max_seq_len=max_seq_len, static_cache=StaticCache())

        @classmethod
        def from_pretrained(cls, model_name, device="cuda", dtype=torch.bfloat16, attn_implementation="sdpa",
                            max_seq_len=2048, **kwargs):
            record("FasterQwen3TTS.from_pretrained", path=model_name, device=device, dtype=dtype,
                   attn_implementation=attn_implementation)
            return cls(model_name, {}, max_seq_len)

        def _speak(self, name, text, **kwargs):
            """fast_generate's decode loop: the prompt (fake.prefill tokens) in the static cache, then one token
            per codec frame up to EOS; where the cache ends (max_seq_len - 1 tokens cached) it stops without a
            word, the frames so far its audio."""
            wavs, rate = super()._speak(name, text, **kwargs)
            room = self.talker_graph.max_seq_len - fake.prefill  # the frames it can make
            frames = len(wavs[0]) // 1920
            if frames >= room:
                wavs = [wavs[0][:room * 1920]]
            self.talker_graph.static_cache.length = min(fake.prefill + frames, self.talker_graph.max_seq_len - 1)
            return wavs, rate

    def _default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
        """qwen-tts-hf 0.1.1.post1's _transformers_compat._default_rope_parameters, as it is written: the base
        from `config.rope_theta`. qwen_tts registers it as transformers' "default" RoPE when it is imported."""
        base = config.rope_theta
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
                                   / dim))
        return inv_freq, 1.0

    compat = module("qwen_tts._transformers_compat", _default_rope_parameters=_default_rope_parameters)
    qwen_modules = {
        "qwen_tts": module("qwen_tts", Qwen3TTSModel=Qwen3TTSModel, _transformers_compat=compat),
        "qwen_tts._transformers_compat": compat,
        "faster_qwen3_tts": module("faster_qwen3_tts", FasterQwen3TTS=FasterQwen3TTS),
    }

    # --- VoxCPM2 (voxcpm.VoxCPM, VoxCPM2Model) ---------------------------------------------------------
    class StaticKVCache:
        """minicpm4's StaticKVCache: a plain tensor, [2, layers, batch, kv heads, max length, head dim]."""

        def __init__(self, layers):
            self.kv_cache = torch.zeros(2, layers, 1, 2, 16, 4, dtype=torch.bfloat16)

    class VoxCPM2Model(torch.nn.Module):
        sample_rate = 48000

        def __init__(self, device):
            super().__init__()
            self.device = device
            self.layer = torch.nn.Linear(2, 2, bias=False)
            self.base_lm = types.SimpleNamespace(kv_cache=StaticKVCache(28), forward_step=lambda *a: None)
            self.residual_lm = types.SimpleNamespace(kv_cache=StaticKVCache(8), forward_step=lambda *a: None)
            # the modules VoxCPM2Model.optimize compiles besides the LMs' forward_step
            self.feat_encoder = torch.nn.Identity()
            self.feat_decoder = types.SimpleNamespace(estimator=torch.nn.Identity())

        def generate(self, target_text, max_len=2000, **kwargs):
            record("VoxCPM2Model.generate", target_text=target_text, max_len=max_len)
            return torch.zeros(1, 480)

        def build_prompt_cache(self, prompt_text=None, prompt_wav_path=None, reference_wav_path=None,
                               trim_silence_vad=False):
            record("build_prompt_cache", prompt_text=prompt_text,
                   prompt_wav=fake.wavs[prompt_wav_path] if prompt_wav_path else None,
                   reference_wav=fake.wavs[reference_wav_path] if reference_wav_path else None,
                   same_file=prompt_wav_path == reference_wav_path)
            return {"mode": "cache", "prompt_text": prompt_text}

        def generate_with_prompt_cache(self, target_text, prompt_cache, min_len=2, max_len=2000,
                                       inference_timesteps=10, cfg_value=2.0, retry_badcase=False,
                                       retry_badcase_max_times=3, retry_badcase_ratio_threshold=6.0,
                                       streaming_prefix_len=4):
            # 2.0.3 takes no seed (only the unreleased git f0c787f does): the generators' state is what seeds it
            record("generate_with_prompt_cache", target_text=target_text, prompt_cache=prompt_cache, min_len=min_len,
                   max_len=max_len, inference_timesteps=inference_timesteps, cfg_value=cfg_value,
                   retry_badcase=retry_badcase, retry_badcase_max_times=retry_badcase_max_times,
                   retry_badcase_ratio_threshold=retry_badcase_ratio_threshold, seed=torch.initial_seed())
            wav, _ = samples(target_text, 48000, 2000)
            return torch.from_numpy(wav).unsqueeze(0), None, None

    class VoxCPM:
        def __init__(self, device):
            self.tts_model = VoxCPM2Model(device)

        @classmethod
        def from_pretrained(cls, hf_model_id="openbmb/VoxCPM2", load_denoiser=True, optimize=True, device=None,
                            **kwargs):
            record("VoxCPM.from_pretrained", hf_model_id=hf_model_id, load_denoiser=load_denoiser, optimize=optimize,
                   device=device)
            return cls(device)

    class TextNormalizer:
        def normalize(self, text):
            record("TextNormalizer.normalize", text=text)
            return text.upper()

    vox_modules = {
        "voxcpm": module("voxcpm", VoxCPM=VoxCPM),
        "voxcpm.utils": module("voxcpm.utils"),
        "voxcpm.utils.text_normalize": module("voxcpm.utils.text_normalize", TextNormalizer=TextNormalizer),
    }

    # --- BreezyVoice: its checkout's cosyvoice, hyperpyyaml, g2pw ---------------------------------------
    checkout = tmp_path / "BreezyVoice"
    (checkout / "cosyvoice").mkdir(parents=True)
    (checkout / "utils").mkdir()
    (checkout / "cosyvoice" / "__init__.py").write_text("")
    (checkout / "utils" / "word_utils.py").write_text(WORD_UTILS, encoding="utf-8")
    fake.checkout = checkout

    class Normalizer:
        """WeTextProcessing's stand-in: marks the text it normalised."""

        def __init__(self, mark):
            self.mark = mark

        def normalize(self, text):
            return text + self.mark

    class InferenceSession:
        def __init__(self, path, sess_options=None, providers=None):
            record("onnxruntime.InferenceSession", path=path, sess_options=sess_options, providers=providers)
            self.path, self.sess_options, self.providers = path, sess_options, providers

    class SessionOptions:
        graph_optimization_level = None

    onnxruntime = module("onnxruntime", InferenceSession=InferenceSession, SessionOptions=SessionOptions,
                         GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="ORT_ENABLE_ALL"))

    class CosyVoiceFrontEnd:
        """cosyvoice/cli/frontend.py: both ONNX sessions built in __init__, the speech tokenizer's on CUDA when
        torch sees it; frontend_zero_shot's inputs, the text tokens being the texts themselves here."""

        def __init__(self, get_tokenizer, feat_extractor, model_dir, campplus_model, speech_tokenizer_model,
                     spk2info="", instruct=False, allowed_special="all"):
            record("CosyVoiceFrontEnd", model_dir=model_dir, campplus_model=campplus_model,
                   speech_tokenizer_model=speech_tokenizer_model, spk2info=spk2info, instruct=instruct,
                   allowed_special=allowed_special)
            self.campplus_session = InferenceSession(campplus_model, providers=["CPUExecutionProvider"])
            self.speech_tokenizer_session = InferenceSession(speech_tokenizer_model, providers=["CUDAExecutionProvider"])
            self.use_ttsfrd = False
            self.zh_tn_model, self.en_tn_model = Normalizer("。"), Normalizer("")
            self.inflect_parser = "inflect"

        def _extract_text_token(self, text):
            record("_extract_text_token", text=text)
            return text, len(text)

        def frontend_zero_shot(self, tts_text, prompt_text, prompt_speech_16k):
            record("frontend_zero_shot", tts_text=tts_text, prompt_text=prompt_text, prompt_speech_16k=prompt_speech_16k,
                   speech_tokenizer=self.speech_tokenizer_session.providers)
            text, text_len = self._extract_text_token(tts_text)
            prompt, prompt_len = self._extract_text_token(prompt_text)
            tokens = ("speech tokens", prompt_speech_16k)
            return {"text": text, "text_len": text_len, "prompt_text": prompt, "prompt_text_len": prompt_len,
                    "llm_prompt_speech_token": tokens, "llm_prompt_speech_token_len": 2,
                    "flow_prompt_speech_token": tokens, "flow_prompt_speech_token_len": 2,
                    "prompt_speech_feat": ("mel", prompt_speech_16k), "prompt_speech_feat_len": 3,
                    "llm_embedding": "embedding", "flow_embedding": "embedding"}

    class CosyVoiceModel:
        def __init__(self, llm, flow, hift):
            self.llm, self.flow, self.hift = llm, flow, hift

        def load(self, llm_model, flow_model, hift_model):
            record("CosyVoiceModel.load", llm_model=llm_model, flow_model=flow_model, hift_model=hift_model)

        def inference(self, **model_input):
            record("CosyVoiceModel.inference", seed=torch.initial_seed(), **model_input)
            wav, _ = samples(model_input["text"], 22050, 900)
            return {"tts_speech": torch.from_numpy(wav).unsqueeze(0)}

    import re

    frontend_utils = module(
        "cosyvoice.utils.frontend_utils",
        contains_chinese=lambda text: bool(re.search(r"[一-鿿]", text)),
        replace_blank=lambda text: text, replace_corner_mark=lambda text: text,
        remove_bracket=lambda text: text.replace("（", "").replace("）", ""),
        spell_out_number=lambda text, parser: text.replace("2", "two"))

    def load_hyperpyyaml(f):
        record("load_hyperpyyaml", path=f.name)
        return {"llm": Weights("llm"), "flow": Weights("flow"), "hift": Weights("hift"), "get_tokenizer": "tokenizer",
                "feat_extractor": "mel", "allowed_special": "all", "sample_rate": 22050}

    def g2pw_converter(model_dir="G2PWModel/"):
        record("G2PWConverter", model_dir=model_dir)
        return lambda text: [[fake.readings.get(char) for char in text]]

    breezy_modules = {
        "cosyvoice": module("cosyvoice", __file__=str(checkout / "cosyvoice" / "__init__.py")),
        "cosyvoice.cli": module("cosyvoice.cli"),
        "cosyvoice.cli.frontend": module("cosyvoice.cli.frontend", CosyVoiceFrontEnd=CosyVoiceFrontEnd),
        "cosyvoice.cli.model": module("cosyvoice.cli.model", CosyVoiceModel=CosyVoiceModel),
        "cosyvoice.utils": module("cosyvoice.utils", frontend_utils=frontend_utils),
        "cosyvoice.utils.frontend_utils": frontend_utils,
        "hyperpyyaml": module("hyperpyyaml", load_hyperpyyaml=load_hyperpyyaml),
        "g2pw": module("g2pw", G2PWConverter=g2pw_converter),
        "onnxruntime": onnxruntime,
    }

    for name, mod in {**chatterbox_modules, **qwen_modules, **vox_modules, **breezy_modules}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    fake.modules = {"chatterbox": chatterbox_modules, "qwen": qwen_modules, "voxcpm": vox_modules,
                    "breezyvoice": breezy_modules}
    return fake


def remove(monkeypatch, *names):
    """Makes the modules `names` unimportable (a missing engine)."""
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


def reference(seconds=3.0, rate=44100, channels=2):
    """AUDIO: a sine per channel, as a reference clip."""
    import math

    import torch

    t = torch.arange(round(seconds * rate), dtype=torch.float32) / rate
    wave = torch.stack([0.3 * torch.sin(2 * math.pi * (200 + 50 * c) * t) for c in range(channels)])
    return {"waveform": wave[None], "sample_rate": rate}
