"""IndexTTS-2.5 (bilibili IndexTeam; weights and code under the bilibili Model Use License Agreement, LICENSE here) on
the pack's TTS core: zero-shot speech in zh, en, ja, es and ar at 22.05 kHz.

A line goes text.py (normalised text -> token ids, language id) -> the GPT (gpt.py) conditioned on CAMPPlus' speaker
style (models/common/tts/campplus.py) and the emotion vector of w2v-BERT 2.0 features (emotion.py), guided by eight emotion weights
from a vector or QwenEmotion's reading of a text (qwen_emotion.py) -> 25 Hz semantic codes -> the
semantic codec (codec.py, 50 Hz features) -> Seed-VC's S2M flow-matching stage (s2m.py on models/common/tts/s2m.py, the
80-band mel after the reference's) -> BigVGAN v2 (models/common/tts/bigvgan.py, audio). engine.py drives them and registers TTS engine "indextts2"."""
from ..common import registry
from .engine import ENGINE, IndexTTS2Engine

registry.register("tts_engine", ENGINE, IndexTTS2Engine)
