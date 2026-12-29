"""Seed-VC (Plachtaa/seed-vc; code and weights GPL-3.0, models/common/tts/LICENSE-GPL-3.0): zero-shot voice
conversion, its v1 offline speech model at 22.05 kHz. A source speech goes whisper.py (Whisper-small's encoder:
content features) -> the S2M (models/common/tts/s2m.py: length regulator and DiT flow matching, conditioned on the
reference's mel and CAMPPlus style; IndexTTS-2.5 runs it too) -> BigVGAN v2 (models/common/tts/bigvgan.py); engine.py
drives them. Not a
registry family: Seed-VC Convert (nodes/voice.py, pipelines/seedvc.py) calls engine.convert."""
