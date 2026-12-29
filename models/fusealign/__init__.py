"""FuseAlign v2 (Zyphra; Apache-2.0, its text encoder from nari-labs/Dia-1.6B-0626, Apache-2.0): a word-level forced
aligner, a recording and its words -> each word's start and end on a 1 ms grid and its presence probability; the word
timer of ZONOS3-Mini Speech Edit (pipelines/fusealign.py). Outside the registry: aligner.load keeps the model in the
speech engines' cache (models/common/engine.py)."""
