# Derived from Zyphra/fusealign-multilingual (3f11097, Apache-2.0): fusealign_hub/aligner.py (FuseAlignAligner:
# _forward_batch, _forward_group, intervals_batch, _long, align_batch; load_aligner).
# Modified: ported onto this pack's layers; the approximate word times of a long recording are the caller's (its
# Whisper anchoring is not ported).
"""FuseAlign v2's word-level forced alignment: 16 kHz mono clips and their words -> per word its start and end in
seconds (1 ms grid) and its presence probability.

- The words go to the model as Dia's prompt: the speaker id 1, a space, then the words' UTF-8 bytes joined by spaces;
  each word pools the encoded bytes it spans. A word without a letter or a digit (punctuation) is not sent: it is
  zero-long at the end of the word before it.
- A clip up to MAX_SECONDS whose words take at most longform.MAX_TEXT_BYTES is one forward; clips share padded
  forwards, sorted by length, at most `batch` clips and BATCH_SAMPLES padded samples each (a padded clip scores as it
  would alone, but for bf16 rounding on CUDA). A longer clip is aligned long-form (longform.py): routed by
  approximate word times the caller gives (`anchors`: an ASR's words, {word, start, end} in the clip's seconds; empty:
  the VAD character-time map) and its speech regions (`regions`: Silero VAD's, in seconds), its chunks forwarded
  together and stitched.
- A word whose presence is under PRESENCE_THRESHOLD, every word of a clip under one 512-sample patch and a word no
  chunk can hold are unplaced: unplaced words share the gap between their placed neighbours equally (the paper's
  fallback). There is no snapping and no order repair.

The checkpoint (FILES, `fusealign-hub/1`: the network fp32 under `model.`, Dia's text encoder bf16 under
`text_encoder.`, their configs in the metadata; the caller's `precision` picks the release's file or its int8 ConvRot
file, the Linears of the network's transformer blocks and of the encoder's layers in int8 ConvRot on core's
mixed-precision operations, each part computing in its own dtype) is downloaded on first use into
ComfyUI/models/asr/<REPO's name>/ from beycanai/tts-models' copy, and kept in the speech engines' cache under
ComfyUI's model management. The aligner runs at
PyTorch's default float32 precision whatever another node's job left set (engine.default_precision)."""
import os
import unicodedata

import torch

from ..common import engine
from ..common.operations import speech_operations
from ..common.tts import weights
from . import longform
from .net import Args, DiaConfig, FuseAlign, TextEncoder, cast_autocast_weights

SAMPLE_RATE = 16000
MAX_SECONDS = 30.0
PRESENCE_THRESHOLD = 0.1
BATCH = 64
# padded samples per forward (Zyphra measured 4.4 GB of CUDA memory for 64 corpus-like spans, ~1 GB of it weights)
BATCH_SAMPLES = 960 * SAMPLE_RATE
REPO = "Zyphra/zyphra-fusealign-v2"
# the file each precision loads: the int8 ConvRot one (scripts/convert_tts_models.py) or the release's
# fusealign-multilingual-v2.safetensors with cast_autocast_weights' layers in bf16 (scripts/slim_models.py; then the
# release's own, which earlier versions downloaded), named by their precisions (the TTS engines' precision names)
INT8, BF16 = "INT8 ConvRot", "BF16"
FILES = {INT8: ("fusealign-multilingual-v2_int8_convrot.safetensors",),
         BF16: ("fusealign-multilingual-v2_bf16_fp32.safetensors", "fusealign-multilingual-v2_fp32_bf16.safetensors")}
FORMAT = "fusealign-hub/1"
FOLDER = "asr"  # ComfyUI's model folder, as the ASR engines' (models/asr/engine.FOLDER)
LABEL = "FuseAlign v2"


def wordy(token):
    """Whether `token` holds a letter or a digit: anything to say."""
    return any(unicodedata.category(ch)[0] in "LN" for ch in token)


def long_form(samples, tokens):
    """Whether a clip of `samples` (16 kHz) and its `tokens` is aligned long-form: over MAX_SECONDS, or its tokens joined
    by spaces over longform.MAX_TEXT_BYTES UTF-8 bytes."""
    return samples > MAX_SECONDS * SAMPLE_RATE or len(" ".join(tokens).encode("utf-8")) > longform.MAX_TEXT_BYTES


class Aligner:
    """The network and its text encoder on `device` (their weights there), aligning in padded forwards of at most
    `batch` clips (batch 1: each clip's outputs exactly as alone)."""

    def __init__(self, net: FuseAlign, text_encoder: TextEncoder, device, batch=BATCH):
        self.net, self.text_encoder, self.device, self.batch = net, text_encoder, torch.device(device), batch

    def _forward_batch(self, items):
        """(intervals | None, presence) per word of each (16 kHz clip, words) item, in order: the items with words
        length-sorted into groups of at most `batch` clips and BATCH_SAMPLES padded samples."""
        from comfy import model_management

        results = [([], []) for _ in items]
        order = sorted((i for i, (_, words) in enumerate(items) if words), key=lambda i: items[i][0].numel())
        groups, group = [], []
        for i in order:
            # ascending lengths: this item's is its group's padded length
            if group and (len(group) == self.batch or (len(group) + 1) * items[i][0].numel() > BATCH_SAMPLES):
                groups.append(group)
                group = []
            group.append(i)
        if group:
            groups.append(group)
        for group in groups:
            model_management.throw_exception_if_processing_interrupted()
            for i, result in zip(group, self._forward_group([items[i] for i in group])):
                results[i] = result
        return results

    def _forward_group(self, items):
        """One padded forward over (clip, words) items: (intervals | None, presence) per word; the word spans count
        UTF-8 bytes after Dia's two prefix tokens."""
        net, device = self.net, self.device
        id_rows, span_rows = [], []
        for wav, words in items:
            if wav.numel() < net.args.patch_window:
                raise ValueError("A clip FuseAlign aligns must hold at least one 512-sample patch.")
            transcript, spans = bytearray(), []
            for index, word in enumerate(words):
                if index:
                    transcript.append(32)
                start = len(transcript)
                transcript.extend(word.encode("utf-8"))
                spans.append((start, len(transcript)))
            if len(transcript) > longform.MAX_TEXT_BYTES:
                raise ValueError(f"A transcript over {longform.MAX_TEXT_BYTES} UTF-8 bytes is aligned long-form.")
            id_rows.append([1, 32, *transcript])
            span_rows.append(spans)
        batch, max_ids, max_words = len(items), max(map(len, id_rows)), max(map(len, span_rows))
        wav = torch.zeros(batch, max(w.numel() for w, _ in items))
        text_ids = torch.zeros(batch, max_ids, dtype=torch.long)
        text_mask = torch.zeros(batch, max_ids, dtype=torch.bool)
        word_spans = torch.zeros(batch, max_words, 2, dtype=torch.long)
        word_mask = torch.zeros(batch, max_words, dtype=torch.bool)
        for row, ((clip, _), ids, spans) in enumerate(zip(items, id_rows, span_rows)):
            wav[row, :clip.numel()] = clip
            text_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            text_mask[row, :len(ids)] = True
            word_spans[row, :len(spans)] = torch.tensor(spans, dtype=torch.long)
            word_mask[row, :len(spans)] = True
        wav_lengths = torch.tensor([w.numel() for w, _ in items], dtype=torch.long)
        wav, wav_lengths, text_ids, text_mask, word_spans, word_mask = (
            t.to(device) for t in (wav, wav_lengths, text_ids, text_mask, word_spans, word_mask))
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                    enabled=device.type == "cuda"):
            text_feats = self.text_encoder(text_ids, text_mask)
            if device.type != "cuda":  # the text encoder stays bf16; the network computes in fp32 off CUDA
                text_feats = text_feats.float()
            predictions = net(wav, wav_lengths, text_feats, text_mask, word_spans, word_mask)
            frames = torch.arange(predictions["start_logits"].shape[-1], device=device)
            beyond = frames[None, None, :] >= predictions["frame_lengths"][:, None, None]
            start = predictions["start_logits"].masked_fill(beyond, float("-inf")).argmax(dim=-1)
            end = torch.maximum(predictions["end_logits"].masked_fill(beyond, float("-inf")).argmax(dim=-1), start)
            decoded = torch.stack((start, end), dim=-1).cpu().tolist()
            # a forward can come back NaN for a clip (Zyphra saw it on some sub-second clips): its words unplaced
            presence = predictions["presence_logits"].sigmoid().nan_to_num(0.0).cpu().tolist()
        results = []
        for row, spans in enumerate(span_rows):
            probs = presence[row][:len(spans)]
            results.append(([(a / 1000.0, b / 1000.0) if p >= PRESENCE_THRESHOLD else None
                             for (a, b), p in zip(decoded[row], probs)], probs))
        return results

    @engine.default_precision()
    def intervals(self, waves, word_lists, anchors=None, regions=None):
        """Per clip of `waves` (1-D float 16 kHz), (intervals | None, presence) per word of its words: under one patch
        every word unplaced; up to MAX_SECONDS and MAX_TEXT_BYTES one forward (shared with the other short clips);
        otherwise long-form, by its `anchors` and `regions` (the module docstring; both needed)."""
        anchors = anchors or [None] * len(waves)
        regions = regions or [None] * len(waves)
        if not len(waves) == len(word_lists) == len(anchors) == len(regions):
            raise ValueError("The clips, their words, anchors and regions differ in number.")
        results, short, short_at = [None] * len(waves), [], []
        for i, (wav, words) in enumerate(zip(waves, word_lists)):
            if wav.dim() != 1:
                raise ValueError("FuseAlign aligns mono 1-D waveforms.")
            if not words:
                results[i] = ([], [])
            elif wav.numel() < self.net.args.patch_window:
                results[i] = ([None] * len(words), [0.0] * len(words))
            elif not long_form(wav.numel(), words):
                short.append((wav, words))
                short_at.append(i)
            else:
                if anchors[i] is None or regions[i] is None:
                    raise ValueError("A clip aligned long-form needs its anchors (an ASR's words, or none) and its "
                                     "speech regions.")
                results[i] = self._long(wav, words, anchors[i], regions[i])
        for i, result in zip(short_at, self._forward_batch(short)):
            results[i] = result
        return results

    def _long(self, wav, words, anchors, regions):
        """Approximate times, chunks around cores, one batched forward over the chunks, stitched."""
        duration = wav.numel() / SAMPLE_RATE
        approx = longform.approximate_times(words, anchors, regions, duration)
        # plan_chunks raises for a word no chunk can hold, which would fail the whole clip: such words stay unplaced
        skipped = longform.unroutable(words, approx)
        keep = [i for i in range(len(words)) if i not in skipped]
        chunks = longform.plan_chunks([words[i] for i in keep], [approx[i] for i in keep], regions, duration)
        for chunk in chunks:
            chunk["indices"] = [keep[i] for i in chunk["indices"]]
        items, offsets = [], []
        for chunk in chunks:
            start_seconds, end_seconds = chunk["audio"]
            first = max(0, min(wav.numel(), round(start_seconds * SAMPLE_RATE)))
            last = max(first, min(wav.numel(), round(end_seconds * SAMPLE_RATE)))
            items.append((wav[first:last], [words[index] for index in chunk["indices"]]))
            offsets.append(first / SAMPLE_RATE)
        predictions, presences = [], []
        for offset, (found, probs) in zip(offsets, self._forward_batch(items)):
            predictions.append([None if iv is None else (iv[0] + offset, iv[1] + offset) for iv in found])
            presences.append(probs)
        stitched = longform.stitch_predictions(len(words), chunks, predictions)
        presence, taken = [0.0] * len(words), [False] * len(words)
        for chunk, placed, probs in zip(chunks, predictions, presences, strict=True):
            for index, iv, p in zip(chunk["indices"], placed, probs, strict=True):
                if stitched[index] is not None:
                    if not taken[index] and iv == stitched[index]:
                        presence[index], taken[index] = p, True
                else:
                    presence[index] = max(presence[index], p)
        return stitched, presence

    @engine.default_precision()
    def words(self, waves, token_lists, anchors=None, regions=None):
        """Per clip of `waves` (1-D float 16 kHz), one {word, start, end, presence, placed} per token of its tokens
        (non-empty strings without whitespace), in order, times in seconds: the tokens with a letter or a digit
        aligned (intervals), unplaced ones given the uniform fallback; the others zero-long at the previous token's end
        (the first placed start before any), presence 0, not placed."""
        for tokens in token_lists:
            if any(not isinstance(t, str) or not t or any(ch.isspace() for ch in t) for t in tokens):
                raise ValueError("FuseAlign's tokens must be non-empty strings without whitespace.")
        spoken = [[k for k, token in enumerate(tokens) if wordy(token)] for tokens in token_lists]
        found = self.intervals(waves, [[tokens[k] for k in ks] for tokens, ks in zip(token_lists, spoken)], anchors,
                               regions)
        out = []
        for wav, tokens, ks, (ivs, probs) in zip(waves, token_lists, spoken, found):
            filled = longform.fill_unplaced(ivs, wav.numel() / SAMPLE_RATE)
            by_token = {k: (filled[j], probs[j], ivs[j] is not None) for j, k in enumerate(ks)}
            first_start = filled[0][0] if filled else 0.0
            previous_end, words = None, []
            for k, token in enumerate(tokens):
                if k in by_token:
                    (start, end), p, placed = by_token[k]
                    words.append({"word": token, "start": start, "end": end, "presence": p, "placed": placed})
                    previous_end = end
                else:
                    t = previous_end if previous_end is not None else first_start
                    words.append({"word": token, "start": t, "end": t, "presence": 0.0, "placed": False})
                    previous_end = t
            out.append(words)
        return out


def _build(precision):
    from ..common.download import TTS_MODELS, file_held, model_dir

    name = file_held(FOLDER, REPO.rsplit("/", 1)[-1], FILES[precision])
    folder = model_dir(FOLDER, REPO.rsplit("/", 1)[-1], (name,), TTS_MODELS)
    state, metadata = weights.read(os.path.join(folder, name))
    if metadata.get("format") != FORMAT:
        raise ValueError(f"{name} is not a {FORMAT} checkpoint (its format: {metadata.get('format')!r}): use the file "
                         "the node downloads.")
    parts = {"model.": {}, "text_encoder.": {}}
    for key, value in state.items():
        prefix = next((p for p in parts if key.startswith(p)), None)
        if prefix is None:
            raise ValueError(f"{name} holds an unexpected tensor {key!r}: use the file the node downloads.")
        parts[prefix][key.removeprefix(prefix)] = value
    # the network computes in fp32 but for what cast_autocast_weights stores in bf16 again
    parts["model."] = weights.widened(parts["model."])
    device = engine.compute_device()
    args, config = Args(**weights.config(metadata, "model_args")), DiaConfig.of(weights.config(metadata,
                                                                                                "text_encoder_config"))
    # each part on operations computing in its own dtype: the network float32, the encoder bf16
    net_ops = speech_operations(parts["model."], torch.float32, device)
    net = weights.build(lambda: FuseAlign(args, net_ops), parts["model."]).eval()
    if device.type == "cuda":  # it computes under bf16 autocast there
        cast_autocast_weights(net)
    text_ops = speech_operations(parts["text_encoder."], torch.bfloat16, device)
    text_encoder = weights.build(lambda: TextEncoder(config, text_ops), parts["text_encoder."]).eval()
    return engine.EngineModel(f"{LABEL} ({precision})", (net, text_encoder), {"model": net, "text_encoder": text_encoder})


def load(precision):
    """The Aligner of FuseAlign v2 from `precision`'s file (FILES), its weights on the compute device (built and
    downloaded the first time)."""
    loaded = engine.loaded(("fusealign", REPO, precision), f"{LABEL} ({precision})", lambda: _build(precision))
    net, text_encoder = loaded.load()
    return Aligner(net, text_encoder, loaded.device)
