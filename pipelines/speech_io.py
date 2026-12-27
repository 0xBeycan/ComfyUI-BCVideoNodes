"""The speech file and the speech view. A BCV_SPEECH is kept as one lossless FLAC (PyAV): its audio, and
its lines as JSON in the file's `bcv_speech` tag ({"version": 1, "lines": [...]}, the SpeechLine keys).
Save Speech writes it into output/speech/, Load Speech reads it back, Speech Preview writes it into the
temp folder; each returns the payload the frontend's speech view reads (the file, the duration, the
rate, the lines), which the Prompt Timeline returns too.

FLAC stores whole numbers: the samples are written at 24 bits (round(x * 2^23)), so a speech read back
is the speech on the 24-bit grid (at most 2^-24 from each sample, far below 16-bit audio's own step;
+1.0 becomes the largest 24-bit value, 1 - 2^-23), with its sample count and rate; a file read back and written again is the same, sample for sample. A
sample beyond full scale is clipped to it, with a warning. The lines' start_s and end_s are written as
they are (JSON keeps a float exactly), so they fall on the same samples of the audio read back.

The file carries a SEEKTABLE, which FFmpeg's FLAC muxer does not write: without one a browser seeks by
a binary search over the frames, and Chromium's demuxer fails it at some positions (in a silent tail of
small frames), after which the player cannot play the file. The table is added to the written file
(_add_seektable), one point per SEEK_SECONDS of audio; the audio frames stay the encoder's, byte for byte.
"""
import bisect
import json
import os
import struct

from ..libs import log
from ..libs.audio import audio_seconds, check_clip
from ..libs.av_timing import line_spans
from ..libs.av_types import SpeechLine
from ..libs.server import temp_file

TAG = "bcv_speech"  # the FLAC tag (a Vorbis comment) that holds the lines
VERSION = 1
SPEECH_FOLDER = "speech"  # Save Speech's folder in ComfyUI's output folder, which Load Speech lists
EXTENSION = "flac"
BITS = 24  # FLAC's sample size here: PyAV's encoder writes 32-bit samples as their top 24 bits
LINE_KEYS = tuple(SpeechLine.__annotations__)
NO_LINES = "no speech lines in this file: load it with Load Audio and run Speech Segments"
SEEK_SECONDS = 1  # a seek point per second of audio (metaflac's --add-seekpoint default is one per 10 s)
_PADDING, _SEEKTABLE = 1, 3  # FLAC metadata block types


def _lines(lines):
    """`lines` as plain dicts of exactly the SpeechLine keys, in their order; raises naming a missing key."""
    try:
        return [{key: line[key] for key in LINE_KEYS} for line in lines]
    except KeyError as error:
        raise ValueError(f"a speech line has no {error.args[0]!r}: a line holds {', '.join(LINE_KEYS)}.") from None


def view_payload(speech, filename, subfolder, folder_type):
    """The speech view's payload for `speech` stored as `filename` in `subfolder` of ComfyUI's
    `folder_type` folder ("temp", "output", "input"): the file the view plays, the speech's duration
    in seconds and rate, and its lines."""
    audio = speech["audio"]
    return {"audio": {"filename": filename, "subfolder": subfolder, "type": folder_type},
            "duration": audio_seconds(audio), "sample_rate": audio["sample_rate"], "lines": _lines(speech["lines"])}


def write_speech(speech, path, metadata=None):
    """Writes `speech` (BCV_SPEECH) as a FLAC file at `path`: its audio at 24 bits, its lines in the TAG,
    and `metadata` (name -> a string or a JSON-able value) as more tags. Raises unless the audio is one
    clip and the lines lie in order inside it."""
    import av
    import numpy as np
    import torch

    audio = speech["audio"]
    check_clip(audio, "the speech's audio")
    wave, rate = audio["waveform"][0], audio["sample_rate"]
    lines = _lines(speech["lines"])
    line_spans(lines, wave.shape[-1], rate)
    full = 2 ** (BITS - 1)
    clipped = int((wave.abs() > 1).sum())
    if clipped:
        log.warning(f"{clipped} samples of the speech beyond full scale (peak {float(wave.abs().max()):.3f}) are "
                    f"clipped to it in {os.path.basename(path)}")
    levels = torch.round(wave.float() * full).clamp_(-full, full - 1).to(torch.int32) * 2 ** (32 - BITS)
    layout = av.AudioLayout(f"{wave.shape[0]}c").name
    try:
        with av.open(path, "w", format=EXTENSION) as container:
            container.metadata[TAG] = json.dumps({"version": VERSION, "lines": lines}, ensure_ascii=False)
            for key, value in (metadata or {}).items():
                container.metadata[key] = value if isinstance(value, str) else json.dumps(value)
            stream = container.add_stream(EXTENSION, rate=rate, layout=layout)
            stream.codec_context.format = "s32"
            # packed: the channels interleaved, one row
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(levels.T.cpu().numpy()).reshape(1, -1),
                                               format="s32", layout=layout)
            frame.sample_rate = rate
            frame.pts = 0
            frames = []  # (first sample, bytes) of each FLAC frame, which the muxer writes back to back
            for packets in (stream.encode(frame), stream.encode(None)):
                # read before muxing, which takes the packet's data; the last packet is empty (the final
                # STREAMINFO rides on it)
                frames += [(packet.pts, packet.size) for packet in packets if packet.size]
                container.mux(packets)
        _add_seektable(path, frames, wave.shape[-1], rate)
    except BaseException:
        # a half-written file would take the next counter value and not load
        if os.path.exists(path):
            os.remove(path)
        raise


def _add_seektable(path, frames, samples, rate):
    """Puts a SEEKTABLE block into the FLAC file at `path` that FFmpeg wrote, whose `frames` (first sample,
    bytes) the encoder returned in file order and whose audio holds `samples` samples at `rate`. A point
    per SEEK_SECONDS: the frame that holds that second's first sample (its first sample, its offset from
    the first frame's header, its sample count), as libFLAC fills metaflac's --add-seekpoint. The block
    goes before PADDING and takes its room out of it (PADDING dropped when too small); the frames stay as
    they are. Raises when the frames are not where the encoder's packets put them."""
    with open(path, "rb") as file:
        data = file.read()
    blocks, at = [], 4  # (type, body) of each metadata block after the "fLaC" marker
    while True:
        head, size = data[at], int.from_bytes(data[at + 1:at + 4], "big")
        blocks.append((head & 0x7F, data[at + 4:at + 4 + size]))
        at += 4 + size
        if head & 0x80:  # the last metadata block
            break
    audio, offsets, offset = data[at:], [], 0
    for _, size in frames:
        offsets.append(offset)
        offset += size
    # a frame header starts with the sync code 0xFFF8 (fixed block size) or 0xFFF9 (variable)
    if offset != len(audio) or any(audio[o:o + 2] not in (b"\xff\xf8", b"\xff\xf9") for o in offsets):
        raise RuntimeError(f"{os.path.basename(path)}: the FLAC frames are not where the encoder's packets put them "
                           f"(has PyAV's FLAC muxer changed?), so its seek table cannot be written.")
    starts = [first for first, _ in frames]
    ends = starts[1:] + [samples]
    points = sorted({bisect.bisect_right(starts, t) - 1 for t in range(0, samples, SEEK_SECONDS * rate)})
    table = b"".join(struct.pack(">QQH", starts[i], offsets[i], ends[i] - starts[i]) for i in points)
    padding = next((i for i, (kind, _) in enumerate(blocks) if kind == _PADDING), len(blocks))
    room = len(blocks[padding][1]) - 4 - len(table) if padding < len(blocks) else -1
    blocks[padding:padding + 1] = [(_SEEKTABLE, table)] + ([(_PADDING, bytes(room))] if room >= 0 else [])
    with open(path, "wb") as file:
        file.write(b"fLaC")
        for i, (kind, body) in enumerate(blocks):
            file.write(bytes([kind | (0x80 if i == len(blocks) - 1 else 0)]) + len(body).to_bytes(3, "big") + body)
        file.write(audio)


def read_speech(path):
    """The BCV_SPEECH of the speech file at `path`: its audio (float32, one clip) and the lines of its
    TAG. Raises NO_LINES for a file without the tag (a plain recording)."""
    import av

    from ..libs.video_decode import read_audio

    name = os.path.basename(path)
    with av.open(path) as container:
        tag = next((value for key, value in container.metadata.items() if key.lower() == TAG), None)
        if tag is None or not container.streams.audio:
            raise ValueError(NO_LINES)
        stream = container.streams.audio[0]
        if stream.duration is None:
            raise ValueError(f"{name}: the length of its audio is unknown; save the speech again with Save Speech.")
        seconds = float(stream.duration * stream.time_base)
    try:
        record = json.loads(tag)
        version = record.get("version")
        if version != VERSION:
            raise ValueError(f"version {version!r}; this pack reads version {VERSION}")
        lines = _lines(record["lines"])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{name}: its {TAG} tag holds no speech lines this pack reads ({error}); save the speech "
                         f"again with Save Speech.") from None
    audio = read_audio(path, 0.0, seconds)
    line_spans(lines, audio["waveform"].shape[-1], audio["sample_rate"])
    return {"audio": audio, "lines": lines}


def speech_view_payload(speech, prefix):
    """The speech view's payload of `speech`, written as a speech file into ComfyUI's temp folder under a
    name of its own (libs/server.temp_file: <prefix>.<8 hex digits>.flac): Speech Preview's, and the Prompt
    Timeline's with a speech connected."""
    path, filename = temp_file(prefix, EXTENSION)
    write_speech(speech, path)
    return view_payload(speech, filename, "", "temp")


def save_speech(speech, filename_prefix, metadata=None):
    """Save Speech: `speech` written as output/speech/<filename_prefix>_<counter>.flac (ComfyUI's file name
    rules: subfolders in the prefix, the next free counter, the time tokens %year% to %second%; `metadata`,
    the workflow, as more tags); the speech view's payload of the saved file."""
    import folder_paths

    root = os.path.join(folder_paths.get_output_directory(), SPEECH_FOLDER)
    folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, root)
    filename = f"{name}_{counter:05}.{EXTENSION}"
    write_speech(speech, os.path.join(folder, filename), metadata)
    return view_payload(speech, filename, os.path.join(SPEECH_FOLDER, subfolder) if subfolder else SPEECH_FOLDER,
                        "output")
