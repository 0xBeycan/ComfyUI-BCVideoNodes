# Derived from Zyphra/fusealign-multilingual (3f11097, Apache-2.0): fusealign_hub/longform.py.
# Modified: ported onto this pack's layers; the anchors' word keys keep every script's letters (below).
"""FuseAlign's long-form routing (the paper's Appendix G.3): approximate word times, cores of at most 26 s with 2 s
of context cut at silences, the chunks' predictions stitched; and the paper's uniform fallback for unplaced words.

One change from Zyphra's code: an anchor (an ASR's word) matches a transcript word on their letters and digits of any
script, lower-cased (`_key`). Zyphra keeps only a-z and 0-9, which leaves every word of a non-Latin script empty, so
such words all equal each other and the matcher pairs them by position, whatever was said; and an empty key here
matches nothing. On Latin text without diacritics the two keys are the same."""
import difflib
import unicodedata
from bisect import bisect_left, bisect_right

CORE_SECONDS = 26.0
CONTEXT_SECONDS = 2.0
MAX_TEXT_BYTES = 1022  # Dia reads 1024 tokens, its two prefix tokens included


def _oversized_start_group(words, approx):
    previous, size = None, 0
    for word, (start, _) in zip(words, approx):
        size = size + 1 if start == previous else 0
        size += len(word.encode("utf-8"))
        if size > MAX_TEXT_BYTES:
            return True
        previous = start
    return False


def unroutable(words, approx) -> set:
    """Indices of the words no chunk can hold: one over MAX_TEXT_BYTES, and every word of a run sharing one approximate
    start (no time cut separates them) whose text, once those are left out, is over it too."""
    out = {i for i, word in enumerate(words) if len(word.encode("utf-8")) > MAX_TEXT_BYTES}
    run, size, previous = [], 0, None
    for i, (word, (start, _)) in enumerate(zip(words, approx)):
        if i in out:
            continue
        length = len(word.encode("utf-8"))
        if run and start == previous:
            run.append(i)
            size += 1 + length
        else:
            if size > MAX_TEXT_BYTES:
                out.update(run)
            run, size = [i], length
        previous = start
    if size > MAX_TEXT_BYTES:
        out.update(run)
    return out


def _speech_intervals(speech_regions, duration):
    """The speech regions ({start, end} or (start, end) seconds) clipped to the recording and merged."""
    intervals = []
    for region in speech_regions:
        start, end = (region["start"], region["end"]) if isinstance(region, dict) else region
        start, end = max(0.0, float(start)), min(duration, float(end))
        if end > start:
            intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _speech_fallback(words, speech_regions, duration):
    """The VAD character-time map: the words laid over the speech regions by their characters."""
    regions = _speech_intervals(speech_regions, duration)
    if not regions:
        return [(0.0, 0.0) for _ in words]
    cumulative = [0.0]
    for start, end in regions:
        cumulative.append(cumulative[-1] + end - start)
    lengths = [len(word) for word in words]
    if not sum(lengths):
        lengths = [1] * len(words)
    total_chars = sum(lengths)

    def recording_time(speech_time, *, is_end):
        # at a seam between regions a start belongs to the next region and an end to the one before, so a word
        # ending at a seam takes no silence
        search = bisect_left if is_end else bisect_right
        index = max(0, min(len(regions) - 1, search(cumulative, speech_time) - 1))
        return regions[index][0] + speech_time - cumulative[index]

    times, chars = [], 0
    for length in lengths:
        start = recording_time(cumulative[-1] * chars / total_chars, is_end=False)
        chars += length
        end = recording_time(cumulative[-1] * chars / total_chars, is_end=True)
        times.append((start, max(start, end)))
    return times


def _key(word):
    """What an anchor and a transcript word are matched on: their letters and digits, case-folded."""
    return "".join(ch for ch in word.casefold() if unicodedata.category(ch)[0] in "LN")


def approximate_times(words, asr_words, speech_regions, duration):
    """(start, end) seconds per word of `words`: the anchors `asr_words` ({word, start, end}) matched to them and
    gated, the words between interpolated; too few anchors, or a run sharing one start over MAX_TEXT_BYTES, give the
    VAD character-time map instead."""
    if not words:
        return []
    asr = [word for word in asr_words if word.get("start") is not None and word.get("end") is not None]
    # an empty key (a word of punctuation alone) is a value of its own, equal to nothing
    matcher = difflib.SequenceMatcher(None, [_key(word) or ("word", i) for i, word in enumerate(words)],
                                      [_key(word["word"]) or ("asr", j) for j, word in enumerate(asr)],
                                      autojunk=False)
    candidates = [(target + offset, source + offset) for target, source, size in matcher.get_matching_blocks()
                  for offset in range(size)]
    anchors = []
    for target, source in candidates:
        start, end = float(asr[source]["start"]), float(asr[source]["end"])
        if not anchors or start - anchors[-1][2] <= 10.0 + 0.5 * (target - anchors[-1][0] - 1):
            anchors.append((target, start, end))
    minimum = 1 if len(words) <= 2 else 2
    if len(anchors) < minimum or len(anchors) < 0.5 * len(candidates):
        return _speech_fallback(words, speech_regions, duration)

    times: list = [None] * len(words)  # each set below: by its anchor, else by a spread between anchors
    for index, start, end in anchors:
        times[index] = (start, end)

    def spread(lo, hi, start, end):
        count = hi - lo
        for offset in range(count):
            times[lo + offset] = (start + (end - start) * offset / count, start + (end - start) * (offset + 1) / count)

    first, last = anchors[0], anchors[-1]
    spread(0, first[0], float(asr[0]["start"]), first[1])
    for left, right in zip(anchors, anchors[1:]):
        spread(left[0] + 1, right[0], left[2], right[1])
    spread(last[0] + 1, len(words), last[2], float(asr[-1]["end"]))
    previous_start = float("-inf")
    result = []
    for start, end in times:
        start = max(start, previous_start)
        result.append((start, max(start, end)))
        previous_start = start
    if _oversized_start_group(words, result):
        # no time cut separates words that share one start: such a run over MAX_TEXT_BYTES takes the VAD map
        return _speech_fallback(words, speech_regions, duration)
    return result


def _cut_tiers(approx, speech_regions, duration):
    """The cut points, best first: the midpoints of silences of 0.5 s or more that no word's approximate interval
    covers, every such silence's midpoint, the midpoints between words."""
    silences, previous_end = [], 0.0
    for start, end in _speech_intervals(speech_regions, duration):
        if start - previous_end >= 0.5:
            silences.append((start + previous_end) / 2.0)
        previous_end = end
    if duration - previous_end >= 0.5:
        silences.append((duration + previous_end) / 2.0)
    # silence midpoints against the union of the words' intervals (running maximum of the ends: overlaps)
    starts, furthest_ends, furthest = [], [], float("-inf")
    for start, end in sorted(approx):
        starts.append(start)
        furthest = max(furthest, end)
        furthest_ends.append(furthest)
    safe = []
    for point in silences:
        index = bisect_right(starts, point) - 1
        if index < 0 or furthest_ends[index] < point:
            safe.append(point)
    word_gaps = sorted({(left[1] + right[0]) / 2.0 for left, right in zip(approx, approx[1:])})
    return safe, silences, word_gaps


def plan_chunks(words, approx, speech_regions, duration):
    """[{core, audio, indices}]: cores of at most CORE_SECONDS, their audio CONTEXT_SECONDS wider on each side, and the
    words each holds (its own by approximate start, and its neighbours the context overlaps); a chunk whose text is
    over MAX_TEXT_BYTES first loses the context's words, then its core is split at a cut point, again and again."""
    if not words:
        return []
    if len(words) != len(approx):
        raise ValueError("Word and approximate-time counts differ")
    starts = [float(interval[0]) for interval in approx]
    byte_prefix = [0]
    for word in words:
        length = len(word.encode("utf-8"))
        if length > MAX_TEXT_BYTES:
            raise ValueError(f"A single word exceeds the {MAX_TEXT_BYTES}-byte transcript limit")
        byte_prefix.append(byte_prefix[-1] + length)

    def text_bytes(lo, hi):
        return byte_prefix[hi] - byte_prefix[lo] + max(0, hi - lo - 1)

    if _oversized_start_group(words, approx):
        raise ValueError(f"Words sharing an approximate start exceed the {MAX_TEXT_BYTES}-byte limit")
    tiers = _cut_tiers(approx, speech_regions, duration)
    cores, a = [], 0.0
    while duration - a > CORE_SECONDS:
        b = a + CORE_SECONDS
        for tier in tiers:
            right = bisect_right(tier, b)
            if right and tier[right - 1] > a:
                b = tier[right - 1]
                break
        cores.append((a, b))
        a = b
    cores.append((a, float(duration)))

    def route(core):
        a, b = core
        audio = (max(0.0, a - CONTEXT_SECONDS), min(duration, b + CONTEXT_SECONDS))
        # the first and the last core also own the starts on the recording's outer edges
        owned_lo = 0 if a == 0.0 else bisect_left(starts, a)
        owned_hi = len(words) if b == duration else bisect_left(starts, b)
        lo, hi = owned_lo, owned_hi

        def overlaps(index):
            start, end = approx[index]
            return start < audio[1] and end > audio[0]

        while lo > 0 and overlaps(lo - 1):
            lo -= 1
        while hi < len(words) and overlaps(hi):
            hi += 1
        if text_bytes(lo, hi) > MAX_TEXT_BYTES:
            lo, hi = owned_lo, owned_hi
        if text_bytes(lo, hi) <= MAX_TEXT_BYTES:
            return {"core": core, "audio": audio, "indices": list(range(lo, hi))}
        return None

    result, pending = [], list(reversed(cores))
    while pending:
        core = pending.pop()
        chunk = route(core)
        if chunk is not None:
            result.append(chunk)
            continue
        a, b = core
        midpoint = cut = (a + b) / 2.0
        for tier in tiers:
            lo, hi = bisect_right(tier, a), bisect_left(tier, b)
            if lo < hi:
                near = bisect_left(tier, midpoint, lo, hi)
                cut = min(tier[max(lo, near - 1):min(hi, near + 1)], key=lambda point: (abs(point - midpoint), -point))
                break
        if not a < cut < b:
            raise ValueError("Cannot split an oversized transcript at distinct recording times")
        pending.append((cut, b))
        pending.append((a, cut))
    return result


def stitch_predictions(n_words, chunks, predictions):
    """One placed prediction (recording seconds) per word: a centre inside its chunk's core beats any outside; inside,
    the largest margin to the core's edges; outside, the smallest distance to the core; ties keep the first chunk's."""
    result = [None] * n_words
    priorities = [None] * n_words
    for chunk, placed in zip(chunks, predictions, strict=True):
        a, b = chunk["core"]
        for index, interval in zip(chunk["indices"], placed, strict=True):
            if interval is None:
                continue
            start, end = interval
            center = (start + end) / 2.0
            priority = (1, min(center - a, b - center)) if a <= center <= b else (0, -max(a - center, center - b))
            if priorities[index] is None or priority > priorities[index]:
                priorities[index] = priority
                result[index] = (start, end)
    return result


def fill_unplaced(intervals, duration):
    """Each maximal run of None split into equal parts of the gap around it (a leading gap from 0, a trailing one to
    `duration`, all of the clip when nothing is placed); placed intervals kept as they are (no clamping, reordering or
    overlap repair)."""
    filled = list(intervals)
    index = 0
    while index < len(filled):
        if filled[index] is not None:
            index += 1
            continue
        lo = index
        while index < len(filled) and filled[index] is None:
            index += 1
        left = filled[lo - 1][1] if lo else 0.0
        right = filled[index][0] if index < len(filled) else duration
        width = (right - left) / (index - lo)
        for offset in range(index - lo):
            filled[lo + offset] = (left + offset * width,
                                   right if lo + offset + 1 == index else left + (offset + 1) * width)
    return filled
