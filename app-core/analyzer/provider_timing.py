"""Verified reuse of real provider word timestamps; never invent word timing."""
import math
import re
import statistics
from difflib import SequenceMatcher
import unicodedata

from diagnostics import event, timed
import cjk
from audio import ALIGNMENT_SAMPLE_RATE, load_audio, silent_gaps
from analyzer_compat import align_device_for, align_with_fallback, progress


def _key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _word(text, start, end):
    return {"word": text, "start": float(start), "end": float(end)}


def _segment(text, words):
    if not words or _key(text) != _key("".join(w["word"] for w in words)):
        raise ValueError("incomplete provider word timestamps")
    return {"text": text.strip(), "start": words[0]["start"], "end": words[-1]["end"], "words": words}


def _mugen(data):
    result = []
    for line in data:
        start, end = float(line["start"]), float(line["end"])
        cursor = start
        words = []
        for item in line["fullText"]:
            tag_values = [v for tag in item.get("tags", []) for k, v in tag.items() if k.lower() in ("k", "kf", "ko")]
            if any("kt" in tag for tag in item.get("tags", [])) or len(tag_values) > 1:
                raise ValueError("unsupported ASS karaoke timing")
            text = item.get("text", "")
            if item.get("drawing") or text.startswith(("#|", "#｜")):
                if tag_values and float(tag_values[0]) != 0:
                    raise ValueError("timed drawing or ruby annotation")
                continue
            text = re.split(r"[|｜]", text, maxsplit=1)[0]
            duration = float(tag_values[0]) / 100 if tag_values else 0.0
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("invalid ASS karaoke duration")
            if _key(text):
                if duration <= 0:
                    raise ValueError("untimed syllable")
                words.append(_word(text, cursor, cursor + duration))
            elif text and words:
                # Non-sung spaces/punctuation are not separate timed words.
                words[-1]["word"] += text
            cursor += duration
        if words:
            if cursor > end + 0.25:
                raise ValueError("ASS durations exceed the line window")
            # Use base syllables, including their original spaces.
            result.append(_segment("".join(w["word"] for w in words), words))
        elif _key(line.get("text", "")):
            raise ValueError("line has no syllable timing")
    return result


def _lyricsfile(data):
    import yaml
    if not isinstance(data, str) or len(data) > 1024 * 1024:
        raise ValueError("invalid lyricsfile")
    document = yaml.safe_load(data)
    lines = document["lines"]
    if not isinstance(lines, list) or len(lines) > 1000:
        raise ValueError("invalid lyricsfile lines")
    result = []
    for line in lines:
        text = line.get("text", "")
        if not _key(text):
            continue
        entries = line["words"]
        if not isinstance(entries, list) or len(entries) > 2000:
            raise ValueError("invalid lyricsfile word list")
        words = []
        for index, word in enumerate(entries):
            # Lyricsfile permits an implicit end at the next word's start,
            # or the enclosing line's end for the final word.
            end = word.get("end_ms")
            if end is None:
                end = entries[index + 1]["start_ms"] if index + 1 < len(entries) else line["end_ms"]
            if not _key(word["text"]):
                if words:
                    words[-1]["word"] += word["text"]
                continue
            words.append(_word(word["text"], word["start_ms"] / 1000, end / 1000))
        segment = _segment(text, words)
        if ("start_ms" in line and segment["start"] < line["start_ms"]/1000 - 0.1
                or "end_ms" in line and segment["end"] > line["end_ms"]/1000 + 0.1):
            raise ValueError("word timestamps exceed lyricsfile line")
        result.append(segment)
    return result


def _yrc(data):
    result = []
    for line in data.splitlines():
        head = re.match(r"^\[(\d+),(\d+)\]", line)
        if not head:
            continue
        start, duration = (int(v) / 1000 for v in head.groups())
        body = line[head.end():]
        chunks = list(re.finditer(r"\((\d+),(\d+),\d+\)([^\n]*?)(?=\(\d+,\d+,\d+\)|$)", body))
        if not chunks or chunks[0].start() != 0:
            raise ValueError("incomplete YRC timing")
        words = [_word(m[3], int(m[1])/1000, (int(m[1])+int(m[2]))/1000)
                 for m in chunks if _key(m[3])]
        if words:
            segment = _segment("".join(w["word"] for w in words), words)
            if segment["start"] < start - 0.1 or segment["end"] > start + duration + 0.1:
                raise ValueError("YRC word exceeds line window")
            result.append(segment)
    return result


def _youtube_cc(data):
    if not isinstance(data, list) or len(data) > 1000:
        raise ValueError("invalid youtube_cc data")
    result = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("invalid youtube_cc entry")
        text = item.get("text", "")
        if not isinstance(text, str) or not _key(text):
            continue
        raw_words = item.get("words")
        if isinstance(raw_words, list):
            if not raw_words or len(raw_words) > 2000:
                raise ValueError("invalid youtube_cc words")
            words = [_word(w["word"], w["start"], w["end"]) for w in raw_words]
            for w in words:
                if not (math.isfinite(w["start"]) and math.isfinite(w["end"]) and 0 <= w["start"] < w["end"]):
                    raise ValueError("invalid youtube_cc word timestamps")
            result.append(_segment(text, words))
        else:
            start, end = float(item["start"]), float(item["end"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError("invalid youtube_cc timestamps")
            result.append(_segment(text, [_word(text, start, end)]))
    return result


def _youtube_cc_words(data):
    segments = _youtube_cc(data)
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("invalid youtube_cc entry")
        text = item.get("text", "")
        if not isinstance(text, str) or not _key(text):
            continue
        if not isinstance(item.get("words"), list):
            raise ValueError("youtube_cc requires word-level timestamps")
    return segments


def parse_timing(payload):
    """Validate word timing within each cue, allowing concurrent cues."""
    if not isinstance(payload, dict):
        return None
    parser = {
        "mugen": _mugen,
        "lyricsfile": _lyricsfile,
        "yrc": _yrc,
        "youtube_cc": _youtube_cc_words,
    }.get(payload.get("format"))
    if parser is None:
        return None
    def rejected(reason, **details):
        event("lyrics", "provider_word_parse", "rejected", format=payload.get("format"), reason=reason, **details)
        return None
    try:
        segments = parser(payload["data"])
        if len(segments) < 2 or len(segments) > 1000:
            return rejected("Invalid cue count", cues=len(segments))
        previous_start = -0.001
        for index, seg in enumerate(segments):
            if not seg["words"] or len(seg["words"]) > 2000:
                return rejected("Invalid word count", cue=index)
            # Distinct cues can overlap, but each cue must be internally ordered.
            if seg["start"] < previous_start:
                return rejected("Cue starts out of order", cue=index)
            previous = -0.001
            for word_index, word in enumerate(seg["words"]):
                start, end = word["start"], word["end"]
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end
                        and start >= previous - 0.03):
                    return rejected("Invalid or overlapping word timestamps within cue", cue=index, word_index=word_index, start=start if math.isfinite(start) else None, end=end if math.isfinite(end) else None, previous_end=previous)
                previous = end
            previous_start = seg["start"]
        return segments
    except Exception as error:
        print(f"[nightingale:LOG] Invalid provider word timing ({type(error).__name__}); realigning", flush=True)
        return rejected(str(error)[:300], error_type=type(error).__name__)



def _language(text, hint, override=None):
    if override and override not in ("auto", "unknown", "und"):
        return override
    if hint == "ja" and not cjk._has_hangul(text):
        return "ja"
    from multilingual import needs_multilingual, dominant_script_language
    if needs_multilingual([text]):
        return dominant_script_language(text)
    if any("ぁ" <= ch <= "ヶ" for ch in text):
        return "ja"
    if any(cjk._is_kanji(ch) for ch in text):
        return "ja" if hint == "ja" else "zh"
    if cjk._has_hangul(text):
        return "ko"
    return "ja" if hint == "ja" else "en"


def native_youtube_captions(payload, expected_lines, duration, language_override=None):
    """Reuse this video's original caption cues, including any native word times."""
    if not isinstance(payload, dict) or payload.get("format") not in ("youtube_cc", "youtube_cc_lines"):
        return None
    data = payload.get("data")
    if not isinstance(data, list) or not 2 <= len(data) <= 1000:
        return None
    try:
        recording = float(payload["duration"])
        if not math.isfinite(recording + duration) or abs(recording - duration) > 3.0:
            return None
        if expected_lines is not None and (len(data) != len(expected_lines) or any(
                _key(item["text"]) != _key(line) for item, line in zip(data, expected_lines))):
            return None
        segments = []
        duplicates = {}
        previous = -1.0
        for item in data:
            text = item["text"]
            start, end = float(item["start"]), float(item["end"])
            if (not isinstance(text, str) or not _key(text) or not math.isfinite(start + end)
                    or start < previous or not 0 <= start < min(end, duration) or end > duration + 3.5):
                return None
            previous = start
            end = min(duration, end)
            words = [{"word": text, "start": start, "end": end, "estimated": True}]
            raw_words = item.get("words")
            if isinstance(raw_words, list) and 0 < len(raw_words) <= 2000:
                try:
                    native = [_word(word["word"], word["start"], word["end"]) for word in raw_words]
                    if (_key("".join(word["word"] for word in native)) == _key(text)
                            and all(math.isfinite(word["start"] + word["end"])
                                    and start <= word["start"] < word["end"] <= float(item["end"])
                                    for word in native)
                            and all(right["start"] >= left["end"] for left, right in zip(native, native[1:]))
                            and native[-1]["start"] < end):
                        native[-1]["end"] = min(end, native[-1]["end"])
                        words = native
                except (KeyError, TypeError, ValueError):
                    pass  # Keep the actual line cue when word timing is malformed.
            key = (text, start, end)
            existing = next((segments[index] for index in duplicates.get(key, [])
                             if segments[index]["words"] == words
                             or segments[index]["words"][0].get("estimated") or words[0].get("estimated")), None)
            if existing is not None:
                if existing["words"][0].get("estimated") and not words[0].get("estimated"):
                    existing["words"] = words
                continue
            duplicates.setdefault(key, []).append(len(segments))
            segments.append({"text": text, "start": start, "end": end, "words": words})
    except (KeyError, TypeError, ValueError):
        return None

    from multilingual import needs_multilingual, _reading
    lines = [segment["text"] for segment in segments]
    hint = payload.get("language_hint")
    language = _language("".join(lines), hint, language_override)
    if needs_multilingual(lines):
        language = "mul"
    elif language_override in (None, "", "auto", "unknown", "und") and hint:
        from qwen_asr import language_code
        hinted = language_code(hint)
        if hinted and (language == "en" or (language == "zh" and hinted in ("zh", "yue"))):
            language = hinted
    for segment in segments:
        if language == "mul":
            for word in segment["words"]:
                _reading(word)
        elif cjk.is_supported_lang(language):
            cjk.attach_reading(segment["words"], language, line=segment["text"])
    print(f"[nightingale:LOG] Parsed native YouTube caption timestamps: {len(segments)} cues", flush=True)
    return {"language": language, "segments": segments, "source": "lyrics"}


def _anchor_window(first, language, duration):
    text = first["text"]
    if language == "ja":
        if any("ぁ" <= ch <= "ヶ" or cjk._is_kanji(ch) for ch in text):
            from transcribe import _has_mixed_japanese
            if _has_mixed_japanese(text):
                # The single anchor must have a known acoustic vocabulary.
                return None
            text = cjk.to_alignment_text(text, "ja")
        else:
            # A Japanese song with native lyrics can still start in English.
            language = "en"
    elif cjk.is_cjk(language):
        text = cjk.to_alignment_text(text, language)
    if len(_key(text)) < 4:
        return None
    start, end = first["start"], first["end"]
    window = {"text": text, "start": max(0., start - 3.5), "end": min(duration, end + 3.5)}
    return language, window


def _offset_from_words(first, words, line_level):
    start, end = first["start"], first["end"]
    timed = [w for w in words if w.get("start") is not None and w.get("end") is not None
             and w["end"] > w["start"]]
    if not words or len(timed) / len(words) < 0.85:
        return None
    scores = [float(w["score"]) for w in timed if w.get("score") is not None]
    if len(scores) < len(timed) * 0.8 or not all(math.isfinite(s) for s in scores) or statistics.median(scores) < 0.35:
        return None
    a, b = timed[0]["start"] - start, timed[-1]["end"] - end
    if line_level:
        if (abs(a) > 3.5
                or timed[-1]["end"] - timed[0]["start"] < 0.25
                or b > max(0.65, (end - start) * 0.20)
                or abs(b) > 5.0):
            return None
        return a
    if abs(a - b) > max(0.65, (end - start) * 0.20) or max(abs(a), abs(b)) > 3.5:
        return None
    return (a + b) / 2


def _first_line_offset(first, audio, language, device, cleanup):
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    candidate = _anchor_window(first, language, duration)
    if candidate is None:
        return None
    align_language, window = candidate
    aligned = align_with_fallback([window], audio, cjk.align_lang_code(align_language),
                                  align_device_for(device), cleanup, model_name=cjk.align_model_for(align_language))
    segments = aligned.get("segments", [])
    words = segments[0].get("words", []) if len(segments) == 1 else []
    return _offset_from_words(first, words, False)


# The existing provider sample budget and strict excerpt minimum are also
# the evidence requirements for adjudicating native captions.
PROVIDER_ANCHOR_LIMIT = 24
DISTRIBUTED_ANCHOR_MIN = 5


def _anchor_consensus(anchors, outputs, duration, mode, short_excerpt):
    """Score existing CTC windows without requesting inference or applying an offset."""
    from diagnostics import bounded_indices

    def samples(items):
        return [items[i][:2] for i in bounded_indices(len(items))]

    if len(outputs) != len(anchors):
        event("quality", "provider_anchor_consensus", "rejected", mode=mode, attempted=len(anchors),
              output_windows=len(outputs), reason="Anchor output count mismatch")
        return None, []
    observations = []
    for (segment, window), output in zip(anchors, outputs):
        words = output.get("words", [])
        offset = _offset_from_words(segment, words, True)
        if offset is not None:
            # A narrow search must have genuine acoustic evidence rather
            # than a forced token pinned to either edge of the window.
            timed = [word for word in words if word.get("start") is not None and word.get("end") is not None]
            if mode in ("local", "caption") and (
                    timed[0]["start"] <= window["start"] + 0.04 or timed[-1]["end"] >= window["end"] - 0.04):
                continue
            observations.append((segment["start"], offset, _key(segment["text"])))
    if len(observations) < 2:
        event("quality", "provider_anchor_consensus", "rejected", mode=mode, attempted=len(anchors),
              observations=samples(observations), reason="Insufficient acoustic matches")
        return None, observations
    consensus = max(([item for item in observations if abs(item[1] - offset) <= 0.75]
                     for _, offset, _ in observations),
                    key=lambda group: (len(group), group[-1][0] - group[0][0]))
    required = max(DISTRIBUTED_ANCHOR_MIN, math.ceil(len(anchors) * 0.25)) if short_excerpt else min(3, len(anchors))
    spread = consensus[-1][0] - consensus[0][0]
    # A hypothesized excerpt or an override of the language probe needs
    # tighter, distinct evidence distributed across the recording.
    excerpt_uncertain = short_excerpt and (
        consensus[0][0] > duration * 0.35 or consensus[-1][0] < duration * 0.75
        or spread < duration * 0.45 or len({item[2] for item in consensus}) < required
        or any(b[0] - a[0] > duration * 0.35 for a, b in zip(consensus, consensus[1:]))
        or max(item[1] for item in consensus) - min(item[1] for item in consensus) > 0.30)
    if (excerpt_uncertain or len(consensus) < required or spread < duration * 0.35
            or (mode in ("local", "caption") and len({item[2] for item in consensus}) < required)):
        event("quality", "provider_anchor_consensus", "rejected", mode=mode, attempted=len(anchors), matched=len(consensus),
              required=required, spread_seconds=spread, observations=samples(observations),
              reason="Insufficient distributed consensus")
        return None, observations
    offset = statistics.median(item[1] for item in consensus)
    event("quality", "provider_anchor_consensus", "accepted", mode=mode, matched=len(consensus), attempted=len(anchors),
          offset_seconds=offset, spread_seconds=spread, observations=samples(observations),
          consensus=samples(consensus))
    print(f"[nightingale:LOG] Lyric timing corroborated by {len(consensus)}/{len(anchors)} "
          f"acoustic anchors (offset={offset:+.2f}s, {mode})", flush=True)
    return offset, observations


def caption_anchor_check(cues, windows, outputs, duration, *, conflict):
    """Check primary vocal CTC evidence, never change native cue boundaries.

    A probe conflict needs affirmative, distinct evidence across the recording.
    On a language match, weak singing can be inconclusive. Only veto a full,
    distributed batch with no corroboration; sparse cues retain line timing.
    """
    if len(outputs) != len(cues) or len(windows) != len(cues):
        return None
    eligible = [((cue, window), output) for cue, window, output in zip(cues, windows, outputs)
                if len(_key(window["text"])) >= 4]
    if len(eligible) < DISTRIBUTED_ANCHOR_MIN:
        return None
    anchors, aligned = zip(*eligible)
    if not conflict:
        # Sparse evidence or missing backend scores cannot veto a language
        # match. Require scored windows distributed over a full anchor batch.
        scored = [cue for (cue, _), output in eligible
                  if any(w.get("score") is not None for w in output.get("words", []))]
        if (len(scored) < PROVIDER_ANCHOR_LIMIT or len({_key(cue["text"]) for cue in scored}) < 3
                or scored[-1]["start"] - scored[0]["start"] < duration * 0.35):
            return None
    offset, _ = _anchor_consensus(anchors, aligned, duration, "caption", short_excerpt=conflict)
    # Match the existing local search radius. Never calibrate YouTube time.
    return offset is not None and (not conflict or abs(float(offset)) <= 0.5)


def _provider_line_offset(segments, audio, language, device, cleanup, *, short_excerpt=False):
    """Use a consensus of independent acoustic anchors for database LRC.

    The first line can have low acoustic confidence in sung vocals. Do not
    discard the entire supplied timeline when several other well-separated
    lines corroborate a common offset. Batch one language to load CTC once.
    """
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    from multilingual import needs_multilingual, dominant_script_language
    multilingual = needs_multilingual([segment["text"] for segment in segments])
    candidates = []
    for segment in segments:
        # Mixed-script text cannot be a reliable monolingual CTC anchor.
        if multilingual and (needs_multilingual([segment["text"]]) or dominant_script_language(segment["text"]) != language):
            continue
        anchor = _anchor_window(segment, language, duration)
        if anchor is not None and anchor[0] == language:
            candidates.append((segment, anchor[1]))
    if len(candidates) > PROVIDER_ANCHOR_LIMIT:
        from diagnostics import bounded_indices
        candidates = [candidates[i] for i in bounded_indices(len(candidates), PROVIDER_ANCHOR_LIMIT)]
    if len(candidates) < 2:
        event("quality", "provider_anchor_consensus", "rejected", attempted=len(candidates), reason="Insufficient eligible anchor windows")
        return None
    def check(anchors, mode):
        aligned = align_with_fallback([window for _, window in anchors], audio, cjk.align_lang_code(language),
                                      align_device_for(device), cleanup, model_name=cjk.align_model_for(language))
        outputs = aligned.get("segments", [])
        return _anchor_consensus(anchors, outputs, duration, mode, short_excerpt)

    offset, observations = check(candidates, "wide")
    if offset is not None or not observations or len(candidates) < 3:
        return offset
    # Widely padded cues can include several identical rapid phrases. A
    # second, local check can disambiguate them when at least one wide anchor
    # already matched; the score, coverage and distributed consensus gates
    # are identical and repeated text alone cannot establish a match.
    local = [(segment, dict(window, start=max(0., segment["start"] - 0.5),
                            end=min(duration, segment["end"] + 0.5)))
             for segment, window in candidates]
    return check(local, "local")[0]


def independent_line_timing(payload, expected_lines):
    """An independent LRC must match the actual lyric rows one for one."""
    if not isinstance(payload, dict) or payload.get("format") != "yrc":
        return None
    candidate = payload.get("line_timing")
    if not isinstance(candidate, dict) or candidate.get("format") != "provider_line_windows":
        return None
    try:
        data = _youtube_cc(candidate["data"])
        if not 2 <= len(data) <= 1000 or len(data) != len(expected_lines or []) or any(
                _key(segment["text"]) != _key(line) for segment, line in zip(data, expected_lines)):
            event("lyrics", "provider_line_timing", "rejected", stage="independent_source", reason="Independent LRC rows differ from selected lyrics")
            return None
        duration = float(payload["duration"])
        if not math.isfinite(duration) or duration <= 0 or max(segment["end"] for segment in data) > duration + 8.0 or any(
                right["start"] < left["start"] for left, right in zip(data, data[1:])):
            event("lyrics", "provider_line_timing", "rejected", stage="independent_source", reason="Invalid independent LRC ordering or range")
            return None
        return dict(candidate, duration=duration)
    except (TypeError, KeyError, ValueError) as error:
        event("lyrics", "provider_line_timing", "rejected", stage="independent_source", reason=str(error)[:300])
        return None


def _netease_credit(text):
    label = re.split(r"[:：]", text.strip(), maxsplit=1)
    return (len(label) == 2 and label[0].strip().casefold() in {
        "作词", "作詞", "作曲", "编曲", "編曲", "制作", "製作", "混音", "母带", "母帶", "演唱", "歌手",
        "lyricist", "composer", "arranger", "producer"}) or text.strip().casefold().startswith(("纯音乐", "純音樂", "instrumental"))


def _crosscheck_yrc(segments, line_timing, lines):
    """Both formats describe the same recording; large relative shifts are contradictory.

    Only remove explicit credits when the independent lyric rows corroborate
    every remaining cue. A discrepancy cannot be resolved by the first-line
    word-timing probe alone. LRC still requires acoustic verification separately.
    """
    source = _youtube_cc(line_timing["data"])
    without_credits = [segment for segment in segments if not _netease_credit(segment["text"])]
    if len(without_credits) != len(lines) or any(_key(segment["text"]) != _key(line)
                                                for segment, line in zip(without_credits, lines)):
        event("lyrics", "provider_word_timing", "rejected", stage="crosscheck", reason="YRC and independent LRC lyric rows differ",
              word_cues=len(segments), lyric_cues=len(lines))
        return None
    offsets = [word["start"] - line["start"] for word, line in zip(without_credits, source)]
    median = statistics.median(offsets)
    conflicts = [{"line": i, "yrc_start": without_credits[i]["start"], "yrc_end": without_credits[i]["end"],
                  "lrc_start": source[i]["start"], "lrc_end": source[i]["end"], "difference": round(offset, 3)}
                 for i, offset in enumerate(offsets) if abs(offset - median) > 3.5]
    if conflicts:
        event("lyrics", "provider_word_timing", "rejected", stage="crosscheck", reason="YRC and LRC have inconsistent relative cue positions",
              removed_credits=len(segments)-len(without_credits), median_offset=median, conflicting_lines=len(conflicts), samples=conflicts[:24])
        return None
    event("lyrics", "provider_word_timing", "checked", stage="crosscheck", removed_credits=len(segments)-len(without_credits), median_offset=median)
    return without_credits


def _restrict_inferred_line_ends(windows, audio):
    """An LRC end inferred from the next onset is not a sung duration.

    If a sustained low-vocal region reaches the next cue (within normal
    one-second vocal-region padding), a preceding line should not search
    that region or the next singer's attack. Explicitly overlapping windows
    and pauses followed by vocals within the same cue are preserved.
    """
    from cue_windows import overlapping_indices
    gaps = silent_gaps(audio)
    concurrent = overlapping_indices([(window["start"], window["end"]) for window in windows])
    changes = []
    for i in range(len(windows) - 1):
        if i in concurrent:
            continue
        start, end = windows[i]["start"], windows[i]["end"]
        # This provider's plain LRC uses the next distinct start as its end.
        if abs(end - windows[i+1]["start"]) > 0.001:
            continue
        for gap_start, gap_end in gaps:
            if start + 0.25 <= gap_start < end and end - 1.0 <= gap_end <= end + 1.0:
                windows[i]["end"] = round(gap_start, 3)
                changes.append({"index": i, "original": [start, end], "restricted": [start, gap_start], "low_vocal_gap": [gap_start, gap_end]})
                break
    if changes:
        event("alignment", "inferred_line_windows", "restricted", reason="Sustained low-vocal gap reaches next lyric onset", count=len(changes), samples=changes[:24])
    return windows


@timed("provider_line_verification")
def calibrate_line_windows(payload, vocals_path, device, language_override=None, pre_align_cleanup=None, expected_lines=None):
    """Corroborate external lyric sources with distributed acoustic anchors."""
    if not isinstance(payload, dict) or payload.get("format") != "provider_line_windows":
        return None
    def reject(reason, **fields):
        event("lyrics", "provider_line_verification", "rejected", reason=reason, **fields)
        return None
    try:
        segments = _youtube_cc(payload["data"])
    except Exception as error:
        print(f"[nightingale:LOG] Invalid caption line windows ({type(error).__name__}); using full alignment", flush=True)
        return reject(str(error)[:300], stage="parse")
    if len(segments) < 2 or len(segments) > 1000:
        return reject("Invalid cue count", cues=len(segments))
    if expected_lines:
        expected = _key("".join(expected_lines))
        actual = _key("".join(s["text"] for s in segments))
        if not expected or not actual or max(len(expected), len(actual)) > 15000:
            return reject("Invalid normalized lyric length")
        ratio = SequenceMatcher(None, expected, actual, autojunk=False).ratio()
        if ratio < 0.97:
            return reject("Line timing text differs from reference", similarity=ratio)
    audio = load_audio(vocals_path)
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    try:
        recording = float(payload["duration"])
        if not math.isfinite(recording) or abs(recording - duration) > 8.0 or max(seg["end"] for seg in segments) > duration + 8.0:
            return reject("Recording duration or timing range incompatible", provider_duration=recording if math.isfinite(recording) else None, audio_duration=duration)
        language = _language("".join(s["text"] for s in segments), payload.get("language_hint"), language_override)
        progress(75, "Checking lyric line timing...")
        offset = _provider_line_offset(segments, audio, language, device, pre_align_cleanup)
        if offset is None or segments[0]["start"] + offset < -0.05 or segments[-1]["start"] + offset >= duration:
            return reject("Distributed acoustic anchors did not establish an in-range offset", offset_seconds=offset)
        windows = []
        for segment in segments:
            start = round(max(0.0, segment["start"] + offset), 3)
            end = round(min(duration, max(start + 0.05, segment["end"] + offset)), 3)
            windows.append({"start": start, "end": end})
        if payload.get("ends_inferred") is True:
            windows = _restrict_inferred_line_ends(windows, audio)
        from diagnostics import bounded_indices
        event("quality", "provider_line_windows", "calibrated", offset_seconds=offset, lines=len(windows),
              samples=[{"index": i, "source": [segments[i]["start"], segments[i]["end"]],
                        "corrected": [windows[i]["start"], windows[i]["end"]]} for i in bounded_indices(len(windows))])
        progress(78, f"Lyric line windows calibrated ({offset:+.2f}s offset)")
        return windows
    except Exception as error:
        print(f"[nightingale:LOG] Could not calibrate caption line windows ({type(error).__name__}); using full alignment", flush=True)
        return reject(str(error)[:300], stage="verification")


@timed("provider_word_verification")
def try_timed_lyrics(payload, vocals_path, device, language_override=None, pre_align_cleanup=None, expected_lines=None):
    if isinstance(payload, dict) and payload.get("format") in ("youtube_cc", "youtube_cc_lines"):
        audio = load_audio(vocals_path)
        return native_youtube_captions(payload, expected_lines, len(audio) / ALIGNMENT_SAMPLE_RATE, language_override)
    def rejected(stage, reason, **details):
        event("lyrics", "provider_word_timing", "rejected", stage=stage, reason=reason, **details)
        return None
    segments = parse_timing(payload)
    if not segments:
        return rejected("parse", "No valid word timing cues")
    independent = independent_line_timing(payload, expected_lines)
    if independent is not None:
        segments = _crosscheck_yrc(segments, independent, expected_lines)
        if segments is None:
            return None
    if payload.get("language_hint") == "ja" and not any(
            "ぁ" <= ch <= "ヶ" or cjk._is_kanji(ch)
            for seg in segments for ch in seg["text"]):
        return rejected("text", "Japanese timing contains no Japanese script")
    if expected_lines:
        expected = _key("".join(expected_lines))
        actual = _key("".join(s["text"] for s in segments))
        if not expected or not actual or max(len(expected), len(actual)) > 15000:
            return rejected("text", "Invalid normalized lyric length")
        ratio = SequenceMatcher(None, expected, actual, autojunk=False).ratio()
        if ratio < 0.97:
            return rejected("text", "Word timing text differs from selected lyrics", similarity=ratio, expected_lines=len(expected_lines), timed_lines=len(segments))
    audio = load_audio(vocals_path)
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    try:
        recording = float(payload["duration"])
        # An offset is not a tempo/arrangement correction. Only use trusted
        # word timing for essentially the same length and in-range timeline.
        if not math.isfinite(recording) or abs(recording - duration) > 3.0 or max(seg["end"] for seg in segments) > duration + 3.5:
            return rejected("duration", "Recording duration or cue range incompatible", provider_duration=recording if math.isfinite(recording) else None, audio_duration=duration)
        language = _language("".join(s["text"] for s in segments), payload.get("language_hint"), language_override)
        progress(75, "Checking first lyric line timing...")
        offset = _first_line_offset(segments[0], audio, language, device, pre_align_cleanup)
        if offset is None or segments[0]["start"] + offset < -0.05:
            return rejected("acoustic_anchor", "First lyric acoustic anchor failed or would start before audio", offset_seconds=offset)
        if max(seg["end"] for seg in segments) + offset > duration + 0.05:
            return rejected("range", "Corrected cue extends beyond audio", offset_seconds=offset)
        for segment in segments:
            for word in segment["words"]:
                start = round(max(0., word["start"] + offset), 3)
                end = round(min(duration, word["end"] + offset), 3)
                word["start"], word["end"] = start, end
            segment["start"], segment["end"] = segment["words"][0]["start"], segment["words"][-1]["end"]
            # No duplicate reading on already romanized Japanese text.
            if cjk.is_supported_lang(language) and (language != "ja" or any(
                    "ぁ" <= c <= "ヶ" or cjk._is_kanji(c) for c in segment["text"])):
                cjk.attach_reading(segment["words"], language, line=segment["text"])
        event("lyrics", "provider_word_timing", "accepted", offset_seconds=offset)
        progress(90, f"Provider word timings verified ({offset:+.2f}s offset)")
        return {"language": language, "segments": segments, "source": "lyrics"}
    except Exception as error:
        print(f"[nightingale:LOG] Could not verify provider timing ({type(error).__name__}); realigning", flush=True)
        return rejected("verification", str(error)[:300], error_type=type(error).__name__)
