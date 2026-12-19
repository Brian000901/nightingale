"""Verified reuse of real provider word timestamps; never invent word timing."""
import math
import re
import statistics
from difflib import SequenceMatcher
import unicodedata

import cjk
from audio import ALIGNMENT_SAMPLE_RATE, load_audio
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
    """Reject partial, overlapping, malformed or non-monotonic word timing."""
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
    try:
        segments = parser(payload["data"])
        if len(segments) < 2 or len(segments) > 1000:
            return None
        previous_start, previous_end = -0.001, -0.001
        for seg in segments:
            if not seg["words"] or len(seg["words"]) > 2000:
                return None
            # Published word-sync records sometimes overlap neighboring
            # lines slightly (backing vocals). Preserve that source timing
            # rather than clamping it; reject large or backwards overlaps.
            if seg["start"] < previous_start or seg["start"] < previous_end - 1.0:
                return None
            previous = -0.001
            for word in seg["words"]:
                start, end = word["start"], word["end"]
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end
                        and start >= previous - 0.03):
                    return None
                previous = end
            previous_start, previous_end = seg["start"], max(previous_end, seg["end"])
        return segments
    except Exception as error:
        print(f"[nightingale:LOG] Invalid provider word timing ({type(error).__name__}); realigning", flush=True)
        return None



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
            # A multiline CC event may have several lines with identical
            # timestamps. Show both together without inventing separate cues.
            if segments and segments[-1]["start"] == start:
                segment = segments[-1]
                segment["text"] += " " + text
                segment["end"] = max(segment["end"], end)
                if (not any(word.get("estimated") for word in segment["words"] + words)
                        and segment["words"][-1]["end"] <= words[0]["start"]):
                    segment["words"].extend(words)
                else:
                    segment["words"] = [{"word": segment["text"], "start": start, "end": segment["end"], "estimated": True}]
            else:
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
    print(f"[nightingale:LOG] Reusing native YouTube caption timestamps: {len(segments)} cues", flush=True)
    return {"language": language, "segments": segments, "source": "lyrics"}


def automatic_caption_rejection(segments, audio):
    """Reject only clearly incomplete automatic tracks, without moving cues."""
    import numpy as np
    from audio import _windowed_rms

    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    characters = sum(len(_key(segment["text"])) for segment in segments)
    covered = 0.0
    previous_end = 0.0
    for segment in segments:
        start, end = segment["start"], min(duration, segment["end"])
        covered += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)

    # The same inexpensive check used on newly downloaded automatic captions
    # also catches older, already-cached fragments.
    if ((duration >= 60 and len(segments) < 3)
            or (duration >= 45 and characters < duration * 0.65 and covered < duration * 0.25)):
        return f"only {characters} characters over {covered:.1f}/{duration:.1f}s of caption cues"

    # Compare cue coverage with sustained audible vocals, rather than with
    # the whole video. Long intros and instrumental breaks need no captions.
    if duration < 30:
        return None
    rms = np.asarray(_windowed_rms(audio, ALIGNMENT_SAMPLE_RATE, 0.5))
    if not rms.size or not np.isfinite(rms).all():
        return None
    active = rms >= max(0.005, float(rms.max()) * 0.15)
    active_seconds = float(active.sum()) * 0.5
    if active_seconds < 15 or characters >= active_seconds:
        return None
    centers = (np.arange(len(rms)) + 0.5) * 0.5
    has_caption = np.zeros(len(rms), dtype=bool)
    for segment in segments:
        has_caption |= (centers >= segment["start"] - 0.5) & (centers <= segment["end"] + 0.5)
    covered_active = float((active & has_caption).sum()) * 0.5
    if covered_active < active_seconds * 0.25:
        return f"only {characters} characters covering {covered_active:.1f}/{active_seconds:.1f}s of active vocals"
    return None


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


def _provider_line_offset(segments, audio, language, device, cleanup):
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
    if len(candidates) > 24:
        candidates = [candidates[round(i * (len(candidates) - 1) / 23)] for i in range(24)]
    if len(candidates) < 2:
        return None
    aligned = align_with_fallback([window for _, window in candidates], audio, cjk.align_lang_code(language),
                                  align_device_for(device), cleanup, model_name=cjk.align_model_for(language))
    outputs = aligned.get("segments", [])
    if len(outputs) != len(candidates):
        return None
    observations = []
    for (segment, _), output in zip(candidates, outputs):
        offset = _offset_from_words(segment, output.get("words", []), True)
        if offset is not None:
            observations.append((segment["start"], offset))
    if len(observations) < 2:
        return None
    consensus = max(([item for item in observations if abs(item[1] - offset) <= 0.75]
                     for _, offset in observations),
                    key=lambda group: (len(group), group[-1][0] - group[0][0]))
    required = min(3, len(candidates))
    if len(consensus) < required or consensus[-1][0] - consensus[0][0] < duration * 0.35:
        return None
    offset = statistics.median(item[1] for item in consensus)
    print(f"[nightingale:LOG] Provider lyric timing corroborated by {len(consensus)}/{len(candidates)} "
          f"acoustic anchors (offset={offset:+.2f}s)", flush=True)
    return offset


def calibrate_line_windows(payload, vocals_path, device, language_override=None, pre_align_cleanup=None, expected_lines=None):
    """Corroborate external lyric sources with distributed acoustic anchors."""
    if not isinstance(payload, dict) or payload.get("format") != "provider_line_windows":
        return None
    try:
        segments = _youtube_cc(payload["data"])
    except Exception as error:
        print(f"[nightingale:LOG] Invalid caption line windows ({type(error).__name__}); using full alignment", flush=True)
        return None
    if len(segments) < 2 or len(segments) > 1000:
        return None
    if expected_lines:
        expected = _key("".join(expected_lines))
        actual = _key("".join(s["text"] for s in segments))
        if not expected or not actual or max(len(expected), len(actual)) > 15000:
            return None
        if SequenceMatcher(None, expected, actual, autojunk=False).ratio() < 0.97:
            return None
    audio = load_audio(vocals_path)
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    try:
        recording = float(payload["duration"])
        if not math.isfinite(recording) or abs(recording - duration) > 8.0 or segments[-1]["end"] > duration + 8.0:
            return None
        language = _language("".join(s["text"] for s in segments), payload.get("language_hint"), language_override)
        progress(75, "Checking lyric line timing...")
        offset = _provider_line_offset(segments, audio, language, device, pre_align_cleanup)
        if offset is None or segments[0]["start"] + offset < -0.05 or segments[-1]["start"] + offset >= duration:
            return None
        windows = []
        for segment in segments:
            start = round(max(0.0, segment["start"] + offset), 3)
            end = round(min(duration, max(start + 0.05, segment["end"] + offset)), 3)
            windows.append({"start": start, "end": end})
        progress(78, f"Lyric line windows calibrated ({offset:+.2f}s offset)")
        return windows
    except Exception as error:
        print(f"[nightingale:LOG] Could not calibrate caption line windows ({type(error).__name__}); using full alignment", flush=True)
        return None


def try_timed_lyrics(payload, vocals_path, device, language_override=None, pre_align_cleanup=None, expected_lines=None):
    if isinstance(payload, dict) and payload.get("format") in ("youtube_cc", "youtube_cc_lines"):
        audio = load_audio(vocals_path)
        return native_youtube_captions(payload, expected_lines, len(audio) / ALIGNMENT_SAMPLE_RATE, language_override)
    segments = parse_timing(payload)
    if not segments:
        return None
    if payload.get("language_hint") == "ja" and not any(
            "ぁ" <= ch <= "ヶ" or cjk._is_kanji(ch)
            for seg in segments for ch in seg["text"]):
        return None
    if expected_lines:
        expected = _key("".join(expected_lines))
        actual = _key("".join(s["text"] for s in segments))
        if not expected or not actual or max(len(expected), len(actual)) > 15000:
            return None
        if SequenceMatcher(None, expected, actual, autojunk=False).ratio() < 0.97:
            return None
    audio = load_audio(vocals_path)
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    try:
        recording = float(payload["duration"])
        # An offset is not a tempo/arrangement correction. Only use trusted
        # word timing for essentially the same length and in-range timeline.
        if not math.isfinite(recording) or abs(recording - duration) > 3.0 or segments[-1]["end"] > duration + 3.5:
            return None
        language = _language("".join(s["text"] for s in segments), payload.get("language_hint"), language_override)
        progress(75, "Checking first lyric line timing...")
        offset = _first_line_offset(segments[0], audio, language, device, pre_align_cleanup)
        if offset is None or segments[0]["start"] + offset < -0.05:
            return None
        if segments[-1]["end"] + offset > duration + 0.05:
            return None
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
        progress(90, f"Provider word timings verified ({offset:+.2f}s offset)")
        return {"language": language, "segments": segments, "source": "lyrics"}
    except Exception as error:
        print(f"[nightingale:LOG] Could not verify provider timing ({type(error).__name__}); realigning", flush=True)
        return None
