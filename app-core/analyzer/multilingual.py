"""Source-preserving forced alignment for lyrics that switch writing systems."""

import math
import statistics
import unicodedata
from collections import Counter

import cjk
from diagnostics import event


def _script(char, japanese=False):
    code = ord(char)
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
        return "ko"
    if "ぁ" <= char <= "ゖ" or "ァ" <= char <= "ヶ":
        return "ja"
    if cjk._is_kanji(char):
        return "ja" if japanese else "zh"
    if char.isalpha() and "LATIN" in unicodedata.name(char, ""):
        return "latin"
    return None


def script_counts(text):
    text = unicodedata.normalize("NFKC", text)
    japanese = any("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ" for ch in text)
    return Counter(kind for ch in text if (kind := _script(ch, japanese)))


def needs_multilingual(lines):
    counts = script_counts("\n".join(lines))
    scripts = {kind for kind, count in counts.items() if count >= (6 if kind == "latin" else 2)}
    # Ordinary Japanese/English songs keep their established code-switch
    # path. A few kana in predominantly Latin lyrics are a different case.
    if scripts == {"ja", "latin"}:
        return counts["ja"] <= 8 and counts["latin"] >= max(40, 8 * counts["ja"])
    return len(scripts) >= 2


def dominant_script_language(text):
    counts = script_counts(text)
    if not counts:
        return None
    kind = counts.most_common(1)[0][0]
    return "en" if kind == "latin" else kind


def _alignment_text(line):
    """Add token boundaries between scripts without altering display text."""
    line = unicodedata.normalize("NFKC", line)
    japanese = any(_script(ch) == "ja" for ch in line)
    previous = None
    output = []
    for ch in line:
        kind = _script(ch, japanese)
        if kind and previous and kind != previous and output and not output[-1].isspace():
            output.append(" ")
        output.append(ch)
        if ch.isspace():
            previous = None
        elif kind:
            previous = kind
    return "".join(output)


def _key(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _script_language(text):
    counts = script_counts(text)
    # An estimated source line may include Latin words together with one
    # CJK language. Still provide its reading while keeping the whole line.
    cjk_kinds = set(counts) - {"latin"}
    if len(cjk_kinds) != 1:
        return None
    kind = next(iter(cjk_kinds))
    return kind if kind in ("ja", "ko", "zh") else None


def _reading(word):
    language = _script_language(word["word"])
    if language:
        word["language"] = language
        cjk.attach_reading([word], language)


def _estimated_line(line, start, end):
    word = {"word": line, "start": round(start, 3), "end": round(end, 3), "estimated": True}
    _reading(word)
    return {"text": line, "start": word["start"], "end": word["end"], "words": [word]}


def _line_from_units(line, units, start, end):
    """Match model tokens back to the original spelling, accents and punctuation."""
    units = [word for word in units if _key(word.get("word", ""))]
    if not units or "".join(_key(word["word"]) for word in units) != _key(line):
        return _estimated_line(line, start, end)
    positions = [index for index, ch in enumerate(line) for _ in _key(ch)]
    if len(positions) != len(_key(line)):
        return _estimated_line(line, start, end)
    words = []
    cursor = 0
    surface_start = 0
    previous_end = start
    for index, unit in enumerate(units):
        cursor += len(_key(unit["word"]))
        surface_end = positions[cursor] if cursor < len(positions) else len(line)
        surface = line[surface_start:surface_end].strip()
        surface_start = surface_end
        a, b = unit.get("start"), unit.get("end")
        if not surface or not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or not math.isfinite(a + b):
            return _estimated_line(line, start, end)
        a = max(previous_end, min(end, a))
        b = max(a, min(end, b))
        word = {"word": surface, "start": round(a, 3), "end": round(b, 3)}
        _reading(word)
        words.append(word)
        previous_end = b
    # An entire sentence in a tiny burst is not usable karaoke timing.
    if len(words) >= 3 and (words[-1]["end"] - words[0]["start"] < min(0.10 * len(words), 0.35 * (end - start))
                            or sum(w["end"] <= w["start"] for w in words) > len(words) / 3):
        return _estimated_line(line, start, end)
    words[-1]["end"] = round(end, 3)
    return {"text": line, "start": round(start, 3), "end": round(end, 3), "words": words}


def source_windows(timing, lines, duration):
    """Accept a source timeline only as a candidate until audio corroborates it."""
    if not isinstance(timing, dict):
        return None
    if timing.get("format") in ("provider_line_windows", "youtube_cc_lines"):
        data = timing.get("data")
    else:
        from provider_timing import parse_timing
        data = parse_timing(timing)
    if not isinstance(data, list) or len(data) != len(lines):
        return None
    try:
        recording_duration = float(timing["duration"])
        if not math.isfinite(recording_duration) or abs(recording_duration - duration) > 8.0:
            return None
        windows = [(float(item["start"]), float(item["end"])) for item in data]
        if not all(_key(item["text"]) == _key(line) for item, line in zip(data, lines)):
            return None
        if not all(math.isfinite(start + end) and 0 <= start < end <= duration + 8.0 for start, end in windows):
            return None
        if any(right[0] < left[0] for left, right in zip(windows, windows[1:])):
            return None
        return windows
    except (KeyError, TypeError, ValueError):
        return None


def _corroborate_source_windows(candidate, segments, duration):
    if candidate is None or len(candidate) != len(segments):
        return None
    observations = []
    for (start, end), segment in zip(candidate, segments):
        words = segment["words"]
        if not any(not word.get("estimated") for word in words):
            continue
        a, b = segment["start"] - start, segment["end"] - end
        if max(abs(a), abs(b)) <= 3.5 and abs(a - b) <= max(1.0, 0.4 * (end - start)):
            observations.append((start, (a + b) / 2))
    if len(observations) < 3:
        return None
    consensus = max(([item for item in observations if abs(item[1] - offset) <= 0.85]
                     for _, offset in observations),
                    key=lambda group: (len(group), group[-1][0] - group[0][0]))
    if len(consensus) < 3 or consensus[-1][0] - consensus[0][0] < duration * 0.35:
        return None
    offset = statistics.median(item[1] for item in consensus)
    windows = [(max(0.0, start + offset), min(duration, end + offset)) for start, end in candidate]
    if any(end <= start for start, end in windows):
        return None
    event("quality", "multilingual_source_timeline", "accepted",
          corroborated_lines=len(consensus), total_lines=len(candidate), offset_seconds=offset)
    print(f"[nightingale:LOG] Multilingual source timeline corroborated by {len(consensus)} "
          f"acoustic lines (offset={offset:+.2f}s)", flush=True)
    return windows


def _align_windows(lines, audio, windows, align, cleanup, outputs=None):
    if outputs is None:
        from cue_windows import overlapping_indices
        overlapping = overlapping_indices(windows)
        indices = [i for i in range(len(lines)) if i not in overlapping]
        raw = [{"text": _alignment_text(lines[i]), "start": windows[i][0], "end": windows[i][1]}
               for i in indices]
        outputs = [{} for _ in lines]
        try:
            result = align(raw, audio, None, cleanup) if raw else {}
            aligned = result.get("segments", [])
            if len(aligned) == len(indices):
                for i, output in zip(indices, aligned):
                    outputs[i] = output
        except Exception as error:
            print(f"[nightingale:LOG] Multilingual word alignment unavailable: {error}; preserving verified line times", flush=True)
    if len(outputs) != len(lines):
        outputs = [{} for _ in lines]
    return [_line_from_units(line, output.get("words", []), *window)
            for line, output, window in zip(lines, outputs, windows)]


def _group_units(lines, units):
    units = [word for word in units if _key(word.get("word", ""))]
    if "".join(_key(word["word"]) for word in units) != "".join(_key(line) for line in lines):
        return None
    groups = []
    index = 0
    for line in lines:
        count = len(_key(line))
        collected = []
        consumed = 0
        while index < len(units) and consumed < count:
            collected.append(units[index])
            consumed += len(_key(units[index]["word"]))
            index += 1
        if not collected or consumed != count:
            return None
        groups.append(collected)
    return groups


def _align_candidate_windows(lines, audio, candidate, duration, align, cleanup):
    """Align bounded groups of nearby lines, then verify the source timeline."""
    from cue_windows import overlapping_indices
    overlapping = overlapping_indices(candidate)
    groups = []
    first = None
    for index in range(len(lines)):
        if index in overlapping:
            if first is not None:
                groups.append((first, index))
                first = None
            continue
        if first is None:
            first = index
        elif candidate[index][1] - candidate[first][0] > 24 or candidate[index][0] - candidate[index - 1][1] > 3:
            groups.append((first, index))
            first = index
    if first is not None:
        groups.append((first, len(lines)))
    if not groups:
        return None
    raw = [{"text": "\n".join(_alignment_text(line) for line in lines[first:last]),
            "start": max(0.0, candidate[first][0] - 1.5),
            "end": min(duration, candidate[last - 1][1] + 1.5)} for first, last in groups]
    try:
        outputs = align(raw, audio, None, cleanup).get("segments", [])
    except Exception as error:
        print(f"[nightingale:LOG] Multilingual candidate timeline verification failed: {error}", flush=True)
        return None
    if len(outputs) != len(groups):
        return None
    observations = [{"start": 0.0, "end": 0.0, "words": []} for _ in lines]
    for (first, last), output in zip(groups, outputs):
        grouped = _group_units(lines[first:last], output.get("words", []))
        if grouped is None:
            grouped = [[] for _ in range(first, last)]
        for i, units in enumerate(grouped, first):
            usable = (units and all(isinstance(word.get("start"), (int, float)) and isinstance(word.get("end"), (int, float))
                                    and math.isfinite(word["start"] + word["end"]) for word in units))
            if not usable or units[-1]["end"] - units[0]["start"] < min(0.1 * len(units), 0.5):
                continue
            else:
                observations[i] = {"start": units[0]["start"], "end": units[-1]["end"], "words": units}
    verified = _corroborate_source_windows(candidate, observations, duration)
    if verified is None:
        event("alignment", "multilingual_source_timeline", "fallback", reason="Distributed acoustic anchors did not corroborate source times")
        return None
    event("stage", "whole_song_alignment", "skipped", reason="Verified multilingual source timeline")
    print("[nightingale:LOG] Skipping whole-song alignment after source timeline verification", flush=True)
    return _align_windows(lines, audio, verified, align, cleanup, observations)


def align_multilingual_lyrics(lines, audio, vocal_start, vocal_end, line_windows, cleanup=None,
                               candidate_windows=None):
    """One multilingual Qwen pass using script boundaries, not a monolingual tokenizer."""
    from qwen_align import qwen_align_with_cpu_fallback

    from audio import ALIGNMENT_SAMPLE_RATE
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    if line_windows is not None:
        segments = _align_windows(lines, audio, line_windows, qwen_align_with_cpu_fallback, cleanup)
    else:
        segments = (_align_candidate_windows(lines, audio, candidate_windows, duration,
                                            qwen_align_with_cpu_fallback, cleanup)
                    if candidate_windows is not None else None)
    if segments is None:
        from cue_windows import overlapping_indices
        if candidate_windows is not None and overlapping_indices(candidate_windows):
            from wav2vec2_align import NoAlignmentError
            raise NoAlignmentError("Overlapping lyric cues have unverified source timing")
        # Without provider timings, derive the per-line boundaries from a
        # single acoustic pass and require that all source characters survived.
        raw = [{"text": "\n".join(_alignment_text(line) for line in lines),
                "start": vocal_start, "end": vocal_end}]
        result = qwen_align_with_cpu_fallback(raw, audio, None, cleanup)
        units = [word for segment in result.get("segments", []) for word in segment.get("words", [])
                 if _key(word.get("word", ""))]
        if "".join(_key(word["word"]) for word in units) != "".join(_key(line) for line in lines):
            raise RuntimeError("Multilingual alignment could not account for all supplied lyric text")
        segments = []
        index = 0
        for line in lines:
            count = len(_key(line))
            collected = []
            consumed = 0
            while index < len(units) and consumed < count:
                collected.append(units[index])
                consumed += len(_key(units[index]["word"]))
                index += 1
            if consumed != count or not collected:
                raise RuntimeError("Multilingual alignment could not establish a lyric line boundary")
            start, end = collected[0]["start"], collected[-1]["end"]
            if end <= start:
                raise RuntimeError("Multilingual alignment produced an empty lyric line window")
            segments.append(_line_from_units(line, collected, start, end))
        verified = _corroborate_source_windows(candidate_windows, segments, duration)
        if verified is not None:
            segments = _align_windows(lines, audio, verified, qwen_align_with_cpu_fallback, cleanup)
    print(f"[nightingale:LOG] Multilingual lyrics preserved: {len(segments)} lines", flush=True)
    return {"language": "mul", "segments": segments, "source": "lyrics"}
