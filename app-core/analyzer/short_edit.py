"""Conservative CPU-only matching of an ASR transcript to a longer lyric reference.

The reference can omit entire lines at zero cost; within a selected line,
ordinary edit penalties apply. The dynamic program preserves chronological
order, including repeated refrains, without assuming that a TV edit begins
at line one. No original recording timestamps or extra ASR are used.
"""
import json
import math
import os
import tempfile
import time
import unicodedata

import cjk

# Bounds for untrusted provider data and the quadratic DP. A TV edit should
# have far less text. Reject oversized references instead of blocking analysis.
MAX_TEXT_CHARS = 6000
MAX_CELLS = 5_000_000
MIN_MATCHED = 24
MIN_LINES = 3
MIN_ASR_COVERAGE = 0.72
MIN_REFERENCE_COVERAGE = 0.78
MIN_LINE_COVERAGE = 0.50
JUMP_PENALTY = 8
SKIP_LINE_PENALTY = 1
REFERENCE_WAIT_SECONDS = 30.0
_DIAG, _DELETE, _INSERT = 1, 2, 3
_ORIGIN_FRESH, _ORIGIN_CONT, _ORIGIN_SKIP = 0, 1, 2


def _key(text, language, phonetic=False):
    text = cjk.parse_reading_markup(text)[0]
    text = unicodedata.normalize("NFKC", text).casefold()
    if phonetic and language == "ja":
        # Per-character readings preserve Latin text in mixed-language
        # refrains, unlike the hiragana-only alignment vocabulary.
        if any(cjk._is_kanji(ch) for ch in text):
            text = "".join(cjk._japanese_char_kana(text))
        text = cjk._katakana_to_hiragana(text)
    elif language in ("zh", "yue"):
        from wav2vec2_align import _simplifier
        mapping = _simplifier()
        text = "".join(mapping.get(ch, ch) for ch in text)
    return "".join(ch for ch in text if ch.isalnum() or (language == "ja" and ch == "ー"))


def _align_lines(keys, actual):
    """Align all ASR chars to an in-order subset of complete reference lines.

    Uses a 2-state DP so leading skips (before the first selected line),
    trailing skips (after the last selected line), and consecutive selected
    lines are free, while resuming selection after skipping one or more lines
    incurs ``-JUMP_PENALTY``. Store byte traceback rows instead of a Python
    int matrix.
    """
    width = len(actual) + 1
    neg_inf = -10**9
    fresh = [-2 * i for i in range(width)]
    prev_cont = [neg_inf] * width
    prev_skipped = [neg_inf] * width
    best_end_score = neg_inf
    best_end_index = -1
    trace = []
    for index, key in enumerate(keys):
        entry = [0] * width
        entry_origin = bytearray(width)
        for j in range(width):
            c = prev_cont[j]
            f = fresh[j]
            s = prev_skipped[j] - JUMP_PENALTY
            if c >= f and c >= s:
                entry[j] = c
                entry_origin[j] = _ORIGIN_CONT
            elif f >= s:
                entry[j] = f
                entry_origin[j] = _ORIGIN_FRESH
            else:
                entry[j] = s
                entry_origin[j] = _ORIGIN_SKIP

        skip_from = bytearray(width)
        new_skipped = [neg_inf] * width
        for j in range(width):
            c = prev_cont[j]
            s = prev_skipped[j] - SKIP_LINE_PENALTY
            if c >= s:
                new_skipped[j] = c
                skip_from[j] = 0
            else:
                new_skipped[j] = s
                skip_from[j] = 1

        previous = entry
        rows = []
        for letter in key:
            current = [previous[0] - 2] + [0] * (width - 1)
            directions = bytearray(width)
            directions[0] = _DELETE
            for j, other in enumerate(actual, 1):
                best = previous[j - 1] + (3 if letter == other else -2)
                direction = _DIAG
                deletion = previous[j] - 2
                insertion = current[j - 1] - 2
                if deletion > best:
                    best, direction = deletion, _DELETE
                if insertion > best:
                    best, direction = insertion, _INSERT
                current[j] = best
                directions[j] = direction
            previous = current
            rows.append(directions)

        prev_cont = previous
        prev_skipped = new_skipped
        trace.append((rows, entry_origin, skip_from))
        # Trailing skips after the final selected line remain free (0).
        if prev_cont[width - 1] > best_end_score:
            best_end_score = prev_cont[width - 1]
            best_end_index = index

    end_j = width - 1
    if best_end_index < 0 or best_end_score <= fresh[end_j]:
        return []

    state = _ORIGIN_CONT
    selected_lines = []
    j = end_j
    for index in range(best_end_index, -1, -1):
        rows, entry_origin, skip_from = trace[index]
        if state == _ORIGIN_SKIP:
            state = _ORIGIN_CONT if skip_from[j] == 0 else _ORIGIN_SKIP
            continue
        end = j
        i = len(rows)
        hits = []
        while i:
            direction = rows[i - 1][j]
            if direction == _DIAG:
                i -= 1
                j -= 1
                if keys[index][i] == actual[j]:
                    hits.append(j)
            elif direction == _DELETE:
                i -= 1
            else:
                j -= 1
        selected_lines.append((index, j, end, hits))
        origin = entry_origin[j]
        if origin == _ORIGIN_FRESH:
            break
        state = origin
    return list(reversed(selected_lines))


def _candidate(lines, raw_segments, language, phonetic):
    # Drop formatting-only lines while preserving original text for display.
    reference = [(line, _key(line, language, phonetic)) for line in lines
                 if isinstance(line, str) and line.strip()]
    reference = [(line, key) for line, key in reference if key]
    recognized = []
    for segment in raw_segments:
        key = _key(segment.get("text", ""), language, phonetic)
        if key:
            recognized.append((segment, key))
    actual = "".join(key for _, key in recognized)
    keys = [key for _, key in reference]
    if (len(reference) < MIN_LINES or len(actual) < MIN_MATCHED
            or max(sum(map(len, keys)), len(actual)) > MAX_TEXT_CHARS
            or sum(map(len, keys)) * len(actual) > MAX_CELLS):
        return None

    matches = _align_lines(keys, actual)
    # Drop spurious low-coverage lines sitting directly on a jump boundary
    # (e.g. a 1-2 char accidental hit on an unsung transition line).
    while len(matches) >= MIN_LINES:
        to_drop = set()
        for idx, (a, b) in enumerate(zip(matches, matches[1:])):
            if b[0] > a[0] + 1:
                if len(a[3]) < max(min(3, len(keys[a[0]])), MIN_LINE_COVERAGE * len(keys[a[0]])):
                    to_drop.add(idx)
                if len(b[3]) < max(min(3, len(keys[b[0]])), MIN_LINE_COVERAGE * len(keys[b[0]])):
                    to_drop.add(idx + 1)
        if not to_drop:
            break
        matches = [m for idx, m in enumerate(matches) if idx not in to_drop]
    if len(matches) < MIN_LINES:
        return None
    matched = sum(len(hits) for _, _, _, hits in matches)
    reference_len = sum(len(keys[i]) for i, _, _, _ in matches)
    jumps = sum(1 for a, b in zip(matches, matches[1:]) if b[0] > a[0] + 1)
    if jumps > 3 and jumps * 2 >= len(matches):
        return None
    jump_edges = []
    for a, b in zip(matches, matches[1:]):
        if b[0] > a[0] + 1:
            jump_edges.extend((a, b))
    good_lines = sum(
        1 for i, _, _, hits in matches
        if len(hits) >= max(min(3, len(keys[i])), MIN_LINE_COVERAGE * len(keys[i]))
    )
    min_good_lines = len(matches) if len(matches) < 5 else 0.80 * len(matches)
    # Require substantial evidence from both sides. A chorus-only overlap
    # cannot replace a full ASR transcript; a partial edge line must not add
    # words which were never sung. Reject the whole correction if uncertain.
    if (matched < MIN_MATCHED or matched / len(actual) < MIN_ASR_COVERAGE
            or matched / reference_len < MIN_REFERENCE_COVERAGE
            or good_lines < min_good_lines
            or any(len(hits) / len(keys[i]) < MIN_LINE_COVERAGE for i, _, _, hits in (matches[0], matches[-1]))
            or any(len(hits) / len(keys[i]) < 0.65 for i, _, _, hits in jump_edges)):
        return None

    # Map the DP's text spans back to the original real audio chunk windows.
    # A line spanning more than one chunk extends the window to both; adjacent
    # lines sharing a window are grouped together rather than inventing line
    # timestamps via character lengths.
    bounds = []
    pos = 0
    for segment, key in recognized:
        bounds.append((pos, pos + len(key), segment))
        pos += len(key)
    # A globally good match can still omit one complete ASR chunk. Do not
    # replace its lyrics with a correction that silently loses that section.
    hit_positions = {position for _, _, _, hits in matches for position in hits}
    if any(b - a >= 12 and sum(pos in hit_positions for pos in range(a, b)) / (b - a) < 0.45
           for a, b, _ in bounds):
        return None
    selected = []
    groups = []
    for i, start, end, _ in matches:
        line = reference[i][0]
        overlapping = [(k, seg) for k, (a, b, seg) in enumerate(bounds) if a < end and b > start]
        if not overlapping:
            return None
        first, last = overlapping[0][0], overlapping[-1][0]
        selected.append(line)
        if groups and groups[-1][1] >= first:
            groups[-1][1] = max(groups[-1][1], last)
            groups[-1][2].append(line)
        else:
            groups.append([first, last, [line]])
    corrected = [{"text": "\n".join(group_lines),
                  "start": bounds[first][2]["start"], "end": bounds[last][2]["end"]}
                 for first, last, group_lines in groups]
    quality = min(matched / len(actual), matched / reference_len)
    return selected, corrected, quality


def match_reference(lines, raw_segments, language):
    """Return original selected lines and corrected ASR windows, or None."""
    if not isinstance(lines, list) or not raw_segments:
        return None
    # Bound work before dictionary-based normalization.
    if sum(len(line) for line in lines if isinstance(line, str)) > MAX_TEXT_CHARS:
        return None
    if sum(len(seg.get("text", "")) for seg in raw_segments) > MAX_TEXT_CHARS:
        return None
    candidates = []
    for phonetic in ((False, True) if language == "ja" else (False,)):
        try:
            result = _candidate(lines, raw_segments, language, phonetic)
        except (ImportError, RuntimeError, ValueError) as error:
            print(f"[nightingale:LOG] Short-edit text normalization unavailable: {error}", flush=True)
            continue
        if result is not None:
            candidates.append(result)
    return max(candidates, key=lambda candidate: candidate[2], default=None)


def wait_for_references(path, timeout=REFERENCE_WAIT_SECONDS):
    """Rust publishes one atomic, job-local file, including an empty result."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except FileNotFoundError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("[nightingale:LOG] Short-edit reference lookup timed out", flush=True)
                return []
            time.sleep(min(0.15, remaining))
        except (OSError, ValueError) as error:
            print(f"[nightingale:LOG] Short-edit reference lookup failed: {error}", flush=True)
            return []


def _excerpt_offset(clip, recording):
    """Find a single constant offset using independent waveform matches.

    Work at 4 kHz to tolerate encoding differences and bound the FFT cost.
    A common offset across the whole clip is required; a shared chorus,
    different arrangement, or an edit with internal cuts is insufficient.
    """
    import numpy as np
    from scipy import signal
    rate = 4000
    clip = signal.resample_poly(clip, 1, 4).astype(np.float64)
    recording = signal.resample_poly(recording, 1, 4).astype(np.float64)
    window = 5 * rate
    if len(clip) < 20 * rate or len(recording) < len(clip) + rate:
        return None
    energies = np.r_[0., np.cumsum(recording * recording)]
    reference_energy = energies[window:] - energies[:-window]
    offsets = []
    for start in np.linspace(0, len(clip) - window, 8, dtype=int):
        excerpt = clip[start:start + window]
        energy = float(np.dot(excerpt, excerpt))
        if energy < 1e-4:
            continue
        correlation = np.abs(signal.correlate(recording, excerpt, mode="valid", method="fft"))
        correlation /= np.sqrt(np.maximum(reference_energy * energy, 1e-12))
        index = int(np.argmax(correlation))
        if correlation[index] >= 0.70:
            offsets.append((index - start) / rate)
    if len(offsets) < 7:
        return None
    offset = float(np.median(offsets))
    if max(abs(value - offset) for value in offsets) > 0.08 or offset < -0.25:
        return None
    return offset


def verify_recording_excerpt(references, original_audio_path, duration, language_override=None):
    from audio import load_audio, ALIGNMENT_SAMPLE_RATE

    for reference in references:
        if not isinstance(reference, dict) or not reference.get("same_recording"):
            continue
        path, timing = reference.get("reference_audio"), reference.get("timing")
        if not isinstance(path, str) or not isinstance(timing, dict) or timing.get("format") not in ("provider_line_windows", "yrc"):
            continue
        from provider_timing import _language, _youtube_cc, parse_timing
        try:
            source = load_audio(path)
            clip = load_audio(original_audio_path)
            if abs(len(source) / ALIGNMENT_SAMPLE_RATE - float(timing["duration"])) > 3.0:
                continue
            if abs(len(clip) / ALIGNMENT_SAMPLE_RATE - duration) > 0.5:
                continue
            offset = _excerpt_offset(clip, source)
            if offset is None:
                continue
            timed = _youtube_cc(timing["data"]) if timing["format"] == "provider_line_windows" else parse_timing(timing)
            if not timed or _key("".join(s["text"] for s in timed), "") != _key("".join(reference["lines"]), ""):
                continue
            segments = []
            for line in timed:
                start, end = line["start"] - offset, line["end"] - offset
                if start < -0.25 or start >= duration or end <= max(start, 0.0):
                    continue
                start, end = round(max(0.0, start), 3), round(min(duration, end), 3)
                # Plain LRC provides real line times; word-level highlighting
                # would be invented. Preserve the complete line as one unit.
                segments.append({"text": line["text"], "start": start, "end": end,
                                 "words": [{"word": line["text"], "start": start, "end": end, "estimated": True}]})
            if len(segments) < 2:
                continue
            from multilingual import needs_multilingual, _reading
            if needs_multilingual([s["text"] for s in segments]):
                language = "mul"
                for segment in segments:
                    _reading(segment["words"][0])
            else:
                language = _language("".join(s["text"] for s in segments), None, language_override)
            print(f"[nightingale:LOG] Verified identical recording excerpt (offset={offset:+.3f}s), "
                  f"{len(segments)} timed lines, language={language}", flush=True)
            result = {"language": language, "segments": segments, "source": "lyrics",
                      "lyrics_provider": reference.get("provider"), "lyrics_variant": "matched_recording_excerpt"}
            cjk.fill_recording_excerpt_readings(result)
            return result
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            print(f"[nightingale:LOG] Reference recording verification failed: {error}", flush=True)
    return None


def complete_display(lines, result, language):
    """Do not publish a corrected cache if alignment silently lost lines."""
    expected = _key("".join(lines), language)
    actual = _key("".join(seg.get("text", "") for seg in result.get("segments", [])), language)
    if not expected or not actual:
        return False
    # Alignment may split/regroup lines and normalize spaces/punctuation.
    # Text should otherwise stay close to the selected authoritative lyrics.
    from difflib import SequenceMatcher
    if max(len(expected), len(actual)) > MAX_TEXT_CHARS:
        return False
    matched = sum(block.size for block in SequenceMatcher(None, expected, actual, autojunk=False).get_matching_blocks())
    if matched / len(expected) < 0.97 or matched / len(actual) < 0.97:
        return False
    return any(
        isinstance(word.get("start"), (int, float)) and isinstance(word.get("end"), (int, float))
        and math.isfinite(word["start"]) and math.isfinite(word["end"]) and word["end"] > word["start"]
        for segment in result.get("segments", []) for word in segment.get("words", [])
    )


def cache_recording_excerpt(path, result):
    try:
        publish_verified_lyrics(path, [s["text"] for s in result["segments"]],
                                result["lyrics_provider"], result["lyrics_variant"], recording=result)
    except OSError as error:
        print(f"[nightingale:LOG] Could not cache verified recording lyrics: {error}", flush=True)


def cached_recording_result(lyrics_data, vocals_path, language_override=None):
    from audio import load_audio, ALIGNMENT_SAMPLE_RATE
    result = lyrics_data.get("recording_excerpt")
    if not isinstance(result, dict) or not isinstance(result.get("segments"), list):
        return None
    segments = result["segments"]
    if not all(isinstance(s, dict) for s in segments) or [s.get("text") for s in segments] != lyrics_data.get("lines"):
        return None
    duration = len(load_audio(vocals_path)) / ALIGNMENT_SAMPLE_RATE
    if not segments or not all(isinstance(s.get("start"), (float, int))
                               and isinstance(s.get("end"), (float, int))
                               and 0 <= s["start"] < s["end"] <= duration + 0.1 for s in segments):
        return None
    if language_override and language_override not in ("auto", "unknown", "und"):
        result = dict(result, language=language_override)
    cjk.fill_recording_excerpt_readings(result)
    return result


def publish_verified_lyrics(path, lines, provider, variant="short_edit", recording=None):
    """Publish the verified reference without overwriting a manual sidecar."""
    with tempfile.TemporaryDirectory(prefix=".short-edit-", dir=os.path.dirname(os.path.abspath(path))) as tmp:
        candidate = os.path.join(tmp, "lyrics.json")
        with open(candidate, "w", encoding="utf-8") as f:
            data = {"lines": lines, "lyrics_provider": provider, "lyrics_variant": variant}
            if recording is not None:
                data["recording_excerpt"] = recording
            json.dump(data, f, ensure_ascii=False, indent=2)
        # Atomic no-replace publication on the same filesystem.
        try:
            os.link(candidate, path)
        except FileExistsError:
            pass
