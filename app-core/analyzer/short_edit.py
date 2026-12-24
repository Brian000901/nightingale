"""Conservative CPU-only matching of an ASR transcript to a longer lyric reference.

The reference can omit entire lines at zero cost; within a selected line,
ordinary edit penalties apply. The dynamic program preserves chronological
order, including repeated refrains, without assuming that a TV edit begins
at line one. No original recording timestamps or extra ASR are used.
"""
import json
import math
import os
import statistics
import tempfile
import time
import unicodedata

from diagnostics import event, timed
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
    """Prefer the completed snapshot, or use already available references.

    Rust may publish a partial snapshot while additional searches/downloads
    run. Never wait for optional candidates when a usable snapshot exists.
    Legacy jobs still publish just the final JSON array.
    """
    started = time.monotonic()
    deadline = started + timeout
    partial = os.path.splitext(path)[0] + ".partial.json"
    while True:
        invalid_final = False
        for candidate, state in ((path, "complete"), (partial, "partial")):
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    event("lyrics", "short_edit_reference_wait", "available", state=state,
                          candidates=len(data), seconds=time.monotonic()-started, timing_kind="wait")
                    return data
                invalid_final = invalid_final or state == "complete"
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as error:
                event("lyrics", "short_edit_reference_wait", "error", state=state, reason=str(error)[:300])
                invalid_final = invalid_final or state == "complete"
        if invalid_final:
            return []
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            event("lyrics", "short_edit_reference_wait", "timeout" if timeout else "pending",
                  seconds=time.monotonic()-started, timing_kind="wait")
            if timeout:
                print("[nightingale:LOG] Short-edit reference lookup timed out", flush=True)
            return []
        time.sleep(min(0.15, remaining))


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


@timed("recording_excerpt_verification")
def verify_recording_excerpt(references, original_audio_path, duration, language_override=None):
    from audio import load_audio, ALIGNMENT_SAMPLE_RATE

    for reference in references:
        if not isinstance(reference, dict):
            continue
        fields = {"provider": reference.get("provider"), "record_id": reference.get("record_id"), "record": reference.get("record")}
        if not reference.get("same_recording"):
            event("lyrics", "recording_excerpt", "skipped", **fields, reason="Reference is eligible only for text verification")
            continue
        path, timing = reference.get("reference_audio"), reference.get("timing")
        if not isinstance(path, str) or not isinstance(timing, dict) or timing.get("format") not in ("provider_line_windows", "yrc"):
            event("lyrics", "recording_excerpt", "skipped", **fields, reason="No compatible audio reference and timing")
            continue
        from provider_timing import _language, _youtube_cc, parse_timing
        event("lyrics", "recording_excerpt", "started", **fields, timing_type=timing["format"])
        try:
            source = load_audio(path)
            clip = load_audio(original_audio_path)
            if abs(len(source) / ALIGNMENT_SAMPLE_RATE - float(timing["duration"])) > 3.0:
                event("lyrics", "recording_excerpt", "rejected", **fields, reason="Reference duration differs from provider timing", audio_duration=len(source) / ALIGNMENT_SAMPLE_RATE, timing_duration=timing["duration"])
                continue
            if abs(len(clip) / ALIGNMENT_SAMPLE_RATE - duration) > 0.5:
                event("lyrics", "recording_excerpt", "rejected", **fields, reason="Clip audio duration differs from vocal duration")
                continue
            offset = _excerpt_offset(clip, source)
            if offset is None:
                event("lyrics", "recording_excerpt", "rejected", **fields, reason="No consistent waveform offset")
                continue
            timed = _youtube_cc(timing["data"]) if timing["format"] == "provider_line_windows" else parse_timing(timing)
            if not timed or _key("".join(s["text"] for s in timed), "") != _key("".join(reference["lines"]), ""):
                event("lyrics", "recording_excerpt", "rejected", **fields, reason="Timed text differs from reference lyrics")
                continue
            segments = []
            for line in timed:
                start, end = line["start"] - offset, line["end"] - offset
                if start < -0.25 or start >= duration or end <= max(start, 0.0):
                    continue
                start, end = round(max(0.0, start), 3), round(min(duration, end), 3)
                words = [{"word": line["text"], "start": start, "end": end, "estimated": True}]
                if timing["format"] == "yrc":
                    # The verified recording offset applies to the provider's
                    # original word timestamps as well. No alignment is needed
                    # if every word survived trimming to the clip.
                    shifted = [dict(word, start=round(max(start, word["start"] - offset), 3),
                                    end=round(min(end, word["end"] - offset), 3)) for word in line["words"]]
                    if all(word["end"] > word["start"] for word in shifted):
                        words = shifted
                segments.append({"text": line["text"], "start": start, "end": end, "words": words})
            if len(segments) < 2:
                event("lyrics", "recording_excerpt", "rejected", **fields, reason="Fewer than two timed lines in clip", reference_lines=len(timed), output_lines=len(segments))
                continue
            from multilingual import needs_multilingual, _reading
            if needs_multilingual([s["text"] for s in segments]):
                language = "mul"
                for segment in segments:
                    for word in segment["words"]:
                        _reading(word)
            else:
                language = _language("".join(s["text"] for s in segments), None, language_override)
            event("lyrics", "recording_excerpt", "accepted", **fields, offset_seconds=offset, reference_lines=len(timed), output_lines=len(segments), reason="Verified constant waveform offset; only cues intersecting clip retained")
            print(f"[nightingale:LOG] Verified identical recording excerpt (offset={offset:+.3f}s), "
                  f"{len(segments)} timed lines, language={language}", flush=True)
            result = {"language": language, "segments": segments, "source": "lyrics",
                      "lyrics_provider": reference.get("provider"), "lyrics_variant": "matched_recording_excerpt"}
            if reference.get("record") is not None:
                result["lyrics_record"] = reference["record"]
            cjk.fill_recording_excerpt_readings(result)
            return result
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            event("lyrics", "recording_excerpt", "failed", **fields, reason=str(error)[:1000])
            print(f"[nightingale:LOG] Reference recording verification failed: {error}", flush=True)
    return None


def verify_timed_prefix(references, audio, duration, device, language_override=None, cleanup=None):
    """Corroborate a timed prefix acoustically when reference audio is unavailable."""
    for reference in references:
        if (not isinstance(reference, dict) or not reference.get("same_recording")
                or reference.get("variant") != "short_edit" or reference.get("reference_audio")):
            continue
        timing = reference.get("timing")
        if not isinstance(timing, dict) or timing.get("format") != "provider_line_windows":
            continue
        from provider_timing import _language, _youtube_cc, _provider_line_offset, _restrict_inferred_line_ends
        fields = {"provider": reference.get("provider"), "record_id": reference.get("record_id"), "record": reference.get("record")}
        try:
            recording = float(timing["duration"])
            timed = _youtube_cc(timing["data"])
            lines = reference.get("lines")
            if (not math.isfinite(recording) or recording < max(duration + 15., duration * 1.15)
                    or not isinstance(lines, list) or len(timed) != len(lines)
                    or any(_key(cue["text"], "") != _key(line, "") for cue, line in zip(timed, lines))
                    or any(b["start"] < a["start"] for a, b in zip(timed, timed[1:]))
                    or not timed or max(cue["end"] for cue in timed) > recording + 8.):
                continue
            prefix = [dict(cue, end=min(duration, cue["end"])) for cue in timed if cue["start"] < duration]
            if len(prefix) < 5 or prefix[0]["start"] > duration * 0.35 or prefix[-1]["start"] < duration * 0.75:
                continue
            language = _language("".join(cue["text"] for cue in prefix), timing.get("language_hint"), language_override)
            event("lyrics", "timed_prefix", "started", **fields, reason="Reference audio unavailable; checking shorter recording against provider line timing", candidate_lines=len(prefix))
            offset = _provider_line_offset(prefix, audio, language, device, cleanup, short_excerpt=True)
            if offset is None or prefix[0]["start"] + offset < -0.05:
                event("lyrics", "timed_prefix", "rejected", **fields, reason="No distributed acoustic consensus for the shorter recording")
                return None
            segments = []
            for cue in timed:
                start = round(max(0., cue["start"] + offset), 3)
                end = round(min(duration, cue["end"] + offset), 3)
                if start < end:
                    segments.append({"text": cue["text"], "start": start, "end": end})
            if not segments:
                return None
            if timing.get("ends_inferred") is True:
                windows = _restrict_inferred_line_ends([{"start": cue["start"], "end": cue["end"]} for cue in segments], audio)
                for cue, window in zip(segments, windows):
                    cue.update(window)
            for cue in segments:
                cue["words"] = [{"word": cue["text"], "start": cue["start"], "end": cue["end"], "estimated": True}]
            result = {"language": language, "segments": segments, "source": "lyrics",
                      "lyrics_provider": reference.get("provider"), "lyrics_variant": "verified_timed_prefix",
                      "lyrics_record": reference.get("record")}
            cjk.fill_recording_excerpt_readings(result)
            event("lyrics", "timed_prefix", "accepted", **fields, offset_seconds=offset, output_lines=len(segments))
            return result
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            event("lyrics", "timed_prefix", "rejected", **fields, reason=str(error)[:300])
            return None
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
                                result["lyrics_provider"], result["lyrics_variant"], recording=result, record_metadata=result.get("lyrics_record"))
    except OSError as error:
        print(f"[nightingale:LOG] Could not cache verified recording lyrics: {error}", flush=True)


def _excerpt_word_times(source, aligned, require_scores, caption=False, rejection=None):
    """Keep only complete, plausible word timings inside the verified cue."""
    from multilingual import _key as display_key

    def reject(reason):
        if rejection is not None:
            rejection.append(reason)
        return None

    words = aligned.get("words", [])
    if len(words) < 2:
        return reject("no usable word timings")
    if display_key("".join(w["word"] for w in words)) != display_key(source["text"]):
        return reject("incomplete lyric text")
    start, end = source["start"], source["end"]
    previous = start
    accepted = []
    for word in words:
        a, b = word.get("start"), word.get("end")
        if word.get("estimated") or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return reject("unverified word timing")
        if not math.isfinite(a + b) or a < start - 0.35 or b > end + 0.35 or a < previous - 0.35:
            return reject("timing outside source cue")
        a, b = max(start, previous, a), min(end, b)
        if b - a < 0.015:
            return reject("collapsed word timing")
        accepted.append(dict(word, start=round(a, 3), end=round(b, 3)))
        previous = b
    if accepted[-1]["end"] - accepted[0]["start"] < min(0.10 * len(accepted), 0.5):
        return reject("compressed word timings")
    if caption and len(accepted) >= 3:
        # The final word can be held to the cue end by the aligner. Check
        # successive onsets as well, so a burst of words cannot appear valid.
        onset_span = accepted[-1]["start"] - accepted[0]["start"]
        if onset_span < min(0.10 * (len(accepted) - 1), 0.35 * (end - start)):
            return reject("compressed word timings")
    if require_scores:
        scores = [w.get("score") for w in accepted]
        if (not all(isinstance(score, (int, float)) and math.isfinite(score) for score in scores)
                or statistics.median(scores) < 0.10):
            return reject("low acoustic confidence")
    return accepted


def refine_recording_excerpt(result, audio, device, cleanup=None):
    """Refine verified line cues in one batch, retaining uncertain source cues."""
    if result.get("excerpt_word_alignment"):
        return result
    return refine_timed_lines(result, audio, device, cleanup)


def refine_timed_lines(result, audio, device, cleanup=None, caption=False, original_audio_path=None,
                       require_caption_evidence=False):
    """Keep native cue boundaries. Return None if caption verification fails."""
    segments = result["segments"]
    indices = [index for index, segment in enumerate(segments)
               if len(segment.get("words", [])) == 1 and segment["words"][0].get("estimated")]
    if not indices:
        return None if require_caption_evidence else result
    from cue_windows import overlapping_indices
    overlapping = overlapping_indices([(segment["start"], segment["end"]) for segment in segments])
    source_indices = indices
    indices = [index for index in indices if index not in overlapping]
    language = result["language"]
    from analyzer_compat import align_device_for, align_with_fallback, progress
    from audio import ALIGNMENT_SAMPLE_RATE
    from multilingual import _align_windows, needs_multilingual
    from align import _map_chars_to_lines_cjk, _trim_words_to_vocals, _window_segments
    from collections import Counter

    label = "YouTube caption" if caption else "Verified excerpt"
    started = time.perf_counter()
    audio_duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    progress(75, f"Aligning words within {label.lower()} lines...")
    failures = {index: "overlapping source cues" for index in source_indices if index in overlapping}

    # Only the initial vocal pass may corroborate a disputed language.
    # Never count the original-mix retry as independent evidence.
    support = None

    def align_group(group, use_ctc, source_audio):
        if not group:
            return 0
        if require_caption_evidence and source_audio is audio:
            from provider_timing import DISTRIBUTED_ANCHOR_MIN
            if not use_ctc or len(group) < DISTRIBUTED_ANCHOR_MIN:
                return 0
        lines = [segments[index]["text"] for index in group]
        windows = [(segments[index]["start"], segments[index]["end"]) for index in group]
        duration = len(source_audio) / ALIGNMENT_SAMPLE_RATE
        try:
            candidates = group_candidates(lines, windows, duration, use_ctc, source_audio)
            _trim_words_to_vocals(candidates, source_audio)
        except Exception as error:
            print(f"[nightingale:LOG] Timed-line word alignment unavailable ({error}); keeping source lines", flush=True)
            failures.update({index: "alignment unavailable" for index in group})
            return 0
        if len(candidates) != len(group):
            failures.update({index: "alignment incomplete" for index in group})
            return 0
        count = 0
        for index, candidate in zip(group, candidates):
            source = segments[index]
            if candidate.get("text") != source["text"]:
                failures[index] = "incomplete lyric text"
                continue
            rejection = []
            words = _excerpt_word_times(source, candidate, use_ctc, caption, rejection)
            if words is None:
                failures[index] = rejection[0]
                continue
            if language != "mul" and cjk.is_supported_lang(language):
                for word in words:
                    word.pop("language", None)
                    word.pop("reading", None)
                cjk.attach_reading(words, language, line=source["text"])
            source["words"] = words
            failures.pop(index, None)
            count += 1
        return count

    def group_candidates(lines, windows, duration, use_ctc, source_audio):
        nonlocal support
        if use_ctc:
            pairs = [cjk.tokenize_for_alignment(line, language) for line in lines] if cjk.is_cjk(language) else None
            texts = ["".join(reading for _, reading in tokens) for tokens in pairs] if pairs is not None else lines
            if caption:
                # The source cue boundaries remain authoritative. Japanese
                # CTC benefits from a small surrounding acoustic context.
                # The word-time validator still clips to the actual cue.
                pad = 0.30 if language == "ja" else 0.0
                raw = [{"text": text, "start": max(0.0, start - pad), "end": min(duration, end + pad)}
                       for text, (start, end) in zip(texts, windows)]
            else:
                raw = _window_segments(texts, windows, duration)
            aligned = align_with_fallback(raw, source_audio, cjk.align_lang_code(language), align_device_for(device), cleanup,
                                          model_name=cjk.align_model_for(language))
            if caption and source_audio is audio:
                from provider_timing import caption_anchor_check
                cues = [dict(text=line, start=start, end=end) for line, (start, end) in zip(lines, windows)]
                support = caption_anchor_check(cues, raw, aligned.get("segments", []), duration,
                                               conflict=require_caption_evidence)
            if pairs is not None:
                return _map_chars_to_lines_cjk(aligned, lines, pairs, [[] for _ in lines],
                                               language, windows, split_long=False)
            from align import _map_words_to_lines
            return _map_words_to_lines(aligned, lines, [[] for _ in lines], language,
                                       windows, split_long=False)
        from qwen_align import qwen_align_with_cpu_fallback
        return _align_windows(lines, source_audio, windows, qwen_align_with_cpu_fallback, cleanup)

    def japanese_line(index):
        line = segments[index]["text"]
        return not cjk._has_hangul(line) and not needs_multilingual([line]) and not any(
            ch.isascii() and ch.isalpha() for ch in line)

    def reject_caption():
        if not caption:
            return False
        if require_caption_evidence:
            return support is not True
        return support is False

    if caption and language == "ja":
        # A single English title/credit or code-switching cue must not
        # change the acoustic aligner for every other Japanese lyric line.
        japanese = [index for index in indices if japanese_line(index)]
        mixed = [index for index in indices if not japanese_line(index)]
        ctc_started = time.perf_counter()
        refined = align_group(japanese, True, audio)
        ctc_elapsed = time.perf_counter() - ctc_started
        if reject_caption():
            return None
        # A first cue with explicit featured-artist credits is a title card,
        # often over instrumental intro audio. Retain its line-level display.
        if mixed and mixed[0] == 0 and segments[0]["start"] <= 3.0 and any(marker in segments[0]["text"].lower()
                for marker in (" feat.", " ft.", " featuring ")):
            mixed.remove(0)
            failures[0] = "title/artist credit"
        refined += align_group(mixed, False, audio)
        retry = [index for index in japanese if index in failures]
        if retry and original_audio_path:
            elapsed = time.perf_counter() - started
            estimated_retry = ctc_elapsed * max(0.5, len(retry) / len(japanese))
            if elapsed + estimated_retry <= 0.6 * audio_duration:
                try:
                    from audio import load_audio
                    original = load_audio(original_audio_path)
                    if abs(len(original) - len(audio)) <= ALIGNMENT_SAMPLE_RATE * 0.5:
                        recovered = align_group(retry, True, original)
                        refined += recovered
                        print(f"[nightingale:LOG] Original-audio caption retry: {recovered}/{len(retry)} lines recovered", flush=True)
                except Exception as error:
                    print(f"[nightingale:LOG] Original-audio caption retry unavailable: {error}", flush=True)
            else:
                print("[nightingale:LOG] Original-audio caption retry skipped to limit real-time factor", flush=True)
    else:
        use_ctc = language == "ja" and all(japanese_line(index) for index in indices)
        if caption and language != "mul":
            from analyzer_compat import get_align_backend
            use_ctc = get_align_backend() != "qwen"
        refined = align_group(indices, use_ctc, audio)
        if reject_caption():
            return None
    if refined and not caption:
        result["excerpt_word_alignment"] = True
    if failures:
        counts = Counter(failures.values())
        print(f"[nightingale:LOG] {label} unrefined cues: "
              + ", ".join(f"{reason}={count}" for reason, count in counts.most_common()), flush=True)
    elapsed = time.perf_counter() - started
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0
    event("quality", "source_line_refinement", "measured", label=label, refined=refined, total=len(source_indices), reasons=dict(Counter(failures.values())), seconds=elapsed, audio_seconds=audio_duration)
    print(f"[nightingale:LOG] {label} word alignment: {refined}/{len(source_indices)} lines refined; "
          f"{len(source_indices) - refined} kept at source line timing; {elapsed:.2f}s (RTF={rtf:.3f})", flush=True)
    return result


def cached_recording_result(lyrics_data, vocals_path, language_override=None, device=None, cleanup=None):
    from audio import load_audio, ALIGNMENT_SAMPLE_RATE
    result = lyrics_data.get("recording_excerpt")
    if not isinstance(result, dict) or not isinstance(result.get("segments"), list):
        return None
    segments = result["segments"]
    if not all(isinstance(s, dict) for s in segments) or [s.get("text") for s in segments] != lyrics_data.get("lines"):
        return None
    audio = load_audio(vocals_path)
    duration = len(audio) / ALIGNMENT_SAMPLE_RATE
    if not segments or not all(isinstance(s.get("start"), (float, int))
                               and isinstance(s.get("end"), (float, int))
                               and 0 <= s["start"] < s["end"] <= duration + 0.1 for s in segments):
        return None
    if language_override and language_override not in ("auto", "unknown", "und"):
        result = dict(result, language=language_override)
    cjk.fill_recording_excerpt_readings(result)
    if device is not None:
        result = refine_recording_excerpt(result, audio, device, cleanup)
    return result


def publish_verified_lyrics(path, lines, provider, variant="short_edit", recording=None, record_metadata=None):
    """Publish the verified reference without overwriting a manual sidecar."""
    with tempfile.TemporaryDirectory(prefix=".short-edit-", dir=os.path.dirname(os.path.abspath(path))) as tmp:
        candidate = os.path.join(tmp, "lyrics.json")
        with open(candidate, "w", encoding="utf-8") as f:
            data = {"lines": lines, "lyrics_provider": provider, "lyrics_variant": variant}
            if recording is not None:
                data["recording_excerpt"] = recording
            if record_metadata is not None:
                data["lyrics_record"] = record_metadata
            json.dump(data, f, ensure_ascii=False, indent=2)
        # Atomic no-replace publication on the same filesystem.
        try:
            os.link(candidate, path)
        except FileExistsError:
            pass
