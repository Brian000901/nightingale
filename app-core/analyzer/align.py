"""Lyrics alignment: align pre-fetched lyrics text to vocals audio using wav2vec2."""

import itertools
import json
import math
import re
import statistics

import cjk
from diagnostics import event, timed, enabled, mixed_timing, word_timing_summary
from audio import ALIGNMENT_SAMPLE_RATE, detect_vocal_region, silent_gaps, load_audio, recover_alignment_audio
from analyzer_compat import progress, align_device_for, align_with_fallback, get_align_backend
from wav2vec2_align import NoAlignmentError


@timed("supplied_lyrics_alignment")
def align_lyrics(
    lyrics_path: str,
    vocals_path: str,
    device: str,
    language_override: str | None = None,
    pre_align_cleanup=None,
    windows_override=None,
    detected_language=None,
    original_audio_path=None,
) -> dict:
    """Align pre-existing lyrics to vocals audio using wav2vec2.

    Steps:
      1. Load lyrics text from JSON
      2. Load vocals audio and detect vocal region via RMS
      3. Detect language
      4. Probe multiple start offsets to find where vocals actually begin
      5. Run final forced alignment from the best offset
      6. Map aligned word timestamps back to original lyric lines
    """
    progress(55, "Loading lyrics...")
    with open(lyrics_path, "r", encoding="utf-8") as f:
        lyrics_data = json.load(f)

    lines = lyrics_data.get("lines", [])
    print(f"[nightingale:LOG] Lyrics loaded: {len(lines)} lines", flush=True)
    windows = _line_windows(
        windows_override if windows_override is not None else lyrics_data.get("windows"),
        len(lines),
    )

    # {base|note} markup puts a note above a word; strip it here so the
    # aligners and displayed text only see the base, and keep the spans.
    clean_lines: list[str] = []
    line_spans: list[list[tuple[int, int, str]]] = []
    line_windows: list[tuple[float, float]] | None = [] if windows is not None else None
    for index, line in enumerate(lines):
        text = line.strip() if isinstance(line, str) else str(line).strip()
        # Legacy NetEase caches can contain an explicitly labeled production
        # credit. It is metadata, not a vocal target; remove its paired window.
        label = re.split(r"[:：]", text, maxsplit=1)
        if lyrics_data.get("lyrics_provider") == "netease" and len(label) == 2 and label[0].strip() in ("制作人", "製作人"):
            event("lyrics", "non_vocal_credit", "skipped", index=index)
            continue
        text, spans = cjk.parse_reading_markup(text)
        if text:
            clean_lines.append(text)
            line_spans.append(spans)
            if line_windows is not None and windows is not None:
                line_windows.append(windows[index])
    if line_windows is not None:
        print(
            f"[nightingale:LOG] Line timings provided: aligning words within "
            f"{len(line_windows)} line windows",
            flush=True,
        )
    if any(line_spans):
        print(
            f"[nightingale:LOG] Lyric notes: {sum(len(s) for s in line_spans)}",
            flush=True,
        )

    audio = load_audio(vocals_path)
    duration_secs = len(audio) / ALIGNMENT_SAMPLE_RATE
    print(f"[nightingale:LOG] Vocals audio loaded: {len(audio)} samples ({duration_secs:.1f}s)", flush=True)
    if line_windows is not None:
        if any(start >= duration_secs for start, _ in line_windows):
            print("[nightingale:LOG] LRC windows exceed audio duration; using whole-song alignment", flush=True)
            line_windows = None
        else:
            line_windows = [(start, min(end, duration_secs)) for start, end in line_windows]

    progress(56, "Detecting vocal regions...")
    vocal_start, vocal_end = detect_vocal_region(audio)
    event("alignment", "stem_vocal_region", "measured", start=vocal_start, end=vocal_end, audio_duration=duration_secs)
    recovered = {}
    if original_audio_path is not None and line_windows is not None and get_align_backend() in ("wav2vec2", "ctc", "whisperx"):
        audio, recovered = recover_alignment_audio(audio, original_audio_path, line_windows)

    a_device = align_device_for(device)

    from multilingual import needs_multilingual, align_multilingual_lyrics, source_windows
    from cue_windows import overlapping_indices
    if needs_multilingual(clean_lines):
        event("alignment", "multilingual", "selected")
        progress(58, "Multilingual lyrics detected...")
        timing = lyrics_data.get("timed_lyrics")
        candidate = source_windows(timing, clean_lines, duration_secs)
        if isinstance(timing, dict) and timing.get("format") == "yrc":
            from provider_timing import independent_line_timing, parse_timing, _crosscheck_yrc
            independent = independent_line_timing(timing, clean_lines)
            if independent is not None:
                word_cues = parse_timing(timing)
                if candidate is None or word_cues is None or _crosscheck_yrc(word_cues, independent, clean_lines) is None:
                    candidate = source_windows(independent, clean_lines, duration_secs)
                    event("lyrics", "provider_line_timing", "checking", reason="Independent LRC candidate for multilingual acoustic verification")
        result = align_multilingual_lyrics(clean_lines, audio, vocal_start, vocal_end,
                                            line_windows, pre_align_cleanup, candidate)
        progress(90, f"Multilingual alignment complete: {len(result['segments'])} lines")
        return result

    if line_windows is None:
        candidate = source_windows(lyrics_data.get("timed_lyrics"), clean_lines, duration_secs)
        if candidate is not None and overlapping_indices(candidate):
            # The source times were not corroborated. Its concurrent lines
            # still cannot be interpreted as an ordered lyric sequence.
            raise NoAlignmentError("Overlapping lyric cues have unverified source timing")

    import qwen_asr
    if language_override and language_override.strip().lower() not in ("unknown", "und", "auto", ""):
        language = qwen_asr.language_code(language_override) or language_override
        print(f"[nightingale:LOG] Using language override: '{language}'", flush=True)
        progress(58, f"Language override: {language}")
    elif _looks_japanese(clean_lines):
        language = "ja"
        event("lyrics", "language", "detected_from_script", language=language)
        print("[nightingale:LOG] Japanese kana detected in supplied lyrics", flush=True)
    else:
        progress(58, "Detecting language...")
        detected = detected_language or qwen_asr.detect_language(audio, device)
        if detected_language:
            event("asr", "language_probe", "reused", language=detected_language)
        language = _reconcile_script_language(clean_lines, detected)
        if language != detected:
            print(
                f"[nightingale:LOG] Overriding detected language '{detected}' -> '{language}' based on lyric script",
                flush=True,
            )
        print(f"[nightingale:LOG] Detected language: '{language}'", flush=True)
        progress(58, f"Detected language: {language}")

    check_unverified_gaps = bool(lyrics_data.get("timed_lyrics")) and lyrics_data.get("lyrics_provider") in ("netease", "lrclib", "utaten", "youtube_manual")
    overlapping = overlapping_indices(line_windows) if line_windows is not None else set()
    if overlapping:
        # Verified concurrent cues have no reliable sequential acoustic target.
        # Keep them as individual source-timed lines and align the rest once
        # with the same backend and fallback policy.
        isolated = [i for i in range(len(clean_lines)) if i not in overlapping]
        result = _align_prepared(
            [clean_lines[i] for i in isolated], [line_spans[i] for i in isolated],
            [line_windows[i] for i in isolated], audio, duration_secs, language,
            vocal_start, vocal_end, a_device, pre_align_cleanup, check_unverified_gaps,
            {index: recovered[i] for index, i in enumerate(isolated) if i in recovered},
        ) if isolated else {"language": language, "segments": [], "source": "lyrics"}
        for i in sorted(overlapping):
            start, end = recovered.get(i, line_windows[i])
            word = {"word": clean_lines[i], "start": start, "end": end, "estimated": True}
            if cjk.is_supported_lang(language):
                cjk.attach_reading([word], language, line=clean_lines[i], spans=line_spans[i])
            result["segments"].append({"text": clean_lines[i], "start": start, "end": end, "words": [word]})
        result["segments"].sort(key=lambda segment: segment["start"])
        event("alignment", "overlapping_source_cues", "preserved", count=len(overlapping))
        return result
    return _align_prepared(clean_lines, line_spans, line_windows, audio, duration_secs,
                           language, vocal_start, vocal_end, a_device, pre_align_cleanup, check_unverified_gaps, recovered)


def _align_prepared(clean_lines, line_spans, line_windows, audio, duration_secs,
                    language, vocal_start, vocal_end, a_device, pre_align_cleanup, check_unverified_gaps=False,
                    recovered=None):
    progress(75, f"Preparing alignment from {vocal_start:.1f}s...")

    if get_align_backend() == "qwen":
        import qwen_align
    if get_align_backend() == "qwen" and qwen_align.is_supported(language):
        qwen_segments = _align_lyrics_qwen(
            clean_lines, line_spans, audio, language, vocal_start, vocal_end, pre_align_cleanup,
            line_windows,
        )
        if qwen_segments is not None:
            _trim_words_to_vocals(qwen_segments, audio)
            progress(90, f"Alignment complete: {len(qwen_segments)} segments, lang={language}")
            if qwen_segments:
                print(f"[nightingale:LOG] First segment: '{qwen_segments[0]['text'][:100]}'", flush=True)
                print(f"[nightingale:LOG] Last segment: '{qwen_segments[-1]['text'][:100]}'", flush=True)
            return {"language": language, "segments": qwen_segments, "source": "lyrics"}
        event("alignment", "qwen", "fallback", reason="No usable Qwen result")
        print(
            "[nightingale:LOG] Qwen lyrics alignment unavailable; falling back to wav2vec2 path",
            flush=True,
        )

    if get_align_backend() == "wav2vec2_bert_2pass":
        import wav2vec2_bert_2pass
        if wav2vec2_bert_2pass.is_supported(language):
            # Pass 1: plain wav2vec2 on the whole song, same call every other
            # backend already falls back to. Not one of `_run_align`'s
            # specially-dispatched backend names, so this transparently runs
            # the default wav2vec2-base CTC path regardless of the
            # "wav2vec2_bert_2pass" backend configured above. Line windows are
            # deliberately bypassed here (`line_windows=None` below): pass 2's
            # pause-bounded chunks don't line up with per-line LRC windows, so
            # reconciling the two isn't attempted -- this backend always maps
            # from its own whole-song passes.
            pass1_result = align_with_fallback(
                [{"text": " ".join(clean_lines), "start": vocal_start, "end": vocal_end}],
                audio, language, a_device, pre_align_cleanup,
            )
            pass1_segments = _map_words_to_lines(pass1_result, clean_lines, line_spans, language, None)

            try:
                pass2_result = wav2vec2_bert_2pass.refine_with_pauses(
                    pass1_segments, audio, vocal_start, vocal_end, a_device,
                )
            except Exception as e:
                event("alignment", "bert_second_pass", "fallback", reason=str(e)[:1000])
                print(
                    f"[nightingale:LOG] wav2vec2-bert-2pass: pass 2 failed ({e}); "
                    f"using pass 1 (wav2vec2) timing only",
                    flush=True,
                )
                pass2_result = None

            segments = pass1_segments
            if pass2_result is not None:
                pass2_segments = _map_words_to_lines(pass2_result, clean_lines, line_spans, language, None)
                segments = wav2vec2_bert_2pass.merge_with_pass1(pass1_segments, pass2_segments)

            _trim_words_to_vocals(segments, audio)
            progress(90, f"Alignment complete: {len(segments)} segments, lang={language}")
            if segments:
                print(f"[nightingale:LOG] First segment: '{segments[0]['text'][:100]}'", flush=True)
                print(f"[nightingale:LOG] Last segment: '{segments[-1]['text'][:100]}'", flush=True)
            return {"language": language, "segments": segments, "source": "lyrics"}
        print(
            f"[nightingale:LOG] wav2vec2-bert-2pass unsupported for language "
            f"'{language}'; falling back to wav2vec2 path",
            flush=True,
        )

    if language == "ja" and re.search(r"[A-Za-z]", "".join(clean_lines)):
        # Supplied reference lyrics have the same code-switch problem as ASR.
        # Keep English runs out of the kana-only alignment vocabulary.
        from transcribe import _has_mixed_japanese, _align_mixed_japanese
        combined = "\n".join(clean_lines)
        if _has_mixed_japanese(combined):
            if line_windows is not None:
                return _align_mixed_japanese_lines(
                    clean_lines, line_spans, line_windows, duration_secs,
                    audio, a_device, pre_align_cleanup, recovered=recovered,
                )
            raw = [{"text": combined, "start": vocal_start, "end": vocal_end}]
            result = _align_mixed_japanese(raw, audio, a_device, pre_align_cleanup, preserve_reference=True)
            gaps = _trim_words_to_vocals(result["segments"], audio)
            if check_unverified_gaps and _suspicious_gap_alignment(result["segments"], gaps or []):
                raise NoAlignmentError("Global mixed lyric alignment places words in sustained low-vocal gaps")
            result["source"] = "lyrics"
            return result

    line_token_pairs: list[list[tuple[str, str]]] | None = None
    if cjk.is_cjk(language):
        line_token_pairs = [
            cjk.tokenize_for_alignment(line, language, spans)
            for line, spans in zip(clean_lines, line_spans)
        ]
        cleaned_lines = ["".join(r for _, r in toks) for toks in line_token_pairs]
        full_text = "".join(cleaned_lines)
        segment_texts = cleaned_lines
        print(
            f"[nightingale:LOG] CJK alignment input: {len(full_text)} chars across "
            f"{sum(1 for c in cleaned_lines if c)} non-empty lines (lang={language}, "
            f"model={cjk.align_model_for(language) or 'default'})",
            flush=True,
        )
    else:
        full_text = " ".join(clean_lines)
        segment_texts = clean_lines

    if line_windows is not None:
        raw_segments = _window_segments(segment_texts, line_windows, duration_secs)
    else:
        raw_segments = [{"text": full_text, "start": vocal_start, "end": vocal_end}]

    event("alignment", "window_selection", "selected", mode="per_line" if line_windows is not None else "global_vocal_region",
          reason="Verified or supplied line windows" if line_windows is not None else "No verified per-line timing; vocal region gives outer bounds only",
          windows=len(raw_segments), vocal_start=vocal_start, vocal_end=vocal_end)
    try:
        align_result = align_with_fallback(
            raw_segments, audio, cjk.align_lang_code(language), a_device, pre_align_cleanup,
            model_name=cjk.align_model_for(language),
        )
    except NoAlignmentError as error:
        clipped = line_windows is not None or vocal_start > 0.0 or vocal_end < duration_secs
        if language != "ja" or not clipped or not error.matched_tokens:
            raise
        # None of the LRC windows (or the RMS-trimmed vocal region) could
        # produce a valid CTC path. Retry on the real full vocal track.
        print(f"[nightingale:LOG] {error}; retrying Japanese whole-song alignment", flush=True)
        event("alignment", "window_selection", "fallback", reason="Japanese CTC yielded no usable path in supplied windows", mode="whole_audio")
        line_windows = None
        recovered = None
        align_result = align_with_fallback(
            [{"text": full_text, "start": 0.0, "end": duration_secs}],
            audio, "ja", a_device, pre_align_cleanup,
            model_name=cjk.align_model_for(language),
        )

    if cjk.is_cjk(language):
        segments = _map_chars_to_lines_cjk(
            align_result, clean_lines, line_token_pairs, line_spans, language, line_windows,
            recovered=recovered,
        )
    else:
        segments = _map_words_to_lines(
            align_result, clean_lines, line_spans, language, line_windows,
            recovered=recovered,
        )

    gaps = _trim_words_to_vocals(segments, audio)
    if check_unverified_gaps and line_windows is None:
        suspicious = _suspicious_gap_alignment(segments, gaps or [])
        if suspicious:
            event("quality", "global_alignment_vocal_gap", "rejected", reason="A lyric line places words deep inside a sustained low-vocal gap, separated from other words of that line", samples=suspicious[:24], count=len(suspicious))
            # No verified cue window can safely recover the words. Use the
            # existing automatic-provider ASR fallback instead of relabeling
            # incorrect CTC timestamps as estimates.
            raise NoAlignmentError("Global lyric alignment spans sustained low-vocal gaps with misplaced words")

    progress(90, f"Alignment complete: {len(segments)} segments, lang={language}")
    if segments:
        print(f"[nightingale:LOG] First segment: '{segments[0]['text'][:100]}'", flush=True)
        print(f"[nightingale:LOG] Last segment: '{segments[-1]['text'][:100]}'", flush=True)

    return {"language": language, "segments": segments, "source": "lyrics"}

def _reconcile_script_language(lines: list[str], detected: str) -> str:
    """Prevent non-Latin lyrics from being routed to an incompatible acoustic
    model when audio language detection misclassifies screaming/noisy vocals."""
    if detected in ("ja", "zh", "yue", "ko"):
        return detected
    import unicodedata
    text = unicodedata.normalize("NFKC", "".join(lines))
    kana = sum("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ" for ch in text)
    han = sum(cjk._is_kanji(ch) for ch in text)
    hangul = sum("가" <= ch <= "힣" for ch in text)
    latin = sum("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in text)
    total = latin + kana + han + hangul
    if total == 0 or latin >= 0.15 * total:
        return detected
    if hangul >= 2 and hangul >= han + kana:
        return "ko"
    if kana >= 2:
        return "ja"
    if han >= 2:
        return "zh"
    return detected


def _looks_japanese(lines: list[str]) -> bool:
    # Han characters alone are ambiguous with Chinese; actual kana letters
    # (not the shared punctuation or long-vowel mark) distinguish Japanese.
    import unicodedata
    text = unicodedata.normalize("NFKC", "".join(lines))
    kana = sum("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ" for ch in text)
    han = sum(cjk._is_kanji(ch) for ch in text)
    return kana >= 2 and kana >= 0.10 * (kana + han)


# LRC line timestamps are often a little early or late, so each line is aligned
# against its window widened by this much on both sides, while capping overlap
# into tightly adjacent neighbor windows.
WINDOW_PAD_SECONDS = 0.5
WINDOW_NEIGHBOR_OVERLAP_SECONDS = 0.15


def _line_windows(raw, line_count: int) -> list[tuple[float, float]] | None:
    """Validate the lyrics file's optional per-line ``{start, end}`` windows.

    Returns ``None`` (plain whole-song alignment) when absent or malformed.
    """
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != line_count:
        print("[nightingale:LOG] Ignoring line timings: they don't match the lyric lines", flush=True)
        return None
    windows: list[tuple[float, float]] = []
    for window in raw:
        try:
            start, end = float(window["start"]), float(window["end"])
        except (TypeError, KeyError, ValueError):
            print("[nightingale:LOG] Ignoring line timings: malformed window", flush=True)
            return None
        if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
            print("[nightingale:LOG] Ignoring line timings: invalid window", flush=True)
            return None
        windows.append((start, end))
    return windows


def _window_segments(
    texts: list[str], windows: list[tuple[float, float]], duration: float,
) -> list[dict]:
    """One alignment segment per non-empty line, spanning its padded window."""
    segments: list[dict] = []
    for i, (text, (start, end)) in enumerate(zip(texts, windows)):
        pad_start = max(0.0, start - WINDOW_PAD_SECONDS)
        if i > 0:
            if windows[i - 1][1] <= start:
                pad_start = max(pad_start, windows[i - 1][1] - WINDOW_NEIGHBOR_OVERLAP_SECONDS)
            else:
                pad_start = max(pad_start, start - WINDOW_NEIGHBOR_OVERLAP_SECONDS)
        pad_end = min(duration, end + WINDOW_PAD_SECONDS)
        if i + 1 < len(windows):
            if windows[i + 1][0] >= end:
                pad_end = min(pad_end, windows[i + 1][0] + WINDOW_NEIGHBOR_OVERLAP_SECONDS)
            else:
                pad_end = min(pad_end, end + WINDOW_NEIGHBOR_OVERLAP_SECONDS)
        segments.append({
            "text": text,
            "start": pad_start,
            "end": max(pad_start, pad_end),
        })
    return segments


def _same_lyric_text(original, words):
    import unicodedata
    def key(text):
        return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())
    return key(original) == key("".join(word.get("word", "") for word in words))


def _estimated_line_words(original, bounds, language, spans):
    start, end = bounds
    words = [{"word": original, "start": round(start, 3), "end": round(end, 3), "estimated": True}]
    if cjk.is_supported_lang(language) or spans:
        cjk.attach_reading(words, language, line=original, spans=spans)
    return words


def _recovered_line_words(index, original, words, bounds, language, spans):
    # Original audio in a missing-stem region may contain only accompaniment.
    # Use the existing provider anchor score requirement for precise recovery;
    # weaker evidence retains the corroborated line cue, never invented words.
    scores = [word["score"] for word in words if isinstance(word.get("score"), (int, float))]
    complete = _same_lyric_text(original, words)
    reliable = (bool(words) and complete and len(scores) >= 0.8 * len(words)
                and all(math.isfinite(score) for score in scores) and statistics.median(scores) >= 0.35
                and not any(word.get("estimated") or word["end"] <= word["start"] for word in words)
                and words[0]["start"] >= bounds[0] - WINDOW_PAD_SECONDS
                and words[-1]["end"] <= bounds[1] + WINDOW_PAD_SECONDS)
    if reliable:
        event("quality", "missing_stem_cue", "aligned", index=index, window=list(bounds), score_median=statistics.median(scores))
        return words
    event("quality", "missing_stem_cue", "estimated", index=index, window=list(bounds), complete_text=complete,
          score_median=statistics.median(scores) if scores else None,
          reason="Original audio did not establish reliable word timings; retaining corroborated line timing")
    return _estimated_line_words(original, bounds, language, spans)


def _align_mixed_japanese_lines(
    clean_lines: list[str],
    line_spans: list[list[tuple[int, int, str]]],
    line_windows: list[tuple[float, float]],
    duration_secs: float,
    audio,
    a_device: str,
    pre_align_cleanup=None,
    *, recovered=None,
) -> dict:
    """Align line-windowed mixed Japanese/English lyrics while keeping exact line order.

    Unlike unsegmented ASR alignment (``transcribe._align_mixed_japanese``), each
    supplied lyric line stays a single segment in its original order, never splits
    across lines or interleaves via global sorting, holds words to the line window,
    and falls back to the supplied window when acoustic alignment produces no anchors.
    """
    from transcribe import (
        _interpolate_words,
        _recover_dropped_words,
        _redistribute_words_across_spans,
        _script_runs,
        _trim_vocal_window,
        remove_hallucinated_words,
    )

    padded = _window_segments(clean_lines, line_windows, duration_secs)

    def _anchored(words: list[dict]) -> list[dict]:
        return [
            w for w in words
            if w.get("start") is not None and w.get("end") is not None
            and w["end"] > w["start"]
        ]

    def _align_batch(inputs: list[dict], lang: str) -> list[dict | None]:
        if not inputs:
            return []
        try:
            result = align_with_fallback(
                inputs, audio, lang, a_device, pre_align_cleanup,
                model_name=cjk.align_model_for(lang),
            )
        except NoAlignmentError:
            return [None] * len(inputs)
        outputs = result.get("segments", [])
        if len(outputs) != len(inputs):
            raise RuntimeError(f"{lang} code-switch alignment segment count differs")
        return outputs

    line_entries: list[dict] = []
    ja_inputs: list[tuple[dict, dict]] = []
    for original, spans, (win_start, win_end), pad_seg in zip(
        clean_lines, line_spans, line_windows, padded,
    ):
        runs = _script_runs(original)
        if not any(lang == "en" for lang, _ in runs):
            runs = [("ja", original)]
        ja_run_count = sum(1 for lang, _ in runs if lang == "ja")
        single_ja_part = ja_run_count == 1 and not any(lang == "en" for lang, _ in runs)
        parts: list[dict] = []
        for lang, surface in runs:
            if lang == "ja":
                token_pairs = cjk.tokenize_for_alignment(
                    surface, "ja", spans if single_ja_part else (),
                )
                clean = "".join(r for _, r in token_pairs)
                if clean.strip():
                    parts.append({
                        "lang": "ja",
                        "surface": surface,
                        "text": clean,
                        "token_pairs": token_pairs,
                        "use_line_spans": single_ja_part,
                    })
            else:
                if parts and parts[-1]["lang"] == "en":
                    parts[-1]["text"] += " " + surface
                    parts[-1]["surface"] += " " + surface
                elif surface.strip():
                    parts.append({
                        "lang": "en",
                        "surface": surface,
                        "text": surface,
                    })
        entry = {
            "original": original,
            "spans": spans,
            "win_start": win_start,
            "win_end": win_end,
            "pad_start": pad_seg["start"],
            "pad_end": pad_seg["end"],
            "parts": parts,
        }
        line_entries.append(entry)
        kana = "".join(part["text"] for part in parts if part["lang"] == "ja")
        if kana:
            ja_inputs.append((entry, {"text": kana, "start": pad_seg["start"], "end": pad_seg["end"]}))

    for (entry, _), aligned in zip(ja_inputs, _align_batch([item for _, item in ja_inputs], "ja")):
        if not aligned:
            continue
        stream = aligned.get("words", [])
        cursor = 0
        for part in entry["parts"]:
            if part["lang"] != "ja":
                continue
            count = len(part["text"])
            chars = stream[cursor:cursor + count]
            cursor += count
            hits = _anchored(chars)
            if not hits or len(chars) != count:
                continue
            part["anchors"] = (hits[0]["start"], hits[-1]["end"])
            token_pairs = part["token_pairs"]
            surfaces = [s for s, _ in token_pairs]
            lengths = [len(r) for _, r in token_pairs]
            entries = cjk.attribute_chars_to_tokens(
                surfaces, chars,
                fallback_start=hits[0]["start"],
                fallback_end=hits[-1]["end"],
                cleaned_lengths=lengths,
            )
            entries = cjk.merge_punct(entries)
            valid = [e for e in entries if e.get("start") is not None and e.get("end") is not None]
            if not valid:
                continue
            for e in valid:
                e["start"] = round(e["start"], 3)
                e["end"] = round(e["end"], 3)
                if e["end"] < e["start"]:
                    e["end"] = e["start"]
                if "score" in e and e["score"] is not None:
                    e["score"] = round(e["score"], 3)
            if part["use_line_spans"]:
                cjk.attach_reading(valid, "ja", line=entry["original"], spans=entry["spans"])
            else:
                cjk.attach_reading(valid, "ja", line=part["surface"])
            part["words"] = valid

    en_inputs: list[tuple[dict, dict]] = []
    for entry in line_entries:
        parts = entry["parts"]
        win_start = entry["win_start"]
        win_end = entry["win_end"]
        pad_start = entry["pad_start"]
        pad_end = entry["pad_end"]
        for i, part in enumerate(parts):
            if part["lang"] != "en":
                continue
            left = next(
                (p["anchors"][1] for p in reversed(parts[:i]) if "anchors" in p),
                win_start,
            )
            right = next(
                (p["anchors"][0] for p in parts[i + 1:] if "anchors" in p),
                win_end,
            )
            if right < left:
                left, right = win_start, win_end
            word_count = len(re.findall(r"[A-Za-z]+", part["text"]))
            min_span = min(0.18 * word_count, 0.5 * (win_end - win_start))
            if (word_count >= 3 and right - left < min_span
                    and sum(p["lang"] == "en" for p in parts) == 1
                    and any(p["lang"] == "ja" for p in parts)):
                # In a mixed line, kana CTC can falsely claim the start of
                # the English phrase. Let English CTC search the verified
                # source line independently before allocating the kana.
                entry["widened_english"] = part
                part["minimum_span"] = min_span
                part["gap"] = (win_start, win_end)
                en_inputs.append((part, {"text": part["text"], "start": pad_start, "end": pad_end}))
                continue
            trimmed = _trim_vocal_window(audio, left, right)
            if trimmed is not None:
                v_start, v_end, active_spans = trimmed
                start = max(left, v_start - 0.12) if v_start > left + 0.20 else max(pad_start, left - 0.10)
                end = min(right, v_end + 0.12) if v_end < right - 0.20 else min(pad_end, right + 0.10)
                part["active_window"] = (v_start, v_end)
                part["active_spans"] = active_spans
            else:
                start = max(pad_start, left - 0.35)
                end = min(pad_end, right + 0.35)
            start = max(pad_start, start)
            end = min(pad_end, end)
            part["gap"] = (left, right)
            if end - start >= 0.25:
                en_inputs.append((part, {"text": part["text"], "start": start, "end": end}))

    for window_index, ((part, raw), aligned) in enumerate(zip(en_inputs, _align_batch([item for _, item in en_inputs], "en"))):
        acoustic = word_timing_summary(aligned.get("words", []) if aligned else [], detail=True) if enabled() and window_index < 24 else None
        if not aligned or not _anchored(aligned.get("words", [])):
            mixed_timing(window_index, raw, part, acoustic, [], "rejected", "No anchored English words")
            continue
        _recover_dropped_words([raw], [aligned])
        words = remove_hallucinated_words(_interpolate_words([aligned]))
        left, right = part["gap"]
        for word in words:
            word["start"] = max(left, word["start"])
            word["end"] = min(right, word["end"])
        words = [w for w in words if w["end"] > w["start"]]
        if "minimum_span" in part:
            scores = [w["score"] for w in words if isinstance(w.get("score"), (int, float))]
            expected = re.sub(r"[^a-z0-9]", "", part["surface"].casefold())
            actual = re.sub(r"[^a-z0-9]", "", "".join(w["word"] for w in words).casefold())
            if (not words or words[-1]["end"] - words[0]["start"] < part["minimum_span"]
                    or not scores or statistics.median(scores) < 0.10 or actual != expected):
                mixed_timing(window_index, raw, part, acoustic, words, "rejected", "Existing widened-window span, score or text check failed")
                continue
            # Low confidence in sung English: retain the acoustic placement
            # but explicitly mark its word timings as estimates.
            if statistics.median(scores) < 0.35:
                for word in words:
                    word["estimated"] = True
        corrected_reason = None
        active_spans = part.get("active_spans")
        if active_spans and len(words) >= 3:
            v_start, v_end = part["active_window"]
            active_dur = sum(e - s for s, e in active_spans)
            aligned_span = words[-1]["end"] - words[0]["start"]
            collapsed = aligned_span < max(0.35, 0.25 * active_dur) and aligned_span / len(words) < 0.12
            early_burst = words[0]["start"] < v_start - 0.25 and words[-1]["end"] < v_start + 0.35 * (v_end - v_start)
            if active_dur >= 1.2 and (collapsed or early_burst):
                print(
                    f"[nightingale:LOG] Redistributed collapsed English CTC burst "
                    f"({len(words)} words, {aligned_span:.2f}s -> {active_dur:.2f}s active)",
                    flush=True,
                )
                words = _redistribute_words_across_spans(words, active_spans)
                corrected_reason = "Existing collapsed/early-burst recovery"
        mixed_timing(window_index, raw, part, acoustic, words, "accepted" if words else "rejected", corrected_reason)
        if words:
            part["words"] = words

    segments: list[dict] = []
    for index, entry in enumerate(line_entries):
        original = entry["original"]
        win_start = entry["win_start"]
        win_end = entry["win_end"]
        line_words: list[dict] = []
        widened = entry.get("widened_english")
        if widened:
            english = widened.get("words", [])
            if english:
                english_index = entry["parts"].index(widened)
                for part_index, part in enumerate(entry["parts"]):
                    if part["lang"] != "ja" or not part.get("words"):
                        continue
                    left, right = ((win_start, english[0]["start"]) if part_index < english_index
                                   else (english[-1]["end"], win_end))
                    words = part["words"]
                    if right <= left:
                        english = []
                        break
                    if words[0]["start"] < left or words[-1]["end"] > right:
                        part["words"] = _redistribute_words_across_spans(words, [(left, right)])
            if not english:
                # Neither model could place the mixed words reliably. Keep
                # the entire verified line window instead of a flashing phrase.
                bounds = (recovered or {}).get(index, (win_start, win_end))
                words = (_recovered_line_words(index, original, [], bounds, "ja", entry["spans"])
                         if index in (recovered or {}) else _estimated_line_words(original, bounds, "ja", entry["spans"]))
                segments.append({"text": original, "start": words[0]["start"], "end": words[0]["end"], "words": words})
                continue
        for part in entry["parts"]:
            if part["lang"] == "ja":
                part_words = part.get("words") or []
                for w in part_words:
                    line_words.append(dict(w))
            else:
                part_words = part.get("words")
                if not part_words:
                    left, right = part.get("gap", (win_start, win_end))
                    if right > left:
                        part_words = [{
                            "word": part["surface"],
                            "start": round(left, 3),
                            "end": round(max(left + 0.01, right), 3),
                            "estimated": True,
                        }]
                    else:
                        part_words = []
                for idx, w in enumerate(part_words):
                    item = dict(w)
                    text = item.get("word", "")
                    if idx + 1 < len(part_words) and text and not text.endswith(" "):
                        item["word"] = f"{text} "
                    line_words.append(item)

        if index in (recovered or {}):
            line_words = _recovered_line_words(index, original, line_words, recovered[index], "ja", entry["spans"])
        elif not line_words or not _same_lyric_text(original, line_words):
            line_words = _estimated_line_words(original, (win_start, win_end), "ja", entry["spans"])
        else:
            if win_end > win_start:
                clamp_lo = max(0.0, win_start - 0.25)
                clamp_hi = min(duration_secs, win_end + 0.25)
                prev_end = clamp_lo
                for w in line_words:
                    s = max(clamp_lo, min(clamp_hi, float(w["start"])))
                    e = max(clamp_lo, min(clamp_hi, float(w["end"])))
                    if s < prev_end:
                        s = prev_end
                    if e < s:
                        e = s
                    w["start"] = round(s, 3)
                    w["end"] = round(e, 3)
                    if "score" in w and w["score"] is not None:
                        w["score"] = round(w["score"], 3)
                    prev_end = w["end"]
            _hold_words_in_window(line_words, win_end)

        seg_start = line_words[0]["start"]
        seg_end = max(seg_start, line_words[-1]["end"])
        segments.append({
            "text": original,
            "start": seg_start,
            "end": seg_end,
            "words": line_words,
        })

    for i in range(1, len(segments)):
        prev = segments[i - 1]
        cur = segments[i]
        if cur["start"] < prev["end"]:
            cur["start"] = prev["end"]
            if cur["end"] < cur["start"]:
                cur["end"] = cur["start"]

    _trim_words_to_vocals(segments, audio)
    print(
        f"[nightingale:LOG] Mixed-script line alignment: {len(segments)} lines, "
        f"{len(en_inputs)} English acoustic windows",
        flush=True,
    )
    progress(90, f"Alignment complete: {len(segments)} segments, lang=ja")
    if segments:
        print(f"[nightingale:LOG] First segment: '{segments[0]['text'][:100]}'", flush=True)
        print(f"[nightingale:LOG] Last segment: '{segments[-1]['text'][:100]}'", flush=True)
    return {"language": "ja", "segments": segments, "source": "lyrics"}


def _hold_words_in_window(words: list[dict], window_end: float) -> None:
    """Keep each word lit until the next one starts, and the line's last word
    until its LRC end.

    CTC aligners often end a word right after its onset, which makes the player
    drop a line long before it is sung out. Holds that cross a long vocal
    silence are cut back afterwards by :func:`_trim_words_to_vocals`.
    """
    for word, following in zip(words, words[1:]):
        word["end"] = round(max(word["end"], following["start"]), 3)
    if words:
        words[-1]["end"] = round(max(words[-1]["end"], window_end), 3)


def _chars_per_window_line(align_result: dict, counts: list[int]) -> list[list[dict]]:
    """Aligned chars of each line when every line was its own alignment segment.

    A segment the aligner could not place comes back with no words, so lines
    are matched to output segments one by one instead of slicing a flat char
    stream, which would shift every later line. ``counts`` is each line's
    alignment-char count; a line whose segment failed gets no chars.
    """
    segments = align_result.get("segments", [])
    lines: list[list[dict]] = []
    for index, count in enumerate(counts):
        chars = (
            _collect_aligned({"segments": [segments[index]]})[:count]
            if index < len(segments)
            else []
        )
        lines.append(chars)
    return lines


def _trim_words_to_vocals(segments: list[dict], audio) -> None:
    """Shrink words that span a long vocal silence to their longest sung part.

    Aligners fill instrumental breaks by stretching the neighbouring word across
    them (風 highlighted through a 40 s interlude). Words lying entirely inside a
    silence are left alone: there is no sung part to move them to.
    """
    gaps = silent_gaps(audio)
    if not gaps:
        return gaps
    trimmed = 0
    for seg in segments:
        words = seg.get("words") or []
        for w in words:
            start, end = w.get("start"), w.get("end")
            if start is None or end is None:
                continue
            pieces: list[tuple[float, float]] = []
            cursor = start
            for g_start, g_end in gaps:
                if g_end <= cursor or g_start >= end:
                    continue
                if g_start > cursor:
                    pieces.append((cursor, g_start))
                cursor = max(cursor, g_end)
            if cursor < end:
                pieces.append((cursor, end))
            if not pieces or pieces == [(start, end)]:
                continue
            best_start, best_end = max(pieces, key=lambda p: p[1] - p[0])
            w["start"] = round(best_start, 3)
            w["end"] = round(best_end, 3)
            trimmed += 1
        if words:
            seg["start"] = words[0]["start"]
            seg["end"] = max(seg["start"], words[-1]["end"])
    if trimmed:
        event("quality", "vocal_silence_trim", "completed", trimmed_words=trimmed, detected_gaps=len(gaps))
        print(f"[nightingale:LOG] Trimmed {trimmed} words stretched over vocal silences", flush=True)
    return gaps


def _suspicious_gap_alignment(segments, gaps):
    """Require structural and acoustic evidence, not a low CTC score alone.

    Allow a real pause between words that are both outside the quiet region.
    A word deep in a sustained gap, separated by at least the existing
    three-second silence detection interval from the next/previous word of
    the same line outside the gap, is incompatible with reliable global
    word placement. The one-second margin tolerates approximate RMS edges.
    """
    suspicious = []
    for index, segment in enumerate(segments):
        for left, right in zip(segment.get("words", []), segment.get("words", [])[1:]):
            if right["start"] - left["end"] < 3.0:
                continue
            for start, end in gaps:
                left_inside = start + 1.0 <= left["start"] <= left["end"] <= end - 1.0
                right_inside = start + 1.0 <= right["start"] <= right["end"] <= end - 1.0
                if (left_inside and right["start"] >= end) or (right_inside and left["end"] <= start):
                    suspicious.append({"line": index, "gap": [start, end], "left": [left["start"], left["end"]],
                                       "right": [right["start"], right["end"]], "scores": [left.get("score"), right.get("score")]})
                    break
    return suspicious


def _normalize(word: str) -> str:
    return re.sub(r"[^\w]", "", word).lower()


def _collect_aligned(align_result: dict) -> list[dict]:
    """Extract every aligned word in input-text order, including NaN-timestamp ones.

    The aligner iterates input characters in order and groups them by a
    monotonically-increasing word index, so the resulting word list preserves
    lyric order. Words the CTC backtrack could not place are emitted without
    "start"/"end" keys ; we keep those in the
    stream as None-timestamp entries so the line-mapper can treat them as
    missing rather than silently consuming a later occurrence's timestamp.
    """
    out: list[dict] = []
    for seg in align_result.get("segments", []):
        for w in seg.get("words", []):
            text = w.get("word", "").strip()
            if not text:
                continue
            out.append({
                "word": text,
                "norm": _normalize(text),
                "start": w.get("start"),
                "end": w.get("end"),
                "score": w.get("score"),
            })
    return out


def _map_chars_to_lines_cjk(
    align_result: dict,
    original_lines: list[str],
    line_token_pairs: list[list[tuple[str, str]]],
    line_spans: list[list[tuple[int, int, str]]],
    language: str,
    line_windows: list[tuple[float, float]] | None = None,
    *, split_long: bool = True, recovered=None,
) -> list[dict]:
    """Map per-character wav2vec2 timestamps onto fugashi/jieba tokens.

    ``line_token_pairs[i]`` is the per-token (display_surface,
    alignment_text) decomposition of ``original_lines[i]``. The aligner saw
    the concatenation of every alignment_text and emitted one timed entry
    per char in input order; we slice that stream per line by the line's
    total alignment-char count, then reattribute char timings onto tokens
    using each token's alignment-text length (which may differ from the
    surface length, e.g. when surface=kanji and alignment=hiragana).
    """
    aligned = _collect_aligned(align_result)
    timed_count = sum(1 for a in aligned if a["start"] is not None and a["end"] is not None)
    print(
        f"[nightingale:LOG] CJK alignment: {len(aligned)} chars emitted "
        f"({timed_count} timed, {len(aligned) - timed_count} NaN)",
        flush=True,
    )

    segments: list[dict] = []
    cursor = 0
    skipped_empty = 0
    window_chars = (
        _chars_per_window_line(
            align_result, [sum(len(r) for _, r in pairs) for pairs in line_token_pairs],
        )
        if line_windows is not None
        else None
    )

    for index, (original, token_pairs, spans) in enumerate(
        zip(original_lines, line_token_pairs, line_spans)
    ):
        n = sum(len(r) for _, r in token_pairs)
        if n == 0:
            skipped_empty += 1
            continue

        if window_chars is not None:
            slice_chars = window_chars[index]
        else:
            slice_chars = aligned[cursor:cursor + n]
            cursor += len(slice_chars)

        if not token_pairs:
            continue
        surfaces = [s for s, _ in token_pairs]
        lengths = [len(r) for _, r in token_pairs]

        fb_start = next((c["start"] for c in slice_chars if c["start"] is not None), None)
        fb_end = next((c["end"] for c in reversed(slice_chars) if c["end"] is not None), None)
        if language == "ja" and line_windows is not None and (fb_start is None or fb_end is None):
            # Preserve the supplied line cue rather than invent syllable
            # timings for a line that the acoustic model could not align.
            start, end = line_windows[index]
            entries = [{"word": original, "start": start, "end": end, "estimated": True}]
        else:
            if line_windows is not None and (fb_start is None or fb_end is None):
                fb_start, fb_end = line_windows[index]
            entries = cjk.attribute_chars_to_tokens(
                surfaces, slice_chars,
                fallback_start=fb_start,
                fallback_end=fb_end,
                cleaned_lengths=lengths,
            )
            entries = cjk.merge_punct(entries)

        valid = [e for e in entries if e.get("start") is not None and e.get("end") is not None]
        if index in (recovered or {}):
            valid = _recovered_line_words(index, original, valid, recovered[index], language, spans)
        if not valid:
            continue

        for e in valid:
            e["start"] = round(e["start"], 3)
            e["end"] = round(e["end"], 3)
            if e["end"] < e["start"]:
                e["end"] = e["start"]
            if "score" in e and e["score"] is not None:
                e["score"] = round(e["score"], 3)

        cjk.attach_reading(valid, language, line=original, spans=spans)
        if line_windows is not None and index not in (recovered or {}):
            _hold_words_in_window(valid, line_windows[index][1])

        seg_start = valid[0]["start"]
        seg_end = valid[-1]["end"]
        if seg_end < seg_start:
            seg_end = seg_start

        segments.append({
            "text": original,
            "start": seg_start,
            "end": seg_end,
            "words": valid,
        })

    for i in range(1, len(segments)):
        prev = segments[i - 1]
        cur = segments[i]
        if cur["start"] < prev["end"]:
            cur["start"] = prev["end"]
            if cur["end"] < cur["start"]:
                cur["end"] = cur["start"]

    total_words = sum(len(s["words"]) for s in segments)
    print(
        f"[nightingale:LOG] CJK lyrics alignment: {len(segments)} lines, "
        f"{total_words} tokens ({skipped_empty} empty lines skipped)",
        flush=True,
    )

    return _split_long_segments(segments, joiner="") if split_long else segments


def _split_long_segments(segments: list[dict], joiner: str = " ") -> list[dict]:
    MAX_WORDS_PER_LINE = 10
    out: list[dict] = []
    for seg in segments:
        words = seg["words"]
        if len(words) <= MAX_WORDS_PER_LINE:
            out.append(seg)
            continue
        for chunk in [words[i:i+MAX_WORDS_PER_LINE] for i in range(0, len(words), MAX_WORDS_PER_LINE)]:
            out.append({
                "text": joiner.join(w["word"] for w in chunk),
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"],
                "words": chunk,
            })
    return out


def _align_lyrics_qwen(
    clean_lines: list[str],
    line_spans: list[list[tuple[int, int, str]]],
    audio,
    language: str,
    vocal_start: float,
    vocal_end: float,
    pre_align_cleanup=None,
    line_windows: list[tuple[float, float]] | None = None,
) -> list[dict] | None:
    """Align lyrics with Qwen3-ForcedAligner and map tokens back to lines.

    Without LRC windows, the whole vocal region is aligned in one pass against
    the newline-joined lyrics and the flat token stream is sliced onto lines.
    With windows, each line is aligned independently so a failed line cannot
    shift later ones. Returns ``None`` on any qwen failure so the caller falls
    back to the wav2vec2 path.
    """
    import qwen_align

    if line_windows is not None:
        raw_segments = _window_segments(clean_lines, line_windows, len(audio) / ALIGNMENT_SAMPLE_RATE)
    else:
        full_text = "\n".join(clean_lines)
        raw_segments = [{"text": full_text, "start": vocal_start, "end": vocal_end}]
    try:
        result = qwen_align.qwen_align_with_cpu_fallback(
            raw_segments, audio, language, pre_align_cleanup,
        )
    except qwen_align.QwenUnsupportedError as e:
        print(f"[nightingale:LOG] Qwen aligner unsupported: {e}", flush=True)
        return None
    except Exception as e:
        print(f"[nightingale:LOG] Qwen aligner failed: {e}", flush=True)
        return None

    segments = _map_qwen_units_to_lines(result, clean_lines, line_spans, language, line_windows)
    if not segments:
        return None

    total_words = sum(len(s["words"]) for s in segments)
    print(
        f"[nightingale:LOG] Qwen lyrics alignment: {len(segments)} lines, {total_words} tokens",
        flush=True,
    )
    return segments


def _map_qwen_units_to_lines(
    align_result: dict,
    clean_lines: list[str],
    line_spans: list[list[tuple[int, int, str]]],
    language: str,
    line_windows: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Map Qwen's timed-token stream onto lyric lines.

    With LRC windows, output segments map directly to their source lines.
    Otherwise, token surfaces concatenate to each line's kept content, so a
    running kept-char counter attributes tokens without normalized-text matching.
    Readings are attached per line for CJK/Korean.

    Qwen's tokenizer can merge the last word of a line with the first of the next
    (金の塔 / 北の丘 -> "塔北"), so such units are split at the line boundary
    first, and the counter is cumulative so any leftover mismatch stays local
    instead of shifting every following line.
    """
    line_lens = [cjk.qwen_kept_len(line) for line in clean_lines]
    window_units = (
        [
            _collect_aligned({"segments": [segment]})
            for segment in align_result.get("segments", [])
        ]
        if line_windows is not None
        else None
    )
    units = (
        []
        if window_units is not None
        else _split_units_at_boundaries(
            _collect_aligned(align_result),
            set(itertools.accumulate(line_lens)),
        )
    )
    segments: list[dict] = []
    cursor = 0
    consumed = 0
    target = 0

    for index, (line_text, spans, need) in enumerate(zip(clean_lines, line_spans, line_lens)):
        if need == 0:
            continue
        target += need

        if window_units is not None:
            taken = window_units[index] if index < len(window_units) else []
        else:
            taken: list[dict] = []
            while cursor < len(units) and consumed < target:
                u = units[cursor]
                cursor += 1
                taken.append(u)
                consumed += cjk.qwen_kept_len(u["word"])

        words: list[dict] = []
        for u in taken:
            if u["start"] is None or u["end"] is None:
                continue
            entry = {"word": u["word"], "start": round(u["start"], 3), "end": round(u["end"], 3)}
            if entry["end"] < entry["start"]:
                entry["end"] = entry["start"]
            if u["score"] is not None:
                entry["score"] = round(u["score"], 3)
            words.append(entry)

        if not words and line_windows is not None:
            start, end = line_windows[index]
            words = [{"word": line_text, "start": start, "end": end, "estimated": True}]
        if not words:
            continue

        if cjk.is_supported_lang(language) or spans:
            cjk.attach_reading(words, language, line=line_text, spans=spans)
        if line_windows is not None:
            _hold_words_in_window(words, line_windows[index][1])

        seg_start = words[0]["start"]
        seg_end = words[-1]["end"]
        if seg_end < seg_start:
            seg_end = seg_start

        segments.append({
            "text": line_text,
            "start": seg_start,
            "end": seg_end,
            "words": words,
        })

    for i in range(1, len(segments)):
        prev = segments[i - 1]
        cur = segments[i]
        if cur["start"] < prev["end"]:
            cur["start"] = prev["end"]
            if cur["end"] < cur["start"]:
                cur["end"] = cur["start"]

    joiner = "" if cjk.is_cjk(language) else " "
    return _split_long_segments(segments, joiner=joiner)


def _split_units_at_boundaries(units: list[dict], boundaries: set[int]) -> list[dict]:
    """Split units whose kept chars straddle a cumulative line boundary.

    Each piece keeps its share of the unit's time span, proportional to its
    kept-char count.
    """
    out: list[dict] = []
    consumed = 0
    for u in units:
        n = cjk.qwen_kept_len(u["word"])
        cuts = sorted(b - consumed for b in boundaries if consumed < b < consumed + n)
        consumed += n
        if not cuts:
            out.append(u)
            continue

        pieces: list[str] = []
        current = ""
        kept = 0
        for ch in u["word"]:
            current += ch
            kept += cjk.qwen_kept_len(ch)
            if cuts and kept == cuts[0]:
                pieces.append(current)
                current = ""
                cuts.pop(0)
        if current:
            pieces.append(current)

        timed = u["start"] is not None and u["end"] is not None
        offset = 0
        for piece in pieces:
            k = cjk.qwen_kept_len(piece)
            part = dict(u, word=piece, norm=_normalize(piece))
            if timed:
                span = u["end"] - u["start"]
                part["start"] = u["start"] + span * offset / n
                part["end"] = u["start"] + span * (offset + k) / n
            offset += k
            out.append(part)
    return out


def _map_words_to_lines(
    align_result: dict,
    clean_lines: list[str],
    line_spans: list[list[tuple[int, int, str]]],
    language: str,
    line_windows: list[tuple[float, float]] | None = None,
    *, split_long: bool = True, recovered=None,
) -> list[dict]:
    """Map aligned word timestamps back to original lyric lines.

    Without LRC windows, walks the aligned stream with a single forward cursor
    and bounded lookahead. With windows, each line only searches its own output
    segment so a failed line cannot consume a later line's timestamps.
    """
    aligned = _collect_aligned(align_result)
    timed_count = sum(1 for a in aligned if a["start"] is not None and a["end"] is not None)
    print(
        f"[nightingale:LOG] Final alignment: {len(aligned)} words emitted "
        f"({timed_count} timed, {len(aligned) - timed_count} NaN)",
        flush=True,
    )

    LOOKAHEAD = 6
    ai = 0
    window_words = (
        [
            _collect_aligned({"segments": [segment]})
            for segment in align_result.get("segments", [])
        ]
        if line_windows is not None
        else None
    )
    segments = []
    missed_lyric_words = 0
    interpolated_drops = 0

    for index, (line_text, spans) in enumerate(zip(clean_lines, line_spans)):
        candidates = (
            window_words[index]
            if window_words is not None and index < len(window_words)
            else ([] if window_words is not None else aligned)
        )
        line_ai = 0 if window_words is not None else ai
        word_entries = []
        for word_text in line_text.split():
            target = _normalize(word_text)
            matched = -1
            if target:
                limit = min(line_ai + LOOKAHEAD, len(candidates))
                for k in range(line_ai, limit):
                    if candidates[k]["norm"] == target:
                        matched = k
                        break

            if matched >= 0:
                a = candidates[matched]
                line_ai = matched + 1
                if a["start"] is not None and a["end"] is not None:
                    entry = {
                        "word": word_text,
                        "start": round(a["start"], 3),
                        "end": round(a["end"], 3),
                    }
                    if a["score"] is not None:
                        entry["score"] = round(a["score"], 3)
                else:
                    entry = {"word": word_text, "start": None, "end": None, "estimated": True}
                    interpolated_drops += 1
            else:
                entry = {"word": word_text, "start": None, "end": None, "estimated": True}
                missed_lyric_words += 1
            word_entries.append(entry)

        if window_words is None:
            ai = line_ai
        _interpolate_missing(word_entries)

        valid_words = [e for e in word_entries if e["start"] is not None]
        if index in (recovered or {}):
            valid_words = _recovered_line_words(index, line_text, valid_words, recovered[index], language, spans)
        if not valid_words and line_windows is not None:
            # Nothing in this line aligned: keep it as one token over its window.
            start, end = line_windows[index]
            valid_words = [{"word": line_text, "start": start, "end": end, "estimated": True}]
        if not valid_words:
            continue
        if cjk.is_supported_lang(language) or spans:
            cjk.attach_reading(valid_words, language, line=line_text, spans=spans)
        if line_windows is not None and index not in (recovered or {}):
            _hold_words_in_window(valid_words, line_windows[index][1])

        seg_start = valid_words[0]["start"]
        seg_end = valid_words[-1]["end"]
        if seg_end < seg_start:
            seg_end = seg_start

        segments.append({
            "text": line_text,
            "start": seg_start,
            "end": seg_end,
            "words": valid_words,
        })

    for i in range(1, len(segments)):
        prev = segments[i - 1]
        cur = segments[i]
        if cur["start"] < prev["end"]:
            cur["start"] = prev["end"]
            if cur["end"] < cur["start"]:
                cur["end"] = cur["start"]

    total_words = sum(len(s["words"]) for s in segments)
    event("quality", "reference_alignment", "measured", lines=len(segments),
          words=total_words, interpolated_from_nan=interpolated_drops,
          unmatched_lyric_words=missed_lyric_words)
    print(
        f"[nightingale:LOG] Lyrics alignment: {len(segments)} lines preserved, "
        f"{total_words} words ({interpolated_drops} interpolated from NaN, "
        f"{missed_lyric_words} unmatched lyric words)",
        flush=True,
    )

    return _split_long_segments(segments, joiner=" ") if split_long else segments


def _interpolate_missing(word_entries: list[dict]):
    """Fill in timestamps for words the aligner couldn't place, using neighbors."""
    unset = [i for i, e in enumerate(word_entries) if e["start"] is None]
    set_entries = [e for e in word_entries if e["start"] is not None]

    if not unset or not set_entries:
        return

    for ui in unset:
        prev_end = set_entries[0]["start"]
        next_start = set_entries[-1]["end"]
        for j in range(ui - 1, -1, -1):
            if word_entries[j]["start"] is not None:
                prev_end = word_entries[j]["end"]
                break
        for j in range(ui + 1, len(word_entries)):
            if word_entries[j]["start"] is not None:
                next_start = word_entries[j]["start"]
                break
        mid = (prev_end + next_start) / 2
        word_entries[ui]["start"] = round(prev_end, 3)
        word_entries[ui]["end"] = round(mid, 3)
