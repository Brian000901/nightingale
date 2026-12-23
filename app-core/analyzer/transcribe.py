"""Qwen3-ASR transcription of separated vocals with existing forced alignment."""

import re
import json
import os
import tempfile
import statistics
import unicodedata
from difflib import SequenceMatcher

import cjk
from diagnostics import event, timed, enabled, mixed_timing, word_timing_summary
from audio import load_audio, ALIGNMENT_SAMPLE_RATE, detect_vocal_region, highpass_filter, normalize_rms, confidently_instrumental, sparse_vocal_leakage
from gpu import hard_free_gpu
from hallucination import is_hallucination, remove_hallucinated_words
from analyzer_compat import progress, align_with_fallback, get_align_backend


@timed("vocal_transcription")
def transcribe_vocals(
    vocals_path: str,
    original_audio_path: str,
    device: str,
    language_override: str | None = None,
    pre_align_cleanup=None,
    detect_instrumental=True,
    remix_lyrics_path=None,
    short_edit_references=None,
    short_edit_lyrics_output=None,
    song_title=None,
) -> dict:
    """Recognize actual vocal chunks, then align their words against the full stem."""
    import qwen_asr

    progress(55, f"Loading audio ({vocals_path})...")
    full_audio = load_audio(vocals_path)
    duration_secs = len(full_audio) / ALIGNMENT_SAMPLE_RATE
    if not len(full_audio):
        _discard_unverified_remix(remix_lyrics_path)
        return {"language": language_override or "unknown", "segments": [], "source": "generated"}
    # Do this before gain normalization, which amplifies separation leakage.
    weak_vocals = False
    if detect_instrumental:
        try:
            original_audio = load_audio(original_audio_path)
            if confidently_instrumental(full_audio, original_audio):
                event("instrumental", "vocal_energy", "detected")
                progress(90, "Nearly silent vocal stem; skipping transcription")
                _discard_unverified_remix(remix_lyrics_path)
                return {"language": "unknown", "segments": [], "source": "generated", "no_stems": True}
            weak_vocals = sparse_vocal_leakage(full_audio, original_audio)
            event("instrumental", "vocal_energy", "weak_vocals" if weak_vocals else "vocals_present")
            del original_audio
        except (OSError, RuntimeError) as error:
            event("instrumental", "vocal_energy", "inconclusive", reason=str(error)[:1000])
            print(f"[nightingale:LOG] Instrumental check inconclusive: {error}", flush=True)
    if not detect_instrumental:
        event("instrumental", "vocal_energy", "skipped", reason="Forced transcription")
    progress(56, "Detecting vocal region...")
    references = None
    references_complete = False
    attempted = set()
    if short_edit_references and short_edit_lyrics_output:
        import short_edit
        references_complete = os.path.isfile(short_edit_references)
        references = short_edit.wait_for_references(short_edit_references, timeout=0)
        attempted = {_reference_identity(reference) for reference in references if isinstance(reference, dict)}
        verified = short_edit.verify_recording_excerpt(references, original_audio_path, duration_secs, language_override)
        if verified is not None:
            verified = short_edit.refine_recording_excerpt(verified, full_audio, device, pre_align_cleanup)
            short_edit.cache_recording_excerpt(short_edit_lyrics_output, verified)
            return verified
        if references_complete:
            verified = short_edit.verify_timed_prefix(references, full_audio, duration_secs, device,
                                                     language_override, pre_align_cleanup)
            if verified is not None:
                verified = short_edit.refine_recording_excerpt(verified, full_audio, device, pre_align_cleanup)
                short_edit.cache_recording_excerpt(short_edit_lyrics_output, verified)
                return verified
        event("lyrics", "short_edit_asr", "started", reason="No verified excerpt available before transcription",
              references_available=len(references), lookup_complete=references_complete)
    vocal_start, vocal_end = detect_vocal_region(full_audio)
    start_sample = int(vocal_start * ALIGNMENT_SAMPLE_RATE)
    audio = full_audio[start_sample:int(vocal_end * ALIGNMENT_SAMPLE_RATE)]
    audio = normalize_rms(highpass_filter(audio)) if len(audio) else audio
    raw_segments, language = qwen_asr.transcribe(audio, device, language_override, song_title=song_title)
    # Qwen's ranges are relative to the trimmed audio. Restore the true song
    # position before the existing forced aligner consumes the segments.
    offset = start_sample / ALIGNMENT_SAMPLE_RATE
    for seg in raw_segments:
        seg["start"] = round(seg["start"] + offset, 3)
        seg["end"] = round(seg["end"] + offset, 3)
    hard_free_gpu("qwen3_asr_before_alignment")
    if remix_lyrics_path:
        # Prefer the original only if it matches. Reuse these ASR chunks
        # when the original source does not yield usable alignment.
        checked = _try_remix_lyrics(remix_lyrics_path, raw_segments, duration_secs,
                                    vocals_path, device, language_override, pre_align_cleanup)
        if checked is not None:
            return checked
    if short_edit_references and short_edit_lyrics_output:
        if not references_complete:
            references = short_edit.wait_for_references(short_edit_references) or references
            new_references = [reference for reference in references if isinstance(reference, dict)
                              and _reference_identity(reference) not in attempted]
            if new_references:
                verified = short_edit.verify_recording_excerpt(new_references, original_audio_path, duration_secs, language_override)
                if verified is not None:
                    verified = short_edit.refine_recording_excerpt(verified, full_audio, device, pre_align_cleanup)
                    short_edit.cache_recording_excerpt(short_edit_lyrics_output, verified)
                    return verified
        if raw_segments:
            checked = _try_short_edit_lyrics(short_edit_references, short_edit_lyrics_output,
                                             raw_segments, full_audio, language, duration_secs, device,
                                             pre_align_cleanup, references=references)
            if checked is not None:
                return checked
        if not references_complete:
            verified = short_edit.verify_timed_prefix(references, full_audio, duration_secs, device,
                                                     language_override, pre_align_cleanup)
            if verified is not None:
                verified = short_edit.refine_recording_excerpt(verified, full_audio, device, pre_align_cleanup)
                short_edit.cache_recording_excerpt(short_edit_lyrics_output, verified)
                return verified
        event("lyrics", "short_edit_asr", "fallback", reason="No independently verified reference yielded usable lyrics",
              references_available=len(references or []), recognized_segments=len(raw_segments))
    if weak_vocals and sum(ch.isalnum() for seg in raw_segments
                           if not is_hallucination(seg) and not _nonlexical_vocalization(seg.get("text", ""))
                           for ch in seg.get("text", "")) < 12:
        event("instrumental", "asr_and_vocal_energy", "detected", reason="Sparse leakage and insufficient recognized vocals")
        print("[nightingale:LOG] No substantial recognized vocals and only sparse stem leakage; using original mix", flush=True)
        return {"language": "unknown", "segments": [], "source": "generated", "no_stems": True}
    result = _build_result_from_raw_segments(
        raw_segments, full_audio, language, duration_secs, device, pre_align_cleanup, "qwen3_asr",
    )
    if not result.get("segments") and weak_vocals:
        print("[nightingale:LOG] No recognized vocals and only sparse stem leakage; using original mix", flush=True)
        result.update(language="unknown", no_stems=True)
    return result


def _reference_identity(reference):
    lines = reference.get("lines")
    identity = tuple(reference.get(key) if isinstance(reference.get(key), str) else None
                     for key in ("provider", "record_id", "reference_audio"))
    return (*identity, tuple(line for line in lines if isinstance(line, str)) if isinstance(lines, list) else ())


def _nonlexical_vocalization(text):
    # Isolated hums/exclamations are common ASR artifacts after normalizing
    # nearly silent stems. This test is used only with weak-vocal evidence.
    tokens = re.findall(r"[a-z]+|[^\W\d_]", unicodedata.normalize("NFKC", text).casefold())
    fillers = {"oh", "ooh", "ah", "uh", "um", "hmm", "hm", "mmm", "mm", "huh", "woo", "woah",
               "嗯", "啊", "哦", "喔", "噢", "呃", "唔", "嗚", "呜", "あ", "う", "ん", "え", "お",
               "ア", "ウ", "ン", "エ", "オ", "ー"}
    return bool(tokens) and all(token in fillers for token in tokens)


def _try_short_edit_lyrics(references_path, lyrics_output, raw_segments, full_audio,
                          language, duration_secs, device, pre_align_cleanup, *, references=None):
    import short_edit

    progress(74, "Checking full-version lyrics against recognized vocals...")
    if references is None:
        references = short_edit.wait_for_references(references_path)
    if not references:
        return None
    good = _filter_hallucinations(raw_segments, duration_secs)
    if not good:
        return None
    seen = set()
    for reference in references:
        if not isinstance(reference, dict) or not isinstance(reference.get("lines"), list):
            continue
        lines = reference["lines"]
        key = tuple(line for line in lines if isinstance(line, str))
        if not key or key in seen:
            continue
        seen.add(key)
        match = short_edit.match_reference(lines, good, language)
        fields = {"provider": reference.get("provider"), "record_id": reference.get("record_id"), "record": reference.get("record")}
        if match is None:
            event("lyrics", "short_edit", "rejected", **fields, reason="Reference lyrics did not match recognized vocals")
            continue
        selected, corrected, quality = match
        event("lyrics", "short_edit", "accepted_for_alignment", **fields, matched_lines=len(selected), reference_lines=len(lines), text_match=quality)
        print(f"[nightingale:LOG] Short-edit reference {reference.get('provider', 'unknown')}: "
              f"selected {len(selected)}/{len(lines)} lines, confidence={quality:.0%}", flush=True)
        try:
            # Keep the ASR language and its actual chunk windows. The usual
            # aligner runs once on the corrected text, with no language probe
            # or second recognition pass.
            result = _align_and_build(corrected, full_audio, language, device, pre_align_cleanup)
            if not short_edit.complete_display(selected, result, language):
                raise RuntimeError("Corrected alignment did not retain the selected lyrics")
            # A user may have supplied manual lyrics while analysis was running.
            # Never replace an existing sidecar with a background suggestion.
            if not os.path.exists(lyrics_output):
                try:
                    short_edit.publish_verified_lyrics(lyrics_output, selected, reference.get("provider"),
                                                       reference.get("variant", "short_edit"), record_metadata=reference.get("record"))
                except OSError as error:
                    print(f"[nightingale:LOG] Could not cache verified short-edit lyrics: {error}", flush=True)
            result["source"] = "lyrics"
            result["lyrics_provider"] = reference.get("provider")
            result["lyrics_variant"] = reference.get("variant", "short_edit")
            output_lines = len(result.get("segments", []))
            event("lyrics", "short_edit", "accepted", **fields, reference_lines=len(lines), matched_lines=len(selected),
                  output_lines=output_lines, reason="Display segmentation or text normalization changed line count; existing text coverage check passed"
                  if output_lines != len(selected) else "Verified excerpt retained its line count")
            return result
        except Exception as error:
            # Do not load another alignment model for each alternate provider
            # once acoustics reject the best text. Reuse original ASR instead.
            event("lyrics", "short_edit", "fallback", **fields, reason=str(error)[:1000])
            print(f"[nightingale:LOG] Short-edit alignment failed ({error}); using original ASR", flush=True)
            return None
    print("[nightingale:LOG] No full-version reference matched; using original ASR", flush=True)
    return None


def _remix_text_key(lines):
    text = "".join(cjk.parse_reading_markup(line)[0] for line in lines if isinstance(line, str))
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _remix_words_match(lines, raw_segments):
    """Conservative independent text check; reject omissions/extra verses."""
    expected = _remix_text_key(lines)
    actual = _remix_text_key(seg.get("text", "") for seg in raw_segments)
    # Short or highly divergent ASR output is not sufficient evidence.
    # Bound worst-case comparison cost for malformed/repetitive lyrics.
    if min(len(expected), len(actual)) < 12 or max(len(expected), len(actual)) > 8000:
        return False
    if min(len(expected), len(actual)) / max(len(expected), len(actual)) < 0.85:
        return False
    matcher = SequenceMatcher(None, expected, actual, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(expected) >= 0.85 and matched / len(actual) >= 0.85


def _discard_unverified_remix(path):
    if path:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as error:
            print(f"[nightingale:LOG] Could not remove unverified remix lyrics: {error}", flush=True)


def _try_remix_lyrics(path, raw_segments, duration_secs, vocals_path, device,
                      language_override, pre_align_cleanup):
    try:
        with open(path, "r", encoding="utf-8") as f:
            reference = json.load(f)
        if not isinstance(reference, dict):
            raise ValueError("Invalid pending remix lyrics")
    except (OSError, ValueError) as error:
        print(f"[nightingale:LOG] Could not load pending remix lyrics: {error}; using ASR", flush=True)
        _discard_unverified_remix(path)
        return None

    try:
        if _remix_words_match(reference.get("lines", []),
                              _filter_hallucinations(raw_segments, duration_secs)):
            from align import align_lyrics
            event("lyrics", "remix", "accepted_for_alignment", provider=reference.get("lyrics_provider"))
            print("[nightingale:LOG] Original lyrics match remix vocals; realigning without source timings", flush=True)
            result = align_lyrics(path, vocals_path, device, language_override=language_override,
                                  pre_align_cleanup=pre_align_cleanup)
            if not result.get("segments"):
                raise ValueError("Remix alignment returned no segments")
            # Only successful verification and alignment promote the original.
            # Drop the pending marker and any legacy fallback data.
            provider = reference.get("lyrics_provider")
            _promote_remix_lyrics(path, reference["lines"], provider=provider,
                                  variant="remix_original" if provider else None)
            if provider:
                result["lyrics_provider"] = provider
                result["lyrics_variant"] = "remix_original"
            return result
        event("lyrics", "remix", "rejected", provider=reference.get("lyrics_provider"), reason="Original lyric text differs from ASR")
        print("[nightingale:LOG] Original lyrics do not match remix vocals; using existing ASR", flush=True)
    except Exception as error:
        event("lyrics", "remix", "fallback", provider=reference.get("lyrics_provider"), reason=str(error)[:1000])
        print(f"[nightingale:LOG] Remix lyric verification/alignment failed: {error}; using existing ASR", flush=True)
    _discard_unverified_remix(path)
    return None


def _promote_remix_lyrics(path, lines, provider=None, variant=None):
    # Atomic replacement keeps the pending marker intact if a write fails.
    with tempfile.TemporaryDirectory(prefix=".remix-lyrics-", dir=os.path.dirname(os.path.abspath(path))) as tmp:
        candidate = os.path.join(tmp, "lyrics.json")
        with open(candidate, "w", encoding="utf-8") as f:
            value = {"lines": lines}
            if provider:
                value["lyrics_provider"] = provider
            if variant:
                value["lyrics_variant"] = variant
            json.dump(value, f, ensure_ascii=False, indent=2)
        os.replace(candidate, path)


def _build_result_from_raw_segments(
    raw_segments, full_audio, language, duration_secs, device, pre_align_cleanup, engine_used,
) -> dict:
    """Filter hallucinations, run forced alignment, and build display segments."""
    total_raw_words = sum(len(s.get("text", "").split()) for s in raw_segments)
    print(f"[nightingale:LOG] Transcription ({engine_used}): language='{language}', segments={len(raw_segments)}, ~{total_raw_words} words", flush=True)

    for i, seg in enumerate(raw_segments):
        duration = seg.get("end", 0) - seg.get("start", 0)
        words = len(seg.get("text", "").split())
        wps = words / duration if duration > 0 else 0
        print(f"[nightingale:LOG] Seg {i}: [{seg.get('start',0):.1f}-{seg.get('end',0):.1f}] ({duration:.1f}s, {words}w, {wps:.1f}w/s) {seg.get('text','')[:80]}", flush=True)

    raw_segments = _filter_hallucinations(raw_segments, duration_secs)

    progress(75, f"Language: {language}")
    if not raw_segments:
        progress(90, f"No speech found, lang={language}")
        return {"language": language, "segments": [], "source": "generated"}

    result = _align_and_build(raw_segments, full_audio, language, device, pre_align_cleanup)
    result["source"] = "generated"
    return result


def _filter_hallucinations(raw_segments: list[dict], duration_secs: float) -> list[dict]:
    """Remove hallucinated segments and log coverage."""
    good_segments = []
    hallucinated = []
    for seg in raw_segments:
        if is_hallucination(seg):
            hallucinated.append(seg)
        else:
            good_segments.append(seg)

    if hallucinated:
        for seg in hallucinated:
            dur = seg.get("end", 0) - seg.get("start", 0)
            print(f"[nightingale:LOG] Discarded hallucination [{seg.get('start',0):.1f}-{seg.get('end',0):.1f}] ({dur:.1f}s): {seg.get('text','')[:80]}", flush=True)
        print(f"[nightingale:LOG] Kept {len(good_segments)} segments, discarded {len(hallucinated)} hallucinations", flush=True)

    covered = sum(s.get("end", 0) - s.get("start", 0) for s in good_segments)
    print(f"[nightingale:LOG] Coverage: {covered:.1f}s / {duration_secs:.1f}s ({covered/duration_secs*100:.0f}%)", flush=True)

    return good_segments


def _english_only(text: str) -> bool:
    # Do not confuse punctuation-only, numeric, or mixed-script chunks with
    # English. Normalize full-width Latin letters for classification only.
    letters = [ch for ch in unicodedata.normalize("NFKC", text) if ch.isalpha()]
    return bool(letters) and all(ch.isascii() for ch in letters)


def _align_japanese_with_english(raw_segments, audio, device, pre_align_cleanup):
    """Align separate English chunks with English CTC, not the kana model.

    Batch each language to load its model only once. Rebuild chronological
    contiguous groups independently so short lines never merge across a
    language change, and English words retain spaces.
    """
    from wav2vec2_align import NoAlignmentError

    groups = []
    for seg in raw_segments:
        lang = "en" if _english_only(seg.get("text", "")) else "ja"
        if not groups or groups[-1][0] != lang:
            groups.append((lang, []))
        groups[-1][1].append(seg)

    output = []
    skipped_windows = 0
    for lang in ("ja", "en"):
        selected = [group for group_lang, group in groups if group_lang == lang]
        if not selected:
            continue
        prepared = []
        lengths = []
        for group in selected:
            count = 0
            for seg in group:
                if lang == "ja":
                    text = cjk.to_alignment_text(seg.get("text", ""), lang)
                    if not text:
                        continue
                    seg = dict(seg, _orig_text=seg["text"], text=text)
                else:
                    seg = dict(seg, text=unicodedata.normalize("NFKC", seg["text"]))
                prepared.append(seg)
                count += 1
            lengths.append(count)
        if not prepared:
            continue
        progress(75, f"Preparing word alignment (lang={lang})...")
        try:
            result = align_with_fallback(
                prepared, audio, lang, device, pre_align_cleanup,
                model_name=cjk.align_model_for(lang),
            )
        except NoAlignmentError as error:
            print(f"[nightingale:LOG] {lang} code-switch alignment failed: {error}", flush=True)
            skipped_windows += len(prepared)
            continue
        aligned = result.get("segments", [])
        if len(aligned) != len(prepared):
            # The CTC contract is one output entry per input window.
            # Do not pair text with a different chunk's timestamps.
            raise RuntimeError(f"{lang} alignment returned an unexpected number of segments")
        cursor = 0
        for count in lengths:
            source = prepared[cursor:cursor + count]
            timings = aligned[cursor:cursor + count]
            cursor += count
            # No acoustic anchors means no karaoke timing for this window.
            # Avoid inventing timestamps across an entirely failed chunk.
            pairs = [(raw, timed) for raw, timed in zip(source, timings)
                     if any(w.get("start") is not None and w.get("end") is not None
                            for w in timed.get("words", []))]
            skipped_windows += count - len(pairs)
            if not pairs:
                continue
            source, timings = map(list, zip(*pairs))
            if lang == "ja":
                words = _retokenize_cjk(source, timings, lang)
            else:
                _recover_dropped_words(source, timings)
                words = remove_hallucinated_words(_interpolate_words(timings))
            output.extend(_build_segments(words, is_cjk=(lang == "ja")))
    output.sort(key=lambda seg: seg["start"])
    if not output:
        raise RuntimeError("Could not align any recognized Japanese or English lyrics")
    print(f"[nightingale:LOG] Japanese/English alignment: {len(output)} display segments, "
          f"{skipped_windows} windows without acoustic timing", flush=True)
    progress(90, f"Transcription complete: {len(output)} segments, lang=ja")
    return {"language": "ja", "segments": output}


def _script_runs(text):
    """Partition Latin phrases and Japanese text without estimating time."""
    text = unicodedata.normalize("NFKC", text)
    pattern = r"[A-Za-z][A-Za-z0-9'’]*(?:[ \t.,!?;:/\-]+[A-Za-z][A-Za-z0-9'’]*)*"
    runs = []
    pos = 0
    for match in re.finditer(pattern, text):
        if text[pos:match.start()].strip():
            runs.append(("ja", text[pos:match.start()].strip()))
        runs.append(("en", match.group().strip()))
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        if runs and not any(ch.isalnum() for ch in tail):
            lang, previous = runs[-1]
            runs[-1] = lang, previous + tail
        else:
            runs.append(("ja", tail))
    return runs


def _has_mixed_japanese(text):
    runs = _script_runs(text)
    return any(lang == "en" for lang, _ in runs) and any(
        lang == "ja" and any(cjk._is_kanji(c) or "ぁ" <= c <= "ヶ" for c in run)
        for lang, run in runs)


def _trim_vocal_window(audio, left, right, sr=ALIGNMENT_SAMPLE_RATE):
    """Find active vocal spans inside [left, right] using 50ms RMS energy."""
    import numpy as np

    start_idx = max(0, int(left * sr))
    end_idx = min(len(audio), int(right * sr))
    segment = np.asarray(audio[start_idx:end_idx], dtype=np.float32)
    if len(segment) < int(0.1 * sr) or float(np.max(np.abs(segment))) < 0.01:
        return None
    win = max(1, int(0.05 * sr))
    hop = max(1, int(0.025 * sr))
    rms_values = []
    times = []
    for pos in range(0, len(segment) - win + 1, hop):
        frame = segment[pos:pos + win]
        rms_values.append(float(np.sqrt(np.mean(frame * frame))))
        times.append((start_idx + pos) / sr)
    if not rms_values:
        return None
    peak_rms = max(rms_values)
    threshold = max(0.01, peak_rms * 0.12)
    frame_dur = win / sr
    raw_spans = []
    for t, rms in zip(times, rms_values):
        if rms >= threshold:
            s, e = t, min(right, t + frame_dur)
            if raw_spans and s <= raw_spans[-1][1] + 0.001:
                raw_spans[-1] = (raw_spans[-1][0], max(raw_spans[-1][1], e))
            else:
                raw_spans.append((s, e))
    if not raw_spans:
        return None
    spans = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        if s - spans[-1][1] < 0.35:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
    return (spans[0][0], spans[-1][1], spans)


def _redistribute_words_across_spans(words, spans):
    """Distribute words proportionally by alphanumeric length across active spans."""
    total_dur = sum(e - s for s, e in spans)
    if total_dur <= 0 or not words:
        return words
    weights = [max(1, len(re.sub(r"\W+", "", w.get("word", "")))) for w in words]
    total_weight = sum(weights)

    def map_time(offset):
        rem = max(0.0, min(total_dur, offset))
        for s, e in spans:
            dur = e - s
            if rem <= dur:
                return s + rem
            rem -= dur
        return spans[-1][1]

    cursor = 0.0
    out = []
    for w, weight in zip(words, weights):
        dur = total_dur * (weight / total_weight)
        entry = dict(w)
        entry["start"] = round(map_time(cursor), 3)
        entry["end"] = round(map_time(cursor + dur), 3)
        entry["estimated"] = True
        if entry["end"] <= entry["start"]:
            entry["end"] = round(entry["start"] + 0.01, 3)
        out.append(entry)
        cursor += dur
    return out


def _estimate_reference_gap(surface, audio, left, right, reference_runs=1):
    """A failed global CTC run can only estimate one acoustically supported phrase."""
    active = _trim_vocal_window(audio, left, right) if right > left else None
    min_ctc_duration = 0.02 * len(_remix_text_key([surface]))
    if (reference_runs > 1 or active is None or active[1] - active[0] < min_ctc_duration
            or any(b[0] - a[1] >= 3.0 for a, b in zip(active[2], active[2][1:]))):
        return None
    return active[:2]


def _align_mixed_japanese(raw_segments, audio, device, pre_align_cleanup, *, preserve_reference=False):
    """First place kana runs acoustically. Use gaps between their anchors
    as English CTC search windows; never attach an English sentence to a
    neighboring kana character or divide a chunk in proportion to text."""
    from wav2vec2_align import NoAlignmentError

    chunks = []
    ja_inputs = []
    for seg in raw_segments:
        runs = _script_runs(seg["text"])
        if not any(lang == "en" for lang, _ in runs):
            runs = [("ja", seg["text"])]
        parts = []
        for lang, surface in runs:
            clean = cjk.to_alignment_text(surface, "ja") if lang == "ja" else surface
            if clean.strip():
                if parts and lang == "en" and parts[-1]["lang"] == "en":
                    parts[-1]["text"] += " " + clean
                    parts[-1]["surface"] += " " + surface
                    parts[-1]["reference_runs"] = parts[-1].get("reference_runs", 1) + 1
                else:
                    parts.append({"lang": lang, "surface": surface, "text": clean, "reference_runs": 1})
        if not parts:
            continue
        chunk = {"start": seg["start"], "end": seg["end"], "parts": parts}
        chunks.append(chunk)
        kana = "".join(part["text"] for part in parts if part["lang"] == "ja")
        if kana:
            ja_inputs.append((chunk, {"text": kana, "start": seg["start"], "end": seg["end"]}))

    def align_batch(inputs, lang):
        if not inputs:
            return []
        try:
            result = align_with_fallback(inputs, audio, lang, device, pre_align_cleanup,
                                         model_name=cjk.align_model_for(lang))
        except NoAlignmentError:
            return [None] * len(inputs)
        outputs = result.get("segments", [])
        if len(outputs) != len(inputs):
            raise RuntimeError(f"{lang} code-switch alignment segment count differs")
        return outputs

    def anchored(words):
        return [w for w in words if w.get("start") is not None and w.get("end") is not None
                and w["end"] > w["start"]]

    for (chunk, _), aligned in zip(ja_inputs, align_batch([item for _, item in ja_inputs], "ja")):
        if not aligned:
            continue
        stream = aligned.get("words", [])
        cursor = 0
        for part in chunk["parts"]:
            if part["lang"] != "ja":
                continue
            # Direct CTC emits one entry for each kana (including unaligned).
            count = len(part["text"])
            chars = stream[cursor:cursor + count]
            cursor += count
            hits = anchored(chars)
            if not hits or len(chars) != count:
                continue
            part["anchors"] = hits[0]["start"], hits[-1]["end"]
            words = _retokenize_cjk([{"_orig_text": part["surface"], "text": part["text"],
                                       "start": hits[0]["start"], "end": hits[-1]["end"]}],
                                    [{"words": chars, "start": hits[0]["start"],
                                      "end": hits[-1]["end"]}], "ja")
            part["display"] = _build_segments(words, is_cjk=True)

    en_inputs = []
    for chunk in chunks:
        parts = chunk["parts"]
        for i, part in enumerate(parts):
            if part["lang"] != "en":
                continue
            if any(p["lang"] == "ja" for p in parts) and not any("anchors" in p for p in parts):
                continue
            left = next((p["anchors"][1] for p in reversed(parts[:i]) if "anchors" in p), chunk["start"])
            right = next((p["anchors"][0] for p in parts[i+1:] if "anchors" in p), chunk["end"])
            part["gap"] = (left, right)
            # Trim leading/trailing silence inside [left, right] when active
            # vocals are present so English CTC doesn't bleed into adjacent
            # Japanese vocals or cram words into an early burst.
            trimmed = _trim_vocal_window(audio, left, right)
            if trimmed is not None:
                v_start, v_end, active_spans = trimmed
                start = max(left, v_start - 0.12) if v_start > left + 0.20 else max(chunk["start"], left - 0.10)
                end = min(right, v_end + 0.12) if v_end < right - 0.20 else min(chunk["end"], right + 0.10)
                part["active_window"] = (v_start, v_end)
                part["active_spans"] = active_spans
            else:
                start = max(chunk["start"], left - 0.35)
                end = min(chunk["end"], right + 0.35)
            if end - start >= 0.25:
                en_inputs.append((part, {"text": part["text"], "start": start, "end": end}))
    for window_index, ((part, raw), aligned) in enumerate(zip(en_inputs, align_batch([item for _, item in en_inputs], "en"))):
        acoustic = word_timing_summary(aligned.get("words", []) if aligned else [], detail=True) if enabled() and window_index < 24 else None
        if not aligned or not anchored(aligned.get("words", [])):
            mixed_timing(window_index, raw, part, acoustic, [], "rejected", "No anchored English words")
            continue
        _recover_dropped_words([raw], [aligned])
        words = remove_hallucinated_words(_interpolate_words([aligned]))
        left, right = part["gap"]
        # The acoustic margin is for recognition only; avoid displaying
        # English words simultaneously with adjacent anchored Japanese.
        for word in words:
            word["start"] = max(left, word["start"])
            word["end"] = min(right, word["end"])
        words = [w for w in words if w["end"] > w["start"]]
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
        if words and preserve_reference and not part.get("active_spans"):
            scores = [word["score"] for word in words if isinstance(word.get("score"), (int, float))]
            if not scores or statistics.median(scores) < 0.35:
                mixed_timing(window_index, raw, part, acoustic, [], "rejected", "Weak forced path without detected vocal activity")
                continue
        mixed_timing(window_index, raw, part, acoustic, words, "accepted" if words else "rejected", corrected_reason)
        if words:
            part["display"] = _build_segments(words, is_cjk=False)
    if preserve_reference:
        # With supplied lyrics the text is already known. If the English CTC
        # path fails, retain the phrase as a single estimated line in the gap
        # between acoustic Japanese anchors instead of silently deleting it.
        for chunk in chunks:
            for part in chunk["parts"]:
                if part["lang"] != "en":
                    continue
                display = "".join(s["text"] for s in part.get("display", []))
                if _remix_text_key([display]) == _remix_text_key([part["surface"]]):
                    continue
                left, right = part.get("gap", (chunk["start"], chunk["end"]))
                # An unverified gap is not a line cue. Never stretch several
                # failed lyric rows over one guessed interval.
                active = (_estimate_reference_gap(part["surface"], audio, left, right, part["reference_runs"])
                          if "gap" in part else None)
                if active is None:
                    event("quality", "mixed_reference_gap", "rejected", window=[left, right],
                          reason="Missing or discontinuous acoustic support for unverified English lyrics")
                    raise NoAlignmentError("Unverified mixed lyric gap lacks reliable acoustic coverage")
                start, end = active
                word = {"word": part["surface"], "start": start, "end": end, "estimated": True}
                part["display"] = [{"text": part["surface"], "start": start, "end": end, "words": [word]}]
                print("[nightingale:LOG] Preserved supplied English lyric within detected active span", flush=True)
    output = [seg for chunk in chunks for part in chunk["parts"] for seg in part.get("display", [])]
    output.sort(key=lambda seg: seg["start"])
    if not output:
        raise RuntimeError("No timed lyrics recovered for mixed Japanese/English vocals")
    print(f"[nightingale:LOG] Mixed-script alignment: {len(en_inputs)} English acoustic windows", flush=True)
    progress(90, f"Transcription complete: {len(output)} segments, lang=ja")
    return {"language": "ja", "segments": output}


def _align_and_build(raw_segments: list[dict], audio, language: str, device: str, pre_align_cleanup=None) -> dict:
    """Run forced alignment, interpolate unaligned words, and build final segments."""
    align_device = "cpu" if device == "mps" else device
    is_cjk = cjk.is_cjk(language)

    from multilingual import needs_multilingual, align_multilingual_lyrics
    lines = [segment.get("text", "") for segment in raw_segments]
    if needs_multilingual(lines):
        windows = [(segment["start"], segment["end"]) for segment in raw_segments]
        return align_multilingual_lyrics(lines, audio, windows[0][0], windows[-1][1], windows, pre_align_cleanup)

    if get_align_backend() == "qwen":
        import qwen_align
    if get_align_backend() == "qwen" and qwen_align.is_supported(language):
        qwen_result = _align_and_build_qwen(raw_segments, audio, language, pre_align_cleanup)
        if qwen_result is not None:
            return qwen_result
        print(
            "[nightingale:LOG] Qwen alignment unavailable; falling back to wav2vec2 path",
            flush=True,
        )

    if language == "ja" and any(_has_mixed_japanese(seg.get("text", "")) for seg in raw_segments):
        return _align_mixed_japanese(raw_segments, audio, align_device, pre_align_cleanup)
    if language == "ja" and any(_english_only(seg.get("text", "")) for seg in raw_segments):
        return _align_japanese_with_english(raw_segments, audio, align_device, pre_align_cleanup)

    if is_cjk:
        cleaned: list[dict] = []
        for seg in raw_segments:
            orig = seg.get("text", "")
            stripped = cjk.to_alignment_text(orig, language)
            if not stripped:
                continue
            seg = dict(seg)
            seg["_orig_text"] = orig
            seg["text"] = stripped
            cleaned.append(seg)
        raw_segments = cleaned
        print(
            f"[nightingale:LOG] CJK pre-clean: {len(raw_segments)} segments after dropping punct-only "
            f"(lang={language}, model={cjk.align_model_for(language) or 'default'})",
            flush=True,
        )

    if not raw_segments:
        raise RuntimeError(f"No recognized lyrics can be aligned with language {language}")
    total_input_words = sum(len(s.get("text", "").split()) for s in raw_segments)
    print(f"[nightingale:LOG] Pre-alignment: {len(raw_segments)} segments, {total_input_words} words total", flush=True)

    progress(75, f"Preparing word alignment (lang={language})...")
    result = align_with_fallback(
        raw_segments, audio, cjk.align_lang_code(language), align_device, pre_align_cleanup,
        model_name=cjk.align_model_for(language),
    )

    output_segments = result.get("segments", [])
    total_output_words = sum(len(s.get("words", [])) for s in output_segments)
    print(f"[nightingale:LOG] Post-alignment: {len(output_segments)} segments, {total_output_words} words total", flush=True)

    if is_cjk:
        all_words = _retokenize_cjk(raw_segments, output_segments, language)
    else:
        _recover_dropped_words(raw_segments, output_segments)
        all_words = _interpolate_words(output_segments)
        all_words = remove_hallucinated_words(all_words)
        if cjk.is_korean(language):
            cjk.attach_reading(all_words, language)

    segments = _build_segments(all_words, is_cjk=is_cjk)

    if get_align_backend() == "wav2vec2_bert_2pass" and language == "en" and segments:
        import wav2vec2_bert_2pass
        from align import _map_words_to_lines
        try:
            start, end = detect_vocal_region(audio)
            refined = wav2vec2_bert_2pass.refine_with_pauses(segments, audio, start, end, align_device)
            if refined is not None:
                refined_lines = _map_words_to_lines(
                    refined, [seg["text"] for seg in segments], [[] for _ in segments], language)
                segments = wav2vec2_bert_2pass.merge_with_pass1(segments, refined_lines)
        except Exception as e:
            print(f"[nightingale:LOG] BERT refinement failed ({e}); retaining wav2vec2 timing", flush=True)

    if not segments:
        raise RuntimeError(f"No timed lyrics recovered for language {language}")
    progress(90, f"Transcription complete: {len(segments)} segments, lang={language}")
    if segments:
        print(f"[nightingale:LOG] First segment: '{segments[0]['text'][:100]}'", flush=True)
        if segments[0].get("words"):
            print(f"[nightingale:LOG] First word: '{segments[0]['words'][0]}'", flush=True)
        print(f"[nightingale:LOG] Last segment: '{segments[-1]['text'][:100]}'", flush=True)

    return {"language": language, "segments": segments}


def _align_and_build_qwen(raw_segments: list[dict], audio, language: str, pre_align_cleanup=None) -> dict | None:
    """Align with Qwen3-ForcedAligner and build segments.

    Qwen tokenizes the display text itself (dropping punctuation) and returns a
    timed unit per token, so this skips the wav2vec2 word-recovery /
    interpolation / CJK-retokenize steps: it attaches romanized readings for
    CJK/Korean within each original segment, flattens the timed tokens, and
    groups them into display segments.
    Returns ``None`` on any qwen failure so the caller falls back to wav2vec2.
    """
    import qwen_align

    progress(80, f"Aligning word timestamps with Qwen (lang={language})...")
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

    all_words: list[dict] = []
    for seg in result.get("segments", []):
        seg_words: list[dict] = []
        for w in seg.get("words", []):
            word_text = w.get("word", "").strip()
            if not word_text or w.get("start") is None or w.get("end") is None:
                continue
            seg_words.append({"word": word_text, "start": w["start"], "end": w["end"]})
        # Readings come from the original segment's own text, before the
        # timing-based regrouping below can merge or split source lines.
        if seg_words and cjk.is_supported_lang(language):
            cjk.attach_reading(seg_words, language, line=seg.get("text") or None)
        all_words.extend(seg_words)

    if not all_words:
        return None

    all_words = remove_hallucinated_words(all_words)
    segments = _build_segments(all_words, is_cjk=cjk.is_cjk(language))
    if not segments:
        return None
    progress(90, f"Transcription complete: {len(segments)} segments, lang={language}")
    if segments:
        print(f"[nightingale:LOG] First segment: '{segments[0]['text'][:100]}'", flush=True)
        if segments[0].get("words"):
            print(f"[nightingale:LOG] First word: '{segments[0]['words'][0]}'", flush=True)
        print(f"[nightingale:LOG] Last segment: '{segments[-1]['text'][:100]}'", flush=True)

    return {"language": language, "segments": segments}


def _retokenize_cjk(raw_segments: list[dict], aligned_segments: list[dict], language: str) -> list[dict]:
    """Replace per-character CJK alignment output with fugashi/jieba tokens.

    Each raw segment's original (punctuated) text is re-tokenized into words,
    and the aligned char stream for that segment is mapped onto the tokens.
    Punctuation is folded into adjacent tokens via ``cjk.merge_punct`` and a
    romaji/pinyin reading is attached to each displayable token.
    """
    if len(raw_segments) != len(aligned_segments):
        print(
            f"[nightingale:LOG] CJK retokenize: segment count mismatch "
            f"(raw={len(raw_segments)}, aligned={len(aligned_segments)})",
            flush=True,
        )

    pairs = list(zip(raw_segments, aligned_segments))
    all_words: list[dict] = []
    total_chars = 0
    total_tokens = 0

    for raw_seg, aligned_seg in pairs:
        original = raw_seg.get("_orig_text", raw_seg.get("text", ""))
        if not original:
            continue

        char_entries: list[dict] = []
        for w in aligned_seg.get("words", []):
            word_text = w.get("word", "").strip()
            if not word_text:
                continue
            char_entries.append({
                "word": word_text,
                "start": w.get("start"),
                "end": w.get("end"),
                "score": w.get("score"),
            })

        token_pairs = cjk.tokenize_for_alignment(original, language)
        if not token_pairs:
            continue
        surfaces = [s for s, _ in token_pairs]
        lengths = [len(r) for _, r in token_pairs]

        seg_start = aligned_seg.get("start", raw_seg.get("start", 0.0))
        seg_end = aligned_seg.get("end", raw_seg.get("end", seg_start + 0.1))

        entries = cjk.attribute_chars_to_tokens(
            surfaces, char_entries,
            fallback_start=seg_start,
            fallback_end=seg_end,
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

        cjk.attach_reading(valid, language, line=original)

        total_chars += len(char_entries)
        total_tokens += len(valid)
        all_words.extend(valid)

    print(
        f"[nightingale:LOG] CJK retokenize: {total_chars} aligned chars -> {total_tokens} tokens",
        flush=True,
    )
    return all_words


def _normalize(word: str) -> str:
    return re.sub(r"[^\w]", "", word).lower()


def _recover_dropped_words(raw_segments: list[dict], aligned_segments: list[dict]):
    """Compare input vs aligned output and re-inject words the aligner silently dropped."""
    if len(raw_segments) != len(aligned_segments):
        print(
            f"[nightingale:LOG] Segment count mismatch (raw={len(raw_segments)}, "
            f"aligned={len(aligned_segments)}), skipping word recovery",
            flush=True,
        )
        return

    total_recovered = 0

    for raw_seg, aligned_seg in zip(raw_segments, aligned_segments):
        raw_text = raw_seg.get("text", "")
        raw_words = raw_text.split()
        aligned_words: list[dict] = aligned_seg.get("words", [])

        if not raw_words:
            continue

        aligned_norms = [_normalize(w.get("word", "")) for w in aligned_words]

        matched_raw: set[int] = set()
        matched_aligned: set[int] = set()
        ai = 0
        for ri, rw in enumerate(raw_words):
            rn = _normalize(rw)
            if not rn:
                matched_raw.add(ri)
                continue
            for si in range(ai, min(ai + 8, len(aligned_norms))):
                if si not in matched_aligned and aligned_norms[si] == rn:
                    matched_raw.add(ri)
                    matched_aligned.add(si)
                    ai = si + 1
                    break

        missing_indices = [i for i in range(len(raw_words)) if i not in matched_raw]
        if not missing_indices:
            continue

        seg_start = aligned_seg.get("start", raw_seg.get("start", 0))
        seg_end = aligned_seg.get("end", raw_seg.get("end", 0))
        missing_text = " ".join(raw_words[i] for i in missing_indices)
        print(
            f"[nightingale:LOG] Recovering {len(missing_indices)} dropped words in segment "
            f"[{seg_start:.1f}-{seg_end:.1f}]: {missing_text}",
            flush=True,
        )

        for orig_idx in reversed(missing_indices):
            insert_pos = len(aligned_words)
            for check_ri in range(orig_idx + 1, len(raw_words)):
                check_norm = _normalize(raw_words[check_ri])
                for ai_pos, an in enumerate(aligned_norms):
                    if an == check_norm:
                        insert_pos = ai_pos
                        break
                if insert_pos < len(aligned_words):
                    break

            recovered = {"word": raw_words[orig_idx]}
            aligned_words.insert(insert_pos, recovered)
            aligned_norms.insert(insert_pos, _normalize(raw_words[orig_idx]))
            total_recovered += 1

        aligned_seg["words"] = aligned_words

    if total_recovered > 0:
        print(f"[nightingale:LOG] Total recovered words: {total_recovered}", flush=True)


def _interpolate_words(output_segments: list[dict]) -> list[dict]:
    """Extract all words from aligned segments, interpolating missing timestamps."""
    all_words = []
    total_aligned = 0
    total_interpolated = 0

    for seg in output_segments:
        raw_words = seg.get("words", [])
        if not raw_words:
            continue

        seg_start = seg.get("start", 0)
        seg_end = seg.get("end", 0)

        entries = []
        for w in raw_words:
            word_text = w.get("word", "").strip()
            if not word_text:
                continue
            has_ts = "start" in w and "end" in w
            entries.append({
                "word": word_text,
                "start": w.get("start"),
                "end": w.get("end"),
                "score": w.get("score"),
                "aligned": has_ts,
            })

        if not entries:
            continue

        anchors = [(i, e) for i, e in enumerate(entries) if e["aligned"]]

        if not anchors:
            n = len(entries)
            dur = (seg_end - seg_start) / n if seg_end > seg_start else 0.1
            for j, e in enumerate(entries):
                e["start"] = seg_start + j * dur
                e["end"] = seg_start + (j + 1) * dur
        else:
            first_idx = anchors[0][0]
            if first_idx > 0:
                _fill_range(entries, 0, first_idx, seg_start, entries[first_idx]["start"])

            for ai in range(len(anchors) - 1):
                a_idx = anchors[ai][0]
                b_idx = anchors[ai + 1][0]
                if b_idx - a_idx > 1:
                    _fill_range(entries, a_idx + 1, b_idx, entries[a_idx]["end"], entries[b_idx]["start"])

            last_idx = anchors[-1][0]
            if last_idx < len(entries) - 1:
                _fill_range(entries, last_idx + 1, len(entries), entries[last_idx]["end"], seg_end)

        seg_interpolated = sum(1 for e in entries if not e["aligned"])
        total_aligned += len(entries) - seg_interpolated
        total_interpolated += seg_interpolated

        if seg_interpolated > 0:
            print(f"[nightingale:LOG] Interpolated {seg_interpolated}/{len(entries)} words in segment [{seg_start:.1f}-{seg_end:.1f}]", flush=True)

        for e in entries:
            if e["start"] is None or e["end"] is None:
                print(f"[nightingale:LOG] WARNING: Dropping word with no timestamps: '{e['word']}'", flush=True)
                continue
            word_entry = {
                "word": e["word"],
                "start": round(e["start"], 3),
                "end": round(e["end"], 3),
            }
            if e.get("score") is not None:
                word_entry["score"] = round(e["score"], 3)
            if not e["aligned"]:
                word_entry["estimated"] = True
            all_words.append(word_entry)

    event("quality", "alignment_word_stats", "measured", aligned=total_aligned, interpolated=total_interpolated, total=len(all_words))
    print(f"[nightingale:LOG] Word stats: {total_aligned} aligned, {total_interpolated} interpolated, {len(all_words)} total", flush=True)
    return all_words


def _fill_range(entries, start_idx, end_idx, gap_start, gap_end):
    """Evenly distribute timestamps across a range of unaligned words."""
    n = end_idx - start_idx
    if n <= 0:
        return
    if gap_end > gap_start:
        d = (gap_end - gap_start) / n
        for j in range(n):
            entries[start_idx + j]["start"] = gap_start + j * d
            entries[start_idx + j]["end"] = gap_start + (j + 1) * d
    else:
        for j in range(n):
            entries[start_idx + j]["start"] = gap_start
            entries[start_idx + j]["end"] = gap_start + 0.1


_CJK_SENTENCE_ENDERS = ("。", "！", "？", "、", "．", "，")


def _build_segments(all_words: list[dict], is_cjk: bool = False) -> list[dict]:
    """Group words into display segments based on time gaps and punctuation."""
    MAX_WORD_GAP = 3.0
    MIN_SENTENCE_GAP = 0.05
    MIN_WORDS_PER_LINE = 3
    joiner = "" if is_cjk else " "

    def _flush(words):
        return {
            "text": joiner.join(wd["word"] for wd in words),
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "words": words,
        }

    sentence_enders = _CJK_SENTENCE_ENDERS if is_cjk else (".", "!", "?", ",")

    segments = []
    current_words = []
    for w in all_words:
        if current_words:
            gap = w["start"] - current_words[-1]["end"]
            last_text = current_words[-1]["word"]
            next_text = w["word"]
            punctuation_end = last_text.rstrip().endswith(sentence_enders)
            capital_start = True if is_cjk else next_text[:1].isupper()
            long_enough = len(current_words) >= MIN_WORDS_PER_LINE

            if gap > MAX_WORD_GAP:
                segments.append(_flush(current_words))
                current_words = []
            elif long_enough and gap >= MIN_SENTENCE_GAP and punctuation_end and capital_start:
                segments.append(_flush(current_words))
                current_words = []
        current_words.append(w)

    if current_words:
        segments.append(_flush(current_words))

    merged = True
    while merged:
        merged = False
        i = 0
        while i < len(segments):
            if len(segments[i]["words"]) < MIN_WORDS_PER_LINE and len(segments) > 1:
                if i == 0:
                    neighbor = i + 1
                elif i == len(segments) - 1:
                    neighbor = i - 1
                else:
                    gap_before = segments[i]["start"] - segments[i - 1]["end"]
                    gap_after = segments[i + 1]["start"] - segments[i]["end"]
                    neighbor = i - 1 if gap_before <= gap_after else i + 1
                if neighbor < i:
                    segments[neighbor] = _flush(segments[neighbor]["words"] + segments[i]["words"])
                    segments.pop(i)
                else:
                    segments[neighbor] = _flush(segments[i]["words"] + segments[neighbor]["words"])
                    segments.pop(i)
                merged = True
            else:
                i += 1

    for seg in segments:
        print(f"[nightingale:LOG] Segment [{seg['start']:.1f}-{seg['end']:.1f}]: {seg['text'][:80]}", flush=True)

    MAX_WORDS_PER_LINE = 10
    MIN_SPLIT_SIZE = 4
    split_segments = []
    for seg in segments:
        words = seg["words"]
        if len(words) <= MAX_WORDS_PER_LINE:
            split_segments.append(seg)
            continue
        remaining = words
        while len(remaining) > MAX_WORDS_PER_LINE:
            search_end = min(len(remaining), MAX_WORDS_PER_LINE + MIN_SPLIT_SIZE)
            best_gap = -1.0
            best_idx = search_end // 2
            for j in range(MIN_SPLIT_SIZE, search_end):
                gap = remaining[j]["start"] - remaining[j - 1]["end"]
                if gap > best_gap:
                    best_gap = gap
                    best_idx = j
            split_segments.append(_flush(remaining[:best_idx]))
            remaining = remaining[best_idx:]
        if remaining:
            split_segments.append(_flush(remaining))

    if len(split_segments) != len(segments):
        print(f"[nightingale:LOG] Split long lines: {len(segments)} -> {len(split_segments)} segments (max {MAX_WORDS_PER_LINE} words/line)", flush=True)

    return split_segments
