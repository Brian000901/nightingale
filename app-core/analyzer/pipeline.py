"""Shared analysis pipeline used by both server.py and analyze.py."""

import json
import os
import shutil
import tempfile
import traceback

from diagnostics import event, timed, transcript_quality
from audio import encode_mp3_atomic
from gpu import hard_free_gpu, log_vram
from analyzer_compat import progress
from key_detect import detect_key
from stems import ANVUEW_CACHE_ID, separate_stems, separate_stems_anvuew
from transcribe import transcribe_vocals
from align import align_lyrics


DEFAULT_SEPARATOR = "demucs"


@timed("stem_encoding")
def convert_to_mp3(src, dest_mp3):
    encode_mp3_atomic(src, dest_mp3)
    os.remove(src)


def normalize_tempo(tempo):
    try:
        t = float(tempo)
    except (TypeError, ValueError):
        return 1.0
    if t <= 0:
        return 1.0
    return round(t + 1e-8, 1)


def format_tempo(tempo):
    return f"{normalize_tempo(tempo):.1f}"


def sanitize_key(key):
    raw = str(key or "").strip()
    out = []
    for ch in raw:
        if ch.isalnum() or ch in ("#", "b"):
            out.append(ch)
        elif ch in (" ", "-", "_"):
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "Unknown"


def copy_stem(src, dest):
    with tempfile.TemporaryDirectory(prefix=".stem-copy-", dir=os.path.dirname(dest)) as work_dir:
        candidate = os.path.join(work_dir, "stem.mp3")
        shutil.copyfile(src, candidate)
        os.replace(candidate, dest)


def _stem_model(marker):
    try:
        with open(marker, encoding="ascii", errors="replace") as source:
            return source.read(128)
    except FileNotFoundError:
        return "legacy"
    except OSError:
        return "unreadable"


def _cached_stems(output_dir, file_hash, final_vocals, final_instrumental, cached):
    if all(os.path.isfile(path) and os.path.getsize(path) > 0
           for path in (final_vocals, final_instrumental)):
        event("cache", "stems", "hit", model=cached)
        progress(50, "Stems already cached, skipping separation")
        return final_vocals

    if cached != "legacy":
        return None

    legacy_mp3_v = os.path.join(output_dir, f"{file_hash}_vocals.mp3")
    legacy_mp3_i = os.path.join(output_dir, f"{file_hash}_instrumental.mp3")
    if all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in (legacy_mp3_v, legacy_mp3_i)):
        event("cache", "stems", "legacy_hit", model=cached, format="mp3")
        progress(50, "Copying legacy mp3 stems to key/tempo variant...")
        copy_stem(legacy_mp3_v, final_vocals)
        copy_stem(legacy_mp3_i, final_instrumental)
        return final_vocals

    for ext in (".ogg", ".wav"):
        legacy_v = os.path.join(output_dir, f"{file_hash}_vocals{ext}")
        legacy_i = os.path.join(output_dir, f"{file_hash}_instrumental{ext}")
        if all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in (legacy_v, legacy_i)):
            event("cache", "stems", "legacy_hit", model=cached, format=ext)
            progress(50, f"Converting legacy {ext} stems to MP3...")
            # Both conversions must finish before deleting either original.
            encode_mp3_atomic(legacy_v, final_vocals)
            encode_mp3_atomic(legacy_i, final_instrumental)
            os.remove(legacy_v)
            os.remove(legacy_i)
            return final_vocals
    return None


@timed("stems")
def separate_and_cache(audio_path, output_dir, file_hash, separator, device, key, tempo, free_gpu_fn=None):
    """Run stem separation or reuse cached stems. Returns the vocals path."""
    key_safe = sanitize_key(key)
    tempo_safe = format_tempo(tempo)
    final_vocals = os.path.join(output_dir, f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3")
    final_instrumental = os.path.join(output_dir, f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3")

    # Playback keeps the canonical paths. Complete songs can still be reused
    # by run_pipeline without scheduling a new separation.
    if separator not in ("anvuew", "demucs"):
        raise ValueError(f"Unsupported separator: {separator}")
    model = ANVUEW_CACHE_ID if separator == "anvuew" else "demucs"
    marker = final_vocals + ".model"
    cached = _stem_model(marker)

    if cached == model or (cached == "legacy" and separator == DEFAULT_SEPARATOR):
        path = _cached_stems(output_dir, file_hash, final_vocals, final_instrumental, cached)
        if path:
            return path

    event("cache", "stems", "miss", requested=model, previous=cached)
    with tempfile.TemporaryDirectory(prefix="nightingale_") as work_dir:
        if separator == "anvuew":
            torch_home = os.environ.get("TORCH_HOME", "")
            models_base = os.path.dirname(torch_home) if torch_home else output_dir
            models_dir = os.path.join(models_base, "audio_separator")
            os.makedirs(models_dir, exist_ok=True)
            vp, ip = separate_stems_anvuew(audio_path, work_dir, models_dir)
        else:
            vp, ip = separate_stems(audio_path, work_dir, device)
        progress(51, "Saving stems to cache...")
        # Finish both encodes before replacing either stem. Never reuse a
        # half-published pair after an interrupted model change.
        with tempfile.TemporaryDirectory(prefix=".stems-", dir=output_dir) as staging:
            vocals = os.path.join(staging, "vocals.mp3")
            instrumental = os.path.join(staging, "instrumental.mp3")
            convert_to_mp3(vp, vocals)
            convert_to_mp3(ip, instrumental)
            with open(marker, "w", encoding="ascii") as target:
                target.write("pending")
            os.replace(vocals, final_vocals)
            os.replace(instrumental, final_instrumental)
            with open(marker, "w", encoding="ascii") as target:
                target.write(model)

    if free_gpu_fn:
        free_gpu_fn()

    event("stage", "stems_saved", "completed")
    return final_vocals


@timed("lyrics_processing")
def transcribe_or_align(
    vocals_path, audio_path, device, *,
    lyrics_path=None, language_override=None,
    song_title=None,
    short_edit_references=None, short_edit_lyrics_output=None,
    pre_align_cleanup=None, detect_instrumental=True,
    caption_fallback=None, vocals_language=None,
):
    """Choose between lyrics alignment and full transcription."""
    if lyrics_path and os.path.isfile(lyrics_path):
        # Remix fallback carries a cache marker until independently checked
        # against the actual vocal transcription. Normal/manual lyrics are
        # unchanged and still skip full ASR.
        with open(lyrics_path, "r", encoding="utf-8") as f:
            lyrics_data = json.load(f)
        provider = lyrics_data.get("lyrics_provider")
        timing = lyrics_data.get("timed_lyrics")
        event("lyrics", "candidate", "checking", provider=provider,
              timing=timing.get("format") if isinstance(timing, dict) else None,
              lines=len(lyrics_data.get("lines", [])), variant=lyrics_data.get("lyrics_variant"), record=lyrics_data.get("lyrics_record"))
        if provider == "youtube_auto" or (isinstance(timing, dict)
                and timing.get("format") in ("youtube_cc", "youtube_cc_lines") and provider != "youtube_manual"):
            # Older installations may still have a generated or unlabelled
            # YouTube subtitle cache. Only explicitly manual CC is accepted.
            event("lyrics", "candidate", "rejected", provider=provider, reason="Automatic or unlabelled YouTube captions")
            print("[nightingale:LOG] Ignoring legacy YouTube automatic captions; checking actual vocals", flush=True)
            return transcribe_vocals(vocals_path, audio_path, device,
                                    language_override=language_override, song_title=song_title,
                                    pre_align_cleanup=pre_align_cleanup, detect_instrumental=detect_instrumental,
                                    short_edit_references=short_edit_references, short_edit_lyrics_output=short_edit_lyrics_output)
        if lyrics_data.get("recording_excerpt"):
            from short_edit import cached_recording_result
            result = cached_recording_result(lyrics_data, vocals_path, language_override, device, pre_align_cleanup)
            if result is not None:
                return result
        verify_remix = lyrics_data.get("verify_remix") is True
        if verify_remix:
            event("lyrics", "remix", "verification_required", provider=provider)
            return transcribe_vocals(
                vocals_path, audio_path, device,
                language_override=language_override,
                song_title=song_title,
                pre_align_cleanup=pre_align_cleanup,
                detect_instrumental=detect_instrumental,
                remix_lyrics_path=lyrics_path,
            )
        if provider == "youtube_manual":
            from audio import load_audio, ALIGNMENT_SAMPLE_RATE
            from provider_timing import native_youtube_captions
            from short_edit import refine_timed_lines
            import qwen_asr

            audio = load_audio(vocals_path)
            automatic_probe = False
            if vocals_language is None:
                vocals_language = qwen_asr.language_code(language_override)
                if vocals_language is None:
                    automatic_probe = True
                    progress(58, "Checking vocal language before using YouTube captions...")
                    try:
                        vocals_language = qwen_asr.detect_language(audio, device)
                    except qwen_asr.NoRecognizedLanguageError as error:
                        print(f"[nightingale:LOG] Caption language check inconclusive: {error}", flush=True)
            # Derive the caption language independently of the vocal language
            # and user override, which would otherwise mask translated CC.
            result = native_youtube_captions(timing, lyrics_data.get("lines"),
                                             len(audio) / ALIGNMENT_SAMPLE_RATE)
            caption_language = result["language"] if result else None
            matches = result is not None and _caption_matches_vocals(result, timing, vocals_language)
            # Only an automatic probe can be contradicted. Respect explicit
            # overrides, the provider's track tag and any prior rejection.
            conflict = False
            if (automatic_probe and not matches and vocals_language not in (None, "", "unknown", "und")
                    and caption_language not in (None, "mul", vocals_language)
                    and _caption_matches_vocals(result, timing, caption_language)):
                from provider_timing import DISTRIBUTED_ANCHOR_MIN
                conflict = len(result["segments"]) >= DISTRIBUTED_ANCHOR_MIN
            reason = "Vocal and caption languages do not match or caption is invalid"
            if matches or conflict:
                result = refine_timed_lines(result, audio, device, pre_align_cleanup, caption=True,
                                            original_audio_path=audio_path, require_caption_evidence=conflict)
                if result is not None:
                    event("lyrics", "caption_language", "accepted", provider=provider, vocals_language=vocals_language,
                          caption_language=caption_language, reason="Distributed CTC evidence overrides probe"
                          if conflict else "Compatible vocal and caption languages")
                    result["lyrics_provider"] = provider
                    progress(90, "YouTube caption timing retained")
                    return result
                reason = ("Insufficient acoustic evidence for conflicting language" if conflict
                          else "Caption content failed acoustic verification")
            event("lyrics", "candidate", "rejected", provider=provider, reason=reason,
                  vocals_language=vocals_language, caption_language=caption_language)
            print(f"[nightingale:LOG] Rejecting YouTube captions: {reason}; seeking alternate lyrics", flush=True)
            if caption_fallback is not None:
                fallback = caption_fallback(vocals_language)
                if fallback.get("instrumental"):
                    event("instrumental", "provider", "detected")
                    return {"language": "unknown", "source": "generated", "segments": [], "no_stems": True}
                return transcribe_or_align(
                    vocals_path, audio_path, device,
                    lyrics_path=fallback.get("lyrics"),
                    short_edit_references=fallback.get("short_edit_references"),
                    short_edit_lyrics_output=fallback.get("short_edit_lyrics_output"),
                    language_override=language_override, song_title=song_title,
                    pre_align_cleanup=pre_align_cleanup, detect_instrumental=detect_instrumental,
                    vocals_language=vocals_language or "",
                )
            return transcribe_vocals(vocals_path, audio_path, device,
                                    language_override=language_override, song_title=song_title,
                                    pre_align_cleanup=pre_align_cleanup, detect_instrumental=detect_instrumental)
        windows_override = None
        from multilingual import needs_multilingual
        complex_lyrics = needs_multilingual(lyrics_data.get("lines", []))
        if not complex_lyrics and isinstance(timing, dict) and timing.get("format") == "provider_line_windows":
            from provider_timing import calibrate_line_windows
            windows_override = calibrate_line_windows(
                timing, vocals_path, device, language_override, pre_align_cleanup,
                expected_lines=lyrics_data.get("lines"),
            )
            event("lyrics", "provider_line_timing", "accepted" if windows_override is not None else "fallback", provider=provider)
        elif timing and not complex_lyrics:
            from provider_timing import try_timed_lyrics, independent_line_timing, calibrate_line_windows
            result = try_timed_lyrics(timing, vocals_path, device, language_override, pre_align_cleanup,
                                      expected_lines=lyrics_data.get("lines"))
            if result is not None:
                result["lyrics_provider"] = lyrics_data.get("lyrics_provider")
                return result
            event("lyrics", "provider_word_timing", "fallback", provider=provider, reason="Timings could not be verified")
            line_timing = independent_line_timing(timing, lyrics_data.get("lines"))
            if line_timing is not None:
                event("lyrics", "provider_line_timing", "checking", provider=provider, reason="Independent LRC retained after YRC rejection")
                windows_override = calibrate_line_windows(line_timing, vocals_path, device, language_override, pre_align_cleanup,
                                                          expected_lines=lyrics_data.get("lines"))
                event("lyrics", "provider_line_timing", "accepted" if windows_override is not None else "fallback", provider=provider,
                      reason="Independent LRC acoustic verification" if windows_override is not None else "Independent LRC could not be verified")
            elif isinstance(timing, dict) and timing.get("format") == "yrc":
                event("lyrics", "provider_line_timing", "skipped", provider=provider, reason="No matching independent LRC retained")
            # Romanized Japanese cannot be force-aligned as written kana.
            # If its timing cannot be verified, use actual audio recognition.
            if timing.get("format") == "mugen" and timing.get("language_hint") == "ja":
                import cjk
                text = "".join(lyrics_data.get("lines", []))
                if not any("ぁ" <= ch <= "ヶ" or cjk._is_kanji(ch) for ch in text):
                    print("[nightingale:LOG] Unverified romanized karaoke; using ASR", flush=True)
                    return transcribe_vocals(vocals_path, audio_path, device,
                        language_override=language_override, pre_align_cleanup=pre_align_cleanup,
                        song_title=song_title,
                        detect_instrumental=detect_instrumental)
        event("lyrics", "alignment", "started", provider=provider)
        print(f"[nightingale:LOG] Using pre-fetched lyrics: {lyrics_path}", flush=True)
        align_kwargs = {
            "language_override": language_override,
            "pre_align_cleanup": pre_align_cleanup,
        }
        if windows_override is not None:
            align_kwargs["windows_override"] = windows_override
            if provider in ("netease", "lrclib", "utaten"):
                align_kwargs["original_audio_path"] = audio_path
        if vocals_language and vocals_language not in ("unknown", "und"):
            align_kwargs["detected_language"] = vocals_language
        automatic_provider = provider in ("youtube_manual", "netease", "lrclib", "utaten")
        alignment_error = None
        try:
            result = align_lyrics(lyrics_path, vocals_path, device, **align_kwargs)
        except RuntimeError as error:
            from qwen_asr import NoRecognizedLanguageError
            from wav2vec2_align import NoAlignmentError
            if not automatic_provider or not isinstance(error, (NoRecognizedLanguageError, NoAlignmentError)):
                raise
            print(f"[nightingale:LOG] Automatic lyric alignment unavailable: {error}; checking actual vocals", flush=True)
            alignment_error = f"{provider} alignment ({type(error).__name__}): {error}"
            result = None
        if automatic_provider and (not result or not result.get("segments")):
            reason = alignment_error or f"{provider} alignment returned no usable lyric segments"
            event("lyrics", "candidate", "rejected", provider=provider, reason=reason)
            event("lyrics", "asr_fallback", "started", provider=provider, reason=reason)
            try:
                result = transcribe_vocals(vocals_path, audio_path, device,
                                           language_override=language_override, song_title=song_title,
                                           pre_align_cleanup=pre_align_cleanup, detect_instrumental=detect_instrumental)
            except Exception as error:
                raise RuntimeError(f"{reason}; speech transcription failed ({type(error).__name__}): {error}") from error
            if not result.get("segments") and not result.get("no_stems"):
                return lyrics_failure(f"{reason}; speech transcription returned no usable lyrics")
            return result
        for field in ("lyrics_provider", "lyrics_variant"):
            if isinstance(lyrics_data.get(field), str):
                result[field] = lyrics_data[field]
        return result

    if not short_edit_references:
        event("lyrics", "asr_fallback", "started", reason="No supplied or accepted lyric reference available")
    return transcribe_vocals(
        vocals_path, audio_path, device,
        language_override=language_override,
        song_title=song_title,
        pre_align_cleanup=pre_align_cleanup,
        detect_instrumental=detect_instrumental,
        short_edit_references=short_edit_references,
        short_edit_lyrics_output=short_edit_lyrics_output,
    )


def _caption_matches_vocals(result, timing, vocals_language):
    if not vocals_language or vocals_language in ("unknown", "und"):
        return False
    from qwen_asr import language_code
    hint = language_code(timing.get("language_hint"))
    language = result["language"]
    if language == vocals_language or {language, vocals_language} == {"zh", "yue"}:
        return not hint or hint == vocals_language or {hint, vocals_language} == {"zh", "yue"}
    if language != "mul":
        return False
    from multilingual import script_counts
    # A genuinely multilingual caption can contain the detected singing
    # language even when the uploader labels it with a different language.
    counts = script_counts(" ".join(segment["text"] for segment in result["segments"]))
    script = "zh" if vocals_language == "yue" else vocals_language
    if script in ("ja", "ko", "zh"):
        return counts[script] >= max(6, 0.2 * sum(counts.values()))
    return hint == vocals_language


def lyrics_failure(reason, error=None):
    if error is not None:
        reason = f"{reason} ({type(error).__name__}): {error}"
        traceback.print_exc()
    event("error", "lyrics", "partial_success", reason=reason[:4000])
    print(f"[nightingale:LOG] Lyrics unavailable; using original media: {reason}", flush=True)
    progress(90, "Lyrics unavailable; playing original media")
    return {"language": "unknown", "source": "generated", "segments": [],
            "no_stems": True, "lyrics_error": reason[:4000]}


@timed("musical_key")
def _detect_key(audio_path):
    return detect_key(audio_path)


def _read_transcript(path):
    try:
        with open(path, encoding="utf-8") as file:
            value = json.load(file)
        if isinstance(value, dict) and isinstance(value.get("segments"), list) and (value["segments"] or value.get("no_stems")):
            return value
    except (OSError, ValueError):
        pass
    return None


@timed("write_transcript")
def _write_transcript(path, transcript):
    with tempfile.TemporaryDirectory(prefix=".transcript-", dir=os.path.dirname(path)) as work_dir:
        candidate = os.path.join(work_dir, "transcript.json")
        with open(candidate, "w", encoding="utf-8") as file:
            json.dump(transcript, file, ensure_ascii=False, indent=2)
        os.replace(candidate, path)
    transcript_quality(transcript)


def run_pipeline(
    audio_path, output_dir, file_hash, device, *,
    separator=DEFAULT_SEPARATOR,
    lyrics_path=None, language_override=None,
    song_title=None,
    short_edit_references=None, short_edit_lyrics_output=None,
    pre_align_cleanup=None, free_gpu_fn=None,
    skip_transcription=False,
    skip_separation=False,
    detect_instrumental=True,
    caption_fallback=None,
):
    """Full analysis pipeline: stem separation -> transcription -> save.

    When ``skip_transcription`` is set, an existing (LRC-provided) transcript is
    kept as-is: only key detection and stem separation run, and the detected key
    is patched into the transcript. When ``skip_separation`` is also set, stem
    separation is skipped too (the song plays over its original mix); only the
    key is detected and stamped onto the provided transcript.
    """
    os.makedirs(output_dir, exist_ok=True)

    transcript_path = os.path.join(output_dir, f"{file_hash}_transcript.json")
    existing = _read_transcript(transcript_path)
    if skip_transcription and existing is None:
        raise ValueError("Provided transcript is missing or invalid")
    if existing is not None and not skip_transcription:
        key_safe = sanitize_key(existing.get("key"))
        tempo_safe = format_tempo(existing.get("tempo", 1.0))
        stem_pairs = [(f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3",
                       f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3"),
                      (f"{file_hash}_vocals.mp3", f"{file_hash}_instrumental.mp3"),
                      (f"{file_hash}_vocals.ogg", f"{file_hash}_instrumental.ogg")]
        if existing.get("no_stems") or any(all(os.path.isfile(os.path.join(output_dir, file)) and
                os.path.getsize(os.path.join(output_dir, file)) > 0 for file in pair) for pair in stem_pairs):
            event("cache", "transcript", "hit")
            if not existing.get("no_stems"):
                marker = os.path.join(output_dir, stem_pairs[0][0] + ".model")
                event("cache", "stems", "reused", model=_stem_model(marker))
            transcript_quality(existing)
            progress(100, "Already analyzed, skipping")
            return
    event("cache", "transcript", "invalid_or_missing" if existing is None else "incomplete_or_key_pass")

    progress(2, f"Using device: {device}")

    try:
        log_vram("phase:start")
        progress(3, "Detecting musical key...")
        detected_key = _detect_key(audio_path)
        tempo = 1.0

        vocals_path = None
        transcript = None
        if skip_separation:
            event("stage", "stems", "skipped", reason="Original mix requested")
        else:
            try:
                vocals_path = separate_and_cache(
                    audio_path, output_dir, file_hash, separator, device,
                    key=detected_key,
                    tempo=tempo,
                    free_gpu_fn=free_gpu_fn,
                )
            except Exception as error:
                if skip_transcription:
                    raise
                event("stage", "stems", "failed", reason=str(error)[:1000])
                transcript = lyrics_failure("Vocal separation failed", error)
            log_vram("phase:after_separation")

        if skip_transcription:
            # Keep the provided LRC transcript; only stamp key/tempo onto it.
            if _read_transcript(transcript_path) != existing:
                raise RuntimeError("Provided transcript changed during analysis")
            transcript = existing
            event("stage", "lyrics_processing", "skipped", reason="Provided transcript")
            transcript["key"] = detected_key
            transcript["tempo"] = normalize_tempo(tempo)
            progress(95, "Writing transcript...")
            _write_transcript(transcript_path, transcript)
            return

        if transcript is None:
            try:
                transcript = transcribe_or_align(
                    vocals_path, audio_path, device,
                    lyrics_path=lyrics_path,
                    short_edit_references=short_edit_references,
                    short_edit_lyrics_output=short_edit_lyrics_output,
                    language_override=language_override,
                    song_title=song_title,
                    pre_align_cleanup=pre_align_cleanup,
                    detect_instrumental=detect_instrumental,
                    caption_fallback=caption_fallback,
                )
            except Exception as error:
                transcript = lyrics_failure("Lyrics alignment or transcription failed", error)
        if not transcript.get("segments") and not transcript.get("no_stems"):
            transcript = lyrics_failure("Lyrics acquisition returned no usable lyric segments")
        log_vram("phase:after_transcribe_or_align")

        transcript["key"] = detected_key
        transcript["tempo"] = normalize_tempo(tempo)

        progress(95, "Writing transcript...")
        _write_transcript(transcript_path, transcript)
    finally:
        hard_free_gpu("pipeline_end")
