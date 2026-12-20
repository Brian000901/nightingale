"""Shared analysis pipeline used by both server.py and analyze.py."""

import json
import os
import tempfile
import traceback

from audio import run_ffmpeg, encode_mp3_atomic
from gpu import hard_free_gpu, log_vram
from analyzer_compat import progress
from key_detect import detect_key
from stems import separate_stems, separate_stems_uvr
from transcribe import transcribe_vocals
from align import align_lyrics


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
    run_ffmpeg(["-y", "-i", src, "-c:a", "copy", dest], "Stem copy")


def separate_and_cache(audio_path, output_dir, file_hash, separator, device, key, tempo, free_gpu_fn=None):
    """Run stem separation or reuse cached stems. Returns the vocals path."""
    key_safe = sanitize_key(key)
    tempo_safe = format_tempo(tempo)
    final_vocals = os.path.join(output_dir, f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3")
    final_instrumental = os.path.join(output_dir, f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3")

    if all(os.path.isfile(path) and os.path.getsize(path) > 0
           for path in (final_vocals, final_instrumental)):
        progress(50, "Stems already cached, skipping separation")
        return final_vocals

    legacy_mp3_v = os.path.join(output_dir, f"{file_hash}_vocals.mp3")
    legacy_mp3_i = os.path.join(output_dir, f"{file_hash}_instrumental.mp3")
    if os.path.isfile(legacy_mp3_v) and os.path.isfile(legacy_mp3_i):
        progress(50, "Copying legacy mp3 stems to key/tempo variant...")
        copy_stem(legacy_mp3_v, final_vocals)
        copy_stem(legacy_mp3_i, final_instrumental)
        return final_vocals

    for ext in (".ogg", ".wav"):
        legacy_v = os.path.join(output_dir, f"{file_hash}_vocals{ext}")
        legacy_i = os.path.join(output_dir, f"{file_hash}_instrumental{ext}")
        if os.path.isfile(legacy_v) and os.path.isfile(legacy_i):
            progress(50, f"Converting legacy {ext} stems to MP3...")
            convert_to_mp3(legacy_v, final_vocals)
            convert_to_mp3(legacy_i, final_instrumental)
            return final_vocals

    with tempfile.TemporaryDirectory(prefix="nightingale_") as work_dir:
        if separator == "karaoke":
            torch_home = os.environ.get("TORCH_HOME", "")
            models_base = os.path.dirname(torch_home) if torch_home else output_dir
            uvr_models_dir = os.path.join(models_base, "audio_separator")
            os.makedirs(uvr_models_dir, exist_ok=True)
            vp, ip = separate_stems_uvr(audio_path, work_dir, uvr_models_dir)
        else:
            vp, ip = separate_stems(audio_path, work_dir, device)
        progress(51, "Saving stems to cache...")
        convert_to_mp3(vp, final_vocals)
        convert_to_mp3(ip, final_instrumental)

    if free_gpu_fn:
        free_gpu_fn()

    return final_vocals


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
        if provider == "youtube_auto" or (isinstance(timing, dict)
                and timing.get("format") in ("youtube_cc", "youtube_cc_lines") and provider != "youtube_manual"):
            # Older installations may still have a generated or unlabelled
            # YouTube subtitle cache. Only explicitly manual CC is accepted.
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
            if vocals_language is None:
                vocals_language = qwen_asr.language_code(language_override)
                if vocals_language is None:
                    progress(58, "Checking vocal language before using YouTube captions...")
                    try:
                        vocals_language = qwen_asr.detect_language(audio, device)
                    except qwen_asr.NoRecognizedLanguageError as error:
                        print(f"[nightingale:LOG] Caption language check inconclusive: {error}", flush=True)
            # Derive the caption language independently of the vocal language
            # and user override, which would otherwise mask translated CC.
            result = native_youtube_captions(timing, lyrics_data.get("lines"),
                                             len(audio) / ALIGNMENT_SAMPLE_RATE)
            if result is not None and _caption_matches_vocals(result, timing, vocals_language):
                print(f"[nightingale:LOG] Confirmed YouTube caption language: vocals={vocals_language}, captions={result['language']}", flush=True)
                result = refine_timed_lines(result, audio, device, pre_align_cleanup, caption=True,
                                            original_audio_path=audio_path)
                result["lyrics_provider"] = lyrics_data.get("lyrics_provider")
                progress(90, "YouTube caption timing retained")
                return result
            caption_language = result["language"] if result else None
            print(f"[nightingale:LOG] Rejecting YouTube captions: vocals={vocals_language}, captions={caption_language}; seeking alternate lyrics", flush=True)
            if caption_fallback is not None:
                fallback = caption_fallback(vocals_language)
                if fallback.get("instrumental"):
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
        elif timing and not complex_lyrics:
            from provider_timing import try_timed_lyrics
            result = try_timed_lyrics(timing, vocals_path, device, language_override, pre_align_cleanup,
                                      expected_lines=lyrics_data.get("lines"))
            if result is not None:
                result["lyrics_provider"] = lyrics_data.get("lyrics_provider")
                return result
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
        print(f"[nightingale:LOG] Using pre-fetched lyrics: {lyrics_path}", flush=True)
        align_kwargs = {
            "language_override": language_override,
            "pre_align_cleanup": pre_align_cleanup,
        }
        if windows_override is not None:
            align_kwargs["windows_override"] = windows_override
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
    print(f"[nightingale:LOG] Lyrics unavailable; using original media: {reason}", flush=True)
    progress(90, "Lyrics unavailable; playing original media")
    return {"language": "unknown", "source": "generated", "segments": [],
            "no_stems": True, "lyrics_error": reason[:4000]}


def run_pipeline(
    audio_path, output_dir, file_hash, device, *,
    separator="karaoke",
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
    transcript_exists = os.path.isfile(transcript_path)
    if transcript_exists and not skip_transcription:
        progress(100, "Already analyzed, skipping")
        return

    progress(2, f"Using device: {device}")

    try:
        log_vram("phase:start")
        progress(3, "Detecting musical key...")
        detected_key = detect_key(audio_path)
        tempo = 1.0

        vocals_path = None
        transcript = None
        if not skip_separation:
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
                transcript = lyrics_failure("Vocal separation failed", error)
            log_vram("phase:after_separation")

        if skip_transcription:
            # Keep the provided LRC transcript; only stamp key/tempo onto it.
            transcript = {}
            if transcript_exists:
                try:
                    with open(transcript_path, "r", encoding="utf-8") as f:
                        transcript = json.load(f)
                except (OSError, ValueError) as e:
                    print(f"[nightingale:LOG] Failed to read provided transcript: {e}", flush=True)
            transcript["key"] = detected_key
            transcript["tempo"] = normalize_tempo(tempo)
            progress(95, "Writing transcript...")
            with open(transcript_path, "w", encoding="utf-8") as f:
                json.dump(transcript, f, ensure_ascii=False, indent=2)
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
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump(transcript, f, ensure_ascii=False, indent=2)
    finally:
        hard_free_gpu("pipeline_end")
