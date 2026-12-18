"""Shared analysis pipeline used by both server.py and analyze.py."""

import json
import os
import shutil
import tempfile

from audio import run_ffmpeg
from gpu import hard_free_gpu, log_vram
from whisper_compat import get_align_backend, progress
from key_detect import detect_key
from models import ModelDownloadCancelledError, ModelManager
from progress_tracker import emit_stage_progress
from stems import separate_stems, separate_stems_uvr
from transcribe import transcribe_vocals
from align import align_lyrics
import mms_align
import qwen_asr_verify
import rmvpe_pitch
import roformer_split


def _models_base_dir(output_dir):
    torch_home = os.environ.get("TORCH_HOME", "")
    return os.path.dirname(torch_home) if torch_home else output_dir


def convert_to_mp3(src, dest_mp3):
    run_ffmpeg(["-y", "-i", src, "-c:a", "libmp3lame", "-q:a", "2", dest_mp3], "MP3 conversion")
    if os.path.isfile(dest_mp3) and os.path.abspath(src) != os.path.abspath(dest_mp3):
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


def _check_cancelled(cancel_event, context="pipeline"):
    if cancel_event is not None and cancel_event.is_set():
        raise ModelDownloadCancelledError(context)


def separate_and_cache(
    audio_path,
    output_dir,
    file_hash,
    separator,
    device,
    key,
    tempo,
    free_gpu_fn=None,
    backing_vocals_in_karaoke=True,
    cancel_event=None,
):
    """Run stem separation or reuse cached stems.

    Returns ``(vocals_path, sep_meta)`` where ``sep_meta`` records which
    separator ran and whether lead/backing separation succeeded.
    """
    key_safe = sanitize_key(key)
    tempo_safe = format_tempo(tempo)
    final_vocals = os.path.join(output_dir, f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3")
    final_instrumental = os.path.join(output_dir, f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3")
    final_karaoke_m4a = os.path.join(output_dir, f"{file_hash}_karaoke_{key_safe}_{tempo_safe}.m4a")

    if os.path.isfile(final_vocals) and os.path.isfile(final_instrumental):
        emit_stage_progress(
            "separation",
            "Stems already cached, skipping separation",
            stage_status="completed",
            stage_pct=100.0,
            pct=50,
            indeterminate=False,
        )
        return final_vocals, {
            "separator_used": separator,
            "lead_split_used": os.path.isfile(final_karaoke_m4a),
        }

    legacy_mp3_v = os.path.join(output_dir, f"{file_hash}_vocals.mp3")
    legacy_mp3_i = os.path.join(output_dir, f"{file_hash}_instrumental.mp3")
    if os.path.isfile(legacy_mp3_v) and os.path.isfile(legacy_mp3_i):
        progress(50, "Copying legacy mp3 stems to key/tempo variant...")
        copy_stem(legacy_mp3_v, final_vocals)
        copy_stem(legacy_mp3_i, final_instrumental)
        return final_vocals, {"separator_used": "legacy_mp3", "lead_split_used": False}

    for ext in (".ogg", ".wav"):
        legacy_v = os.path.join(output_dir, f"{file_hash}_vocals{ext}")
        legacy_i = os.path.join(output_dir, f"{file_hash}_instrumental{ext}")
        if os.path.isfile(legacy_v) and os.path.isfile(legacy_i):
            progress(50, f"Converting legacy {ext} stems to MP3...")
            convert_to_mp3(legacy_v, final_vocals)
            convert_to_mp3(legacy_i, final_instrumental)
            return final_vocals, {"separator_used": f"legacy_{ext.lstrip('.')}", "lead_split_used": False}

    models_base = _models_base_dir(output_dir)
    sep_meta = {"separator_used": separator, "lead_split_used": False}

    with tempfile.TemporaryDirectory(prefix="nightingale_") as work_dir:
        if separator == "roformer_2stage":
            emit_stage_progress(
                "separation",
                "Separating vocals and backing harmonies (RoFormer 2-stage)...",
                stage_pct=None,
                indeterminate=True,
            )
            result = roformer_split.separate_roformer_2stage(
                audio_path,
                work_dir,
                models_base,
                device,
                enable_lead_split=backing_vocals_in_karaoke,
                model_manager=ModelManager(models_base, cancel_event=cancel_event),
            )
            vp = result.vocals_path
            ip = result.instrumental_path
            sep_meta = {
                "separator_used": result.separator_used,
                "lead_split_used": result.lead_split_used,
                "warnings": list(result.warnings),
            }
            if result.karaoke_m4a_path and os.path.isfile(result.karaoke_m4a_path):
                shutil.copy2(result.karaoke_m4a_path, final_karaoke_m4a)
                # Use the backing-retained karaoke mix as Nightingale's instrumental track
                # when lead/backing split succeeded so playback preserves harmonies.
                if result.lead_split_used:
                    ip = result.karaoke_m4a_path
        elif separator == "karaoke":
            uvr_models_dir = os.path.join(models_base, "audio_separator")
            os.makedirs(uvr_models_dir, exist_ok=True)
            vp, ip = separate_stems_uvr(audio_path, work_dir, uvr_models_dir)
            sep_meta = {"separator_used": "uvr_karaoke", "lead_split_used": False}
        else:
            vp, ip = separate_stems(audio_path, work_dir, device)
            sep_meta = {"separator_used": "htdemucs", "lead_split_used": False}

        progress(51, "Saving stems to cache...")
        convert_to_mp3(vp, final_vocals)
        convert_to_mp3(ip, final_instrumental)

    if free_gpu_fn:
        free_gpu_fn()

    return final_vocals, sep_meta


def _load_mono_16k(audio_path):
    """Decode an audio file to float32 16 kHz mono numpy array using ffmpeg."""
    import numpy as np
    from scipy.io import wavfile

    with tempfile.TemporaryDirectory(prefix="nightingale_16k_") as tmp_dir:
        wav_path = os.path.join(tmp_dir, "audio_16k.wav")
        run_ffmpeg(
            ["-y", "-i", audio_path, "-ac", "1", "-ar", "16000", "-f", "wav", wav_path],
            "16kHz mono decode",
        )
        _sr, data = wavfile.read(wav_path)
        arr = np.asarray(data, dtype=np.float32)
        if np.issubdtype(data.dtype, np.integer):
            arr = arr / float(np.iinfo(data.dtype).max)
        return arr


def transcribe_or_align(
    vocals_path,
    audio_path,
    device,
    *,
    model_name,
    beam_size=5,
    batch_size=16,
    engine="whisper",
    lyrics_path=None,
    language_override=None,
    whisper_model=None,
    pre_align_cleanup=None,
    asr_verify_lyrics=True,
    pitch_ref=None,
    models_base=None,
    cancel_event=None,
):
    """Choose between verified lyrics alignment and full transcription."""
    model_mgr = ModelManager(models_base, cancel_event=cancel_event) if models_base else None
    verification = None
    audio_16k = None

    if lyrics_path and os.path.isfile(lyrics_path):
        print(f"[nightingale:LOG] Using pre-fetched lyrics: {lyrics_path}", flush=True)
        try:
            with open(lyrics_path, "r", encoding="utf-8") as f:
                lyrics_data = json.load(f)
        except (OSError, ValueError):
            lyrics_data = {}

        lines = [str(x) for x in (lyrics_data.get("lines") or [])]
        windows = lyrics_data.get("windows")

        if asr_verify_lyrics and lines and vocals_path and os.path.isfile(vocals_path):
            try:
                emit_stage_progress(
                    "lyrics",
                    "Verifying provider lyrics with Qwen3-ASR...",
                    stage_pct=None,
                    indeterminate=True,
                )
                audio_16k = _load_mono_16k(vocals_path)
                verification = qwen_asr_verify.verify_provider_lyrics(
                    audio_16k,
                    lines,
                    windows,
                    language=language_override,
                    device=device,
                    model_manager=model_mgr,
                )
            except ModelDownloadCancelledError:
                raise
            except Exception as e:
                print(f"[nightingale:LOG] Qwen3-ASR verification skipped: {e}", flush=True)
                verification = {"verdict": "unchecked", "should_use_provider": True}

        if verification and not verification.get("should_use_provider", True):
            print(
                "[nightingale:LOG] Provider lyrics rejected as wrong_song by Qwen3-ASR; "
                "falling back to ASR transcription",
                flush=True,
            )
            qwen_tx = None
            if audio_16k is not None:
                qwen_tx = qwen_asr_verify.transcribe_quiet_chunks(
                    audio_16k,
                    language=language_override,
                    device=device,
                    model_manager=model_mgr,
                )
            if qwen_tx is not None:
                qwen_tx["verification"] = verification
                return qwen_tx
            tx = transcribe_vocals(
                vocals_path,
                audio_path,
                device,
                model_name=model_name,
                beam_size=beam_size,
                batch_size=batch_size,
                engine=engine,
                language_override=language_override,
                whisper_model=whisper_model,
                pre_align_cleanup=pre_align_cleanup,
            )
            tx["verification"] = verification
            return tx

        align_backend = get_align_backend()
        if align_backend in ("mms", "wav2vec2") and lines and vocals_path and os.path.isfile(vocals_path):
            try:
                emit_stage_progress(
                    "alignment",
                    f"Aligning lyrics ({align_backend})...",
                    stage_pct=None,
                    indeterminate=True,
                )
                if audio_16k is None:
                    audio_16k = _load_mono_16k(vocals_path)
                pitch_midi = None
                if isinstance(pitch_ref, dict):
                    pitch_midi = (pitch_ref.get("pitch") or {}).get("midi")
                aligned = mms_align.align_lines_with_fallback(
                    lines,
                    audio_16k,
                    language=language_override or "en",
                    preferred_backend=align_backend,
                    line_windows=windows,
                    pitch_midi_50hz=pitch_midi,
                    device=device,
                    model_manager=model_mgr,
                )
                emit_stage_progress(
                    "alignment",
                    f"Lyrics alignment complete ({aligned['backend_used']})",
                    stage_status="completed",
                    stage_pct=100.0,
                    indeterminate=False,
                )
                if isinstance(pitch_ref, dict) and aligned.get("notes"):
                    emit_stage_progress(
                        "scoring",
                        f"Finalizing {len(aligned['notes'])} pitch scoring notes...",
                        stage_status="completed",
                        stage_pct=100.0,
                        items_done=len(aligned["notes"]),
                        items_total=len(aligned["notes"]),
                        indeterminate=False,
                    )
                    pitch_ref["notes"] = aligned["notes"]
                    pitch_ref.setdefault("made", {})["aligner"] = aligned["backend_used"]
                tx = {
                    "language": language_override or "unknown",
                    "segments": aligned["segments"],
                    "source": "lyrics",
                    "align_backend": aligned["backend_used"],
                }
                if verification:
                    tx["verification"] = verification
                return tx
            except ModelDownloadCancelledError:
                raise
            except Exception as e:
                print(
                    f"[nightingale:LOG] {align_backend} alignment failed ({e}); "
                    "falling back to existing Nightingale aligner",
                    flush=True,
                )

        tx = align_lyrics(
            lyrics_path,
            vocals_path,
            device,
            model_name=model_name,
            language_override=language_override,
            whisper_model=whisper_model,
            pre_align_cleanup=pre_align_cleanup,
        )
        if verification:
            tx["verification"] = verification
        return tx

    # No provider lyrics: try Qwen3-ASR if enabled, then fall back to Whisper / Parakeet.
    if asr_verify_lyrics and vocals_path and os.path.isfile(vocals_path):
        try:
            audio_16k = _load_mono_16k(vocals_path)
            qwen_tx = qwen_asr_verify.transcribe_quiet_chunks(
                audio_16k,
                language=language_override,
                device=device,
                model_manager=model_mgr,
            )
            if qwen_tx is not None:
                return qwen_tx
        except ModelDownloadCancelledError:
            raise
        except Exception as e:
            print(f"[nightingale:LOG] Qwen3-ASR transcription unavailable ({e}); using Whisper/Parakeet", flush=True)

    return transcribe_vocals(
        vocals_path,
        audio_path,
        device,
        model_name=model_name,
        beam_size=beam_size,
        batch_size=batch_size,
        engine=engine,
        language_override=language_override,
        whisper_model=whisper_model,
        pre_align_cleanup=pre_align_cleanup,
    )


def run_pipeline(
    audio_path,
    output_dir,
    file_hash,
    device,
    *,
    model_name="large-v3",
    beam_size=5,
    batch_size=16,
    separator="roformer_2stage",
    engine="whisper",
    lyrics_path=None,
    language_override=None,
    whisper_model=None,
    pre_align_cleanup=None,
    free_gpu_fn=None,
    skip_transcription=False,
    skip_separation=False,
    backing_vocals_in_karaoke=True,
    rmvpe_pitch_enabled=True,
    asr_verify_lyrics=True,
    cancel_event=None,
):
    """Full analysis pipeline: stem separation -> RMVPE pitch -> ASR verify/align -> save."""
    os.makedirs(output_dir, exist_ok=True)

    transcript_path = os.path.join(output_dir, f"{file_hash}_transcript.json")
    pitch_ref_path = os.path.join(output_dir, f"{file_hash}_pitch_ref.json")
    transcript_exists = os.path.isfile(transcript_path)
    if transcript_exists and not skip_transcription:
        progress(100, "Already analyzed, skipping")
        return

    _check_cancelled(cancel_event, "initializing")
    emit_stage_progress(
        "initializing",
        f"Using device: {device}",
        stage_pct=100.0,
        pct=2,
        indeterminate=False,
    )
    models_base = _models_base_dir(output_dir)

    try:
        log_vram("phase:start")
        _check_cancelled(cancel_event, "initializing")
        detected_key = detect_key(audio_path)
        tempo = 1.0

        vocals_path = None
        sep_meta = {"separator_used": separator, "lead_split_used": False}
        if not skip_separation:
            _check_cancelled(cancel_event, "separation")
            vocals_path, sep_meta = separate_and_cache(
                audio_path,
                output_dir,
                file_hash,
                separator,
                device,
                key=detected_key,
                tempo=tempo,
                free_gpu_fn=free_gpu_fn,
                backing_vocals_in_karaoke=backing_vocals_in_karaoke,
                cancel_event=cancel_event,
            )
            log_vram("phase:after_separation")

        pitch_ref = None
        if rmvpe_pitch_enabled and vocals_path and os.path.isfile(vocals_path):
            _check_cancelled(cancel_event, "pitch")
            try:
                pitch_ref = rmvpe_pitch.extract_pitch_reference(
                    vocals_path,
                    device=device,
                    models_dir=models_base,
                    lead_split=bool(sep_meta.get("lead_split_used", False)),
                    separator_used=str(sep_meta.get("separator_used", separator)),
                    model_manager=ModelManager(models_base, cancel_event=cancel_event),
                )
                with open(pitch_ref_path, "w", encoding="utf-8") as pf:
                    json.dump(pitch_ref, pf, ensure_ascii=False)
                if free_gpu_fn:
                    free_gpu_fn()
            except ModelDownloadCancelledError:
                raise
            except Exception as e:
                print(f"[nightingale:LOG] RMVPE pitch extraction skipped: {e}", flush=True)
                pitch_ref = None

        if skip_transcription:
            transcript = {}
            if transcript_exists:
                try:
                    with open(transcript_path, "r", encoding="utf-8") as f:
                        transcript = json.load(f)
                except (OSError, ValueError) as e:
                    print(f"[nightingale:LOG] Failed to read provided transcript: {e}", flush=True)
            transcript["key"] = detected_key
            transcript["tempo"] = normalize_tempo(tempo)
            emit_stage_progress(
            "finalizing",
            "Writing transcript...",
            stage_pct=50.0,
            pct=98,
            indeterminate=False,
        )
            with open(transcript_path, "w", encoding="utf-8") as f:
                json.dump(transcript, f, ensure_ascii=False, indent=2)
            return

        if callable(whisper_model):
            whisper_model = whisper_model()

        _check_cancelled(cancel_event, "lyrics")
        transcript = transcribe_or_align(
            vocals_path,
            audio_path,
            device,
            model_name=model_name,
            beam_size=beam_size,
            batch_size=batch_size,
            engine=engine,
            lyrics_path=lyrics_path,
            language_override=language_override,
            whisper_model=whisper_model,
            pre_align_cleanup=pre_align_cleanup,
            asr_verify_lyrics=asr_verify_lyrics,
            pitch_ref=pitch_ref,
            models_base=models_base,
            cancel_event=cancel_event,
        )
        log_vram("phase:after_transcribe_or_align")

        if pitch_ref is not None:
            try:
                with open(pitch_ref_path, "w", encoding="utf-8") as pf:
                    json.dump(pitch_ref, pf, ensure_ascii=False)
            except OSError as e:
                print(f"[nightingale:LOG] Failed to update pitch reference: {e}", flush=True)

        transcript["key"] = detected_key
        transcript["tempo"] = normalize_tempo(tempo)

        progress(95, "Writing transcript...")
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump(transcript, f, ensure_ascii=False, indent=2)
    finally:
        hard_free_gpu("pipeline_end")
