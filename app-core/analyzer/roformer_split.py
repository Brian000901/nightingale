"""2-stage RoFormer vocal/lead separation and karaoke backing mix construction.

Stage 1 splits the full mix into ``vocals`` and ``instrumental`` via Mel-Band
RoFormer (with Demucs and UVR fallbacks). Stage 2 isolates ``lead`` vocals from
the full mix via BS-RoFormer Karaoke, computes ``backing = vocals - lead``, and
mixes ``instrumental + backing`` into a loudness-normalized, peak-limited
``karaoke.m4a`` track (48 kHz stereo AAC 128 kbps, ``+faststart``).
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from audio import run_ffmpeg
from models import ModelDownloadCancelledError, ModelManager, ModelUnavailableError
from progress_tracker import compute_percent, emit_model_loading, emit_stage_progress

DEFAULT_KARAOKE_SR = 48000
DEFAULT_KARAOKE_BITRATE = "128k"
DEFAULT_PEAK_CEILING = 0.89
DEFAULT_TARGET_RMS_DB = -16.0


@dataclass
class SeparationResult:
    """Outputs and diagnostics from 2-stage RoFormer separation."""

    vocals_path: str
    instrumental_path: str
    lead_path: str | None
    backing_path: str | None
    karaoke_m4a_path: str
    separator_used: str
    lead_split_used: bool
    warnings: list[str] = field(default_factory=list)


def _to_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D audio array into contiguous ``(2, N)`` float32."""
    arr = np.asarray(audio, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0).astype(np.float32, copy=False)

    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    # Normalize layout to (channels, frames).
    if arr.shape[0] == 2:
        stereo = arr
    elif arr.shape[0] == 1:
        stereo = np.repeat(arr, 2, axis=0)
    elif arr.shape[1] == 2 and arr.shape[0] > 2:
        stereo = arr.T
    elif arr.shape[1] == 1 and arr.shape[0] > 2:
        stereo = np.repeat(arr.T, 2, axis=0)
    else:
        # Multi-channel (channels, frames) or (frames, channels): take first 2 channels.
        if arr.shape[0] < arr.shape[1]:
            stereo = arr[:2, :]
        else:
            stereo = arr[:, :2].T

    return np.ascontiguousarray(stereo, dtype=np.float32)


def _resample_stereo(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample ``(2, N)`` float32 audio from ``src_sr`` to ``dst_sr``."""
    if src_sr == dst_sr or audio.shape[1] == 0:
        return audio.astype(np.float32, copy=False)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got {src_sr} -> {dst_sr}")
    gcd = math.gcd(int(dst_sr), int(src_sr))
    up = int(dst_sr) // gcd
    down = int(src_sr) // gcd
    resampled = resample_poly(audio.astype(np.float64), up, down, axis=-1)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a WAV file as ``(2, N)`` float32 using soundfile or scipy fallback."""
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return _to_stereo_f32(data.T), int(sr)
    except ImportError:
        pass

    sr, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            f32 = (data.astype(np.float32) - 128.0) / 128.0
        else:
            info = np.iinfo(data.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            f32 = data.astype(np.float32) / scale
    else:
        f32 = data.astype(np.float32)

    if f32.ndim == 2:
        # scipy wavfile returns (frames, channels)
        f32 = f32.T
    return _to_stereo_f32(f32), int(sr)


def _write_wav_pcm16(path: str, audio: np.ndarray, sr: int) -> None:
    """Write ``(2, N)`` float32 audio to a 16-bit PCM WAV file."""
    stereo = _to_stereo_f32(audio)
    clipped = np.clip(stereo, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(path, clipped.T, int(sr), subtype="PCM_16")
        return
    except ImportError:
        pass

    pcm16 = np.round(clipped.T * 32767.0).astype(np.int16)
    wavfile.write(path, int(sr), pcm16)


def align_audio_pair(
    a: np.ndarray,
    sr_a: int,
    b: np.ndarray,
    sr_b: int,
    target_sr: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align two audio arrays to matching sample rate, stereo ``(2, N)``, and length.

    Uses ``scipy.signal.resample_poly`` for sample-rate conversion and pads the
    shorter signal with trailing zeros so both arrays have identical shape.
    """
    out_sr = int(target_sr) if target_sr is not None else max(int(sr_a), int(sr_b))
    a_stereo = _resample_stereo(_to_stereo_f32(a), int(sr_a), out_sr)
    b_stereo = _resample_stereo(_to_stereo_f32(b), int(sr_b), out_sr)

    max_len = max(a_stereo.shape[1], b_stereo.shape[1])
    if a_stereo.shape[1] < max_len:
        a_stereo = np.pad(a_stereo, ((0, 0), (0, max_len - a_stereo.shape[1])), mode="constant")
    if b_stereo.shape[1] < max_len:
        b_stereo = np.pad(b_stereo, ((0, 0), (0, max_len - b_stereo.shape[1])), mode="constant")

    return (
        np.ascontiguousarray(a_stereo, dtype=np.float32),
        np.ascontiguousarray(b_stereo, dtype=np.float32),
        out_sr,
    )


def compute_backing_stem(vocals: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """Compute ``backing = vocals - lead`` with shape/length alignment and safe clipping."""
    v = _to_stereo_f32(vocals)
    l = _to_stereo_f32(lead)
    max_len = max(v.shape[1], l.shape[1])
    if v.shape[1] < max_len:
        v = np.pad(v, ((0, 0), (0, max_len - v.shape[1])), mode="constant")
    if l.shape[1] < max_len:
        l = np.pad(l, ((0, 0), (0, max_len - l.shape[1])), mode="constant")

    backing = v.astype(np.float64) - l.astype(np.float64)
    backing = np.nan_to_num(backing, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(backing, -1.0, 1.0).astype(np.float32)


def mix_karaoke_track(
    instrumental: np.ndarray,
    backing: np.ndarray | None,
    sr: int,
    *,
    peak_ceiling: float = DEFAULT_PEAK_CEILING,
    target_rms_db: float = DEFAULT_TARGET_RMS_DB,
) -> np.ndarray:
    """Mix ``instrumental + backing``, normalize toward ``target_rms_db``, and limit peaks.

    Guarantees output is ``(2, N)`` float32, finite (no NaN/Inf), and bounded by
    ``abs(x) <= peak_ceiling`` (never clipping above 1.0).
    """
    _ = sr  # Retained in signature for future perceptual/LUFS weighting.
    inst = _to_stereo_f32(instrumental)

    if backing is not None:
        back = _to_stereo_f32(backing)
        max_len = max(inst.shape[1], back.shape[1])
        if inst.shape[1] < max_len:
            inst = np.pad(inst, ((0, 0), (0, max_len - inst.shape[1])), mode="constant")
        if back.shape[1] < max_len:
            back = np.pad(back, ((0, 0), (0, max_len - back.shape[1])), mode="constant")
        mix = inst.astype(np.float64) + back.astype(np.float64)
    else:
        mix = inst.astype(np.float64)

    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    if mix.size == 0:
        return np.zeros((2, 0), dtype=np.float32)

    ceiling = float(min(max(peak_ceiling, 1e-4), 1.0))
    rms = float(np.sqrt(np.mean(mix ** 2)))
    if rms > 1e-8:
        target_rms = 10.0 ** (float(target_rms_db) / 20.0)
        gain = min(target_rms / rms, 10.0)
        mix = mix * gain

    peak = float(np.max(np.abs(mix)))
    if peak > ceiling and peak > 0.0:
        mix = mix * (ceiling / peak)

    mix = np.clip(mix, -ceiling, ceiling)
    return np.ascontiguousarray(mix, dtype=np.float32)


def encode_karaoke_m4a(
    instrumental_path: str,
    backing_path: str | None,
    out_m4a: str,
    *,
    sr: int = DEFAULT_KARAOKE_SR,
    bitrate: str = DEFAULT_KARAOKE_BITRATE,
) -> str:
    """Mix instrumental (+ optional backing) and encode 48 kHz stereo AAC ``karaoke.m4a``."""
    inst, sr_inst = _read_wav(instrumental_path)
    if backing_path is not None and os.path.isfile(backing_path):
        back, sr_back = _read_wav(backing_path)
        inst_aligned, back_aligned, out_sr = align_audio_pair(
            inst, sr_inst, back, sr_back, target_sr=sr
        )
    else:
        inst_aligned = _resample_stereo(inst, sr_inst, sr)
        back_aligned = None
        out_sr = sr

    mixed = mix_karaoke_track(inst_aligned, back_aligned, out_sr)

    out_dir = os.path.dirname(os.path.abspath(out_m4a))
    os.makedirs(out_dir, exist_ok=True)
    tmp_fd, tmp_wav = tempfile.mkstemp(prefix="karaoke_mix_", suffix=".wav", dir=out_dir)
    os.close(tmp_fd)
    try:
        _write_wav_pcm16(tmp_wav, mixed, out_sr)
        run_ffmpeg(
            [
                "-y",
                "-i",
                tmp_wav,
                "-ar",
                str(out_sr),
                "-ac",
                "2",
                "-c:a",
                "aac",
                "-b:a",
                bitrate,
                "-movflags",
                "+faststart",
                out_m4a,
            ],
            "Karaoke M4A encode",
        )
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.unlink(tmp_wav)
            except OSError:
                pass

    return out_m4a


def _resolve_stem_output(output_files: list[str], work_dir: str, tag: str) -> str | None:
    tag_lower = tag.lower()
    for path in output_files:
        full = path if os.path.isabs(path) else os.path.join(work_dir, path)
        if os.path.isfile(full) and tag_lower in os.path.basename(full).lower():
            return full
    return None


def _run_melband_roformer(
    audio_path: str,
    work_dir: str,
    model_manager: ModelManager,
    device: str,
) -> tuple[str, str]:
    """Run Stage 1 Mel-Band RoFormer separation using ``audio_separator``."""
    _ = device
    model_dir = model_manager.ensure_model("melband_roformer", stage="separation")
    spec = model_manager.get_spec("melband_roformer")
    emit_model_loading(spec.id, spec.name, stage="separation")
    from audio_separator.separator import Separator

    stage1_dir = os.path.join(work_dir, "stage1_melband")
    os.makedirs(stage1_dir, exist_ok=True)
    separator = Separator(
        model_file_dir=str(model_dir),
        output_dir=stage1_dir,
        output_format="WAV",
    )
    separator.load_model("MelBandRoformer.ckpt")
    emit_stage_progress(
        "separation",
        f"Separating vocals/instrumental ({spec.name})...",
        stage_pct=None,
        indeterminate=True,
        substage="processing",
        model_id=spec.id,
        model_name=spec.name,
    )
    outputs = separator.separate(audio_path)

    vocals = _resolve_stem_output(outputs, stage1_dir, "vocals")
    instrumental = _resolve_stem_output(outputs, stage1_dir, "instrumental")
    if not vocals or not instrumental:
        raise RuntimeError(f"Mel-Band RoFormer did not emit vocals/instrumental: {outputs}")
    return vocals, instrumental


def _run_bs_roformer_karaoke(
    audio_path: str,
    work_dir: str,
    model_manager: ModelManager,
    device: str,
) -> str:
    """Run Stage 2 BS-RoFormer Karaoke on full mix to isolate lead vocals."""
    _ = device
    model_dir = model_manager.ensure_model("bs_roformer_karaoke", stage="separation")
    spec = model_manager.get_spec("bs_roformer_karaoke")
    emit_model_loading(spec.id, spec.name, stage="separation")
    from audio_separator.separator import Separator

    stage2_dir = os.path.join(work_dir, "stage2_bsroformer")
    os.makedirs(stage2_dir, exist_ok=True)
    separator = Separator(
        model_file_dir=str(model_dir),
        output_dir=stage2_dir,
        output_format="WAV",
    )
    separator.load_model("bs_roformer_karaoke_frazer_becruily.ckpt")
    emit_stage_progress(
        "separation",
        f"Isolating lead vocals ({spec.name})...",
        stage_pct=None,
        indeterminate=True,
        substage="processing",
        model_id=spec.id,
        model_name=spec.name,
    )
    outputs = separator.separate(audio_path)

    lead = _resolve_stem_output(outputs, stage2_dir, "vocals") or _resolve_stem_output(
        outputs, stage2_dir, "lead"
    )
    if not lead:
        raise RuntimeError(f"BS-RoFormer Karaoke did not emit a lead stem: {outputs}")
    return lead


def separate_roformer_2stage(
    audio_path: str,
    work_dir: str,
    models_dir: str | Path,
    device: str = "cpu",
    *,
    enable_lead_split: bool = True,
    model_manager: ModelManager | None = None,
    stage1_fn: Callable[[str, str, str | Path, str], tuple[str, str]] | None = None,
    stage2_fn: Callable[[str, str, str | Path, str], str] | None = None,
    demucs_fn: Callable[[str, str, str], tuple[str, str]] | None = None,
    uvr_fn: Callable[[str, str, str | Path], tuple[str, str]] | None = None,
) -> SeparationResult:
    """Execute 2-stage vocal/lead separation with deterministic fallbacks.

    Stage 1 fallback order:
      1. Mel-Band RoFormer (``melband_roformer``)
      2. Demucs (``htdemucs``)
      3. UVR (``stems.separate_stems_uvr``)

    Stage 2 (when ``enable_lead_split=True``):
      Runs BS-RoFormer Karaoke on the full mix (``audio_path``) to isolate lead
      vocals, computes ``backing = vocals - lead``, and builds ``karaoke.m4a``
      from ``instrumental + backing``. If Stage 2 fails or is unavailable,
      Stage 1 stems are preserved intact and ``karaoke.m4a`` is built from
      ``instrumental``.
    """
    os.makedirs(work_dir, exist_ok=True)
    mgr = model_manager if model_manager is not None else ModelManager(models_dir)
    warnings: list[str] = []

    # --- Stage 1: Vocal / Instrumental separation ---
    stage1_vocals: str | None = None
    instrumental_path: str | None = None
    separator_used = ""
    stage1_errors: list[str] = []

    # 1a. Mel-Band RoFormer
    try:
        if stage1_fn is not None:
            stage1_vocals, instrumental_path = stage1_fn(audio_path, work_dir, models_dir, device)
        else:
            stage1_vocals, instrumental_path = _run_melband_roformer(
                audio_path, work_dir, mgr, device
            )
        separator_used = "melband_roformer"
    except ModelDownloadCancelledError:
        raise
    except (ImportError, ModelUnavailableError, Exception) as exc:
        msg = f"Mel-Band RoFormer unavailable ({exc}); trying Demucs fallback."
        warnings.append(msg)
        stage1_errors.append(f"melband_roformer: {exc}")

    # 1b. Demucs fallback
    if stage1_vocals is None or instrumental_path is None:
        try:
            if demucs_fn is not None:
                stage1_vocals, instrumental_path = demucs_fn(audio_path, work_dir, device)
            else:
                from stems import separate_stems

                stage1_vocals, instrumental_path = separate_stems(audio_path, work_dir, device)
            separator_used = "demucs"
        except (ImportError, Exception) as exc:
            msg = f"Demucs fallback failed ({exc}); trying UVR fallback."
            warnings.append(msg)
            stage1_errors.append(f"demucs: {exc}")

    # 1c. UVR fallback
    if stage1_vocals is None or instrumental_path is None:
        try:
            if uvr_fn is not None:
                stage1_vocals, instrumental_path = uvr_fn(audio_path, work_dir, models_dir)
            else:
                from stems import separate_stems_uvr

                stage1_vocals, instrumental_path = separate_stems_uvr(
                    audio_path, work_dir, str(models_dir)
                )
            separator_used = "uvr"
        except (ImportError, Exception) as exc:
            stage1_errors.append(f"uvr: {exc}")
            raise RuntimeError(
                "All Stage 1 stem separators failed: " + "; ".join(stage1_errors)
            ) from exc

    # --- Stage 2: Lead / Backing split (optional, never destroys Stage 1) ---
    lead_path: str | None = None
    backing_path: str | None = None
    lead_split_used = False
    final_vocals_path = stage1_vocals

    if enable_lead_split:
        try:
            if stage2_fn is not None:
                candidate_lead = stage2_fn(audio_path, work_dir, models_dir, device)
            else:
                candidate_lead = _run_bs_roformer_karaoke(audio_path, work_dir, mgr, device)

            vocals_audio, sr_v = _read_wav(stage1_vocals)
            lead_audio, sr_l = _read_wav(candidate_lead)
            v_aligned, l_aligned, aligned_sr = align_audio_pair(vocals_audio, sr_v, lead_audio, sr_l)
            backing_audio = compute_backing_stem(v_aligned, l_aligned)

            candidate_backing = os.path.join(work_dir, "backing.wav")
            _write_wav_pcm16(candidate_backing, backing_audio, aligned_sr)

            lead_path = candidate_lead
            backing_path = candidate_backing
            final_vocals_path = candidate_lead
            lead_split_used = True
            separator_used = f"{separator_used}+bs_roformer_karaoke"
        except ModelDownloadCancelledError:
            raise
        except (ImportError, ModelUnavailableError, Exception) as exc:
            warnings.append(
                f"Stage 2 BS-RoFormer lead split failed ({exc}); preserving Stage 1 stems."
            )
            lead_path = None
            backing_path = None
            lead_split_used = False
            final_vocals_path = stage1_vocals

    total_steps = 3 if enable_lead_split else 2
    emit_stage_progress(
        "separation",
        "Encoding karaoke mix...",
        stage_pct=compute_percent(total_steps - 1, total_steps),
        indeterminate=False,
        items_done=total_steps - 1,
        items_total=total_steps,
        substage="processing",
    )
    karaoke_m4a_path = os.path.join(work_dir, "karaoke.m4a")
    encode_karaoke_m4a(instrumental_path, backing_path, karaoke_m4a_path)
    emit_stage_progress(
        "separation",
        "Stem separation complete",
        stage_status="completed",
        stage_pct=100.0,
        indeterminate=False,
        items_done=total_steps,
        items_total=total_steps,
        substage="processing",
    )

    return SeparationResult(
        vocals_path=final_vocals_path,
        instrumental_path=instrumental_path,
        lead_path=lead_path,
        backing_path=backing_path,
        karaoke_m4a_path=karaoke_m4a_path,
        separator_used=separator_used,
        lead_split_used=lead_split_used,
        warnings=warnings,
    )
