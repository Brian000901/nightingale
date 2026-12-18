"""50 Hz RMVPE pitch extraction, loudness gating, F0 cleaning, and note slicing.

All DSP helpers (``hz_to_midi``, ``midi_to_hz``, ``gate_by_loudness``,
``clean_f0``, ``downsample_to_50hz``, ``slice_pitch_runs``) are pure NumPy/SciPy
and run cleanly even when PyTorch is not installed. When RMVPE weights or torch
are unavailable, ``extract_f0_100hz`` degrades gracefully to a pure-NumPy
autocorrelation pitch estimator flagged as ``"autocorr_fallback"``.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from audio import run_ffmpeg
from models import ModelDownloadCancelledError, ModelManager, ModelUnavailableError
from progress_tracker import compute_percent, emit_model_loading, emit_stage_progress

INTERNAL_HZ = 100
CURVE_HZ = 50
FRAME_MS = 20.0
RMS_GATE_DB = 30.0
MIN_MIDI = 33.0
MAX_MIDI = 96.0

SAMPLE_RATE = 16000
HOP_SAMPLES = SAMPLE_RATE // INTERNAL_HZ  # 160 samples = 10 ms at 16 kHz

MIN_VOICED_RATIO = 0.15
MIN_REFERENCE_NOTES = 30


def hz_to_midi(hz: np.ndarray | float) -> np.ndarray:
    """Convert frequency in Hz to fractional MIDI note numbers (0.0 for <= 0)."""
    arr = np.asarray(hz, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = 69.0 + 12.0 * np.log2(arr[valid] / 440.0)
    return out


def midi_to_hz(midi: np.ndarray | float) -> np.ndarray:
    """Convert MIDI note numbers to frequency in Hz (0.0 for <= 0)."""
    arr = np.asarray(midi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = 440.0 * (2.0 ** ((arr[valid] - 69.0) / 12.0))
    return out


def gate_by_loudness(
    f0_hz: np.ndarray,
    audio_16k: np.ndarray,
    hop_samples: int = HOP_SAMPLES,
    gate_db: float = RMS_GATE_DB,
) -> tuple[np.ndarray, float, float]:
    """Mute frames more than ``gate_db`` dB below the voiced median RMS.

    Returns ``(gated_f0, level_db, floor_db)``.
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).copy()
    audio = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    n_frames = len(f0)
    if n_frames == 0:
        return f0, -100.0, -100.0

    win_samples = max(int(hop_samples) * 2, 320)
    half_win = win_samples // 2
    n_audio = len(audio)
    rms = np.zeros(n_frames, dtype=np.float64)

    for idx in range(n_frames):
        center = idx * hop_samples + hop_samples // 2
        start = max(0, center - half_win)
        end = min(n_audio, center + half_win)
        if end > start:
            seg = audio[start:end]
            rms[idx] = float(np.sqrt(np.mean(seg * seg)))

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    floor_db = float(np.percentile(rms_db, 25))
    voiced = np.isfinite(f0) & (f0 > 0.0)

    if np.any(voiced):
        level_db = float(np.median(rms_db[voiced]))
        threshold_db = level_db - float(gate_db)
        f0[rms_db < threshold_db] = 0.0
    else:
        level_db = float(np.median(rms_db))

    return f0, round(level_db, 2), round(floor_db, 2)


def clean_f0(
    f0_hz: np.ndarray,
    *,
    hop_s: float = 0.01,
    max_bridge_s: float = 0.04,
    octave_window_s: float = 0.5,
    median_frames: int = 5,
) -> np.ndarray:
    """Clean a 100 Hz F0 contour without inventing pitch in unvoiced regions.

    1. Bridges ONLY internal unvoiced gaps ``<= max_bridge_s`` (40 ms) via
       log-linear interpolation. Longer gaps and leading/trailing silence stay
       strictly 0.0.
    2. Folds +/-12 and +/-24 semitone octave jumps within 3 semitones of the
       running voiced median over ``octave_window_s``.
    3. Applies a ``median_frames``-wide median spike filter strictly over
       voiced frames (unvoiced frames remain 0.0).
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).copy()
    f0[~np.isfinite(f0) | (f0 <= 0.0)] = 0.0
    n = len(f0)
    if n == 0:
        return f0

    # 1. Bridge short internal unvoiced gaps <= max_bridge_s via log-linear interp.
    max_gap = max(0, int(round(max_bridge_s / hop_s)))
    if max_gap > 0:
        i = 0
        while i < n:
            if f0[i] == 0.0:
                start = i
                while i < n and f0[i] == 0.0:
                    i += 1
                end = i
                gap_len = end - start
                if start > 0 and end < n and gap_len <= max_gap:
                    log_left = math.log(f0[start - 1])
                    log_right = math.log(f0[end])
                    interp = np.linspace(log_left, log_right, gap_len + 2)[1:-1]
                    f0[start:end] = np.exp(interp)
            else:
                i += 1

    # 2. Fold +/-12 and +/-24 semitone octave jumps toward local voiced median.
    voiced_mask = f0 > 0.0
    if np.any(voiced_mask):
        midi = hz_to_midi(f0)
        folded_midi = midi.copy()
        half_oct = max(1, int(round((octave_window_s / hop_s) / 2.0)))
        for idx in np.flatnonzero(voiced_mask):
            lo = max(0, idx - half_oct)
            hi = min(n, idx + half_oct + 1)
            local = midi[lo:hi]
            local_voiced = local[local > 0.0]
            if len(local_voiced) < 3:
                continue
            med = float(np.median(local_voiced))
            cur = float(midi[idx])
            best = cur
            best_err = abs(cur - med)
            for shift in (-24.0, -12.0, 12.0, 24.0):
                cand = cur + shift
                err = abs(cand - med)
                if err <= 3.0 and err < best_err - 6.0:
                    best = cand
                    best_err = err
            folded_midi[idx] = best
        f0[voiced_mask] = midi_to_hz(folded_midi[voiced_mask])

    # 3. Median spike filter strictly over voiced frames (never touches unvoiced).
    if median_frames > 1:
        half_med = median_frames // 2
        filtered = f0.copy()
        for idx in np.flatnonzero(f0 > 0.0):
            lo = max(0, idx - half_med)
            hi = min(n, idx + half_med + 1)
            window_vals = f0[lo:hi]
            voiced_vals = window_vals[window_vals > 0.0]
            if len(voiced_vals) >= 3:
                filtered[idx] = float(np.median(voiced_vals))
        filtered[f0 == 0.0] = 0.0
        f0 = filtered

    return f0


def downsample_to_50hz(
    f0_100hz: np.ndarray,
    confidence_100hz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Downsample 100 Hz F0 array 2:1 to 50 Hz (20 ms frames) MIDI curve."""
    f0 = np.asarray(f0_100hz, dtype=np.float64)
    conf = (
        np.asarray(confidence_100hz, dtype=np.float64)
        if confidence_100hz is not None
        else None
    )

    n = len(f0)
    timestamps: list[float] = []
    midi_out: list[float | None] = []
    voiced_out: list[bool] = []
    conf_out: list[float] = []

    frame_s = FRAME_MS / 1000.0
    out_idx = 0
    for idx in range(0, n, 2):
        pair = f0[idx : idx + 2]
        valid = pair[np.isfinite(pair) & (pair > 0.0)]
        timestamps.append(round(out_idx * frame_s, 4))

        if len(valid) > 0:
            midi_val = float(np.mean(hz_to_midi(valid)))
            if MIN_MIDI <= midi_val <= MAX_MIDI:
                midi_out.append(round(midi_val, 2))
                voiced_out.append(True)
                is_voiced = True
            else:
                midi_out.append(None)
                voiced_out.append(False)
                is_voiced = False
        else:
            midi_out.append(None)
            voiced_out.append(False)
            is_voiced = False

        if conf is not None and idx < len(conf):
            c_pair = conf[idx : idx + 2]
            c_val = float(np.mean(np.nan_to_num(c_pair, nan=0.0)))
            conf_out.append(round(float(np.clip(c_val, 0.0, 1.0)), 4))
        else:
            conf_out.append(1.0 if is_voiced else 0.0)

        out_idx += 1

    return {
        "hz": CURVE_HZ,
        "frame_ms": FRAME_MS,
        "start": 0.0,
        "timestamps": timestamps,
        "midi": midi_out,
        "voiced": voiced_out,
        "confidence": conf_out,
    }


def slice_pitch_runs(
    midi_50hz: list[float | None],
    *,
    hz: int = CURVE_HZ,
) -> list[dict[str, Any]]:
    """Slice a 50 Hz MIDI curve into fallback pitch-only notes (``pitch-runs-1``).

    Parameters:
      - 0.10 s median smoothing over voiced frames
      - 0.65-semitone / 60 ms pitch-change split
      - 120 ms short gap bridging
      - 80 ms minimum / 4.0 s maximum note duration
    """
    n = len(midi_50hz)
    if n == 0:
        return []

    arr = np.array(
        [np.nan if (v is None or not np.isfinite(v)) else float(v) for v in midi_50hz],
        dtype=np.float64,
    )

    smooth_frames = max(1, int(round(0.10 * hz)))
    split_semitones = 0.65
    split_hold_frames = max(1, int(round(0.06 * hz)))
    bridge_frames = max(0, int(round(0.12 * hz)))
    min_frames = max(1, int(round(0.08 * hz)))
    max_frames = max(min_frames, int(round(4.0 * hz)))

    # 1. Bridge short unvoiced gaps <= 120 ms when neighboring pitch is close.
    bridged = arr.copy()
    if bridge_frames > 0:
        i = 0
        while i < n:
            if np.isnan(bridged[i]):
                start = i
                while i < n and np.isnan(bridged[i]):
                    i += 1
                end = i
                gap_len = end - start
                if start > 0 and end < n and gap_len <= bridge_frames:
                    if abs(bridged[end] - bridged[start - 1]) < split_semitones:
                        bridged[start:end] = np.linspace(
                            bridged[start - 1], bridged[end], gap_len + 2
                        )[1:-1]
            else:
                i += 1

    # 2. Smooth strictly over voiced frames (0.10 s window).
    smoothed = bridged.copy()
    half_smooth = smooth_frames // 2
    for idx in range(n):
        if np.isnan(bridged[idx]):
            continue
        lo = max(0, idx - half_smooth)
        hi = min(n, idx + half_smooth + 1)
        win = bridged[lo:hi]
        valid = win[~np.isnan(win)]
        if len(valid) > 0:
            smoothed[idx] = float(np.median(valid))

    # 3. Extract contiguous voiced runs and split on >= 0.65 st sustained >= 60 ms.
    raw_runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if np.isnan(smoothed[i]):
            i += 1
            continue
        run_start = i
        while i < n and not np.isnan(smoothed[i]):
            i += 1
        run_end = i

        seg_start = run_start
        cur = run_start + 1
        while cur < run_end:
            ref_midi = float(np.median(smoothed[seg_start:cur]))
            if abs(smoothed[cur] - ref_midi) >= split_semitones:
                hold_end = min(run_end, cur + split_hold_frames)
                if (hold_end - cur) >= split_hold_frames and np.all(
                    np.abs(smoothed[cur:hold_end] - ref_midi) >= split_semitones
                ):
                    raw_runs.append((seg_start, cur))
                    seg_start = cur
                    cur += 1
                    continue
            cur += 1
        raw_runs.append((seg_start, run_end))

    # 4. Enforce max duration (4.0 s) and min duration (80 ms).
    notes: list[dict[str, Any]] = []
    for seg_start, seg_end in raw_runs:
        pos = seg_start
        while pos < seg_end:
            chunk_end = min(seg_end, pos + max_frames)
            if (chunk_end - pos) >= min_frames:
                seg_vals = smoothed[pos:chunk_end]
                valid = seg_vals[~np.isnan(seg_vals)]
                if len(valid) > 0:
                    notes.append(
                        {
                            "start": round(pos / hz, 3),
                            "end": round(chunk_end / hz, 3),
                            "midi": round(float(np.median(valid)), 2),
                            "source": "pitch-runs-1",
                        }
                    )
            pos = chunk_end

    return notes


def _autocorr_f0_100hz(audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy normalized autocorrelation F0 estimator at 100 Hz (16 kHz input)."""
    audio = np.asarray(audio_16k, dtype=np.float64).reshape(-1)
    n_samples = len(audio)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    n_frames = max(1, int(math.ceil(n_samples / HOP_SAMPLES)))
    win_len = 1024
    half_win = win_len // 2
    min_hz = float(midi_to_hz(MIN_MIDI))
    max_hz = min(float(midi_to_hz(MAX_MIDI)), 1600.0)
    min_lag = max(2, int(math.floor(SAMPLE_RATE / max_hz)))
    max_lag = min(win_len // 2 - 1, int(math.ceil(SAMPLE_RATE / min_hz)))

    f0 = np.zeros(n_frames, dtype=np.float64)
    conf = np.zeros(n_frames, dtype=np.float64)

    padded = np.pad(audio, (half_win, half_win), mode="constant")
    fft_size = 1 << (win_len * 2 - 1).bit_length()

    for idx in range(n_frames):
        center = idx * HOP_SAMPLES + HOP_SAMPLES // 2 + half_win
        frame = padded[center - half_win : center + half_win]
        frame = frame - np.mean(frame)
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 1e-4:
            continue

        # Normalized autocorrelation via FFT.
        spec = np.fft.rfft(frame, n=fft_size)
        acf = np.fft.irfft(spec * np.conj(spec), n=fft_size)[: max_lag + 2]
        if acf[0] <= 1e-12:
            continue
        nacf = acf / acf[0]

        search = nacf[min_lag : max_lag + 1]
        if len(search) < 3:
            continue

        # Find local maxima above clarity threshold; prefer the earliest strong peak
        # to avoid sub-harmonic (octave-down) errors.
        peaks = []
        for k in range(1, len(search) - 1):
            if search[k] > search[k - 1] and search[k] >= search[k + 1]:
                peaks.append((k + min_lag, float(search[k])))

        if not peaks:
            continue

        max_peak_val = max(val for _, val in peaks)
        if max_peak_val < 0.55:
            continue

        chosen_lag = peaks[0][0]
        chosen_val = peaks[0][1]
        for lag, val in peaks:
            if val >= 0.85 * max_peak_val:
                chosen_lag = lag
                chosen_val = val
                break

        # Parabolic interpolation around chosen_lag for sub-sample precision.
        if 0 < chosen_lag < len(nacf) - 1:
            y0, y1, y2 = nacf[chosen_lag - 1], nacf[chosen_lag], nacf[chosen_lag + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            refined_lag = chosen_lag + float(np.clip(delta, -0.5, 0.5))
        else:
            refined_lag = float(chosen_lag)

        if refined_lag > 0.0:
            freq = SAMPLE_RATE / refined_lag
            midi_val = float(hz_to_midi(freq))
            if MIN_MIDI <= midi_val <= MAX_MIDI:
                f0[idx] = freq
                conf[idx] = float(np.clip(chosen_val, 0.0, 1.0))

    return f0, conf


def _run_rmvpe_torch(
    audio_16k: np.ndarray,
    ckpt_path: Path,
    device: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run RMVPE checkpoint via PyTorch with automatic CPU fallback on CUDA/MPS OOM."""
    import torch

    def _infer_on(target_device: str) -> tuple[np.ndarray, np.ndarray]:
        model = torch.jit.load(str(ckpt_path), map_location=target_device)
        model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.asarray(audio_16k, dtype=np.float32)).to(target_device)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            out = model(tensor)
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                f0_t, conf_t = out[0], out[1]
                return (
                    f0_t.detach().cpu().numpy().reshape(-1).astype(np.float64),
                    conf_t.detach().cpu().numpy().reshape(-1).astype(np.float64),
                )
            f0_arr = out.detach().cpu().numpy().reshape(-1).astype(np.float64)
            conf_arr = (f0_arr > 0.0).astype(np.float64)
            return f0_arr, conf_arr

    requested = device or "cpu"
    try:
        f0, conf = _infer_on(requested)
        return f0, conf, requested
    except RuntimeError:
        if requested != "cpu":
            f0, conf = _infer_on("cpu")
            return f0, conf, "cpu"
        raise


def extract_f0_100hz(
    audio_16k: np.ndarray,
    device: str = "cpu",
    *,
    model_manager: ModelManager | None = None,
    rmvpe_fn: Callable[..., Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract 100 Hz F0 and confidence from 16 kHz mono audio.

    Uses an injected ``rmvpe_fn`` when provided, else attempts PyTorch RMVPE
    with ``rmvpe.pt`` (falling back to CPU on GPU OOM/error), and degrades
    cleanly to ``_autocorr_f0_100hz`` (``"autocorr_fallback"``) when RMVPE is
    unavailable.
    """
    audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)

    if rmvpe_fn is not None:
        res = rmvpe_fn(audio, device)
        if isinstance(res, tuple):
            if len(res) == 3:
                f0, conf, used_dev = res
                return (
                    np.asarray(f0, dtype=np.float64),
                    np.asarray(conf, dtype=np.float64),
                    str(used_dev),
                )
            if len(res) == 2:
                f0, conf = res
                return (
                    np.asarray(f0, dtype=np.float64),
                    np.asarray(conf, dtype=np.float64),
                    device,
                )
        f0_arr = np.asarray(res, dtype=np.float64)
        return f0_arr, (f0_arr > 0.0).astype(np.float64), device

    try:
        if model_manager is not None:
            model_dir = model_manager.ensure_model("rmvpe", stage="pitch")
            spec = model_manager.get_spec("rmvpe")
            ckpt_path = model_dir / "rmvpe.pt"
            if ckpt_path.is_file():
                emit_model_loading(spec.id, spec.name, stage="pitch")
                return _run_rmvpe_torch(audio, ckpt_path, device)
    except ModelDownloadCancelledError:
        raise
    except (ImportError, ModelUnavailableError, Exception):
        pass

    f0_fb, conf_fb = _autocorr_f0_100hz(audio)
    return f0_fb, conf_fb, "autocorr_fallback"


def _load_audio_16k_mono(audio_path: str) -> np.ndarray:
    """Decode an audio file into 16 kHz mono float32 PCM."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        try:
            import soundfile as sf

            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = np.mean(data, axis=1, dtype=np.float32)
        except ImportError:
            sr, data = wavfile.read(str(path))
            if np.issubdtype(data.dtype, np.integer):
                if data.dtype == np.uint8:
                    f32 = (data.astype(np.float32) - 128.0) / 128.0
                else:
                    info = np.iinfo(data.dtype)
                    f32 = data.astype(np.float32) / float(max(abs(info.min), abs(info.max)))
            else:
                f32 = data.astype(np.float32)
            mono = np.mean(f32, axis=1, dtype=np.float32) if f32.ndim == 2 else f32

        if int(sr) != SAMPLE_RATE and len(mono) > 0:
            gcd = math.gcd(SAMPLE_RATE, int(sr))
            mono = resample_poly(
                mono.astype(np.float64), SAMPLE_RATE // gcd, int(sr) // gcd
            ).astype(np.float32)
        return np.ascontiguousarray(mono, dtype=np.float32)

    tmp_fd, tmp_wav = tempfile.mkstemp(prefix="voice_16k_", suffix=".wav")
    os.close(tmp_fd)
    try:
        run_ffmpeg(
            ["-y", "-i", str(path), "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "wav", tmp_wav],
            "Voice 16kHz decode",
        )
        return _load_audio_16k_mono(tmp_wav)
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.unlink(tmp_wav)
            except OSError:
                pass


def extract_pitch_reference(
    lead_audio_path: str,
    *,
    device: str = "cpu",
    models_dir: str | None = None,
    lead_split: bool = True,
    separator_used: str = "roformer_2stage",
    rmvpe_fn: Callable[..., Any] | None = None,
    model_manager: ModelManager | None = None,
) -> dict[str, Any]:
    """Extract the ``nightingale.pitch.reference`` v1 JSON payload from a lead stem."""
    emit_stage_progress(
        "pitch",
        "Decoding vocals for pitch extraction...",
        stage_pct=0.0,
        indeterminate=False,
        items_done=0,
        items_total=5,
        substage="processing",
    )
    audio_16k = _load_audio_16k_mono(lead_audio_path)
    duration_s = round(len(audio_16k) / float(SAMPLE_RATE), 3)
    mgr = model_manager if model_manager is not None else (ModelManager(models_dir) if models_dir is not None else None)

    emit_stage_progress(
        "pitch",
        "Running 100 Hz F0 pitch inference...",
        stage_pct=20.0,
        indeterminate=False,
        items_done=1,
        items_total=5,
        substage="processing",
    )
    f0_raw, conf_raw, backend = extract_f0_100hz(
        audio_16k, device=device, model_manager=mgr, rmvpe_fn=rmvpe_fn
    )
    emit_stage_progress(
        "pitch",
        "Applying loudness gate to pitch contour...",
        stage_pct=40.0,
        indeterminate=False,
        items_done=2,
        items_total=5,
        substage="processing",
    )
    f0_gated, level_db, floor_db = gate_by_loudness(f0_raw, audio_16k)
    emit_stage_progress(
        "pitch",
        "Cleaning octave jumps and pitch spikes...",
        stage_pct=60.0,
        indeterminate=False,
        items_done=3,
        items_total=5,
        substage="processing",
    )
    f0_clean = clean_f0(f0_gated)
    emit_stage_progress(
        "pitch",
        "Downsampling pitch reference to 50 Hz...",
        stage_pct=80.0,
        indeterminate=False,
        items_done=4,
        items_total=5,
        substage="processing",
    )
    pitch = downsample_to_50hz(f0_clean, conf_raw)
    emit_stage_progress(
        "pitch",
        "Pitch extraction complete",
        stage_status="completed",
        stage_pct=100.0,
        indeterminate=False,
        items_done=5,
        items_total=5,
        substage="processing",
    )
    emit_stage_progress(
        "scoring",
        "Slicing pitch reference notes for scoring...",
        stage_pct=0.0,
        indeterminate=False,
        items_done=0,
        items_total=2,
        substage="processing",
    )
    notes = slice_pitch_runs(pitch["midi"], hz=CURVE_HZ)
    emit_stage_progress(
        "scoring",
        f"Prepared {len(notes)} pitch scoring notes",
        stage_pct=50.0,
        indeterminate=False,
        items_done=1,
        items_total=2,
        substage="processing",
    )

    n_frames = len(pitch["voiced"])
    voiced_ratio = (
        sum(1 for v in pitch["voiced"] if v) / float(n_frames) if n_frames > 0 else 0.0
    )
    quality_ok = (voiced_ratio >= MIN_VOICED_RATIO) and (len(notes) >= MIN_REFERENCE_NOTES)

    return {
        "format": "nightingale.pitch.reference",
        "version": 1,
        "duration_s": duration_s,
        "pitch": pitch,
        "notes": notes,
        "quality": {
            "ok": quality_ok,
            "voiced_ratio": round(voiced_ratio, 4),
            "notes": len(notes),
            "lead_split": bool(lead_split),
            "level_db": level_db,
            "floor_db": floor_db,
        },
        "made": {
            "separator": separator_used,
            "pitch": "autocorr_fallback" if backend == "autocorr_fallback" else "rmvpe",
            "device": backend,
        },
    }


def score_voice_recording(
    audio_path: str,
    *,
    device: str = "cpu",
    models_dir: str | None = None,
    rmvpe_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Decode a recorded voice file to 16 kHz mono and extract 50 Hz MIDI pitch."""
    audio_16k = _load_audio_16k_mono(audio_path)
    mgr = ModelManager(models_dir) if models_dir is not None else None

    f0_raw, conf_raw, backend = extract_f0_100hz(
        audio_16k, device=device, model_manager=mgr, rmvpe_fn=rmvpe_fn
    )
    f0_gated, level_db, floor_db = gate_by_loudness(f0_raw, audio_16k)
    f0_clean = clean_f0(f0_gated)
    pitch = downsample_to_50hz(f0_clean, conf_raw)

    return {
        "ok": True,
        "hz": CURVE_HZ,
        "frame_ms": FRAME_MS,
        "timestamps": pitch["timestamps"],
        "midi": pitch["midi"],
        "voiced": pitch["voiced"],
        "confidence": pitch["confidence"],
        "level_db": level_db,
        "floor_db": floor_db,
        "device": backend,
    }


def score_voice_chunk(
    pcm_f32_16k: np.ndarray,
    start_time_s: float = 0.0,
    *,
    device: str = "cpu",
    models_dir: str | None = None,
    rmvpe_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Extract 50 Hz MIDI frames from a realtime 16 kHz PCM chunk anchored at ``start_time_s``."""
    audio_16k = np.asarray(pcm_f32_16k, dtype=np.float32).reshape(-1)
    mgr = ModelManager(models_dir) if models_dir is not None else None

    f0_raw, conf_raw, backend = extract_f0_100hz(
        audio_16k, device=device, model_manager=mgr, rmvpe_fn=rmvpe_fn
    )
    f0_gated, level_db, floor_db = gate_by_loudness(f0_raw, audio_16k)
    f0_clean = clean_f0(f0_gated)
    pitch = downsample_to_50hz(f0_clean, conf_raw)

    anchored_timestamps = [round(float(start_time_s) + t, 4) for t in pitch["timestamps"]]

    return {
        "ok": True,
        "hz": CURVE_HZ,
        "frame_ms": FRAME_MS,
        "start_time_s": float(start_time_s),
        "timestamps": anchored_timestamps,
        "midi": pitch["midi"],
        "voiced": pitch["voiced"],
        "confidence": pitch["confidence"],
        "level_db": level_db,
        "floor_db": floor_db,
        "device": backend,
    }
