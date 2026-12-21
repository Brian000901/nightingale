"""Audio analysis utilities: vocal region detection, silence splitting, normalization."""

import os
import math
import subprocess
import tempfile

import numpy as np

MAX_FFMPEG_STDERR_CHARS = 1500


def run_ffmpeg(args, what):
    """Run ffmpeg and raise with its stderr so the failure reaches the analysis log."""
    proc = subprocess.run(
        [os.environ.get("FFMPEG_PATH", "ffmpeg"), "-v", "error", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-MAX_FFMPEG_STDERR_CHARS:]
        raise RuntimeError(
            f"{what} failed (ffmpeg exit {proc.returncode})" + (f":\n{detail}" if detail else "")
        )


def encode_mp3_atomic(src, dest):
    """Prefer VBR; retry with CBR if libmp3lame fails, without caching partial files."""
    with tempfile.TemporaryDirectory(
        prefix=".nightingale-encode-", dir=os.path.dirname(os.path.abspath(dest))
    ) as work:
        candidate = os.path.join(work, "encoded.mp3")
        common = ["-y", "-i", os.fspath(src), "-c:a", "libmp3lame"]

        def attempt(options, label):
            run_ffmpeg([*common, *options, candidate], label)
            if not os.path.isfile(candidate) or os.path.getsize(candidate) == 0:
                raise RuntimeError(f"{label} produced no audio")

        try:
            attempt(["-q:a", "2"], "MP3 conversion (VBR)")
        except RuntimeError as first:
            if os.path.exists(candidate):
                os.remove(candidate)
            print(f"[nightingale:LOG] VBR MP3 encoding failed; retrying at 256 kbps CBR: {first}", flush=True)
            try:
                attempt(["-b:a", "256k", "-abr", "0"], "MP3 conversion (CBR)")
            except RuntimeError as second:
                raise RuntimeError(f"MP3 VBR and CBR conversion failed:\n{first}\n{second}") from second

        # Same-volume replacement: only publish a successfully encoded file.
        os.replace(candidate, dest)


ALIGNMENT_SAMPLE_RATE = 16000
"""The sample rate (Hz) the analyzer's alignment side runs at throughout --
transcription, forced alignment, language detection, and pause/vocal-region
detection. The loader resamples every input to mono 16 kHz. Stem separation is a
separate concern with its own rate (see ``stems.py``); it has no reason to
share this constant.
"""

def load_audio(path):
    """Decode mono float32 PCM using Nightingale's managed FFmpeg binary."""
    proc = subprocess.run(
        [os.environ.get("FFMPEG_PATH", "ffmpeg"), "-nostdin", "-v", "error",
         "-i", os.fspath(path), "-f", "f32le", "-ac", "1", "-ar",
         str(ALIGNMENT_SAMPLE_RATE), "pipe:1"], capture_output=True,
    )
    if proc.returncode:
        detail = proc.stderr.decode("utf-8", errors="replace")[-MAX_FFMPEG_STDERR_CHARS:]
        raise RuntimeError(f"Audio decode failed: {detail}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)


DEFAULT_VOCAL_THRESHOLD_PCT = 0.15
_vocal_threshold_pct = DEFAULT_VOCAL_THRESHOLD_PCT


def set_vocal_threshold_pct(pct) -> None:
    """Set the RMS threshold (fraction of peak) used to detect the vocal region.

    Lower values keep more quiet audio at the song's edges (less aggressive
    trimming); higher values trim harder. Invalid/None values are ignored so the
    default stays in effect.
    """
    global _vocal_threshold_pct
    if pct is None:
        return
    try:
        pct = float(pct)
    except (TypeError, ValueError):
        return
    _vocal_threshold_pct = min(max(pct, 0.0), 1.0)


def get_vocal_threshold_pct() -> float:
    return _vocal_threshold_pct


def _windowed_rms(audio, sr: int, win_secs: float) -> list[float]:
    """RMS (root-mean-square) energy for each non-overlapping ``win_secs`` window
    across the song. Used as an indication for "loudness" which can detect pauses
    """
    window_samples = int(win_secs * sr)
    return [
        float(np.sqrt(np.mean(audio[start_idx : start_idx + window_samples] ** 2)))
        for start_idx in range(0, len(audio), window_samples)
    ]


def detect_vocal_region(audio, sr: int = ALIGNMENT_SAMPLE_RATE, win_secs: float = 0.5,
                        threshold_pct=None, min_consecutive: int = 4,
                        padding: float = 1.0) -> tuple[float, float]:
    """Detect where vocals start and end using RMS energy analysis.

    Returns (vocal_start, vocal_end) in seconds. When ``threshold_pct`` is
    ``None`` the module-level configurable threshold is used.
    """
    if threshold_pct is None:
        threshold_pct = _vocal_threshold_pct
    rms_values = _windowed_rms(audio, sr, win_secs)

    duration_secs = len(audio) / sr

    if not rms_values:
        return 0.0, duration_secs

    peak_rms = max(rms_values)
    threshold = peak_rms * threshold_pct
    active = [rms >= threshold for rms in rms_values]
    active_count = sum(active)
    print(f"[nightingale:LOG] Vocal detection: peak_rms={peak_rms:.5f}, threshold({threshold_pct*100:.0f}%)={threshold:.5f}, windows={len(rms_values)}, active={active_count}", flush=True)

    top_windows = sorted(enumerate(rms_values), key=lambda x: x[1], reverse=True)[:10]
    for rank, (idx, rms) in enumerate(top_windows):
        t = idx * win_secs
        print(f"[nightingale:LOG]   RMS top {rank+1}: t={t:.1f}s rms={rms:.5f} {'<<ACTIVE>>' if active[idx] else ''}", flush=True)

    vocal_start_win = 0
    for i in range(len(active) - min_consecutive + 1):
        if all(active[i : i + min_consecutive]):
            vocal_start_win = i
            break

    vocal_end_win = len(rms_values) - 1
    for i in range(len(active) - 1, min_consecutive - 2, -1):
        start_check = max(i - min_consecutive + 1, 0)
        if all(active[start_check : start_check + min_consecutive]):
            vocal_end_win = i
            break

    vocal_start = vocal_start_win * win_secs
    vocal_end = min((vocal_end_win + 1) * win_secs, duration_secs)
    print(f"[nightingale:LOG] Sustained activity (>={min_consecutive} consecutive): first at win={vocal_start_win} ({vocal_start:.1f}s), last at win={vocal_end_win} ({vocal_end:.1f}s)", flush=True)

    vocal_start = max(vocal_start - padding, 0.0)
    vocal_end = min(vocal_end + padding, duration_secs)
    print(f"[nightingale:LOG] Vocal region (with {padding}s padding): {vocal_start:.1f}s - {vocal_end:.1f}s (song duration: {duration_secs:.1f}s)", flush=True)

    return vocal_start, vocal_end


def recover_alignment_audio(vocals, original_path, windows, sr=ALIGNMENT_SAMPLE_RATE):
    """Use the original recording only in verified cues with severe stem loss.

    Energy is a screening signal, never proof of singing. Callers still need
    acoustic token evidence for word timing; weak recovered cues can only use
    the independently verified line timing. Audio is never shifted or resized.
    """
    from diagnostics import event
    step = int(sr * 0.25)
    vocal_rms = np.asarray(_windowed_rms(vocals, sr, 0.25))
    if not len(vocal_rms) or not windows:
        return vocals, {}
    quiet = vocal_rms < max(0.001, max(vocal_rms) * get_vocal_threshold_pct())
    candidates = []
    for index, (start, end) in enumerate(windows):
        bins = np.arange(max(0, int(start * sr) // step), min(len(quiet), math.ceil(end * sr / step)))
        if len(bins) and np.mean(quiet[bins]) >= 0.65:
            candidates.append((index, start, end, bins))
    if not candidates:
        return vocals, {}
    try:
        original = load_audio(original_path)
    except (OSError, RuntimeError) as error:
        event("alignment", "missing_stem_audio", "skipped", reason=str(error)[:300])
        return vocals, {}
    if abs(len(original) - len(vocals)) > sr * 0.1 or not len(original):
        event("alignment", "missing_stem_audio", "skipped", reason="Original and stem lengths differ")
        return vocals, {}
    original_rms = np.asarray(_windowed_rms(original, sr, 0.25))
    count = min(len(original_rms), len(vocal_rms))
    active = original_rms[:count] > max(0.01, max(original_rms) * 0.10)
    missing = quiet[:count] & active & (vocal_rms[:count] < original_rms[:count] * 0.15)
    recovered = {}
    use_original = np.zeros(count, dtype=bool)
    for index, start, end, bins in candidates:
        bins = bins[bins < count]
        if not len(bins) or np.mean(missing[bins]) < 0.60:
            continue
        played = bins[active[bins]]
        if not len(played):
            continue
        # Preserve confirmed source bounds, excluding actual silence at the
        # edges. A short cue is never expanded merely because its text is long.
        left = max(start, played[0] * step / sr)
        right = min(end, (played[-1] + 1) * step / sr, len(vocals) / sr)
        if right <= left:
            continue
        recovered[index] = (float(left), float(right))
        use_original[bins[missing[bins]]] = True
    if not recovered:
        return vocals, {}
    audio = vocals.copy()
    # Avoid raising the global RMS threshold used later to trim the unchanged
    # vocal passages. A common scalar preserves the original waveform timing.
    gain = min(1.0, max(0.01, float(max(vocal_rms))) / float(max(original_rms)))
    for index in np.flatnonzero(use_original):
        start, end = index * step, min((index + 1) * step, len(audio), len(original))
        audio[start:end] = original[start:end] * gain
    event("alignment", "missing_stem_audio", "recovered", reason="Verified lyric windows with strongly attenuated stem and active original audio",
          lines=len(recovered), original_audio_seconds=float(np.sum(use_original)) * step / sr,
          samples=[{"index": i, "window": list(bounds)} for i, bounds in list(recovered.items())[:24]])
    return audio, recovered


def detect_pause_chunks(audio, vocal_start: float, vocal_end: float, sr: int = ALIGNMENT_SAMPLE_RATE,
                        win_secs: float = 0.5, threshold_pct=None,
                        min_pause_secs: float = 0.6) -> list[tuple[float, float]]:
    """Split ``[vocal_start, vocal_end]`` into chunks at detected silence gaps.

    ``sr`` is ``audio``'s sample rate in Hz, used (with ``win_secs``) to turn
    each RMS window into a sample count; it defaults to ``ALIGNMENT_SAMPLE_RATE``, this
    module's own alignment-wide constant (see its definition above).
    ``vocal_start``/``vocal_end`` bound the region to split (seconds, as returned
    by ``detect_vocal_region``) -- only pauses strictly inside that range produce
    a cut.

    Reuses the same windowed-RMS/threshold logic as ``detect_vocal_region``,
    but to find every *internal* run of ``>= min_pause_secs`` consecutive
    low-RMS windows rather than just the first/last active one. Cuts at the
    midpoint of each such run. A song with no internal pause long enough
    returns a single chunk covering the whole vocal region.
    """
    if threshold_pct is None:
        threshold_pct = _vocal_threshold_pct
    rms_values = _windowed_rms(audio, sr, win_secs)
    if not rms_values:
        return [(vocal_start, vocal_end)]

    peak_rms = max(rms_values)
    threshold = peak_rms * threshold_pct
    active = [rms >= threshold for rms in rms_values]
    min_pause_windows = max(1, int(min_pause_secs / win_secs))

    pauses = []
    window_idx, num_windows = 0, len(active)
    while window_idx < num_windows:
        if not active[window_idx]:
            run_end = window_idx
            while run_end < num_windows and not active[run_end]:
                run_end += 1
            if run_end - window_idx >= min_pause_windows:
                pauses.append((window_idx, run_end))
            window_idx = run_end
        else:
            window_idx += 1

    cut_points = sorted(
        cut_time
        for cut_time in (
            ((pause_start + pause_end) / 2) * win_secs for pause_start, pause_end in pauses
        )
        if vocal_start < cut_time < vocal_end
    )
    bounds = [vocal_start, *cut_points, vocal_end]
    chunks = [(bounds[bound_idx], bounds[bound_idx + 1]) for bound_idx in range(len(bounds) - 1)]
    print(
        f"[nightingale:LOG] Pause-detected chunks: {len(chunks)} chunk(s), "
        f"max={max(e - s for s, e in chunks):.1f}s",
        flush=True,
    )
    return chunks


def silent_gaps(audio, sr: int = ALIGNMENT_SAMPLE_RATE, win_secs: float = 0.5,
                min_gap_secs: float = 3.0, threshold_pct=None) -> list[tuple[float, float]]:
    """Return ``(start, end)`` seconds of stretches of at least ``min_gap_secs``
    where the vocal stem's RMS stays under the vocal-detection threshold."""
    if threshold_pct is None:
        threshold_pct = _vocal_threshold_pct
    window_samples = int(win_secs * sr)
    rms_values = [
        float(np.sqrt(np.mean(audio[i : i + window_samples] ** 2)))
        for i in range(0, len(audio), window_samples)
    ]
    if not rms_values:
        return []

    threshold = max(rms_values) * threshold_pct
    gaps: list[tuple[float, float]] = []
    run_start = None
    for i, rms in enumerate(rms_values + [threshold]):
        if rms < threshold:
            if run_start is None:
                run_start = i
            continue
        if run_start is not None and (i - run_start) * win_secs >= min_gap_secs:
            gaps.append((run_start * win_secs, min(i * win_secs, len(audio) / sr)))
        run_start = None
    return gaps


def highpass_filter(audio, sr: int = ALIGNMENT_SAMPLE_RATE, cutoff_hz: float = 80.0):
    """Apply a simple highpass filter to remove sub-bass rumble from stems."""
    from scipy.signal import butter, sosfilt
    sos = butter(5, cutoff_hz, btype="high", fs=sr, output="sos")
    filtered = sosfilt(sos, audio.astype(np.float64)).astype(audio.dtype)
    print(f"[nightingale:LOG] Applied highpass filter at {cutoff_hz}Hz", flush=True)
    return filtered


def normalize_rms(audio, target_rms: float = 0.1, max_gain: float = 10.0):
    """Boost audio volume to a target RMS level. Returns normalized audio."""
    raw_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if raw_rms > 0:
        gain = min(target_rms / raw_rms, max_gain)
        audio = (audio * gain).astype(audio.dtype)
        print(f"[nightingale:LOG] Normalized vocals: rms {raw_rms:.5f} -> {target_rms} (gain {gain:.2f}x)", flush=True)
    return audio


def confidently_instrumental(vocals, mix, sr=ALIGNMENT_SAMPLE_RATE):
    """Only suppress ASR if the *unnormalized* stem is nearly silent throughout.

    Compare aligned half-second windows with the full mix; a single meaningful
    vocal window vetoes the decision. Silence, mismatched audio, or quiet mixes
    are inconclusive. This is deliberately not a general singing detector.
    """
    n = min(len(vocals), len(mix))
    if n < sr or abs(len(vocals) - len(mix)) > sr or sr <= 0:
        return False
    vocals = np.asarray(vocals[:n], dtype=np.float32)
    mix = np.asarray(mix[:n], dtype=np.float32)
    if not np.isfinite(vocals).all() or not np.isfinite(mix).all():
        return False
    mix_rms = float(np.sqrt(np.mean(mix ** 2)))
    if mix_rms < 0.01:
        return False
    vocal_rms = float(np.sqrt(np.mean(vocals ** 2)))
    if vocal_rms > min(0.001, 0.01 * mix_rms):
        return False
    # Do not skip quiet/sparse singing just because the whole-song mean is low.
    window = max(1, sr // 2)
    for start in range(0, n, window):
        v = vocals[start:start + window]
        m = mix[start:start + window]
        v_rms = float(np.sqrt(np.mean(v ** 2)))
        m_rms = float(np.sqrt(np.mean(m ** 2)))
        if v_rms > 0.001 or v_rms > 0.025 * max(m_rms, 0.001):
            return False
    return True


def sparse_vocal_leakage(vocals, mix, sr=ALIGNMENT_SAMPLE_RATE):
    """Secondary evidence for instrumentals after ASR finds no usable words."""
    n = min(len(vocals), len(mix))
    if n < 20 * sr or abs(len(vocals) - len(mix)) > sr:
        return False
    vocals, mix = vocals[:n], mix[:n]
    mix_rms = float(np.sqrt(np.mean(mix ** 2)))
    vocal_rms = float(np.sqrt(np.mean(vocals ** 2)))
    if not np.isfinite(mix_rms + vocal_rms) or mix_rms < 0.01 or vocal_rms > 0.04 * mix_rms:
        return False
    active = sum(v > max(0.005, 0.10 * m) for v, m in zip(
        _windowed_rms(vocals, sr, 0.5), _windowed_rms(mix, sr, 0.5)))
    return active <= max(2, int(n / sr * 0.02))
