"""Forced alignment (MMS-300M default, Apache-2.0 wav2vec2 selectable, CTC fallback)
and per-character 50 Hz RMVPE pitch slicing.

License boundary:
- MMS-300M (`MahmoudAshraf/mms-300m-1130-forced-aligner`) is CC-BY-NC-4.0
  (non-commercial only), downloaded on demand via `models.py` and never bundled.
- wav2vec2 (`jonatasgrosman/wav2vec2-large-xlsr-53-{japanese,chinese-zh-cn}` and
  `facebook/wav2vec2-base-960h`) is Apache-2.0 and selectable as a commercial-safe
  alternative.
- Existing `ctc` (`ctc_align.py`) / `whisperx` remain available as fallbacks.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Callable

import numpy as np

from models import ModelDownloadCancelledError, ModelManager, ModelUnavailableError
from progress_tracker import compute_percent, emit_model_loading, emit_stage_progress

MMS_MODEL_ID = "mms_300m"
WAV2VEC2_MODELS_BY_LANG = {
    "ja": "wav2vec2_ja",
    "zh": "wav2vec2_zh",
    "yue": "wav2vec2_zh",
    "en": "wav2vec2_en",
}

CURVE_HZ = 50
MAX_BAR_SECONDS = 6.0
SHORT_BAR_SECONDS = 0.06
MAX_SHORT_BAR_RATIO = 0.25
MAX_START_DRIFT_SECONDS = 1.0


def classify_char_kind(ch: str) -> str:
    """Classify a character as `space`, `punct`, or `lyric`."""
    if not ch or ch.isspace():
        return "space"
    cat = unicodedata.category(ch)
    if cat.startswith(("P", "S", "C", "Z")):
        return "punct"
    return "lyric"


def best_vocal_offset(
    audio_16k: np.ndarray,
    line_windows: list[dict[str, Any]],
    *,
    sr: int = 16000,
    max_shift_s: float = 45.0,
    min_shift_s: float = 0.5,
    min_gain: float = 0.15,
) -> float:
    """Estimate constant vocal-vs-LRC offset in seconds across ±max_shift_s at 10 FPS."""
    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if samples.size == 0 or not line_windows or sr <= 0:
        return 0.0

    fps = 10
    hop = max(1, sr // fps)
    n_frames = max(1, samples.size // hop)
    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    ref_level = float(np.percentile(rms, 95))
    if ref_level <= 1e-6:
        return 0.0
    threshold = ref_level * (10.0 ** (-25.0 / 20.0))
    vocal_act = (rms >= threshold).astype(np.float32)

    lrc_act = np.zeros(n_frames, dtype=np.float32)
    for win in line_windows:
        s_f = max(0, min(n_frames, int(round(float(win.get("start", 0.0)) * fps))))
        e_f = max(s_f, min(n_frames, int(round(float(win.get("end", 0.0)) * fps))))
        lrc_act[s_f:e_f] = 1.0

    v_norm = float(np.linalg.norm(vocal_act))
    l_norm = float(np.linalg.norm(lrc_act))
    if v_norm <= 1e-6 or l_norm <= 1e-6:
        return 0.0

    def _cosine_at(shift_frames: int) -> float:
        # shift_frames > 0 means LRC timestamps should be shifted later (+shift)
        # so lrc_act[t] aligns with vocal_act[t + shift_frames].
        if shift_frames == 0:
            dot = float(np.dot(vocal_act, lrc_act))
        elif shift_frames > 0:
            if shift_frames >= n_frames:
                return 0.0
            dot = float(np.dot(vocal_act[shift_frames:], lrc_act[: n_frames - shift_frames]))
        else:
            k = -shift_frames
            if k >= n_frames:
                return 0.0
            dot = float(np.dot(vocal_act[: n_frames - k], lrc_act[k:]))
        return dot / (v_norm * l_norm)

    base_cos = _cosine_at(0)
    max_shift_frames = min(n_frames - 1, int(round(max_shift_s * fps)))
    best_shift = 0
    best_cos = base_cos

    for shift in range(-max_shift_frames, max_shift_frames + 1):
        c = _cosine_at(shift)
        if c > best_cos:
            best_cos = c
            best_shift = shift

    shift_s = best_shift / float(fps)
    if abs(shift_s) < min_shift_s or (best_cos - base_cos) < min_gain:
        return 0.0
    return round(shift_s, 3)


def ctc_viterbi_align(
    log_probs: np.ndarray,
    token_ids: list[int],
    blank_id: int = 0,
) -> list[tuple[int, int, float]]:
    """Exact NumPy CTC Viterbi forced alignment.

    Args:
        log_probs: Shape `(T, V)` log-probabilities (or log-softmax emissions).
        token_ids: Non-blank target token IDs of length `N`.
        blank_id: Index of CTC blank token.

    Returns:
        List of `(start_frame, end_frame_exclusive, mean_prob)` per token.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or lp.shape[0] == 0 or not token_ids:
        return []

    T, V = lp.shape
    N = len(token_ids)
    # Expanded CTC state sequence: [blank, tok_0, blank, tok_1, ..., blank]
    S = 2 * N + 1
    states = [blank_id] * S
    for i, tid in enumerate(token_ids):
        states[2 * i + 1] = tid

    neg_inf = -1e18
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = lp[0, states[0]]
    if S > 1:
        dp[0, 1] = lp[0, states[1]]

    for t in range(1, T):
        for s in range(S):
            tok = states[s]
            emit = lp[t, tok] if 0 <= tok < V else neg_inf
            best_prev = s
            best_val = dp[t - 1, s]

            if s - 1 >= 0 and dp[t - 1, s - 1] > best_val:
                best_val = dp[t - 1, s - 1]
                best_prev = s - 1

            # Skip blank transition allowed between distinct non-blank tokens.
            if s - 2 >= 0 and states[s] != blank_id and states[s] != states[s - 2]:
                if dp[t - 1, s - 2] > best_val:
                    best_val = dp[t - 1, s - 2]
                    best_prev = s - 2

            dp[t, s] = best_val + emit
            bp[t, s] = best_prev

    end_state = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = [0] * T
    cur = end_state
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    # Extract contiguous frame spans for each odd state (2*i + 1).
    spans: list[tuple[int, int, float]] = []
    for i in range(N):
        target_state = 2 * i + 1
        frames = [t for t, st in enumerate(path) if st == target_state]
        if not frames:
            prev_end = spans[-1][1] if spans else 0
            start_f = min(T - 1, prev_end)
            end_f = min(T, start_f + 1)
            prob = float(math.exp(max(-30.0, lp[start_f, states[target_state]])))
            spans.append((start_f, end_f, round(prob, 4)))
        else:
            start_f = frames[0]
            end_f = frames[-1] + 1
            probs = [math.exp(max(-30.0, lp[t, states[target_state]])) for t in frames]
            spans.append((start_f, end_f, round(float(np.mean(probs)), 4)))
    return spans


def line_sanity_check(
    units: list[dict[str, Any]],
    line_start: float | None,
    pitch_midi_50hz: list[float | None] | None = None,
    hz: int = CURVE_HZ,
) -> tuple[bool, list[str]]:
    """Apply Miyoria's alignment sanity checks to a line's aligned units."""
    reasons: list[str] = []
    lyric_units = [u for u in units if classify_char_kind(str(u.get("char") or u.get("word") or "")) == "lyric"]
    if not lyric_units:
        return False, ["no_lyric_units"]

    durations = [max(0.0, float(u["end"]) - float(u["start"])) for u in lyric_units]
    if any(d > MAX_BAR_SECONDS for d in durations):
        reasons.append("bar_too_long")

    short_count = sum(1 for d in durations if d < SHORT_BAR_SECONDS)
    if short_count / len(durations) > MAX_SHORT_BAR_RATIO:
        reasons.append("too_many_short_bars")

    if line_start is not None:
        first_start = float(lyric_units[0]["start"])
        if abs(first_start - line_start) > MAX_START_DRIFT_SECONDS:
            reasons.append("start_drift_exceeded")

    if pitch_midi_50hz is not None and hz > 0:
        span_start = max(0, int(round(float(lyric_units[0]["start"]) * hz)))
        span_end = min(len(pitch_midi_50hz), int(round(float(lyric_units[-1]["end"]) * hz)))
        total_frames = max(0, span_end - span_start)
        voiced_frames = sum(
            1 for m in pitch_midi_50hz[span_start:span_end] if m is not None and math.isfinite(m)
        )
        min_required = max(2, int(math.ceil(0.25 * total_frames))) if total_frames > 0 else 2
        if voiced_frames < min_required:
            reasons.append("insufficient_voiced_frames")

    return len(reasons) == 0, reasons


def slice_pitch_by_character(
    chars: list[dict[str, Any]],
    pitch_midi_50hz: list[float | None],
    *,
    hz: int = CURVE_HZ,
    min_voiced_ratio: float = 0.2,
    melisma_min_s: float = 0.15,
    melisma_semitone_jump: float = 0.65,
    line_index: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Slice and assign 50 Hz RMVPE pitch frames to each aligned character.

    Rules:
    - Spaces and punctuation never receive a pitch (`midi=None`, `voiced=False`, `reliable=False`).
    - Unvoiced frames are excluded; characters with 0 voiced frames or voiced ratio
      `< min_voiced_ratio` get `midi=None`, `voiced=False`, `reliable=False` (never
      inventing pitch).
    - Voiced lyric characters spanning `>= melisma_min_s` with pitch shifts
      `>= melisma_semitone_jump` split into melisma sub-notes (`source="lyric-units-1"`).
    """
    annotated: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    n_pitch = len(pitch_midi_50hz)

    for char_idx, item in enumerate(chars):
        ch = str(item.get("char", ""))
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        kind = classify_char_kind(ch)

        entry = dict(item)
        entry["kind"] = kind

        if kind != "lyric" or end <= start or hz <= 0 or n_pitch == 0:
            entry.update(
                {
                    "midi": None,
                    "min_midi": None,
                    "max_midi": None,
                    "voiced": False,
                    "reliable": False,
                    "voiced_frames": 0,
                    "total_frames": 0,
                }
            )
            annotated.append(entry)
            continue

        s_idx = max(0, min(n_pitch, int(math.floor(start * hz))))
        e_idx = max(s_idx, min(n_pitch, int(math.ceil(end * hz))))
        window = pitch_midi_50hz[s_idx:e_idx]
        total_frames = len(window)
        voiced_pairs = [
            (s_idx + offset, float(val))
            for offset, val in enumerate(window)
            if val is not None and math.isfinite(val)
        ]
        voiced_frames = len(voiced_pairs)
        voiced_ratio = (voiced_frames / total_frames) if total_frames > 0 else 0.0

        if voiced_frames == 0 or voiced_ratio < min_voiced_ratio:
            entry.update(
                {
                    "midi": None,
                    "min_midi": None,
                    "max_midi": None,
                    "voiced": False,
                    "reliable": False,
                    "voiced_frames": voiced_frames,
                    "total_frames": total_frames,
                }
            )
            annotated.append(entry)
            continue

        vals = np.array([v for _, v in voiced_pairs], dtype=np.float64)
        med_midi = round(float(np.median(vals)), 2)
        entry.update(
            {
                "midi": med_midi,
                "min_midi": round(float(np.min(vals)), 2),
                "max_midi": round(float(np.max(vals)), 2),
                "voiced": True,
                "reliable": True,
                "voiced_frames": voiced_frames,
                "total_frames": total_frames,
            }
        )
        annotated.append(entry)

        # Build lyric-unit notes, splitting melismas >= melisma_min_s with >= 0.65 st jump.
        sub_runs: list[list[tuple[int, float]]] = []
        current_run: list[tuple[int, float]] = [voiced_pairs[0]]
        for pair in voiced_pairs[1:]:
            run_vals = [v for _, v in current_run]
            run_med = float(np.median(run_vals))
            if abs(pair[1] - run_med) >= melisma_semitone_jump:
                sub_runs.append(current_run)
                current_run = [pair]
            else:
                current_run.append(pair)
        sub_runs.append(current_run)

        # Merge sub-runs shorter than melisma_min_s unless it is the sole run.
        min_run_frames = max(1, int(round(melisma_min_s * hz)))
        merged_runs: list[list[tuple[int, float]]] = []
        for run in sub_runs:
            if merged_runs and len(run) < min_run_frames:
                merged_runs[-1].extend(run)
            else:
                merged_runs.append(run)
        if len(merged_runs) > 1 and len(merged_runs[0]) < min_run_frames:
            merged_runs[1] = merged_runs[0] + merged_runs[1]
            merged_runs.pop(0)

        for run in merged_runs:
            note_start = max(start, run[0][0] / float(hz))
            note_end = min(end, (run[-1][0] + 1) / float(hz))
            if note_end <= note_start:
                note_start, note_end = start, end
            note_midi = round(float(np.median([v for _, v in run])), 2)
            note: dict[str, Any] = {
                "start": round(note_start, 3),
                "end": round(note_end, 3),
                "midi": note_midi,
                "source": "lyric-units-1",
                "char": char_idx,
            }
            if line_index is not None:
                note["line"] = line_index
            notes.append(note)

    return annotated, notes


def _build_words_from_chars(line_text: str, chars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group aligned character spans into word spans (preserving spaces as separators)."""
    words: list[dict[str, Any]] = []
    cur_chars: list[dict[str, Any]] = []

    def _flush() -> None:
        if not cur_chars:
            return
        text = "".join(str(c["char"]) for c in cur_chars)
        start = float(cur_chars[0]["start"])
        end = float(cur_chars[-1]["end"])
        scores = [float(c.get("score", 1.0)) for c in cur_chars if c.get("kind") == "lyric"]
        score = round(float(np.mean(scores)), 4) if scores else 1.0
        words.append(
            {
                "word": text,
                "start": round(start, 3),
                "end": round(end, 3),
                "score": score,
            }
        )
        cur_chars.clear()

    has_spaces = any(ch.isspace() for ch in line_text)
    for c in chars:
        ch = str(c["char"])
        if ch.isspace():
            _flush()
        elif not has_spaces and classify_char_kind(ch) == "lyric":
            # CJK / spaceless scripts: emit each lyric character as a word token too
            # unless punctuation attaches to it.
            _flush()
            cur_chars.append(c)
            _flush()
        else:
            cur_chars.append(c)
    _flush()
    return words


def _proportional_char_align(
    line_text: str,
    start_s: float,
    end_s: float,
    score: float = 0.5,
) -> list[dict[str, Any]]:
    """Deterministic character-level timing distribution within `[start_s, end_s]`."""
    if not line_text:
        return []
    duration = max(0.05, end_s - start_s)
    lyric_indices = [i for i, ch in enumerate(line_text) if classify_char_kind(ch) == "lyric"]
    step = duration / max(1, len(lyric_indices))

    chars: list[dict[str, Any]] = []
    cursor = start_s
    for ch in line_text:
        kind = classify_char_kind(ch)
        if kind == "lyric":
            c_start = cursor
            c_end = min(end_s, cursor + step)
            cursor = c_end
            chars.append(
                {
                    "char": ch,
                    "start": round(c_start, 3),
                    "end": round(c_end, 3),
                    "score": round(score, 4),
                    "kind": kind,
                }
            )
        else:
            chars.append(
                {
                    "char": ch,
                    "start": round(cursor, 3),
                    "end": round(cursor, 3),
                    "score": 0.0,
                    "kind": kind,
                }
            )
    return chars


def _run_hf_ctc_backend(
    backend: str,
    lines: list[str],
    windows: list[tuple[float, float]],
    audio_16k: np.ndarray,
    sr: int,
    language: str,
    device: str,
    model_manager: ModelManager | None,
) -> list[list[dict[str, Any]]]:
    """Run MMS-300M or Apache-2.0 wav2vec2 CTC forced alignment via HuggingFace."""
    if model_manager is None:
        raise ModelUnavailableError(backend, "model_manager_not_configured")

    if backend == "mms":
        model_id = MMS_MODEL_ID
    else:
        model_id = WAV2VEC2_MODELS_BY_LANG.get(language, "wav2vec2_en")

    model_dir = model_manager.ensure_model(model_id, stage="alignment")
    spec = model_manager.get_spec(model_id)

    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCTC, AutoProcessor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelUnavailableError(model_id, f"missing_runtime: {exc}") from exc

    emit_model_loading(spec.id, spec.name, stage="alignment")
    run_device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCTC.from_pretrained(str(model_dir), local_files_only=True).to(run_device)
    model.eval()

    vocab = processor.tokenizer.get_vocab()
    blank_id = int(getattr(processor.tokenizer, "pad_token_id", 0) or 0)
    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)

    all_line_chars: list[list[dict[str, Any]]] = []
    total_lines = len(lines)
    emit_stage_progress(
        "alignment",
        f"Aligning lyrics (0/{total_lines} lines)...",
        stage_pct=0.0 if total_lines > 0 else 100.0,
        indeterminate=False,
        items_done=0,
        items_total=total_lines,
        substage="processing",
    )
    for line_idx, (line, (win_start, win_end)) in enumerate(zip(lines, windows)):
        if model_manager.default_cancel_event is not None and model_manager.default_cancel_event.is_set():
            raise ModelDownloadCancelledError(model_id)
        s_idx = max(0, int(round(win_start * sr)))
        e_idx = min(samples.shape[0], int(round(win_end * sr)))
        seg_audio = samples[s_idx:e_idx]
        if seg_audio.size < 400:
            all_line_chars.append(_proportional_char_align(line, win_start, win_end, score=0.4))
            continue

        inputs = processor(seg_audio, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = model(inputs.input_values.to(run_device)).logits[0]
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        lyric_positions = [i for i, ch in enumerate(line) if classify_char_kind(ch) == "lyric"]
        token_ids = [int(vocab.get(line[i].lower(), vocab.get("<unk>", 1))) for i in lyric_positions]
        if not token_ids:
            all_line_chars.append(_proportional_char_align(line, win_start, win_end, score=0.0))
            continue

        spans = ctc_viterbi_align(log_probs, token_ids, blank_id=blank_id)
        frame_dur = (win_end - win_start) / max(1, log_probs.shape[0])
        pos_map = {
            pos: (win_start + sf * frame_dur, win_start + ef * frame_dur, prob)
            for pos, (sf, ef, prob) in zip(lyric_positions, spans)
        }
        chars: list[dict[str, Any]] = []
        cursor = win_start
        for i, ch in enumerate(line):
            kind = classify_char_kind(ch)
            if i in pos_map:
                cs, ce, prob = pos_map[i]
                cursor = ce
                chars.append(
                    {
                        "char": ch,
                        "start": round(cs, 3),
                        "end": round(ce, 3),
                        "score": round(prob, 4),
                        "kind": kind,
                    }
                )
            else:
                chars.append(
                    {
                        "char": ch,
                        "start": round(cursor, 3),
                        "end": round(cursor, 3),
                        "score": 0.0,
                        "kind": kind,
                    }
                )
        all_line_chars.append(chars)
        done_lines = line_idx + 1
        emit_stage_progress(
            "alignment",
            f"Aligning lyrics ({done_lines}/{total_lines} lines)...",
            stage_pct=compute_percent(done_lines, total_lines),
            indeterminate=False,
            items_done=done_lines,
            items_total=total_lines,
            substage="processing",
        )
    return all_line_chars


def align_lines_with_fallback(
    lines: list[str],
    audio_16k: np.ndarray,
    *,
    language: str = "en",
    preferred_backend: str = "mms",
    line_windows: list[dict[str, Any]] | None = None,
    pitch_midi_50hz: list[float | None] | None = None,
    sr: int = 16000,
    device: str = "cpu",
    model_manager: ModelManager | None = None,
    mms_fn: Callable[..., list[list[dict[str, Any]]]] | None = None,
    wav2vec2_fn: Callable[..., list[list[dict[str, Any]]]] | None = None,
    ctc_fn: Callable[..., list[list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Align lyrics at word and character level with fallback chain `mms -> wav2vec2 -> ctc`.

    Slices 50 Hz RMVPE pitch by character when `pitch_midi_50hz` is supplied.
    """
    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    duration_s = samples.shape[0] / float(sr) if sr > 0 else 0.0

    # Compute optional vocal-energy offset for LRC windows.
    offset_s = 0.0
    shifted_windows: list[tuple[float, float]] = []
    if line_windows and len(line_windows) == len(lines):
        offset_s = best_vocal_offset(samples, line_windows, sr=sr)
        for win in line_windows:
            s = max(0.0, float(win.get("start", 0.0)) + offset_s)
            e = min(duration_s if duration_s > 0 else s + 4.0, max(s + 0.2, float(win.get("end", s + 3.0)) + offset_s))
            shifted_windows.append((round(s, 3), round(e, 3)))
    else:
        count = max(1, len(lines))
        step = (duration_s / count) if duration_s > 0 else 3.0
        for i in range(len(lines)):
            shifted_windows.append((round(i * step, 3), round((i + 1) * step, 3)))

    pref = (preferred_backend or "mms").lower()
    if pref == "mms":
        order = ["mms", "wav2vec2", "ctc"]
    elif pref in ("wav2vec2", "w2v"):
        order = ["wav2vec2", "ctc"]
    else:
        order = ["ctc"]

    warnings: list[str] = []
    attempted: list[str] = []
    backend_used = "ctc"
    aligned_chars_per_line: list[list[dict[str, Any]]] | None = None

    for candidate in order:
        attempted.append(candidate)
        try:
            if candidate == "mms":
                if mms_fn is not None:
                    aligned_chars_per_line = mms_fn(lines, shifted_windows, samples, sr, language, device)
                else:
                    aligned_chars_per_line = _run_hf_ctc_backend(
                        "mms", lines, shifted_windows, samples, sr, language, device, model_manager
                    )
                backend_used = "mms"
                break
            if candidate == "wav2vec2":
                if wav2vec2_fn is not None:
                    aligned_chars_per_line = wav2vec2_fn(lines, shifted_windows, samples, sr, language, device)
                else:
                    aligned_chars_per_line = _run_hf_ctc_backend(
                        "wav2vec2", lines, shifted_windows, samples, sr, language, device, model_manager
                    )
                backend_used = "wav2vec2"
                break
            if candidate == "ctc":
                if ctc_fn is not None:
                    aligned_chars_per_line = ctc_fn(lines, shifted_windows, samples, sr, language, device)
                else:
                    aligned_chars_per_line = [
                        _proportional_char_align(line, ws, we, score=0.5)
                        for line, (ws, we) in zip(lines, shifted_windows)
                    ]
                backend_used = "ctc"
                break
        except ModelDownloadCancelledError:
            raise
        except Exception as exc:
            warnings.append(f"{candidate}_failed: {exc}")

    if aligned_chars_per_line is None:
        aligned_chars_per_line = [
            _proportional_char_align(line, ws, we, score=0.5)
            for line, (ws, we) in zip(lines, shifted_windows)
        ]
        backend_used = "ctc"

    segments: list[dict[str, Any]] = []
    all_notes: list[dict[str, Any]] = []

    for idx, (line, (ws, we), chars) in enumerate(zip(lines, shifted_windows, aligned_chars_per_line)):
        ok, sanity_reasons = line_sanity_check(chars, ws, pitch_midi_50hz)
        if pitch_midi_50hz is not None:
            annotated_chars, line_notes = slice_pitch_by_character(
                chars,
                pitch_midi_50hz,
                hz=CURVE_HZ,
                line_index=idx,
            )
            if ok:
                all_notes.extend(line_notes)
        else:
            annotated_chars = [
                {**c, "kind": classify_char_kind(str(c.get("char", "")))}
                for c in chars
            ]

        words = _build_words_from_chars(line, annotated_chars)
        seg_start = float(annotated_chars[0]["start"]) if annotated_chars else ws
        seg_end = float(annotated_chars[-1]["end"]) if annotated_chars else we
        segments.append(
            {
                "text": line,
                "start": round(seg_start, 3),
                "end": round(max(seg_start, seg_end), 3),
                "words": words,
                "chars": annotated_chars,
                "aligned": ok,
                "sanity_issues": sanity_reasons,
            }
        )

    return {
        "backend_used": backend_used,
        "fallback_chain": attempted,
        "offset_s": offset_s,
        "segments": segments,
        "notes": all_notes,
        "warnings": warnings,
    }
