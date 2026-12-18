"""Structured, measurement-grounded progress tracking for the Nightingale analyzer.

Every reported byte count, percentage, rolling download speed, ETA, stage item
counter, elapsed duration, and heartbeat timestamp is derived directly from real
observed work. When a total size or total item count is unknown, ``indeterminate``
is set to ``True`` and percent/ETA are explicitly ``None`` (never fabricated or
interpolated).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Literal

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
PipelineStage = Literal[
    "initializing",
    "separation",
    "pitch",
    "lyrics",
    "alignment",
    "scoring",
    "finalizing",
    "model",
]
Substage = Literal[
    "downloading",
    "extracting",
    "verifying",
    "loading",
    "processing",
]

STAGE_LABELS: dict[str, str] = {
    "initializing": "Initializing",
    "separation": "Separation",
    "pitch": "Pitch extraction",
    "lyrics": "Lyrics",
    "alignment": "Alignment",
    "scoring": "Scoring",
    "finalizing": "Finalizing",
    "model": "Model download",
}

# Overall stage bands used ONLY when a stage reports genuine measured progress
# (or completes). Never used to fabricate intermediate progress while a stage is
# indeterminate.
STAGE_OVERALL_RANGES: dict[str, tuple[float, float]] = {
    "initializing": (0.0, 2.0),
    "separation": (2.0, 52.0),
    "pitch": (52.0, 62.0),
    "lyrics": (62.0, 74.0),
    "alignment": (74.0, 90.0),
    "scoring": (90.0, 96.0),
    "finalizing": (96.0, 100.0),
}


def compute_percent(done: int | float, total: int | float | None) -> float | None:
    """Compute a clamped ``[0.0, 100.0]`` percentage, or ``None`` if total is unknown."""
    if total is None or total <= 0:
        return None
    if done <= 0:
        return 0.0
    return round(min(100.0, (float(done) / float(total)) * 100.0), 2)


def compute_overall_percent(stage: str | None, stage_pct: float | None) -> int | None:
    """Map a real measured ``stage_pct`` into an overall ``[0, 100]`` integer percent.

    Returns ``None`` when ``stage`` is unknown or ``stage_pct`` is ``None`` so
    indeterminate work never fabricates a percentage.
    """
    if stage is None or stage_pct is None:
        return None
    if stage == "model":
        return max(0, min(100, int(round(stage_pct))))
    bounds = STAGE_OVERALL_RANGES.get(stage)
    if bounds is None:
        return None
    lo, hi = bounds
    clamped = max(0.0, min(100.0, float(stage_pct)))
    return max(0, min(100, int(round(lo + (hi - lo) * (clamped / 100.0)))))


class RollingSpeedTracker:
    """Computes real rolling transfer speed (bytes/sec) and ETA over a time window."""

    def __init__(
        self,
        *,
        window_seconds: float = 5.0,
        min_window_seconds: float = 0.2,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.window_seconds = max(0.5, float(window_seconds))
        self.min_window_seconds = max(0.01, float(min_window_seconds))
        self._clock = clock or time.monotonic
        self._samples: deque[tuple[float, int]] = deque()

    def reset(self) -> None:
        self._samples.clear()

    def record(self, downloaded_bytes: int, now: float | None = None) -> None:
        ts = self._clock() if now is None else float(now)
        val = max(0, int(downloaded_bytes))
        if self._samples and val < self._samples[-1][1]:
            # Counter restarted (e.g. next file or retry); start fresh window.
            self._samples.clear()
        self._samples.append((ts, val))
        cutoff = ts - self.window_seconds
        while len(self._samples) > 2 and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def speed_bps(self) -> float | None:
        if len(self._samples) < 2:
            return None
        t0, b0 = self._samples[0]
        t1, b1 = self._samples[-1]
        dt = t1 - t0
        if dt < self.min_window_seconds:
            return None
        delta_bytes = b1 - b0
        if delta_bytes <= 0:
            return 0.0
        return round(delta_bytes / dt, 2)

    def eta_seconds(self, downloaded_bytes: int, total_bytes: int | None) -> float | None:
        if total_bytes is None or total_bytes <= 0:
            return None
        remaining = max(0, int(total_bytes) - max(0, int(downloaded_bytes)))
        if remaining == 0:
            return 0.0
        speed = self.speed_bps()
        if speed is None or speed <= 0.0:
            return None
        return round(remaining / speed, 2)


@dataclass
class ProgressEvent:
    """Authoritative wire payload for ``{"type": "progress", ...}`` events."""

    status: JobStatus = "running"
    pct: int | None = None
    msg: str = ""
    stage: str | None = None
    stage_label: str | None = None
    stage_status: str | None = None
    stage_pct: float | None = None
    indeterminate: bool = False
    items_done: int | None = None
    items_total: int | None = None
    substage: str | None = None
    model_id: str | None = None
    model_name: str | None = None
    downloaded_bytes: int | None = None
    total_bytes: int | None = None
    speed_bps: float | None = None
    eta_seconds: float | None = None
    started_at_ms: int | None = None
    updated_at_ms: int | None = None
    elapsed_ms: int = 0
    heartbeat: bool = False
    error: str | None = None
    error_stage: str | None = None
    error_model: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "progress",
            "status": self.status,
            "pct": self.pct,
            "msg": self.msg,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "stage_status": self.stage_status,
            "stage_pct": self.stage_pct,
            "indeterminate": bool(self.indeterminate),
            "items_done": self.items_done,
            "items_total": self.items_total,
            "substage": self.substage,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "speed_bps": self.speed_bps,
            "eta_seconds": self.eta_seconds,
            "started_at_ms": self.started_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "elapsed_ms": int(self.elapsed_ms),
            "heartbeat": bool(self.heartbeat),
            "error": self.error,
            "error_stage": self.error_stage,
            "error_model": self.error_model,
        }


class JobProgressContext:
    """Tracks active job timing, last snapshot, and periodic heartbeat emissions."""

    def __init__(
        self,
        emit_fn: Callable[[dict[str, Any]], None],
        *,
        heartbeat_interval_s: float = 1.0,
        wall_clock_ms: Callable[[], int] | None = None,
        mono_clock: Callable[[], float] | None = None,
    ) -> None:
        self._emit_fn = emit_fn
        self._heartbeat_interval_s = max(0.05, float(heartbeat_interval_s))
        self._wall_clock_ms = wall_clock_ms or (lambda: int(time.time() * 1000))
        self._mono_clock = mono_clock or time.monotonic
        self._lock = threading.Lock()
        self._started_at_ms = self._wall_clock_ms()
        self._started_mono = self._mono_clock()
        self._last_event: ProgressEvent | None = None
        self._current_stage: str | None = None
        self._current_model: str | None = None
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    @property
    def current_stage(self) -> str | None:
        with self._lock:
            return self._current_stage

    @property
    def current_model(self) -> str | None:
        with self._lock:
            return self._current_model

    def elapsed_ms(self) -> int:
        return max(0, int(round((self._mono_clock() - self._started_mono) * 1000.0)))

    def emit(
        self,
        *,
        status: JobStatus = "running",
        pct: int | None = None,
        msg: str = "",
        stage: str | None = None,
        stage_label: str | None = None,
        stage_status: str | None = None,
        stage_pct: float | None = None,
        indeterminate: bool | None = None,
        items_done: int | None = None,
        items_total: int | None = None,
        substage: str | None = None,
        model_id: str | None = None,
        model_name: str | None = None,
        downloaded_bytes: int | None = None,
        total_bytes: int | None = None,
        speed_bps: float | None = None,
        eta_seconds: float | None = None,
        heartbeat: bool = False,
        error: str | None = None,
        error_stage: str | None = None,
        error_model: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            resolved_stage = stage if stage is not None else self._current_stage
            resolved_label = stage_label or (
                STAGE_LABELS.get(resolved_stage, resolved_stage) if resolved_stage else None
            )
            if resolved_stage is not None:
                self._current_stage = resolved_stage
            if model_name is not None:
                self._current_model = model_name
            elif model_id is not None:
                self._current_model = model_id
            elif substage == "processing" and model_id is None and model_name is None:
                # Keep stage context but clear stale download model when stage moves on.
                self._current_model = None

            computed_stage_pct = stage_pct
            if computed_stage_pct is None and items_done is not None:
                computed_stage_pct = compute_percent(items_done, items_total)
            if computed_stage_pct is None and downloaded_bytes is not None:
                computed_stage_pct = compute_percent(downloaded_bytes, total_bytes)

            if indeterminate is None:
                resolved_indeterminate = (
                    status == "running" and computed_stage_pct is None and pct is None
                )
            else:
                resolved_indeterminate = bool(indeterminate)

            resolved_pct = pct
            if resolved_pct is None and not resolved_indeterminate:
                resolved_pct = compute_overall_percent(resolved_stage, computed_stage_pct)

            now_ms = self._wall_clock_ms()
            elapsed = self.elapsed_ms()
            event = ProgressEvent(
                status=status,
                pct=resolved_pct,
                msg=str(msg),
                stage=resolved_stage,
                stage_label=resolved_label,
                stage_status=stage_status or status,
                stage_pct=computed_stage_pct,
                indeterminate=resolved_indeterminate,
                items_done=items_done,
                items_total=items_total,
                substage=substage,
                model_id=model_id,
                model_name=model_name,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
                speed_bps=speed_bps,
                eta_seconds=eta_seconds,
                started_at_ms=self._started_at_ms,
                updated_at_ms=now_ms,
                elapsed_ms=elapsed,
                heartbeat=heartbeat,
                error=error,
                error_stage=error_stage,
                error_model=error_model,
            )
            self._last_event = event
            payload = event.to_payload()

        self._emit_fn(payload)
        return payload

    def emit_heartbeat(self) -> dict[str, Any] | None:
        """Re-emit the latest running snapshot with updated timestamp and elapsed time."""
        with self._lock:
            if self._last_event is None or self._last_event.status != "running":
                return None
            prev = self._last_event
            updated = ProgressEvent(
                status=prev.status,
                pct=prev.pct,
                msg=prev.msg,
                stage=prev.stage,
                stage_label=prev.stage_label,
                stage_status=prev.stage_status,
                stage_pct=prev.stage_pct,
                indeterminate=prev.indeterminate,
                items_done=prev.items_done,
                items_total=prev.items_total,
                substage=prev.substage,
                model_id=prev.model_id,
                model_name=prev.model_name,
                downloaded_bytes=prev.downloaded_bytes,
                total_bytes=prev.total_bytes,
                speed_bps=prev.speed_bps,
                eta_seconds=prev.eta_seconds,
                started_at_ms=self._started_at_ms,
                updated_at_ms=self._wall_clock_ms(),
                elapsed_ms=self.elapsed_ms(),
                heartbeat=True,
                error=prev.error,
                error_stage=prev.error_stage,
                error_model=prev.error_model,
            )
            self._last_event = updated
            payload = updated.to_payload()

        self._emit_fn(payload)
        return payload

    def start_heartbeat(self) -> None:
        with self._lock:
            if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
                return
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.wait(self._heartbeat_interval_s):
                    try:
                        self.emit_heartbeat()
                    except Exception:
                        break

            self._heartbeat_thread = threading.Thread(
                target=_loop, name="nightingale-progress-heartbeat", daemon=True
            )
            self._heartbeat_thread.start()

    def stop_heartbeat(self) -> None:
        self._stop_event.set()
        thread = self._heartbeat_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)


# Thread-safe active context used by analyzer stages & ModelManager when no
# explicit callback is passed.
_ACTIVE_CONTEXT_LOCK = threading.Lock()
_ACTIVE_CONTEXT: JobProgressContext | None = None


def set_active_progress_context(ctx: JobProgressContext | None) -> None:
    global _ACTIVE_CONTEXT
    with _ACTIVE_CONTEXT_LOCK:
        _ACTIVE_CONTEXT = ctx


def get_active_progress_context() -> JobProgressContext | None:
    with _ACTIVE_CONTEXT_LOCK:
        return _ACTIVE_CONTEXT


def emit_stage_progress(
    stage: str,
    msg: str,
    *,
    stage_status: str = "running",
    stage_pct: float | None = None,
    pct: int | None = None,
    indeterminate: bool | None = None,
    items_done: int | None = None,
    items_total: int | None = None,
    substage: str | None = "processing",
    model_id: str | None = None,
    model_name: str | None = None,
    downloaded_bytes: int | None = None,
    total_bytes: int | None = None,
    speed_bps: float | None = None,
    eta_seconds: float | None = None,
) -> dict[str, Any] | None:
    """Emit a structured stage progress event if an active progress context exists."""
    ctx = get_active_progress_context()
    if ctx is None:
        return None
    return ctx.emit(
        status="running",
        pct=pct,
        msg=msg,
        stage=stage,
        stage_status=stage_status,
        stage_pct=stage_pct,
        indeterminate=indeterminate,
        items_done=items_done,
        items_total=items_total,
        substage=substage,
        model_id=model_id,
        model_name=model_name,
        downloaded_bytes=downloaded_bytes,
        total_bytes=total_bytes,
        speed_bps=speed_bps,
        eta_seconds=eta_seconds,
    )


def emit_model_loading(
    model_id: str,
    model_name: str,
    *,
    stage: str | None = None,
    msg: str | None = None,
) -> dict[str, Any] | None:
    """Emit a ``loading`` substage event right before loading model weights into memory."""
    ctx = get_active_progress_context()
    if ctx is None:
        return None
    resolved_stage = stage or ctx.current_stage or "model"
    return ctx.emit(
        status="running",
        msg=msg or f"Loading {model_name}...",
        stage=resolved_stage,
        stage_status="running",
        stage_pct=None,
        indeterminate=True,
        substage="loading",
        model_id=model_id,
        model_name=model_name,
    )
