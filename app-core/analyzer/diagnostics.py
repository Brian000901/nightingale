"""Structured per-request observations, independent of pipeline decisions."""

import math
import time
from functools import wraps

_sink = None


def set_sink(sink):
    global _sink
    _sink = sink


def event(category, name, outcome, **data):
    if _sink is not None:
        try:
            _sink({"category": category, "name": name, "outcome": outcome, "data": data})
        except (TypeError, ValueError, OSError) as error:
            print(f"[nightingale:LOG] Could not emit diagnostic: {error}", flush=True)


def timed(name):
    """Record inclusive wall time; nested measurements may overlap."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _sink is None:
                return function(*args, **kwargs)
            started = time.perf_counter()
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                event("stage", name, "error", seconds=time.perf_counter()-started,
                      reason=f"{type(exc).__name__}: {exc}"[:1000])
                raise
            event("stage", name, "completed", seconds=time.perf_counter()-started)
            return result
        return wrapped
    return decorate


def transcript_quality(result):
    if _sink is None:
        return
    segments = result.get("segments", [])
    words = [word for segment in segments if isinstance(segment, dict)
             for word in segment.get("words", []) if isinstance(word, dict)]
    scored = [word["score"] for word in words if isinstance(word.get("score"), (int, float))
              and math.isfinite(word["score"])]
    event("quality", "final_transcript", "measured",
          lines=len(segments), multiword_lines=sum(len(seg.get("words", [])) > 1 for seg in segments),
          timestamped_entries=sum(isinstance(w.get("start"), (int, float)) and isinstance(w.get("end"), (int, float))
                                  and math.isfinite(w["start"]) and math.isfinite(w["end"]) for w in words),
          estimated_entries=sum(w.get("estimated") is True for w in words), entries_with_score=len(scored))
