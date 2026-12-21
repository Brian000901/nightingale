"""Structured per-request observations, independent of pipeline decisions."""

import math
import statistics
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


def bounded_indices(count, limit=24):
    return range(count) if count <= limit else [round(i * (count - 1) / (limit - 1)) for i in range(limit)]


def word_timing_summary(words, detail=False):
    """Numeric evidence only. No lyric text or synthetic confidence."""
    def number(value):
        return round(float(value), 3) if isinstance(value, (int, float)) and math.isfinite(value) else None
    timed = [w for w in words if number(w.get("start")) is not None and number(w.get("end")) is not None]
    scores = [number(w.get("score")) for w in words if number(w.get("score")) is not None]
    summary = {"entries": len(words), "timed": len(timed), "estimated": sum(w.get("estimated") is True for w in words),
               "scored": len(scores), "start": number(timed[0]["start"]) if timed else None,
               "end": number(timed[-1]["end"]) if timed else None}
    if scores:
        summary.update(score_min=min(scores), score_median=round(statistics.median(scores), 3), score_max=max(scores))
    if detail:
        summary["word_samples"] = [{"index": i, "start": number(words[i].get("start")), "end": number(words[i].get("end")),
                                    "score": number(words[i].get("score")), "estimated": words[i].get("estimated") is True}
                                   for i in bounded_indices(len(words), 12)]
    return summary


def alignment_windows(backend, language, inputs, outputs, *, metrics=None, seconds=None, audio_seconds=None):
    if _sink is None:
        return
    rows = []
    for i in bounded_indices(len(inputs)):
        source = inputs[i]
        result = outputs[i] if i < len(outputs) and outputs[i] else {}
        row = {"index": i, "input_start": source.get("start"), "input_end": source.get("end"),
               "target_chars": len(source.get("text") or ""), "output": word_timing_summary(result.get("words", []))}
        if metrics is not None and i < len(metrics):
            row["ctc"] = metrics[i]
        rows.append(row)
    event("alignment", "alignment_windows", "measured", backend=backend, language=language,
          windows=len(inputs), window_samples=rows, seconds=seconds, audio_seconds=audio_seconds)


def mixed_timing(index, window, part, acoustic, corrected, outcome, reason=None):
    if _sink is None or index >= 24:
        return
    event("quality", "mixed_english_window", outcome, index=index, language="en",
          input_window=[window.get("start"), window.get("end")], source_gap=part.get("gap"),
          active_window=part.get("active_window"), acoustic=acoustic,
          corrected=word_timing_summary(corrected, detail=True), reason=reason)


def enabled():
    return _sink is not None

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
          estimated_entries=sum(w.get("estimated") is True for w in words), entries_with_score=len(scored),
          score_min=min(scored) if scored else None, score_median=statistics.median(scored) if scored else None,
          score_max=max(scored) if scored else None)
    event("quality", "final_line_timing", "measured", lines=len(segments), samples=[
        {"index": i, "start": segments[i].get("start"), "end": segments[i].get("end"),
         "words": word_timing_summary(segments[i].get("words", []))} for i in bounded_indices(len(segments))])

    english_lines = [i for i, segment in enumerate(segments) if any(
        char.isascii() and char.isalpha() for char in (segment.get("text") or ""))]
    if english_lines:
        event("quality", "final_english_timing", "measured", lines=len(english_lines), samples=[
            {"index": i, "start": segments[i].get("start"), "end": segments[i].get("end"),
             "words": word_timing_summary(segments[i].get("words", []), detail=True)}
            for i in (english_lines[j] for j in bounded_indices(len(english_lines), 12))])
