"""PyTorch / device compatibility helpers for Nightingale analyzer."""

import torch
from diagnostics import event, timed

from gpu import hard_free_gpu, log_vram, reset_peak_stats, vram_snapshot, gpu_model

_original_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)


torch.load = _patched_torch_load


def _default_progress_sink(pct: int, msg: str):
    print(f"[nightingale:PROGRESS:{pct}] {msg}", flush=True)


_progress_sink = _default_progress_sink


def set_progress_sink(fn):
    global _progress_sink
    _progress_sink = fn or _default_progress_sink


def progress(pct: int, msg: str):
    _progress_sink(pct, msg)


ALIGN_BACKENDS = ("wav2vec2", "ctc", "whisperx", "qwen", "wav2vec2_bert_2pass")
_align_backend = "wav2vec2"


def set_align_backend(name):
    global _align_backend
    _align_backend = name if name in ALIGN_BACKENDS else "wav2vec2"


def get_align_backend():
    return _align_backend


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def align_device_for(device: str) -> str:
    return "cpu" if device == "mps" else device


def is_oom(err):
    lower = str(err).lower()
    return "out of memory" in lower or "outofmemoryerror" in lower


def free_gpu():
    """Backwards-compatible alias for :func:`gpu.hard_free_gpu`."""
    hard_free_gpu()


@timed("forced_alignment")
def _run_align(raw_segments, audio, language, device, model_name=None):
    from wav2vec2_align import align
    if get_align_backend() == "whisperx":
        # Legacy installations may still have WhisperX. Do not install it
        # into a running Torch/Transformers environment.
        try:
            import whisperx
        except Exception as e:
            event("alignment", "whisperx", "fallback", reason=str(e)[:1000])
            print(f"[nightingale:LOG] WhisperX unavailable ({e}); using direct wav2vec2 Viterbi", flush=True)
        else:
            try:
                event("alignment", "whisperx", "started", device=device, language=language, model=model_name)
                with gpu_model(f"whisperx:{model_name or language}:{device}") as held:
                    progress(80, "Loading WhisperX alignment model...")
                    align_model, metadata = whisperx.load_align_model(
                        language_code=language, device=device, model_name=model_name)
                    held.append(align_model)
                    progress(81, "Aligning lyric timestamps with WhisperX...")
                    return whisperx.align(raw_segments, align_model, metadata, audio, device)
            except Exception as e:
                if is_oom(e):
                    raise
                event("alignment", "whisperx", "fallback", reason=str(e)[:1000])
                print(f"[nightingale:LOG] WhisperX failed ({e}); using direct wav2vec2 Viterbi", flush=True)
    event("alignment", "wav2vec2", "started", device=device, language=language, model=model_name)
    return align(raw_segments, audio, language, device, model_name,
                 algorithm="viterbi" if get_align_backend() == "whisperx" else "auto")


def align_with_fallback(raw_segments, audio, language, device, pre_align_cleanup=None, model_name=None):
    """Run wav2vec2 CTC with OOM fallback: retry after cleanup, then CPU.

    ``model_name`` overrides the default wav2vec2 align model for the given
    language (e.g. swap in slplab's hiragana CTC for ``ja``).
    """
    try:
        return _run_align(raw_segments, audio, language, device, model_name=model_name)
    except Exception as e:
        if not is_oom(e):
            raise
        event("alignment", "fallback", "retry", reason="GPU out of memory", device=device)
        log_vram("oom:align_attempt1")

    if pre_align_cleanup:
        print(
            f"[nightingale:LOG] Alignment OOM, freeing other models and retrying on {device}",
            flush=True,
        )
        try:
            pre_align_cleanup()
        except Exception:
            pass
        try:
            return _run_align(raw_segments, audio, language, device, model_name=model_name)
        except Exception as e2:
            if not is_oom(e2):
                raise
            log_vram("oom:align_attempt2")

    print("[nightingale:LOG] Alignment OOM, falling back to CPU", flush=True)
    return _run_align(raw_segments, audio, language, "cpu", model_name=model_name)
