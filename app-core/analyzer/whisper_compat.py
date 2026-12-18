"""PyTorch / device compatibility helpers for Nightingale analyzer."""

import torch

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
    from progress_tracker import get_active_progress_context

    ctx = get_active_progress_context()
    if ctx is not None:
        ctx.emit(status="running", pct=int(pct), msg=str(msg), indeterminate=False)
        return
    _progress_sink(pct, msg)


_align_backend = "mms"

VALID_ALIGN_BACKENDS = (
    "mms",
    "wav2vec2",
    "ctc",
    "whisperx",
    "qwen",
    "wav2vec2_bert_2pass",
)


def set_align_backend(name):
    """Select the forced-alignment backend:

    - ``"mms"`` (default): MMS-300M forced aligner (CC-BY-NC-4.0, on-demand
      download) with automatic fallback to ``wav2vec2`` -> ``ctc`` -> ``whisperx``.
    - ``"wav2vec2"``: Apache-2.0 per-language wav2vec2 forced aligner with
      fallback to ``ctc`` -> ``whisperx``.
    - ``"ctc"``: torchaudio ``forced_align`` C++/CUDA kernel.
    - ``"whisperx"``: pure-Python CTC Viterbi.
    - ``"qwen"``: Qwen3-ForcedAligner token-classification model.
    - ``"wav2vec2_bert_2pass"``: two-pass pause-bounded Wav2Vec2-BERT aligner.
    """
    global _align_backend
    _align_backend = name if name in VALID_ALIGN_BACKENDS else "mms"


def get_align_backend() -> str:
    return _align_backend


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def align_device_for(device: str) -> str:
    return "cpu" if device == "mps" else device


def compute_type_for(device: str) -> str:
    if device != "cuda":
        return "int8"
    major, _ = torch.cuda.get_device_capability()
    if major >= 7:
        return "float16"
    return "int8"


def load_whisper_model(model_name, device, compute_type, **kwargs):
    """whisperx.load_model, falling back to CPU when CTranslate2 lacks CUDA."""
    import whisperx

    if device == "cuda":
        import ctranslate2

        if ctranslate2.get_cuda_device_count() == 0:
            print(
                "[nightingale:LOG] CTranslate2 has no CUDA support; running Whisper on CPU (int8)",
                flush=True,
            )
            device, compute_type = "cpu", "int8"
    return whisperx.load_model(model_name, device, compute_type=compute_type, **kwargs)


def is_oom(err):
    lower = str(err).lower()
    return "out of memory" in lower or "outofmemoryerror" in lower


def free_gpu():
    """Backwards-compatible alias for :func:`gpu.hard_free_gpu`."""
    hard_free_gpu()


def _run_align(raw_segments, audio, language, device, model_name=None):
    import whisperx
    key_suffix = model_name or language
    with gpu_model(f"wav2vec2:{key_suffix}:{device}") as held:
        if model_name:
            print(
                f"[nightingale:LOG] Loading align model '{model_name}' for "
                f"language='{language}' on device='{device}'",
                flush=True,
            )
        else:
            print(
                f"[nightingale:LOG] Loading align model for language='{language}' on device='{device}'",
                flush=True,
            )
        align_model, metadata = whisperx.load_align_model(
            language_code=language, device=device, model_name=model_name,
        )
        held.append(align_model)

        if get_align_backend() in ("ctc", "mms", "wav2vec2"):
            try:
                import ctc_align
                print(
                    f"[nightingale:LOG] Aligning with torchaudio forced_align (ctc) on {device}",
                    flush=True,
                )
                return ctc_align.ctc_align(
                    raw_segments, align_model, metadata, audio, device,
                )
            except Exception as e:
                if is_oom(e):
                    raise
                print(
                    f"[nightingale:LOG] ctc align backend failed ({e}); "
                    f"falling back to whisperx.align",
                    flush=True,
                )

        return whisperx.align(raw_segments, align_model, metadata, audio, device)


def align_with_fallback(raw_segments, audio, language, device, pre_align_cleanup=None, model_name=None):
    """Run whisperx.align with OOM fallback: retry after cleanup, then CPU."""
    try:
        return _run_align(raw_segments, audio, language, device, model_name=model_name)
    except Exception as e:
        if not is_oom(e):
            raise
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
