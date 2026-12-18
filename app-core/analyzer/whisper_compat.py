"""PyTorch / device compatibility helpers for Nightingale analyzer."""

import torch

from gpu import hard_free_gpu, log_vram, reset_peak_stats, vram_snapshot, gpu_model

_original_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)


torch.load = _patched_torch_load


def _default_progress_sink(pct: int, msg: str, download_pct=None):
    print(f"[nightingale:PROGRESS:{pct}] {msg}", flush=True)


_progress_sink = _default_progress_sink


def set_progress_sink(fn):
    global _progress_sink
    _progress_sink = fn or _default_progress_sink


def progress(pct: int, msg: str, download_pct=None):
    try:
        _progress_sink(pct, msg, download_pct)
    except TypeError:
        _progress_sink(pct, msg)


def _format_hf_bytes(num_bytes: float) -> str:
    value = float(max(0.0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.0f} {unit}" if unit in ("B", "KB") else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} GB"


def ensure_hf_model_downloaded(repo_id: str, label: str, base_pct: int) -> str:
    """Ensure a HuggingFace repo is cached locally while streaming live download progress."""
    import threading
    import time

    try:
        from huggingface_hub import snapshot_download
        from tqdm.auto import tqdm as base_tqdm
    except Exception:
        return repo_id

    def _has_complete_weights(snapshot_dir: str) -> bool:
        import json
        from pathlib import Path

        root = Path(snapshot_dir)
        if not root.is_dir():
            return False
        index_file = root / "model.safetensors.index.json"
        if index_file.is_file():
            try:
                index = json.loads(index_file.read_text(encoding="utf-8"))
                shards = set((index.get("weight_map") or {}).values())
                return bool(shards) and all(
                    (root / name).is_file() and (root / name).stat().st_size > 0
                    for name in shards
                )
            except Exception:
                return False
        for single in ("model.safetensors", "pytorch_model.bin"):
            candidate = root / single
            if candidate.is_file() and candidate.stat().st_size > 0:
                return True
        return False

    try:
        cached_dir = snapshot_download(repo_id, local_files_only=True)
        if _has_complete_weights(cached_dir):
            return cached_dir
    except Exception:
        pass

    lock = threading.Lock()
    state = {
        "files_done": 0,
        "files_total": 0,
        "active_bars": {},
        "completed_bytes": 0.0,
        "last_emit": 0.0,
        "last_log": 0.0,
    }

    def emit_state(force: bool = False):
        now = time.monotonic()
        if not force and (now - state["last_emit"]) < 0.25:
            return
        state["last_emit"] = now

        active = state["active_bars"]
        active_done = sum(b["n"] for b in active.values())
        active_total = sum(b["total"] for b in active.values() if b["total"] > 0)
        done_bytes = state["completed_bytes"] + active_done
        total_bytes = state["completed_bytes"] + active_total

        speed = 0.0
        for b in active.values():
            elapsed = max(0.05, now - b["start_time"])
            delta = max(0.0, b["n"] - b["start_n"])
            if delta > 0:
                speed += delta / elapsed

        dl_pct = None
        if total_bytes > 0:
            dl_pct = round(min(100.0, max(0.0, (done_bytes / total_bytes) * 100.0)), 1)
        elif state["files_total"] > 0:
            dl_pct = round(
                min(100.0, max(0.0, (state["files_done"] / state["files_total"]) * 100.0)),
                1,
            )

        file_tag = (
            f" ({state['files_done']}/{state['files_total']})"
            if state["files_total"] > 0
            else ""
        )
        parts = []
        if total_bytes > 0:
            parts.append(f"{_format_hf_bytes(done_bytes)} / {_format_hf_bytes(total_bytes)}")
        elif done_bytes > 0:
            parts.append(_format_hf_bytes(done_bytes))
        if speed > 0:
            parts.append(f"{_format_hf_bytes(speed)}/s")

        pct_text = f" {dl_pct:.1f}%" if dl_pct is not None else ""
        detail_text = f" ({' · '.join(parts)})" if parts else ""
        msg = f"Downloading {label}{file_tag}:{pct_text}{detail_text}"
        progress(base_pct, msg, download_pct=dl_pct)

        if force or (now - state["last_log"]) >= 2.0:
            state["last_log"] = now
            print(f"[nightingale:LOG] {msg}", flush=True)

    class _NightingaleHfTqdm(base_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            self._ng_is_file_counter = (
                isinstance(self.desc, str) and "fetching" in self.desc.lower()
            )
            self._ng_is_bytes = (not self._ng_is_file_counter) and (
                getattr(self, "unit", "") == "B" or bool(getattr(self, "unit_scale", False))
            )
            with lock:
                if self._ng_is_file_counter and self.total:
                    state["files_total"] = int(self.total)
                    state["files_done"] = int(self.n or 0)
                    emit_state(force=True)
                elif self._ng_is_bytes:
                    state["active_bars"][id(self)] = {
                        "n": float(self.n or 0),
                        "total": float(self.total or 0),
                        "start_n": float(self.n or 0),
                        "start_time": time.monotonic(),
                    }
                    emit_state(force=False)

        def display(self, msg=None, pos=None):
            return None

        def refresh(self, nolock=False, lock_args=None):
            return True

        def update(self, n=1):
            res = super().update(n)
            with lock:
                if self._ng_is_file_counter:
                    state["files_done"] = int(self.n or 0)
                    if self.total:
                        state["files_total"] = int(self.total)
                    emit_state(force=False)
                elif self._ng_is_bytes:
                    bar = state["active_bars"].get(id(self))
                    if bar is not None:
                        bar["n"] = float(self.n or 0)
                        if self.total:
                            bar["total"] = float(self.total)
                    emit_state(force=False)
            return res

        def close(self):
            with lock:
                if self._ng_is_bytes:
                    bar = state["active_bars"].pop(id(self), None)
                    if bar is not None:
                        state["completed_bytes"] += max(bar["n"], bar["total"])
                    emit_state(force=True)
                elif self._ng_is_file_counter:
                    state["files_done"] = int(self.n or state["files_done"])
                    emit_state(force=True)
            super().close()

    progress(base_pct, f"Downloading {label}...", download_pct=0.0)
    print(f"[nightingale:LOG] Downloading {label} ({repo_id})...", flush=True)
    local_dir = snapshot_download(repo_id, tqdm_class=_NightingaleHfTqdm)
    progress(base_pct, f"Loading {label}...", download_pct=None)
    return local_dir



def _run_with_torch_hub_progress(label: str, base_pct: int, fn):
    """Temporarily hook torch.hub.download_url_to_file to emit live download progress."""
    import contextlib
    import threading
    import time
    import urllib.request

    lock = threading.Lock()
    state = {"last_emit": 0.0, "last_log": 0.0, "started": False}

    def _download_with_progress(url, dst, hash_prefix=None, progress_bar=True, **kwargs):
        # Support both `progress` kwarg from torch.hub and positional callers.
        del progress_bar, kwargs
        req = urllib.request.Request(url, headers={"User-Agent": "torch.hub"})
        start_time = time.monotonic()
        downloaded = 0
        tmp_dst = f"{dst}.part"
        with urllib.request.urlopen(req) as resp, open(tmp_dst, "wb") as out:
            total_raw = resp.headers.get("Content-Length")
            total = int(total_raw) if total_raw and total_raw.isdigit() else 0
            state["started"] = True
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                with lock:
                    if (now - state["last_emit"]) >= 0.25 or (total > 0 and downloaded >= total):
                        state["last_emit"] = now
                        elapsed = max(0.05, now - start_time)
                        speed = downloaded / elapsed
                        if total > 0:
                            dl_pct = round(min(100.0, max(0.0, (downloaded / total) * 100.0)), 1)
                            msg = (
                                f"Downloading {label}: {dl_pct:.1f}% "
                                f"({_format_hf_bytes(downloaded)} / {_format_hf_bytes(total)} · "
                                f"{_format_hf_bytes(speed)}/s)"
                            )
                        else:
                            dl_pct = None
                            msg = (
                                f"Downloading {label}: {_format_hf_bytes(downloaded)} "
                                f"({_format_hf_bytes(speed)}/s)"
                            )
                        progress(base_pct, msg, download_pct=dl_pct)
                        if (now - state["last_log"]) >= 2.0 or (total > 0 and downloaded >= total):
                            state["last_log"] = now
                            print(f"[nightingale:LOG] {msg}", flush=True)
        import os
        if hash_prefix is not None:
            import hashlib
            sha256 = hashlib.sha256()
            with open(tmp_dst, "rb") as fh:
                for block in iter(lambda: fh.read(64 * 1024), b""):
                    sha256.update(block)
            digest = sha256.hexdigest()
            if not digest.startswith(hash_prefix):
                os.remove(tmp_dst)
                raise RuntimeError(
                    f'invalid hash value (expected "{hash_prefix}", got "{digest}")'
                )
        os.replace(tmp_dst, dst)

    original = getattr(torch.hub, "download_url_to_file", None)
    if original is None:
        return fn()

    def _wrapper(url, dst, hash_prefix=None, progress=True):
        return _download_with_progress(url, dst, hash_prefix=hash_prefix, progress_bar=progress)

    torch.hub.download_url_to_file = _wrapper
    try:
        return fn()
    finally:
        torch.hub.download_url_to_file = original
        if state["started"]:
            progress(base_pct, f"Loading {label}...", download_pct=None)


def run_with_requests_progress(label: str, base_pct: int, fn):
    """Temporarily wrap streamed HTTP downloads (requests / torch.hub) to emit live progress."""
    import threading
    import time

    try:
        import requests
    except Exception:
        return _run_with_torch_hub_progress(label, base_pct, fn)

    lock = threading.Lock()
    state = {"last_emit": 0.0, "last_log": 0.0, "started": False}

    def _wrap_response(resp):
        if resp is None:
            return resp
        total_raw = resp.headers.get("Content-Length") or resp.headers.get("content-length")
        total = int(total_raw) if total_raw and str(total_raw).isdigit() else 0
        # Only track actual binary/model downloads (skip tiny JSON/YAML metadata responses).
        if 0 < total < 1024 * 1024:
            return resp

        orig_iter_content = resp.iter_content

        def _tracked_iter_content(chunk_size=1, decode_unicode=False):
            start_time = time.monotonic()
            downloaded = 0
            state["started"] = True
            for chunk in orig_iter_content(chunk_size=chunk_size, decode_unicode=decode_unicode):
                if chunk:
                    downloaded += len(chunk) if not decode_unicode else len(chunk.encode("utf-8"))
                    now = time.monotonic()
                    with lock:
                        if (now - state["last_emit"]) >= 0.25 or (total > 0 and downloaded >= total):
                            state["last_emit"] = now
                            elapsed = max(0.05, now - start_time)
                            speed = downloaded / elapsed
                            if total > 0:
                                dl_pct = round(min(100.0, max(0.0, (downloaded / total) * 100.0)), 1)
                                msg = (
                                    f"Downloading {label}: {dl_pct:.1f}% "
                                    f"({_format_hf_bytes(downloaded)} / {_format_hf_bytes(total)} · "
                                    f"{_format_hf_bytes(speed)}/s)"
                                )
                            else:
                                dl_pct = None
                                msg = (
                                    f"Downloading {label}: {_format_hf_bytes(downloaded)} "
                                    f"({_format_hf_bytes(speed)}/s)"
                                )
                            progress(base_pct, msg, download_pct=dl_pct)
                            if (now - state["last_log"]) >= 2.0 or (total > 0 and downloaded >= total):
                                state["last_log"] = now
                                print(f"[nightingale:LOG] {msg}", flush=True)
                yield chunk

        resp.iter_content = _tracked_iter_content
        return resp

    orig_session_get = requests.sessions.Session.get

    def _wrapped_session_get(self, url, *args, **kwargs):
        resp = orig_session_get(self, url, *args, **kwargs)
        if kwargs.get("stream"):
            return _wrap_response(resp)
        return resp

    requests.sessions.Session.get = _wrapped_session_get
    try:
        return _run_with_torch_hub_progress(label, base_pct, fn)
    finally:
        requests.sessions.Session.get = orig_session_get
        if state["started"]:
            progress(base_pct, f"Loading {label}...", download_pct=None)


def _ensure_hf_align_model(model_name, language: str, base_pct: int):
    """Pre-download HuggingFace alignment models with live progress before whisperx loads them."""
    repo_id = model_name
    if not repo_id:
        try:
            from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH
            if language in DEFAULT_ALIGN_MODELS_TORCH:
                return None
            repo_id = DEFAULT_ALIGN_MODELS_HF.get(language)
        except Exception:
            return None
    if isinstance(repo_id, str) and "/" in repo_id:
        label = repo_id.split("/")[-1]
        return ensure_hf_model_downloaded(repo_id, label, base_pct=base_pct)
    return repo_id

_align_backend = "whisperx"


def set_align_backend(name):
    """Select the forced-alignment backend:

    - ``"whisperx"`` (default): pure-Python CTC Viterbi.
    - ``"ctc"``: torchaudio ``forced_align`` C++/CUDA kernel.
    - ``"qwen"``: Qwen3-ForcedAligner token-classification model. Handled
      directly by the transcribe/align callers (see ``qwen_align``); when a song
      falls outside its support (unsupported language, over-length audio, or any
      failure) the callers fall through to the wav2vec2 path, where ``_run_align``
      treats any non-``"ctc"`` backend as ``whisperx``.
    - ``"wav2vec2_bert_2pass"``: handled directly by ``align.py``, same as
      ``"qwen"`` above -- a cheap WhisperX pass locates natural pauses'
      line boundaries, then Wav2Vec2-BERT refines each pause-bounded chunk.
      Falls back to the plain WhisperX pass alone (never attempts the
      Wav2Vec2-BERT pass) when no chunk-safe pause structure is found; see
      ``wav2vec2_bert_2pass.py``.
    """
    global _align_backend
    _align_backend = name if name in (
        "whisperx", "ctc", "qwen", "wav2vec2_bert_2pass",
    ) else "whisperx"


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
        align_label = model_name.split("/")[-1] if isinstance(model_name, str) and "/" in model_name else f"align model ({language})"
        resolved_model_name = _ensure_hf_align_model(model_name, language, base_pct=80) or model_name
        progress(80, f"Loading {align_label}...", download_pct=None)
        align_model, metadata = _run_with_torch_hub_progress(
            align_label,
            80,
            lambda: whisperx.load_align_model(
                language_code=language, device=device, model_name=resolved_model_name,
            ),
        )
        held.append(align_model)

        if get_align_backend() == "ctc":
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
                    # Let align_with_fallback's OOM handling retry (it re-enters
                    # _run_align, keeping the fast ctc path, and finally drops to
                    # CPU) instead of silently switching to the slow whisperx path.
                    raise
                print(
                    f"[nightingale:LOG] ctc align backend failed ({e}); "
                    f"falling back to whisperx.align",
                    flush=True,
                )

        return whisperx.align(raw_segments, align_model, metadata, audio, device)


def align_with_fallback(raw_segments, audio, language, device, pre_align_cleanup=None, model_name=None):
    """Run whisperx.align with OOM fallback: retry after cleanup, then CPU.

    ``model_name`` overrides the default WhisperX align model for the given
    language (e.g. swap in slplab's hiragana CTC for ``ja``).
    """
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
