"""GPU lifecycle and bounded host-memory model reuse for the serialized analyzer."""

from __future__ import annotations

import gc
import os
import time
from diagnostics import event
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

import torch

_GIB = 1024 ** 3
_RAM_RESERVE = int(1.5 * _GIB)


@dataclass
class _ModelEntry:
    value: object
    model: object
    size: int
    device: str


# Only one cached model may be resident on an accelerator. Inactive weights
# stay on the host when RAM permits, and the idle server watchdog bounds
# their lifetime across queue requests.
_models: OrderedDict = OrderedDict()
_active_key = None


def _memory_status():
    """Return (physical RAM, available RAM) without another dependency."""
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available",
                        "virtual_total", "virtual_available", "extended")]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total, status.available
        else:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total = os.sysconf("SC_PHYS_PAGES") * page_size
            try:
                with open("/proc/meminfo", encoding="ascii") as info:
                    for line in info:
                        if line.startswith("MemAvailable:"):
                            return total, int(line.split()[1]) * 1024
            except OSError:
                pass
            return total, os.sysconf("SC_AVPHYS_PAGES") * page_size
    except (OSError, ValueError, AttributeError):
        pass
    return None, None


def _model_size(model):
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _make_host_room(extra=0, *, storing=False, exclude=None):
    """Evict oldest parked weights until the host cache and RAM fit."""
    while True:
        total, available = _memory_status()
        limit = min(6 * _GIB, total // 3) if total else 2 * _GIB
        parked = [(key, entry) for key, entry in _models.items() if entry.device == "cpu" and key != exclude]
        cached_bytes = sum(entry.size for _, entry in parked)
        over_budget = cached_bytes + (extra if storing else 0) > limit
        low_ram = available is not None and available < extra + _RAM_RESERVE
        if not over_budget and not low_ram:
            return True
        # A large model must not displace all the smaller models required
        # again on the next song just to park its own weights.
        candidates = [(key, entry) for key, entry in parked
                      if not storing or extra < 2 * _GIB or entry.size >= extra / 2]
        if not candidates:
            return False
        key, _ = candidates[0]
        del parked, candidates, _
        _models.pop(key)
        event("model", str(key[0]), "evicted", reason="Host memory budget")
        print(f"[nightingale:LOG] Evicted parked model {key[0]}", flush=True)
        gc.collect()


def _park_active():
    global _active_key
    key, _active_key = _active_key, None
    if key is None or key not in _models:
        return
    entry = _models[key]
    if entry.device == "cpu":
        if not _make_host_room(entry.size, storing=True, exclude=key):
            _models.pop(key)
        return
    if _make_host_room(entry.size, storing=True, exclude=key):
        try:
            entry.model.to("cpu")
            entry.device = "cpu"
            return
        except Exception:
            pass
    _models.pop(key, None)


@contextmanager
def cached_model(key, device, loader, model_of, *, loading_bytes=0):
    """Reuse a model and its processor; cache parked weights within host RAM."""
    global _active_key
    if _active_key is not None and _active_key != key:
        hard_free_gpu("model_switch")
    entry = _models.pop(key, None)
    started = time.perf_counter()
    try:
        if entry is None:
            _make_host_room(loading_bytes)
            load_started = time.perf_counter()
            value = loader()
            load_seconds = time.perf_counter() - load_started
            model = model_of(value)
            if model is None:
                try:
                    yield value
                finally:
                    move_to_cpu(value)
                    hard_free_gpu("uncached_model")
                return
            entry = _ModelEntry(value, model, _model_size(model), device)
            transfer_started = time.perf_counter()
            model.to(device).eval()
            event("model", str(key[0]), "loaded", device=device, seconds=time.perf_counter()-started,
                  loader_seconds=load_seconds, device_transfer_seconds=time.perf_counter()-transfer_started)
            print(f"[nightingale:LOG] Loaded model {key[0]}", flush=True)
        else:
            transfer_seconds = 0.0
            if entry.device != device:
                transfer_started = time.perf_counter()
                entry.model.to(device).eval()
                transfer_seconds = time.perf_counter() - transfer_started
                entry.device = device
            event("model", str(key[0]), "reused", device=device, seconds=time.perf_counter()-started,
                  device_transfer_seconds=transfer_seconds)
            print(f"[nightingale:LOG] Reusing model {key[0]} on {device}", flush=True)
        _models[key] = entry
        _active_key = key
        yield entry.value
    except BaseException:
        _models.pop(key, None)
        _active_key = None
        if entry is not None and _make_host_room(entry.size):
            move_to_cpu(entry.model)
        hard_free_gpu("failed_model")
        raise


def _cuda_available() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def _mps_available() -> bool:
    try:
        return torch.backends.mps.is_available()
    except Exception:
        return False


def vram_snapshot() -> dict:
    """Return current/peak GPU memory usage in MiB, or empty dict if neither CUDA nor MPS."""
    mib = 1024 * 1024
    if _cuda_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return {
            "allocated": torch.cuda.memory_allocated() // mib,
            "reserved": torch.cuda.memory_reserved() // mib,
            "peak_alloc": torch.cuda.max_memory_allocated() // mib,
            "peak_reserved": torch.cuda.max_memory_reserved() // mib,
        }
    if _mps_available():
        try:
            return {
                "allocated": torch.mps.current_allocated_memory() // mib,
                "reserved": torch.mps.driver_allocated_memory() // mib,
            }
        except Exception:
            pass
    return {}


def log_vram(tag: str) -> None:
    snap = vram_snapshot()
    if not snap:
        return
    parts = [f"{key}={value}MiB" for key, value in snap.items()]
    print(f"[nightingale:LOG] [vram:{tag}] " + " ".join(parts), flush=True)


def reset_peak_stats() -> None:
    if not _cuda_available():
        return
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def hard_free_gpu(tag: str = "") -> None:
    """Aggressively free GPU memory: gc x2, sync, empty_cache, (ipc_collect on CUDA)."""
    started = time.perf_counter()
    _park_active()
    for _ in range(2):
        gc.collect()
    if _cuda_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    elif _mps_available():
        # MPS's caching allocator holds freed buffers until emptied; on Apple
        # Silicon's unified memory that cache shows up directly as process RSS.
        try:
            torch.mps.synchronize()
        except Exception:
            pass
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    if tag:
        log_vram(f"after_free:{tag}")
    elapsed = time.perf_counter() - started
    if elapsed >= 0.05:
        event("model", "gpu_cleanup", "completed", reason=tag or "phase boundary", seconds=elapsed)


def move_to_cpu(model) -> None:
    """Best-effort eviction of model weights from VRAM to host RAM.

    Handles torch modules (``.to``), ctranslate2 models (``unload_model``), and
    the wrapper objects whisperx and the VAD use (recurses into their known
    model-bearing attributes). ctranslate2 does not respond to ``.to()``; its
    weights are freed with ``unload_model()``, so missing that call leaves the
    Whisper model resident on the GPU until the Python object is garbage
    collected, which is too late for the next analysis phase.
    """
    if model is None:
        return
    unload = getattr(model, "unload_model", None)
    if callable(unload):
        try:
            unload()
        except Exception:
            pass
        return
    for attr in ("model", "model_run_obj", "model_instance", "model_run", "separator", "vad_model", "vad_pipeline", "segmentation"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            try:
                move_to_cpu(inner)
            except Exception:
                pass
    try:
        to = getattr(model, "to", None)
        if callable(to):
            to("cpu")
            return
    except Exception:
        pass
    try:
        cpu = getattr(model, "cpu", None)
        if callable(cpu):
            cpu()
    except Exception:
        pass


def release(model, name: str = "") -> None:
    """Move ``model`` to CPU, drop the reference, and free GPU memory."""
    try:
        move_to_cpu(model)
    except Exception:
        pass
    del model
    hard_free_gpu(name)


@contextmanager
def gpu_model(name: str):
    """Context manager that guarantees GPU cleanup for the model(s) it holds.

    Usage:
        with gpu_model("demucs") as held:
            model = load_demucs()
            held.append(model)
            ...

    On exit (success or exception), every model in ``held`` is moved to CPU,
    references are dropped, and GPU memory is forcibly reclaimed.
    """
    if _active_key is not None:
        hard_free_gpu("model_switch")
    log_vram(f"before_load:{name}")
    holder: list = []
    try:
        yield holder
    finally:
        for m in holder:
            try:
                move_to_cpu(m)
            except Exception:
                pass
        holder.clear()
        hard_free_gpu(name)


def end_of_song_cleanup() -> None:
    """Release active device weights; keep bounded parked model weights."""
    hard_free_gpu("end_of_song")
