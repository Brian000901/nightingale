"""Report native model downloads without replacing HTTP or cache logic."""
import os
import time
from contextlib import contextmanager

_sink = None


def set_download_sink(sink):
    global _sink
    _sink = sink


@contextmanager
def report_separator_download(module, model, output_path):
    # Analyzer jobs are serial. Scope the upstream tqdm override to this one
    # file, retaining the original downloader's fallback and checksum checks.
    original_tqdm = module.tqdm
    filename = os.path.basename(output_path)
    active = False

    def emit(phase, downloaded=0, total=None):
        nonlocal active
        active = phase != "finished"
        if _sink is not None:
            _sink({
                "type": "model_download", "model": model, "file_name": filename,
                "downloaded_bytes": downloaded, "total_bytes": total,
                "phase": phase, "active": active,
            })

    class ReportingBar:
        def __init__(self, bar, total):
            self._bar = bar
            self.total = total if total and total > 0 else None
            self.downloaded = 0
            self.last_emit = time.monotonic()
            emit("downloading", 0, self.total)

        def update(self, count=1):
            result = self._bar.update(count)
            self.downloaded += count
            # Content-length may describe compressed bytes rather than the
            # decompressed bytes returned by iter_content.
            if self.total is not None and self.downloaded > self.total:
                self.total = None
            now = time.monotonic()
            if now - self.last_emit >= 0.5:
                emit("downloading", self.downloaded, self.total)
                self.last_emit = now
            return result

        def close(self):
            self._bar.close()
            emit("verifying", self.downloaded, self.total)

        def __getattr__(self, name):
            return getattr(self._bar, name)

    def reporting_tqdm(*args, **kwargs):
        return ReportingBar(original_tqdm(*args, **kwargs), kwargs.get("total"))

    if not os.path.isfile(output_path):
        emit("connecting")
    module.tqdm = reporting_tqdm
    try:
        yield
    finally:
        module.tqdm = original_tqdm
        if active:
            emit("finished")


class _DownloadTracker:
    """Present one active file at a time, even for concurrent model shards.

    Only observe the upstream downloader's counters. Do not change what it
    downloads, how it resumes, verifies or stores a file, or whether it uses Xet.
    """

    def __init__(self, model):
        import threading
        self.model = model
        self.lock = threading.RLock()
        self.files = {}
        self.current = None

    def _emit(self, file, phase):
        if _sink is not None:
            _sink({
                "type": "model_download",
                "model": self.model,
                "file_name": file["name"],
                "downloaded_bytes": file["done"],
                "total_bytes": file["total"],
                "phase": phase,
                "active": phase != "finished",
            })

    def start(self, name, total=None, initial=0):
        key = object()
        with self.lock:
            self.files[key] = {
                "name": name or "model weights",
                "total": int(total) if total and total > 0 else None,
                "done": max(0, int(initial or 0)),
                "last": time.monotonic(),
            }
            file = self.files[key]
            if file["total"] is not None and file["done"] > file["total"]:
                file["total"] = None
            if self.current is None:
                self.current = key
                self._emit(file, "downloading")
        return key

    def update(self, key, count):
        with self.lock:
            file = self.files.get(key)
            if file is None:
                return
            file["done"] = max(0, file["done"] + int(count))
            if file["total"] is not None and file["done"] > file["total"]:
                file["total"] = None
            now = time.monotonic()
            if key == self.current and (now - file["last"] >= 0.5
                                        or file["done"] == file["total"]):
                file["last"] = now
                self._emit(file, "downloading")

    def finish(self, key, successful):
        with self.lock:
            file = self.files.pop(key, None)
            if file is None or key != self.current:
                return
            if successful:
                self._emit(file, "verifying")
            self.current = next(iter(self.files), None)
            if self.current is not None:
                self._emit(self.files[self.current], "downloading")
            else:
                self._emit(file, "finished")

    def clear(self):
        with self.lock:
            if self.current is not None:
                self._emit(self.files[self.current], "finished")
            self.files.clear()
            self.current = None


class _ObservedBar:
    """Wrap updates without substituting the native tqdm implementation."""
    def __init__(self, bar, tracker, key):
        self._bar = bar
        self._tracker = tracker
        self._key = key

    def update(self, n=1):
        result = self._bar.update(n)
        self._tracker.update(self._key, n)
        return result

    def __getattr__(self, name):
        return getattr(self._bar, name)


@contextmanager
def _observe_hf_module(module, tracker):
    original = getattr(module, "_get_progress_bar_context", None)
    if not callable(original):
        yield
        return

    @contextmanager
    def observed_context(*args, **kwargs):
        name = str(kwargs.get("name", ""))
        desc = str(kwargs.get("desc") or "")
        # Snapshot counters enumerate files, not bytes. Modern Xet reports
        # reconstruction and transfer separately; only reconstruction has a
        # known per-file size. HTTP GET reports actual received file bytes.
        is_file = "http_get" in name or (
            "xet_get" in name and "downloading bytes" not in desc.lower()
            and "transfer" not in name.lower()
        )
        with original(*args, **kwargs) as bar:
            if not is_file:
                yield bar
                return
            key = tracker.start(desc, kwargs.get("total"), kwargs.get("initial", 0))
            success = False
            try:
                yield _ObservedBar(bar, tracker, key)
                success = True
            finally:
                tracker.finish(key, success)

    module._get_progress_bar_context = observed_context
    try:
        yield
    finally:
        module._get_progress_bar_context = original


@contextmanager
def report_hf_downloads(model):
    """Observe downloads requested by from_pretrained, never prefetch a repo.

    The progress hook is optional across hub releases. Unsupported versions
    retain their original loading behavior and Nightingale's phase display.
    """
    import importlib
    from contextlib import ExitStack
    tracker = _DownloadTracker(model)
    with ExitStack() as stack:
        for module_name in ("huggingface_hub.file_download",
                            "huggingface_hub.utils._xet_progress_reporting"):
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
            stack.enter_context(_observe_hf_module(module, tracker))
        try:
            yield
        finally:
            tracker.clear()


@contextmanager
def report_torch_downloads(hub, model):
    """Observe torch.hub's own byte progress bar, retaining native hash checks."""
    original = getattr(hub, "tqdm", None)
    if not callable(original):
        yield
        return
    tracker = _DownloadTracker(model)

    class NativeBar(_ObservedBar):
        def __enter__(self):
            self._bar.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            try:
                return self._bar.__exit__(exc_type, exc, tb)
            finally:
                tracker.finish(self._key, exc_type is None)

        def close(self):
            try:
                return self._bar.close()
            finally:
                tracker.finish(self._key, False)

    def observed_tqdm(*args, **kwargs):
        bar = original(*args, **kwargs)
        if kwargs.get("unit") != "B":
            return bar
        key = tracker.start(kwargs.get("desc") or "model weights",
                            kwargs.get("total"), kwargs.get("initial", 0))
        return NativeBar(bar, tracker, key)

    hub.tqdm = observed_tqdm
    try:
        yield
    finally:
        hub.tqdm = original
        tracker.clear()
