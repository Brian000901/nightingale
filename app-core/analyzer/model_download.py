"""Report audio-separator downloads without replacing its HTTP/cache logic."""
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
