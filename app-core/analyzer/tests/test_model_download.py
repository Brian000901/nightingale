"""Regression tests for native download progress reporting."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from contextlib import contextmanager
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_download import report_separator_download, report_hf_downloads, report_torch_downloads, set_download_sink


class FakeBar:
    def __init__(self, **kwargs):
        self.n = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def update(self, count):
        self.n += count

    def close(self):
        self.closed = True


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.module = SimpleNamespace(tqdm=FakeBar)
        set_download_sink(self.events.append)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(set_download_sink, None)
        self.path = os.path.join(self.temp.name, "model.ckpt")

    def test_streaming_progress_and_verification(self):
        with patch("model_download.time.monotonic", side_effect=[0, 0.6, 1.2]):
            with report_separator_download(self.module, "Karaoke", self.path):
                bar = self.module.tqdm(total=100)
                bar.update(20)
                bar.update(80)
                bar.close()
                self.assertTrue(bar._bar.closed)
                self.assertEqual(self.events[-1]["phase"], "verifying")
                self.assertTrue(self.events[-1]["active"])
        self.assertEqual([e["phase"] for e in self.events],
                         ["connecting", "downloading", "downloading", "downloading", "verifying", "finished"])
        self.assertEqual(self.events[-2]["downloaded_bytes"], 100)
        self.assertEqual(self.events[-2]["total_bytes"], 100)
        self.assertEqual(self.events[-2]["file_name"], "model.ckpt")
        self.assertFalse(self.events[-1]["active"])
        self.assertIs(self.module.tqdm, FakeBar)

    def test_cache_hit_does_not_emit(self):
        open(self.path, "wb").close()
        with report_separator_download(self.module, "Karaoke", self.path):
            pass
        self.assertEqual(self.events, [])
        self.assertIs(self.module.tqdm, FakeBar)

    def test_error_clears_indicator_and_restores_downloader(self):
        with self.assertRaisesRegex(RuntimeError, "network failure"):
            with report_separator_download(self.module, "Karaoke", self.path):
                raise RuntimeError("network failure")
        self.assertFalse(self.events[-1]["active"])
        self.assertIs(self.module.tqdm, FakeBar)

    def test_unknown_or_compressed_content_length(self):
        for total in (0, 10):
            self.events.clear()
            with report_separator_download(self.module, "Karaoke", self.path):
                bar = self.module.tqdm(total=total)
                bar.update(30)
                bar.close()
                self.assertIsNone(self.events[-1]["total_bytes"])
                self.assertEqual(self.events[-1]["downloaded_bytes"], 30)


    def test_hf_observes_native_bytes_not_snapshot_file_counts(self):
        bars = []

        @contextmanager
        def native_context(**kwargs):
            bar = FakeBar(**kwargs)
            bars.append(bar)
            with bar:
                yield bar

        module = SimpleNamespace(_get_progress_bar_context=native_context)
        with patch("importlib.import_module", side_effect=[module, ImportError()]):
            with report_hf_downloads("Japanese alignment"):
                with module._get_progress_bar_context(name="snapshot_download", total=3) as bar:
                    bar.update(1)
                self.assertEqual(self.events, [])
                with module._get_progress_bar_context(name="huggingface_hub.http_get", desc="model.safetensors", total=100, initial=30) as bar:
                    self.assertEqual(self.events[-1]["downloaded_bytes"], 30)
                    bar.update(n=70)
                    self.assertEqual(self.events[-1]["downloaded_bytes"], 100)
                    self.assertEqual(self.events[-1]["total_bytes"], 100)
                self.assertFalse(self.events[-1]["active"])
        self.assertIs(module._get_progress_bar_context, native_context)
        self.assertTrue(all(bar.closed for bar in bars))
        self.assertEqual([e["phase"] for e in self.events], ["downloading", "downloading", "verifying", "finished"])

    def test_hf_concurrent_shards_unknown_total_and_error(self):
        @contextmanager
        def native_context(**kwargs):
            yield FakeBar(**kwargs)

        module = SimpleNamespace(_get_progress_bar_context=native_context)
        with patch("importlib.import_module", side_effect=[module, ImportError()]):
            with report_hf_downloads("Qwen"):
                with module._get_progress_bar_context(name="http_get", desc="first", total=100) as first:
                    with module._get_progress_bar_context(name="http_get", desc="second", total=None) as second:
                        second.update(12)
                        self.assertEqual(self.events[-1]["file_name"], "first")
                        first.update(100)
                    # Completing a hidden concurrent file must not hide the active one.
                    self.assertTrue(self.events[-1]["active"])
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    with module._get_progress_bar_context(name="http_get", desc="unknown", total=None) as bar:
                        bar.update(5)
                        raise RuntimeError("interrupted")
                self.assertEqual(self.events[-1]["file_name"], "unknown")
                self.assertIsNone(self.events[-1]["total_bytes"])
                self.assertEqual(self.events[-1]["downloaded_bytes"], 5)
                self.assertFalse(self.events[-1]["active"])
        self.assertIs(module._get_progress_bar_context, native_context)

    def test_torch_progress_and_cache_hit(self):
        with report_torch_downloads(self.module, "Demucs"):
            pass
        self.assertEqual(self.events, [])
        with report_torch_downloads(self.module, "Demucs"):
            with self.module.tqdm(total=40, unit="B") as bar:
                bar.update(40)
                self.assertEqual(self.events[-1]["downloaded_bytes"], 40)
            self.assertTrue(bar._bar.closed)
        self.assertEqual([e["phase"] for e in self.events], ["downloading", "downloading", "verifying", "finished"])
        self.assertIs(self.module.tqdm, FakeBar)


if __name__ == "__main__":
    unittest.main()
