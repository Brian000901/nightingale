"""Regression tests for the separator's download progress bridge."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_download import report_separator_download, set_download_sink


class FakeBar:
    def __init__(self, **kwargs):
        self.n = 0
        self.closed = False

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


if __name__ == "__main__":
    unittest.main()
