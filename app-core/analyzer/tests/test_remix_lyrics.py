"""Verify original-mix text using independent ASR, without downloading models."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Isolate only heavy GPU/model imports, even in the lightweight CI job.
spec = importlib.util.spec_from_file_location(
    "remix_transcribe_test", Path(__file__).resolve().parents[1] / "transcribe.py")
transcribe = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {
    "gpu": types.SimpleNamespace(hard_free_gpu=Mock()),
    "analyzer_compat": types.SimpleNamespace(progress=Mock(), align_with_fallback=Mock(), get_align_backend=Mock()),
}):
    spec.loader.exec_module(transcribe)


class RemixLyricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "lyrics.json"
        # Synthetic text, not song lyrics from a provider.
        self.lines = ["架空のテスト文章です。", "動作確認用の文字列です。"]
        self.path.write_text(json.dumps({"lines": self.lines, "verify_remix": True}), encoding="utf-8")
        self.raw = [{"text": "架空のテスト文章です 動作確認用の文字列です", "start": 0, "end": 12}]

    def test_matches_sung_text_ignores_punctuation_and_readings(self):
        self.assertTrue(transcribe._remix_words_match(
            ["{架空|かくう}のテスト文章です！", self.lines[1]], self.raw))
        self.assertFalse(transcribe._remix_words_match(self.lines, []))
        self.assertFalse(transcribe._remix_words_match(self.lines, [{"text": "違う文章を読み上げます 全く別の内容です"}]))
        self.assertFalse(transcribe._remix_words_match(self.lines, [{"text": self.lines[0]}]))
        self.assertFalse(transcribe._remix_words_match(self.lines, self.raw * 2))

    def test_verified_lyrics_realign_and_remove_marker(self):
        expected = {"segments": [{"text": "test"}], "source": "lyrics"}
        align = Mock(return_value=expected)
        with patch.dict(sys.modules, {"align": types.SimpleNamespace(align_lyrics=align)}):
            with patch.object(transcribe, "_filter_hallucinations", return_value=self.raw):
                self.assertIs(transcribe._try_remix_lyrics(
                    self.path, self.raw, 18, "vocals", "cpu", None, None), expected)
        align.assert_called_once()
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), {"lines": self.lines})

    def test_different_lyrics_are_not_aligned_or_retained(self):
        align = Mock()
        wrong = [{"text": "this is a completely different test phrase", "start": 0, "end": 12}]
        with patch.dict(sys.modules, {"align": types.SimpleNamespace(align_lyrics=align)}):
            with patch.object(transcribe, "_filter_hallucinations", return_value=wrong):
                self.assertIsNone(transcribe._try_remix_lyrics(
                    self.path, wrong, 18, "vocals", "cpu", None, None))
        align.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_failed_alignment_discards_candidate(self):
        align = Mock(side_effect=RuntimeError("alignment failed"))
        with patch.dict(sys.modules, {"align": types.SimpleNamespace(align_lyrics=align)}):
            with patch.object(transcribe, "_filter_hallucinations", return_value=self.raw):
                self.assertIsNone(transcribe._try_remix_lyrics(
                    self.path, self.raw, 18, "vocals", "cpu", None, None))
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
