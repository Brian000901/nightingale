"""Verify original-mix text using independent ASR, without downloading models."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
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

    def stage_captions(self):
        captions = ["Synthetic caption line one", "Synthetic caption line two"]
        cache = json.loads(self.path.read_text(encoding="utf-8"))
        cache["automatic_cc_fallback"] = captions
        self.path.write_text(json.dumps(cache), encoding="utf-8")
        return captions

    def test_matches_sung_text_ignores_punctuation_and_readings(self):
        self.assertTrue(transcribe._remix_words_match(
            ["{架空|かくう}のテスト文章です！", self.lines[1]], self.raw))
        self.assertFalse(transcribe._remix_words_match(self.lines, []))
        self.assertFalse(transcribe._remix_words_match(self.lines, [{"text": "違う文章を読み上げます 全く別の内容です"}]))
        self.assertFalse(transcribe._remix_words_match(self.lines, [{"text": self.lines[0]}]))
        self.assertFalse(transcribe._remix_words_match(self.lines, self.raw * 2))

    def test_verified_lyrics_realign_and_remove_marker(self):
        self.stage_captions()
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

    def test_legacy_captions_without_native_times_reuse_asr(self):
        self.stage_captions()
        wrong = [{"text": "different words", "start": 0, "end": 12}]
        align = Mock()
        with patch.dict(sys.modules, {"align": types.SimpleNamespace(align_lyrics=align)}):
            with patch.object(transcribe, "_filter_hallucinations", return_value=wrong):
                self.assertIsNone(transcribe._try_remix_lyrics(
                    self.path, wrong, 18, "vocals", "cpu", None, None))
        align.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_timed_remix_caption_fallback_retains_native_cues(self):
        lines = ["Early lyric line", "Later lyric line"]
        payload = {"lines": lines, "lyrics_provider": "youtube_auto", "timed_lyrics": {
            "format": "youtube_cc_lines", "duration": 18., "data": [
                {"text": lines[0], "start": 1., "end": 4.},
                {"text": lines[1], "start": 11., "end": 14.},
            ]}}
        reference = json.loads(self.path.read_text(encoding="utf-8"))
        reference["automatic_cc_fallback"] = payload
        self.path.write_text(json.dumps(reference), encoding="utf-8")
        wrong = [{"text": "different words", "start": 0, "end": 12}]
        result = {"segments": [{"text": lines[0], "start": 1., "end": 4.}]}
        align = Mock()
        native = Mock(return_value=result)
        refine = Mock(return_value=result)
        with patch.dict(sys.modules, {
            "align": types.SimpleNamespace(align_lyrics=align),
            "provider_timing": types.SimpleNamespace(native_youtube_captions=native, automatic_caption_rejection=Mock(return_value=None)),
            "short_edit": types.SimpleNamespace(refine_timed_lines=refine),
        }), patch.object(transcribe, "_filter_hallucinations", return_value=wrong), \
             patch.object(transcribe, "load_audio", return_value=np.zeros(18 * transcribe.ALIGNMENT_SAMPLE_RATE)):
            self.assertIs(transcribe._try_remix_lyrics(self.path, wrong, 18., "vocals", "cpu", None, None), result)
        align.assert_not_called()
        native.assert_called_once()
        self.assertTrue(refine.call_args.kwargs["caption"])
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), payload)

    def test_original_alignment_error_also_uses_captions(self):
        captions = self.stage_captions()
        payload = {"lines": captions, "lyrics_provider": "youtube_auto", "timed_lyrics": {"format": "youtube_cc_lines"}}
        reference = json.loads(self.path.read_text(encoding="utf-8"))
        reference["automatic_cc_fallback"] = payload
        self.path.write_text(json.dumps(reference), encoding="utf-8")
        expected = {"segments": [{"text": "caption"}]}
        align = Mock(side_effect=RuntimeError("original alignment failed"))
        with patch.dict(sys.modules, {"align": types.SimpleNamespace(align_lyrics=align),
            "provider_timing": types.SimpleNamespace(native_youtube_captions=Mock(return_value=expected), automatic_caption_rejection=Mock(return_value=None)),
            "short_edit": types.SimpleNamespace(refine_timed_lines=Mock(return_value=expected))}), \
             patch.object(transcribe, "_filter_hallucinations", return_value=self.raw), \
             patch.object(transcribe, "load_audio", return_value=np.zeros(18 * transcribe.ALIGNMENT_SAMPLE_RATE)):
            self.assertIs(transcribe._try_remix_lyrics(
                self.path, self.raw, 18, "vocals", "cpu", None, None), expected)
        align.assert_called_once()
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), payload)

    def test_invalid_native_caption_timing_discards_pending_cache(self):
        for error in (RuntimeError("caption timing failed"), None):
            with self.subTest(error=error):
                self.path.write_text(json.dumps({"lines": self.lines, "verify_remix": True}), encoding="utf-8")
                captions = self.stage_captions()
                reference = json.loads(self.path.read_text(encoding="utf-8"))
                reference["automatic_cc_fallback"] = {"lines": captions, "timed_lyrics": {"format": "youtube_cc_lines"}}
                self.path.write_text(json.dumps(reference), encoding="utf-8")
                wrong = [{"text": "different words", "start": 0, "end": 12}]
                align = Mock()
                with patch.dict(sys.modules, {"align": types.SimpleNamespace(align_lyrics=align),
                    "provider_timing": types.SimpleNamespace(native_youtube_captions=Mock(side_effect=[error]), automatic_caption_rejection=Mock(return_value=None)),
                    "short_edit": types.SimpleNamespace(refine_timed_lines=Mock())}):
                    with patch.object(transcribe, "_filter_hallucinations", return_value=wrong):
                        self.assertIsNone(transcribe._try_remix_lyrics(
                            self.path, wrong, 18, "vocals", "cpu", None, None))
                align.assert_not_called()
                self.assertFalse(self.path.exists())

    def test_rejected_captions_reuse_existing_asr_chunks(self):
        self.stage_captions()
        wrong = [{"text": "different words", "start": 0.0, "end": 1.0}]
        audio = np.ones(transcribe.ALIGNMENT_SAMPLE_RATE, dtype=np.float32)
        asr = Mock(return_value=(wrong, "en"))
        align = Mock(side_effect=RuntimeError("caption alignment failed"))
        expected = {"segments": [{"text": "different words"}], "source": "generated"}
        build = Mock(return_value=expected)
        with patch.dict(sys.modules, {
            "qwen_asr": types.SimpleNamespace(transcribe=asr),
            "align": types.SimpleNamespace(align_lyrics=align),
        }), patch.multiple(
            transcribe,
            load_audio=Mock(return_value=audio),
            detect_vocal_region=Mock(return_value=(0.0, 1.0)),
            normalize_rms=lambda a: a,
            highpass_filter=lambda a: a,
            _filter_hallucinations=Mock(return_value=wrong),
            _build_result_from_raw_segments=build,
        ):
            result = transcribe.transcribe_vocals(
                "vocals", "original", "cpu", detect_instrumental=False,
                remix_lyrics_path=self.path)
        self.assertIs(result, expected)
        asr.assert_called_once()
        align.assert_not_called()
        build.assert_called_once()
        self.assertIs(build.call_args.args[0], wrong)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
