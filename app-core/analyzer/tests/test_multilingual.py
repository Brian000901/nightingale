"""Regression checks for supplied lyrics with multiple writing systems."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import multilingual


class MultilingualTests(unittest.TestCase):
    def test_script_boundary_preserves_accents_and_hangul(self):
        lines = ["Hello 안녕, salut!", "Level은 결정", "Je t'écoute", "セーノ！"]
        self.assertTrue(multilingual.needs_multilingual(lines))
        self.assertEqual(multilingual.dominant_script_language("\n".join(lines)), "en")
        self.assertEqual(multilingual._alignment_text("Level은 결정"), "Level 은 결정")
        self.assertEqual(multilingual._alignment_text("Je t'écoute"), "Je t'écoute")
        self.assertFalse(multilingual.needs_multilingual(["これは日本語の歌", "English chorus"]))

    def test_mixed_words_keep_source_spelling_time_and_reading_language(self):
        line = "Hello, 안녕, salut! セーノ！"
        words = [{"word": text, "start": i, "end": i + 0.8}
                 for i, text in enumerate(("Hello", "안녕", "salut", "セーノ"))]

        def reading(entries, language):
            entries[0]["reading"] = {"ko": "annyeong", "ja": "seeno"}[language]

        with patch.object(multilingual.cjk, "attach_reading", side_effect=reading):
            segment = multilingual._line_from_units(line, words, 0.0, 4.0)
        self.assertEqual(segment["text"], line)
        self.assertEqual([w["word"] for w in segment["words"]], ["Hello,", "안녕,", "salut!", "セーノ！"])
        self.assertEqual(segment["words"][1]["language"], "ko")
        self.assertEqual(segment["words"][1]["reading"], "annyeong")
        self.assertEqual(segment["words"][3]["language"], "ja")
        self.assertEqual(segment["words"][3]["reading"], "seeno")
        self.assertEqual(segment["end"], 4.0)

    def test_missing_model_tokens_keep_whole_verified_line(self):
        line = "Hello 안녕 salut"
        segment = multilingual._line_from_units(line, [{"word": "Hello", "start": 1., "end": 1.5}], 1., 4.)
        self.assertEqual(len(segment["words"]), 1)
        word = segment["words"][0]
        self.assertEqual((word["word"], word["start"], word["end"], word["estimated"], word["language"]),
                         (line, 1., 4., True, "ko"))

    def test_multilingual_model_uses_default_tokenizer_and_preserves_each_line(self):
        lines = ["Hello 안녕", "Salut セーノ"]
        windows = [(1., 3.), (4., 6.)]
        model = Mock(return_value={"segments": [
            {"words": [{"word": "Hello", "start": 1., "end": 2.}, {"word": "안녕", "start": 2., "end": 3.}]},
            {"words": [{"word": "Salut", "start": 4., "end": 5.}, {"word": "セーノ", "start": 5., "end": 6.}]},
        ]})
        with patch.dict(sys.modules, {"qwen_align": types.SimpleNamespace(qwen_align_with_cpu_fallback=model)}), \
             patch.object(multilingual.cjk, "attach_reading"):
            result = multilingual.align_multilingual_lyrics(lines, np.zeros(16000 * 7), 0., 7., windows)
        self.assertEqual(model.call_args.args[2], None)
        self.assertEqual(result["language"], "mul")
        self.assertEqual([s["text"] for s in result["segments"]], lines)

    def test_verified_overlaps_do_not_become_sequential_targets(self):
        lines = ["Hello 안녕", "Translation", "Salut セーノ"]
        windows = [(1., 5.), (2., 4.), (8., 10.)]
        model = Mock(return_value={"segments": [{"words": [
            {"word": "Salut", "start": 8., "end": 9.}, {"word": "セーノ", "start": 9., "end": 10.}]}]})
        with patch.dict(sys.modules, {"qwen_align": types.SimpleNamespace(qwen_align_with_cpu_fallback=model)}), \
             patch.object(multilingual.cjk, "attach_reading"):
            result = multilingual.align_multilingual_lyrics(lines, np.zeros(16000 * 11), 0., 11., windows)
        self.assertEqual([cue["text"] for cue in result["segments"]], lines)
        self.assertEqual([(cue["start"], cue["end"]) for cue in result["segments"]], windows)
        self.assertEqual(len(model.call_args.args[0]), 1)
        self.assertEqual(model.call_args.args[0][0]["text"], "Salut セーノ")
        self.assertTrue(all(cue["words"][0]["estimated"] for cue in result["segments"][:2]))

    def test_unverified_concurrent_cues_never_get_whole_song_target(self):
        from wav2vec2_align import NoAlignmentError
        lines = ["Hello 안녕", "Translation", "Salut セーノ"]
        windows = [(1., 5.), (2., 4.), (8., 10.)]
        model = Mock(return_value={"segments": []})
        with patch.dict(sys.modules, {"qwen_align": types.SimpleNamespace(qwen_align_with_cpu_fallback=model)}):
            with self.assertRaises(NoAlignmentError):
                multilingual.align_multilingual_lyrics(lines, np.zeros(16000 * 11), 0., 11., None,
                                                        candidate_windows=windows)
        model.assert_called_once()
        self.assertEqual([cue["text"] for cue in model.call_args.args[0]], ["Salut セーノ"])

    def test_source_window_consensus_ignores_misaligned_interlude(self):
        windows = [(1., 4.), (10., 13.), (20., 23.), (30., 33.), (40., 43.)]
        segments = [{"start": s + .4, "end": e + .4, "words": [{"word": "test"}]} for s, e in windows]
        segments[3] = {"start": 17., "end": 19., "words": [{"word": "test"}]}
        result = multilingual._corroborate_source_windows(windows, segments, 45.)
        self.assertIsNotNone(result)
        for (a, b), (s, e) in zip(result, windows):
            self.assertAlmostEqual(a, s + .4)
            self.assertAlmostEqual(b, e + .4)

    def test_verified_source_groups_need_only_one_model_call(self):
        lines = ["Hello 안녕", "Salut セーノ", "More text 안녕"]
        windows = [(1., 3.), (10., 12.), (20., 22.)]
        outputs = [{"words": [{"word": token, "start": start + .4 + index * (end - start) / len(line.split()),
                               "end": start + .4 + (index + 1) * (end - start) / len(line.split())}
                             for index, token in enumerate(line.split())]}
                   for line, (start, end) in zip(lines, windows)]
        model = Mock(return_value={"segments": outputs})
        with patch.dict(sys.modules, {"qwen_align": types.SimpleNamespace(qwen_align_with_cpu_fallback=model)}), \
             patch.object(multilingual.cjk, "attach_reading"):
            result = multilingual.align_multilingual_lyrics(lines, np.zeros(16000 * 25), 0., 25., None,
                                                            candidate_windows=windows)
        self.assertEqual(model.call_count, 1)
        self.assertEqual([segment["text"] for segment in result["segments"]], lines)
        self.assertAlmostEqual(result["segments"][0]["start"], 1.4)
        self.assertAlmostEqual(result["segments"][-1]["end"], 22.4)
