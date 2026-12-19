import importlib.util
import sys
from pathlib import Path
import types
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
spec = importlib.util.spec_from_file_location(
    "timing_test", Path(__file__).resolve().parents[1] / "provider_timing.py")
timing = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"analyzer_compat": types.SimpleNamespace(
    progress=Mock(), align_device_for=lambda d: d, align_with_fallback=Mock())}):
    spec.loader.exec_module(timing)

SR = timing.ALIGNMENT_SAMPLE_RATE


class ProviderTimingTests(unittest.TestCase):
    def setUp(self):
        self.payload = {"format": "mugen", "duration": 20, "language_hint": "ja",
                        "data": [
                            {"start": 2, "end": 4, "text": "Test signal",
                             "fullText": [{"text": "Test ", "tags": [{"k": 75}], "drawing": []},
                                          {"text": "signal", "tags": [{"kf": 125}], "drawing": []}]},
                            {"start": 11, "end": 12.5, "text": "確認開始",
                             "fullText": [{"text": "確認", "tags": [{"k": 100}]},
                                          {"text": "開始", "tags": [{"k": 50}]}]},
                        ]}

    def test_mugen_centiseconds_and_romanized_content_preserved(self):
        result = timing.parse_timing(self.payload)
        self.assertEqual([w["word"] for w in result[0]["words"]], ["Test ", "signal"])
        self.assertEqual(result[0]["words"][1]["start"], 2.75)
        self.assertEqual(result[1]["end"], 12.5)

    def test_single_line_anchor_offsets_every_word(self):
        # Japanese-tagged song begins with English. Model only sees line one.
        with patch.object(timing, "load_audio", return_value=np.zeros(20*SR)), \
             patch.object(timing.cjk, "attach_reading"), \
             patch.object(timing, "align_with_fallback", return_value={"segments": [
                 {"words": [{"word": "Test", "start": 2.5, "end": 3.25, "score": .9},
                            {"word": "signal", "start": 3.25, "end": 4.5, "score": .8}]}]}) as align:
            result = timing.try_timed_lyrics(self.payload, "vocals", "cpu")
        self.assertEqual(result["language"], "ja")
        align.assert_called_once()
        self.assertEqual(align.call_args.args[2], "en")
        self.assertEqual(align.call_args.args[0][0]["text"], "Test signal")
        self.assertEqual(result["segments"][1]["words"][1]["start"], 12.5)
        self.assertEqual(result["segments"][1]["end"], 13.0)

    def test_wrong_duration_does_not_load_alignment(self):
        with patch.object(timing, "load_audio", return_value=np.zeros(90*SR)), \
             patch.object(timing, "align_with_fallback") as align:
            self.assertIsNone(timing.try_timed_lyrics(self.payload, "vocals", "cpu"))
            align.assert_not_called()

    def test_wrong_first_line_confidence_or_stretch_rejected(self):
        for words in (
            [{"word":"test", "start":2.2,"end":4.2,"score":.05}],
            [{"word":"test", "start":2.2,"end":6.2,"score":.95}],
        ):
            with patch.object(timing, "load_audio", return_value=np.zeros(20*SR)), \
                 patch.object(timing, "align_with_fallback", return_value={"segments":[{"words":words}]}):
                self.assertIsNone(timing.try_timed_lyrics(self.payload, "vocals", "cpu"))

    def test_no_fabricated_timing_for_partial_line(self):
        self.payload["data"][0]["fullText"][1]["tags"] = []
        self.assertIsNone(timing.parse_timing(self.payload))

    def test_lrclib_yaml_word_timing(self):
        data = """version: '1.0'
lines:
  - text: 'Check device'
    start_ms: 1000
    end_ms: 3000
    words:
      - {text: 'Check ', start_ms: 1000}
      - {text: device, start_ms: 2000, end_ms: 3000}
  - text: 'Signal received'
    start_ms: 5000
    end_ms: 6000
    words:
      - {text: 'Signal ', start_ms: 5000, end_ms: 5500}
      - {text: received, start_ms: 5500}
"""
        result = timing.parse_timing({"format": "lyricsfile", "data": data})
        self.assertEqual(result[1]["words"][1]["start"], 5.5)
        self.assertIsNone(timing.parse_timing({"format": "lyricsfile", "data": data.replace("end_ms: 5500", "end_ms: 5800")}))

    def test_netease_yrc(self):
        result = timing.parse_timing({"format": "yrc", "data":
            "[1000,2000](1000,1200,0)Test (2200,800,0)signal\n[5000,1000](5000,1000,0)check"})
        self.assertEqual(result[0]["words"][1]["end"], 3)
        self.assertEqual(result[1]["start"], 5)

    def test_romanized_only_japanese_is_not_accepted(self):
        self.payload["data"][1] = self.payload["data"][0].copy()
        self.payload["data"][1]["start"] = 8
        self.payload["data"][1]["end"] = 10
        with patch.object(timing, "load_audio") as load:
            self.assertIsNone(timing.try_timed_lyrics(self.payload, "vocals", "cpu"))
            load.assert_not_called()

    def test_youtube_cc_word_times_are_used_directly(self):
        payload = {
            "format": "youtube_cc",
            "duration": 20.0,
            "data": [
                {
                    "text": "First caption line",
                    "start": 2.0,
                    "end": 5.0,
                    "words": [
                        {"word": "First ", "start": 2.0, "end": 3.0},
                        {"word": "caption ", "start": 3.0, "end": 4.0},
                        {"word": "line", "start": 4.0, "end": 5.0},
                    ],
                },
                {
                    "text": "Second caption line",
                    "start": 8.0,
                    "end": 12.0,
                    "words": [
                        {"word": "Second ", "start": 8.0, "end": 9.5},
                        {"word": "caption ", "start": 9.5, "end": 10.5},
                        {"word": "line", "start": 10.5, "end": 12.0},
                    ],
                },
            ],
        }
        with patch.object(timing, "load_audio", return_value=np.zeros(20 * SR)), \
             patch.object(timing.cjk, "attach_reading"), \
             patch.object(timing, "align_with_fallback") as align:
            result = timing.try_timed_lyrics(payload, "vocals", "cpu")
        self.assertIsNotNone(result)
        align.assert_not_called()
        self.assertEqual(result["segments"][0]["words"][0]["start"], 2.0)
        self.assertEqual(result["segments"][1]["words"][1]["start"], 9.5)
        self.assertEqual(result["segments"][1]["end"], 12.0)

    def test_youtube_cc_lines_keep_native_windows_even_for_repetitive_intro(self):
        payload = {
            "format": "youtube_cc_lines",
            "duration": 20.0,
            "data": [
                {"text": "hey hey hey hey hey hey", "start": 2.0, "end": 6.5},
                {"text": "Second caption line", "start": 8.0, "end": 12.0},
                {"text": "Final caption line", "start": 15.0, "end": 21.0},
            ],
        }
        with patch.object(timing, "load_audio", return_value=np.zeros(20 * SR)), \
             patch.object(timing, "align_with_fallback") as align:
            result = timing.try_timed_lyrics(payload, "vocals", "cpu")
        align.assert_not_called()
        self.assertEqual([(s["start"], s["end"]) for s in result["segments"]], [(2., 6.5), (8., 12.), (15., 20.)])
        self.assertTrue(all(s["words"][0]["estimated"] for s in result["segments"]))

    def test_youtube_cc_rejects_invalid_timeline_but_never_calibrates(self):
        payload = {
            "format": "youtube_cc_lines",
            "duration": 20.0,
            "data": [
                {"text": "First caption line", "start": 2.0, "end": 5.0},
                {"text": "Second caption line", "start": 8.0, "end": 12.0},
            ],
        }
        self.assertIsNone(timing.native_youtube_captions(payload, None, 40.))
        self.assertIsNone(timing.native_youtube_captions(payload, ["Different text", "Second caption line"], 20.))
        payload["data"][1]["start"] = 1.
        self.assertIsNone(timing.native_youtube_captions(payload, None, 20.))
        with patch.object(timing, "align_with_fallback") as align:
            self.assertIsNone(timing.calibrate_line_windows(payload, "vocals", "cpu"))
        align.assert_not_called()

    def test_youtube_cc_mixed_native_word_and_line_timing(self):
        payload = {"format": "youtube_cc_lines", "duration": 40., "language_hint": "en", "data": [
            {"text": "Hey hey hey", "start": 2., "end": 5.},
            {"text": "Second line", "start": 32., "end": 36., "words": [
                {"word": "Second", "start": 32.5, "end": 33.5},
                {"word": "line", "start": 33.5, "end": 35.5},
            ]},
        ]}
        result = timing.native_youtube_captions(payload, ["Hey hey hey", "Second line"], 40.)
        self.assertEqual(result["segments"][0]["start"], 2.)
        self.assertTrue(result["segments"][0]["words"][0]["estimated"])
        self.assertEqual(result["segments"][1]["words"], payload["data"][1]["words"])

    def test_sparse_english_auto_captions_do_not_replace_japanese_song(self):
        data = [
            {"text": "Oh", "start": 48.28, "end": 50.28},
            {"text": "Oh", "start": 63.96, "end": 67.23},
            {"text": "ricca-san", "start": 67.23, "end": 69.68},
            {"text": "ah", "start": 77.61, "end": 79.64},
        ]
        result = timing.native_youtube_captions({"format": "youtube_cc_lines", "duration": 119.,
            "language_hint": "en", "data": data}, [item["text"] for item in data], 119.)
        reason = timing.automatic_caption_rejection(result["segments"], np.ones(119 * SR, dtype=np.float32) * .1)
        self.assertIn("14 characters", reason)

    def test_auto_caption_coverage_uses_active_vocals_not_instrumental_time(self):
        data = [{"text": text, "start": start, "end": start + 2.}
                for text, start in zip(("Bright river", "Quiet night", "Silver cloud", "Morning rain"), (20., 22., 24., 26.))]
        audio = np.ones(60 * SR, dtype=np.float32) * .1
        self.assertIn("active vocals", timing.automatic_caption_rejection(data, audio))
        mostly_instrumental = np.zeros_like(audio)
        mostly_instrumental[19 * SR:29 * SR] = .1
        self.assertIsNone(timing.automatic_caption_rejection(data, mostly_instrumental))

    def test_provider_line_timing_uses_distributed_anchors_when_intro_is_noisy(self):
        data = [{"text": f"Test lyric line {index}", "start": start, "end": start + 2.5}
                for index, start in enumerate((1.0, 5.0, 9.0, 13.0, 17.0))]
        payload = {"format": "provider_line_windows", "duration": 20.0, "data": data}
        outputs = []
        for index, line in enumerate(data):
            offset = 1.5 if index == 3 else -0.2
            score = 0.10 if index == 0 else 0.85
            outputs.append({"words": [{"word": "Test", "start": line["start"] + offset,
                                       "end": line["end"] - 0.2, "score": score}]})
        with patch.object(timing, "load_audio", return_value=np.zeros(20 * SR)), \
             patch.object(timing, "align_with_fallback", return_value={"segments": outputs}) as align:
            windows = timing.calibrate_line_windows(payload, "vocals", "cpu")
        align.assert_called_once()
        self.assertEqual(windows, [{"start": round(line["start"] - 0.2, 3),
                                   "end": round(line["end"] - 0.2, 3)} for line in data])


if __name__ == "__main__":
    unittest.main()
