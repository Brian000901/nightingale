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

    def test_yrc_credit_rows_and_disagreeing_lrc_are_not_word_timing(self):
        payload = {"format": "yrc", "duration": 40., "data":
            "[0,1000](0,1000,0)作詞 : Credit\n"
            "[2000,1000](2000,1000,0)First line\n"
            "[5000,1000](5000,1000,0)Second line\n"
            "[8000,1000](8000,1000,0)Final line",
            "line_timing": {"format": "provider_line_windows", "ends_inferred": True, "data": [
                {"text": "First line", "start": 2., "end": 5.},
                {"text": "Second line", "start": 5., "end": 30.},
                {"text": "Final line", "start": 30., "end": 32.}]}}
        lines = ["First line", "Second line", "Final line"]
        with patch.object(timing, "load_audio") as load, patch.object(timing, "align_with_fallback") as align:
            self.assertIsNone(timing.try_timed_lyrics(payload, "vocals", "cpu", expected_lines=lines))
            load.assert_not_called()
            align.assert_not_called()
        independent = timing.independent_line_timing(payload, lines)
        self.assertEqual(independent["data"][2]["start"], 30.)
        self.assertEqual(independent["duration"], 40.)
        # No conflict: the same metadata-only row can safely be discarded,
        # and existing acoustic word-timing verification must still run.
        payload["data"] = payload["data"].replace("8000", "30000")
        with patch.object(timing, "load_audio", return_value=np.zeros(40 * SR)), \
             patch.object(timing, "_first_line_offset", return_value=.2) as anchor:
            result = timing.try_timed_lyrics(payload, "vocals", "cpu", expected_lines=lines)
        anchor.assert_called_once()
        self.assertEqual([segment["text"] for segment in result["segments"]], lines)
        self.assertAlmostEqual(result["segments"][-1]["start"], 30.2)

    def test_inferred_lrc_end_restricted_at_long_gap_before_next_cue(self):
        windows = [{"start": 5., "end": 30.4}, {"start": 30.4, "end": 38.},
                   {"start": 38., "end": 45.}, {"start": 42., "end": 50.}]
        with patch.object(timing, "silent_gaps", return_value=[(8., 30.), (32., 35.), (40., 44.)]):
            result = timing._restrict_inferred_line_ends(windows, None)
        self.assertEqual(result, [{"start": 5., "end": 8.}, {"start": 30.4, "end": 38.},
                                  {"start": 38., "end": 45.}, {"start": 42., "end": 50.}])

    def test_concurrent_source_windows_are_preserved_across_low_vocal_gap(self):
        windows = [{"start": 5., "end": 30.4}, {"start": 5., "end": 30.4}, {"start": 30.4, "end": 38.}]
        with patch.object(timing, "silent_gaps", return_value=[(8., 30.)]):
            self.assertEqual(timing._restrict_inferred_line_ends(windows, None), windows)
            self.assertEqual(windows[1]["end"], 30.4)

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

    def test_native_concurrent_captions_keep_text_windows_and_deduplicate(self):
        data = [
            {"text": "Original lyric", "start": 2., "end": 10.},
            {"text": "Original lyric", "start": 2., "end": 10., "words": [
                {"word": "Original", "start": 2., "end": 4.},
                {"word": "lyric", "start": 4., "end": 10.}]},
            {"text": "Original lyric", "start": 2., "end": 10., "words": [
                {"word": "Original", "start": 3., "end": 5.},
                {"word": "lyric", "start": 5., "end": 10.}]},
            {"text": "Translation", "start": 2., "end": 5.},
            {"text": "Echo", "start": 6., "end": 8.},
        ]
        result = timing.native_youtube_captions({"format": "youtube_cc_lines", "duration": 20., "data": data},
                                                [cue["text"] for cue in data], 20.)
        self.assertEqual([(s["text"], s["start"], s["end"]) for s in result["segments"]],
                         [("Original lyric", 2., 10.), ("Original lyric", 2., 10.),
                          ("Translation", 2., 5.), ("Echo", 6., 8.)])
        self.assertEqual(result["segments"][0]["words"], data[1]["words"])
        self.assertEqual(result["segments"][1]["words"], data[2]["words"])
        self.assertTrue(result["segments"][2]["words"][0]["estimated"])

    def test_external_word_timing_allows_overlaps_but_not_invalid_words(self):
        payload = {"format": "yrc", "data":
                   "[1000,5000](1000,2000,0)Original (3000,3000,0)line\n"
                   "[2000,2000](2000,1000,0)Second (3000,1000,0)line"}
        parsed = timing.parse_timing(payload)
        self.assertEqual([(s["start"], s["end"]) for s in parsed], [(1., 6.), (2., 4.)])
        payload["data"] = payload["data"].replace("(3000,1000,0)", "(2500,1000,0)")
        self.assertIsNone(timing.parse_timing(payload))

    def test_native_caption_ctc_conflict_needs_distinct_distributed_evidence(self):
        cues = [dict(text=f"Sample number {i}", start=x, end=x + 2) for i, x in enumerate((1, 9, 17, 25, 33, 41))]
        windows = [dict(c, start=c["start"] - .3, end=c["end"] + .3) for c in cues]
        def check(hits, repeats=False, pinned=False, drift=False):
            outputs = [{"words": [{"word": c["text"], "start": w["start"] if pinned else c["start"] + .08,
                                    "end": c["end"] - .2, "score": .72 if i in hits else .01}]}
                       for i, (c, w) in enumerate(zip(cues, windows))]
            if drift:
                outputs[3]["words"][0]["start"] += .4
            native = [dict(c, text="same phrase") for c in cues] if repeats else cues
            return timing.caption_anchor_check(native, windows, outputs, 45., conflict=True)
        self.assertTrue(check(range(6)))
        self.assertFalse(check(range(3)))
        self.assertFalse(check(range(6), repeats=True))
        self.assertFalse(check(range(6), pinned=True))
        self.assertFalse(check(range(6), drift=True))
        self.assertFalse(check([]))
        self.assertIsNone(timing.caption_anchor_check(cues, windows, [], 45., conflict=True))

    def test_native_caption_language_match_needs_contrary_content_to_veto(self):
        cues = [dict(text=f"Diagnostic data {i}", start=i * 4, end=i * 4 + 3) for i in range(24)]
        outputs = [{"words": [{"word": c["text"], "start": c["start"] + .1,
                               "end": c["end"] - .1, "score": .01}]} for c in cues]
        def check(n):
            return timing.caption_anchor_check(cues[:n], cues[:n], outputs[:n], 96., conflict=False)
        self.assertIsNone(check(6))
        self.assertFalse(check(24))
        for i in (1, 10, 22):
            outputs[i]["words"][0]["score"] = .8
        self.assertTrue(check(24))
        for output in outputs:
            output["words"][0].pop("score")
        self.assertIsNone(check(24))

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

    def test_rapid_repeated_phrases_retry_local_anchors_without_lowering_scores(self):
        data = [{"text": text, "start": start, "end": start + 2.5}
                for text, start in zip(("repeat repeat", "alternate singer", "another phrase", "repeat repeat", "last lyric"),
                                       (2., 8., 15., 23., 30.))]
        payload = {"format": "provider_line_windows", "duration": 34., "data": data}
        def outputs(indices, score=.9):
            return {"segments": [{"words": [{"word": line["text"], "start": line["start"] + .1,
                       "end": line["end"] - .1, "score": score if i in indices else .05}]}
                       for i, line in enumerate(data)]}
        with patch.object(timing, "load_audio", return_value=np.zeros(34 * SR)), \
             patch.object(timing, "align_with_fallback", side_effect=[outputs({1}), outputs({0, 1, 2, 4})]) as model:
            windows = timing.calibrate_line_windows(payload, "vocals", "cpu")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(model.call_args.args[0][0]["start"], 1.5)
        self.assertEqual(windows[-1], {"start": 30.1, "end": 32.6})
        with patch.object(timing, "load_audio", return_value=np.zeros(34 * SR)), \
             patch.object(timing, "align_with_fallback", side_effect=[outputs({1}), outputs(set(range(5)), .2)]):
            self.assertIsNone(timing.calibrate_line_windows(payload, "vocals", "cpu"))
        # Repeating one phrase at several plausible offsets cannot verify the recording.
        for line in data:
            line["text"] = "repeat repeat"
        with patch.object(timing, "load_audio", return_value=np.zeros(34 * SR)), \
             patch.object(timing, "align_with_fallback", side_effect=[outputs({1}), outputs(set(range(5)))]):
            self.assertIsNone(timing.calibrate_line_windows(payload, "vocals", "cpu"))

    def test_short_prefix_requires_tighter_distributed_distinct_anchors(self):
        data = [{"text": f"Distinct lyric phrase {i}", "start": s, "end": s + 2.}
                for i, s in enumerate((5., 12., 22., 35., 47., 57.))]
        audio = np.zeros(65 * SR)

        def outputs(indices, drift=False):
            return {"segments": [{"words": [{"word": line["text"], "start": line["start"] + (.5 if drift and i == 5 else .1),
                       "end": line["end"] - .1, "score": .9 if i in indices else .05}]}
                       for i, line in enumerate(data)]}

        with patch.object(timing, "align_with_fallback", return_value=outputs(set(range(6)))):
            self.assertAlmostEqual(timing._provider_line_offset(data, audio, "en", "cpu", None, short_excerpt=True), .1)
        for result in (outputs({0, 2, 4}), outputs({0, 1, 2, 3, 4}), outputs(set(range(6)), drift=True)):
            with patch.object(timing, "align_with_fallback", return_value=result):
                self.assertIsNone(timing._provider_line_offset(data, audio, "en", "cpu", None, short_excerpt=True))
        for line in data:
            line["text"] = "Repeated lyric phrase"
        with patch.object(timing, "align_with_fallback", return_value=outputs(set(range(6)))):
            self.assertIsNone(timing._provider_line_offset(data, audio, "en", "cpu", None, short_excerpt=True))


if __name__ == "__main__":
    unittest.main()
