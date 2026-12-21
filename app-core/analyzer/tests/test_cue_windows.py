import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cue_windows import overlapping_indices


class CueWindowTests(unittest.TestCase):
    def test_nested_and_adjacent_cues(self):
        self.assertEqual(overlapping_indices([(1, 10), (1, 3), (5, 6), (10, 11), (13, 14)]), {0, 1, 2})

    def test_global_gap_detection_requires_misplaced_word_not_low_score_or_pause(self):
        import importlib
        shim = types.SimpleNamespace(progress=Mock(), align_device_for=lambda d: d,
                                     align_with_fallback=Mock(), get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
            # An entirely acoustic pause between words is legitimate, even
            # with very low scores. So are independent overlapping cues.
            genuine = [{"words": [{"start": 3., "end": 4., "score": .001}, {"start": 21., "end": 22., "score": .001}]}]
            self.assertEqual(align._suspicious_gap_alignment(genuine, [(5., 20.)]), [])
            wrong = [{"words": [{"start": 12., "end": 13., "score": .9}, {"start": 21., "end": 22., "score": .9}]}]
            self.assertEqual(len(align._suspicious_gap_alignment(wrong, [(5., 20.)])), 1)
            sys.modules.pop("align", None)

    def test_unverified_global_ctc_rejects_gap_misplacement_without_changing_scores(self):
        import importlib
        from wav2vec2_align import NoAlignmentError
        shim = types.SimpleNamespace(progress=Mock(), align_device_for=lambda d: d,
                                     align_with_fallback=Mock(return_value={"segments": []}), get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
            wrong = [{"text": "two words", "start": 12., "end": 22., "words": [
                {"word": "two", "start": 12., "end": 13., "score": .001},
                {"word": "words", "start": 21., "end": 22., "score": .001}]}]
            with patch.object(align, "_map_words_to_lines", return_value=wrong), \
                 patch.object(align, "_trim_words_to_vocals", return_value=[(5., 20.)]):
                with self.assertRaises(NoAlignmentError):
                    align._align_prepared(["two words"], [[]], None, np.zeros(16000 * 25), 25., "en", 0., 25., "cpu", None, True)
                self.assertFalse(wrong[0]["words"][0].get("estimated", False))
            sys.modules.pop("align", None)

    def test_stem_recovery_preserves_alternating_vocalists_overlap_and_silent_tail(self):
        from audio import recover_alignment_audio
        sr = 16000
        vocals = np.zeros(24 * sr, dtype=np.float32)
        original = np.zeros_like(vocals)
        original[:20 * sr] = .4
        vocals[1*sr:5*sr] = .15
        vocals[9*sr:13*sr] = .18
        windows = [(1., 5.), (5., 9.), (6., 8.), (9., 13.), (15., 19.), (20., 24.)]
        # No cue at 13–15: an instrumental break must not be treated as missing vocals.
        with patch("audio.load_audio", return_value=original) as decode:
            output, recovered = recover_alignment_audio(vocals, "original", windows)
        decode.assert_called_once()
        self.assertEqual(set(recovered), {1, 2, 4})
        self.assertEqual(len(output), len(vocals))
        np.testing.assert_array_equal(output[1*sr:5*sr], vocals[1*sr:5*sr])
        np.testing.assert_array_equal(output[9*sr:15*sr], vocals[9*sr:15*sr])
        np.testing.assert_array_equal(output[20*sr:], vocals[20*sr:])
        self.assertGreater(np.max(output[5*sr:9*sr]), .05)
        self.assertLessEqual(np.max(output), np.max(vocals) + 1e-6)
        self.assertEqual(recovered[4], (15., 19.))
        with patch("audio.load_audio") as decode:
            same, recovered = recover_alignment_audio(vocals, "original", [(1., 5.), (9., 13.)])
        decode.assert_not_called()
        self.assertIs(same, vocals)
        self.assertFalse(recovered)
        with patch("audio.load_audio", side_effect=RuntimeError("decode failed")):
            same, recovered = recover_alignment_audio(vocals, "original", windows)
        self.assertIs(same, vocals)
        self.assertFalse(recovered)

    def test_recovered_cue_keeps_precise_words_or_estimates_verified_line_only(self):
        import importlib
        shim = types.SimpleNamespace(progress=Mock(), align_device_for=lambda d: d,
                                     align_with_fallback=Mock(), get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
            words = [{"word": "go", "start": 12., "end": 12.3, "score": .82},
                     {"word": "go", "start": 12.35, "end": 12.6, "score": .71}]
            # A long supplied line window does not lengthen a short reliable phrase.
            valid = align._recovered_line_words(2, "go go", words, (10., 25.), "en", [])
            self.assertEqual(valid[-1]["end"], 12.6)
            self.assertEqual(valid, words)
            low = [dict(word, score=.004) for word in words]
            for unreliable in (low, words[:1], [], [dict(word, estimated=True) for word in words]):
                estimated = align._recovered_line_words(3, "go go", unreliable, (27., 29.), "en", [])
                self.assertEqual(estimated, [{"word": "go go", "start": 27., "end": 29., "estimated": True}])
            sys.modules.pop("align", None)

    def test_single_language_ctc_mappers_keep_verified_windows_and_recovered_words(self):
        import importlib
        shim = types.SimpleNamespace(progress=Mock(), align_device_for=lambda d: d,
                                     align_with_fallback=Mock(), get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
            kana = {"segments": [{"words": [{"word": "あ", "start": 1., "end": 1.2, "score": .01}]},
                                 {"words": [{"word": "い", "start": 4., "end": 4.2, "score": .02}]}]}
            with patch.object(align.cjk, "attach_reading"):
                segments = align._map_chars_to_lines_cjk(kana, ["あ", "い"], [[("あ", "あ")], [("い", "い")]],
                    [[], []], "ja", [(1., 2.), (4., 5.)], split_long=False, recovered={1: (4., 5.)})
            self.assertFalse(segments[0]["words"][0].get("estimated", False))
            self.assertTrue(segments[1]["words"][0]["estimated"])
            align_words = {"segments": [{"words": [{"word": "go", "start": 1., "end": 1.2, "score": .01}]},
                                       {"words": [{"word": "again", "start": 4., "end": 4.2, "score": .02}]}]}
            segments = align._map_words_to_lines(align_words, ["go", "again"], [[], []], "en",
                    [(1., 2.), (4., 5.)], split_long=False, recovered={1: (4., 5.)})
            self.assertFalse(segments[0]["words"][0].get("estimated", False))
            self.assertTrue(segments[1]["words"][0]["estimated"])
            sys.modules.pop("align", None)

    def test_unverified_mixed_gap_cannot_stretch_lines_over_instrumental_breaks(self):
        import importlib
        shim = types.SimpleNamespace(progress=Mock(), align_device_for=lambda d: d,
                                     align_with_fallback=Mock(), get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim, "gpu": types.SimpleNamespace(hard_free_gpu=Mock())}):
            transcribe = importlib.import_module("transcribe")
            sr = 16000
            audio = np.zeros(30 * sr, dtype=np.float32)
            audio[5*sr:7*sr] = .15
            active = transcribe._estimate_reference_gap("Dead Alive Dead Alive", audio, 1., 28.)
            self.assertAlmostEqual(active[0], 5., delta=.1)
            self.assertAlmostEqual(active[1], 7., delta=.1)
            self.assertIsNone(transcribe._estimate_reference_gap("Dead Alive", audio, 10., 28.))
            self.assertIsNone(transcribe._estimate_reference_gap("Dead Alive Dead Alive", audio, 1., 28., reference_runs=2))
            audio[20*sr:22*sr] = .15
            self.assertIsNone(transcribe._estimate_reference_gap("two distant phrases", audio, 1., 28.))
            sys.modules.pop("transcribe", None)

    def test_verified_overlapping_lrc_only_aligns_isolated_cues(self):
        import importlib
        shim = types.SimpleNamespace(progress=Mock(), align_device_for=lambda d: d,
                                     align_with_fallback=Mock(), get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim, "qwen_asr": types.SimpleNamespace(language_code=lambda lang: lang)}):
            align = importlib.import_module("align")
            data = {"lines": ["Original line", "Translation", "Separate line"], "windows": [
                {"start": 1., "end": 6.}, {"start": 2., "end": 4.}, {"start": 8., "end": 10.}]}
            isolated = {"language": "en", "source": "lyrics", "segments": [
                {"text": "Separate line", "start": 8., "end": 10., "words": [
                    {"word": "Separate", "start": 8., "end": 9.}, {"word": "line", "start": 9., "end": 10.}]}]}
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "lyrics.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                with patch.object(align, "load_audio", return_value=np.zeros(16000 * 11)), \
                     patch.object(align, "detect_vocal_region", return_value=(0., 11.)), \
                     patch.object(align, "_align_prepared", return_value=isolated) as model:
                    result = align.align_lyrics(str(path), "vocals", "cpu", language_override="en")
            model.assert_called_once()
            self.assertEqual(model.call_args.args[0], ["Separate line"])
            self.assertEqual([s["text"] for s in result["segments"]], data["lines"])
            self.assertEqual([(s["start"], s["end"]) for s in result["segments"]], [(1., 6.), (2., 4.), (8., 10.)])
            self.assertTrue(all(s["words"][0]["estimated"] for s in result["segments"][:2]))
            from wav2vec2_align import NoAlignmentError
            unverified = {"lines": data["lines"], "timed_lyrics": {
                "format": "provider_line_windows", "duration": 11., "data": [
                    dict(window, text=line) for line, window in zip(data["lines"], data["windows"])]}}
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "lyrics.json"
                path.write_text(json.dumps(unverified), encoding="utf-8")
                with patch.object(align, "load_audio", return_value=np.zeros(16000 * 11)), \
                     patch.object(align, "detect_vocal_region", return_value=(0., 11.)), \
                     patch.object(align, "_align_prepared") as model:
                    with self.assertRaises(NoAlignmentError):
                        align.align_lyrics(str(path), "vocals", "cpu", language_override="en")
                model.assert_not_called()
            sys.modules.pop("align", None)
