"""Short-edit reference matching and provenance without model downloads."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import short_edit
from test_remix_lyrics import transcribe


class ShortEditTests(unittest.TestCase):
    def setUp(self):
        # Invented diagnostic sentences, not song lyrics.
        self.lines = [
            "A silver instrument measures the distance",
            "Cloud sensors record the afternoon temperature",
            "A calendar marks the upcoming inspection",
            "The empty warehouse contains wooden boxes",
            "A small terminal displays the diagnostic report",
            "The operator checks the completed checklist",
            "A second receiver confirms the signal",
        ]
        self.selected = [self.lines[i] for i in (0, 1, 4, 5)]
        self.raw = [
            {"text": " ".join(self.selected[:2]), "start": 5., "end": 25.},
            {"text": " ".join(self.selected[2:]), "start": 25., "end": 48.},
        ]

    def test_skipped_middle_and_no_original_timestamps(self):
        selected, corrected, quality = short_edit.match_reference(self.lines, self.raw, "en")
        self.assertEqual(selected, self.selected)
        self.assertEqual([(s["start"], s["end"]) for s in corrected], [(5., 25.), (25., 48.)])
        self.assertEqual(quality, 1.0)

    def test_mid_song_and_repeated_lines(self):
        lines = self.lines[:2] + [self.lines[0]] + self.lines[2:]
        selected = [lines[i] for i in (2, 3, 4, 6)]
        raw = [{"text": " ".join(selected), "start": 9., "end": 60.}]
        self.assertEqual(short_edit.match_reference(lines, raw, "en")[0], selected)

    def test_wrong_reference_or_missing_chunk_rejected(self):
        self.assertIsNone(short_edit.match_reference(["unrelated"] * 10, self.raw, "en"))
        self.assertIsNone(short_edit.match_reference(self.lines, self.raw + [
            {"text": "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz", "start": 48., "end": 60.},
        ], "en"))

    def test_kana_normalization(self):
        lines = ["しんごうをかくにんする", "センサーのデータをよみとる", "つぎのてんけんをはじめる"]
        raw = [{"text": "しんごうをかくにんする せんさーのでーたをよみとる つぎのてんけんをはじめる",
                "start": 0., "end": 20.}]
        self.assertEqual(short_edit.match_reference(lines, raw, "ja")[0], lines)

    def test_provenance_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lyrics.json"
            short_edit.publish_verified_lyrics(path, self.selected, "lrclib")
            expected = {"lines": self.selected, "lyrics_provider": "lrclib", "lyrics_variant": "short_edit"}
            self.assertEqual(json.loads(path.read_text()), expected)
            short_edit.publish_verified_lyrics(path, ["new"], "mugen")
            self.assertEqual(json.loads(path.read_text()), expected)

    def test_alignment_keeps_all_selected_text(self):
        result = {"segments": [{"text": "\n".join(self.selected), "words": [{"start": 5., "end": 6.}]}]}
        self.assertTrue(short_edit.complete_display(self.selected, result, "en"))
        result["segments"][0]["text"] = self.selected[0]
        self.assertFalse(short_edit.complete_display(self.selected, result, "en"))

    def test_asr_runs_once_and_provider_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs, output = Path(tmp) / "refs.json", Path(tmp) / "lyrics.json"
            refs.write_text(json.dumps([
                {"provider": "netease", "lines": ["unrelated"] * 10},
                {"provider": "lrclib", "lines": self.lines},
                {"provider": "mugen", "lines": self.lines},
            ]))
            audio = np.ones(transcribe.ALIGNMENT_SAMPLE_RATE, dtype=np.float32)
            asr = Mock(return_value=(self.raw, "en"))
            result = {"segments": [{"text": "\n".join(self.selected),
                                     "words": [{"start": 5., "end": 6.}]}]}
            align = Mock(return_value=result)
            with patch.dict(sys.modules, {"qwen_asr": types.SimpleNamespace(transcribe=asr)}), patch.multiple(
                transcribe, load_audio=Mock(return_value=audio), detect_vocal_region=Mock(return_value=(0., 1.)),
                normalize_rms=lambda a: a, highpass_filter=lambda a: a,
                _filter_hallucinations=Mock(return_value=self.raw), _align_and_build=align
            ):
                actual = transcribe.transcribe_vocals(
                    "vocals", "original", "cpu", detect_instrumental=False,
                    short_edit_references=refs, short_edit_lyrics_output=output)
            asr.assert_called_once()
            align.assert_called_once()
            self.assertEqual(actual["lyrics_provider"], "lrclib")
            self.assertEqual(actual["lyrics_variant"], "short_edit")
            self.assertEqual(json.loads(output.read_text())["lines"], self.selected)

    def test_failed_alignment_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs, output = Path(tmp) / "refs.json", Path(tmp) / "lyrics.json"
            refs.write_text(json.dumps([{"provider": "netease", "lines": self.lines}]))
            with patch.multiple(transcribe, _filter_hallucinations=Mock(return_value=self.raw),
                                _align_and_build=Mock(return_value={"segments": []})):
                result = transcribe._try_short_edit_lyrics(refs, output, self.raw, None, "en", 90., "cpu", None)
            self.assertIsNone(result)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
