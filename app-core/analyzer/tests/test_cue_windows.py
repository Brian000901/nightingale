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
