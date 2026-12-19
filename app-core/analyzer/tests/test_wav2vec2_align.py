"""No-model regression tests for the standalone wav2vec2 CTC path."""
import pathlib
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cjk
from ctc_align import viterbi_spans
from wav2vec2_align import token_positions, _align_segment


def emissions(ids, vocab):
    return np.log(np.array([[0.99 if token == i else 0.01 / (vocab - 1)
                             for i in range(vocab)] for token in ids], dtype=np.float32))


class CtcTests(unittest.TestCase):
    def test_alignment_preserves_repeated_tokens_and_blank_gaps(self):
        spans = viterbi_spans(emissions([0, 1, 1, 0, 1, 0, 2, 2, 0], 3), [1, 1, 2])
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(1, 3), (4, 5), (6, 8)])
        self.assertTrue(all(s["score"] > 0.9 for s in spans))

    def test_impossible_repeat_is_not_faked(self):
        self.assertIsNone(viterbi_spans(emissions([1, 1], 2), [1, 1]))

    def test_punctuation_and_unknown_characters_do_not_consume_frames(self):
        ids, positions = token_positions("A!? B", {"a": 1, "b": 2, "|": 3}, 0, "|", "en")
        self.assertEqual(ids, [1, 3, 2])
        self.assertEqual(positions, [0, 3, 4])

    def test_traditional_lookup_keeps_original_character_index(self):
        ids, positions = token_positions("與你", {"与": 1, "你": 2}, 0, "|", "zh")
        self.assertEqual(ids, [1, 2])
        self.assertEqual(positions, [0, 1])

    def test_window_offsets_and_unknown_char_keep_line_mapping(self):
        # Three frames cover 0.6s from the second second of the song.
        with patch("wav2vec2_align._emission",
                return_value=(emissions([0, 1, 0, 2, 0], 3), np.array([.06,.18,.30,.42,.54]))):
            result = _align_segment({"text": "你!好", "start": 1.0, "end": 1.6},
                np.zeros(32000, dtype=np.float32), None, None,
                {"你": 1, "好": 2}, 0, "|", "zh", "cpu")
        words = result["words"]
        self.assertEqual([w["word"] for w in words], ["你", "!", "好"])
        self.assertNotIn("start", words[1])
        self.assertAlmostEqual(words[0]["start"], 1.12)
        self.assertAlmostEqual(words[2]["end"], 1.48)


    def test_japanese_checkpoint_kana_and_nonzero_blank(self):
        # The hiragana checkpoint uses ID 0 for お and a nonzero blank.
        # Katakana/halfwidth input must retain the original character indices.
        ids, positions = token_positions("おキｶ!", {"お": 0, "き": 19, "か": 76, "[pad]": 85},
                                         85, "|", "ja")
        self.assertEqual(ids, [0, 19, 76])
        self.assertEqual(positions, [0, 1, 2])
        self.assertEqual(cjk._katakana_to_hiragana("ｶﾞガー"), "ががー")

    def test_japanese_ctc_retries_short_window_with_real_audio(self):
        # Repeated kana need a separating blank. The initial two frames
        # cannot fit ここ; the expanded window has a genuine acoustic path.
        audio = np.zeros(32000, dtype=np.float32)
        with patch("wav2vec2_align._emission", side_effect=[
            (emissions([1, 1], 2), np.array([.02, .06])),
            (emissions([0, 1, 0, 1, 0], 2), np.array([.2, .6, 1.0, 1.4, 1.8])),
        ]) as inference:
            result = _align_segment(
                {"text": "ここ", "start": .9, "end": .98}, audio, None, None,
                {"こ": 50}, 85, "|", "ja", "cpu", algorithm="viterbi")
        self.assertEqual(inference.call_count, 2)
        self.assertAlmostEqual(result["words"][0]["start"], .4)
        self.assertAlmostEqual(result["words"][1]["start"], 1.2)
        self.assertEqual(result["_ctc"]["reason"], "aligned")

    def test_japanese_no_vocab_or_invalid_logits_stay_untimed(self):
        audio = np.zeros(16000, dtype=np.float32)
        seg = {"text": "漢", "start": 0., "end": 1.}
        with patch("wav2vec2_align._emission") as inference:
            result = _align_segment(seg, audio, None, None, {"あ": 61}, 85, "|", "ja", "cpu")
        inference.assert_not_called()
        self.assertEqual(result["_ctc"]["matched"], 0)
        self.assertNotIn("start", result["words"][0])
        with patch("wav2vec2_align._emission", return_value=(np.array([[np.nan, -1.]]), np.array([.5]))):
            result = _align_segment(dict(seg, text="あ"), audio, None, None,
                                    {"あ": 61}, 85, "|", "ja", "cpu")
        self.assertEqual(result["_ctc"]["reason"], "non-finite acoustic logits")
        self.assertNotIn("start", result["words"][0])

    def test_empty_lrc_window_does_not_shift_later_japanese_line(self):
        # Import the pure mapping helpers without pulling in PyTorch.
        import importlib
        shim = SimpleNamespace(progress=lambda *_: None, align_device_for=lambda d: d,
                               align_with_fallback=lambda *_: None, get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
        try:
            raw = align._window_segments(["あ", "", "い"], [(0, 1), (1, 2), (2, 3)], 3)
            self.assertEqual(len(raw), 3)
            self.assertEqual(raw[1]["text"], "")
            result = {"segments": [{"words": [{"word": "あ", "start": 0., "end": .5}]},
                                   {"words": []},
                                   {"words": [{"word": "い", "start": 2., "end": 2.5}]}]}
            lines = align._chars_per_window_line(result, [1, 0, 1])
            self.assertEqual(lines[2][0]["start"], 2.)
            self.assertTrue(align._looks_japanese(["漢字とカナ"]))
            self.assertFalse(align._looks_japanese(["只有漢字"]))
        finally:
            sys.modules.pop("align", None)

    def test_japanese_lrc_failure_retries_full_song(self):
        import importlib
        import json
        import tempfile
        from wav2vec2_align import NoAlignmentError
        shim = SimpleNamespace(progress=lambda *_: None, align_device_for=lambda d: d,
                               align_with_fallback=lambda *_: None, get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
        try:
            audio = np.zeros(48000, dtype=np.float32)
            with tempfile.TemporaryDirectory() as folder:
                path = pathlib.Path(folder) / "lyrics.json"
                path.write_text(json.dumps({"lines": ["あい"], "windows": [{"start": 1., "end": 2.}]}),
                                encoding="utf-8")
                with patch.object(align, "load_audio", return_value=audio), \
                     patch.object(align, "detect_vocal_region", return_value=(1., 2.)), \
                     patch.object(cjk, "tokenize_for_alignment", return_value=[("あ", "あ"), ("い", "い")]), \
                     patch.object(align, "_map_chars_to_lines_cjk", return_value=[]) as mapper, \
                     patch.object(align, "_trim_words_to_vocals"), \
                     patch.object(align, "align_with_fallback", side_effect=[
                         NoAlignmentError("short window", matched_tokens=2), {"segments": []}
                     ]) as run:
                    align.align_lyrics(str(path), "fake.wav", "cpu")
                self.assertEqual(run.call_count, 2)
                self.assertEqual(run.call_args.args[0], [{"text": "あい", "start": 0., "end": 3.}])
                self.assertIsNone(mapper.call_args.args[-1])
        finally:
            sys.modules.pop("align", None)

    def test_space_delimiters_alone_do_not_match_english_vocab(self):
        en_vocab = {"|": 4, "a": 5, "b": 6}
        self.assertEqual(token_positions("漢字 測試 歌詞", en_vocab, 0, "|", "en"), ([], []))
        self.assertEqual(token_positions("a b", en_vocab, 0, "|", "en"), ([5, 4, 6], [0, 1, 2]))

    def test_reconcile_script_language_overrides_incompatible_detection(self):
        import importlib, types
        shim = types.SimpleNamespace(progress=lambda *_: None, align_device_for=lambda d: d,
                               align_with_fallback=lambda *_: None, get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
        try:
            # Kanji-heavy Japanese with minimal kana should override 'en' -> 'ja'.
            self.assertEqual(align._reconcile_script_language(["無敵笑顔秘密完全究極最高峰銀河系のは"], "en"), "ja")
            # Han-only Chinese should override 'en' -> 'zh'.
            self.assertEqual(align._reconcile_script_language(["星空夢想光芒"], "en"), "zh")
            # Hangul Korean should override 'en' -> 'ko'.
            self.assertEqual(align._reconcile_script_language(["안녕하세요 사랑해요"], "en"), "ko")
            # Matching scripts / already CJK detections stay unchanged.
            self.assertEqual(align._reconcile_script_language(["星空夢想光芒"], "yue"), "yue")
            self.assertEqual(align._reconcile_script_language(["星空夢想光芒"], "zh"), "zh")
            self.assertEqual(align._reconcile_script_language(["hello world music"], "en"), "en")
        finally:
            sys.modules.pop("align", None)

    def test_window_segments_caps_neighbor_overlap(self):
        import importlib, types
        shim = types.SimpleNamespace(progress=lambda *_: None, align_device_for=lambda d: d,
                               align_with_fallback=lambda *_: None, get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"analyzer_compat": shim}):
            align = importlib.import_module("align")
        try:
            segs = align._window_segments(
                ["a", "b", "c"],
                [(10.0, 13.4), (13.45, 16.97), (25.0, 27.0)],
                30.0,
            )
            # Isolated left edge of line 0 keeps full 0.5s pad.
            self.assertAlmostEqual(segs[0]["start"], 9.5)
            # Tightly adjacent boundary (13.4 -> 13.45) is capped at 0.15s overlap.
            self.assertAlmostEqual(segs[0]["end"], 13.60)
            self.assertAlmostEqual(segs[1]["start"], 13.25)
            # Isolated right edge of line 1 and left edge of line 2 keep full 0.5s pad.
            self.assertAlmostEqual(segs[1]["end"], 17.47)
            self.assertAlmostEqual(segs[2]["start"], 24.5)
            self.assertAlmostEqual(segs[2]["end"], 27.5)
        finally:
            sys.modules.pop("align", None)

    def test_mixed_japanese_lines_preserve_order_and_fallback(self):
        import importlib, types

        def fake_tokenize(surface, language, spans=None):
            self.assertIsNotNone(spans)
            return [(ch, ch) for ch in surface if ch.strip()]

        def fake_attribute(surfaces, chars, fallback_start=None, fallback_end=None, cleaned_lengths=None):
            out = []
            cursor = 0
            for surf, length in zip(surfaces, cleaned_lengths or [1] * len(surfaces)):
                chunk = chars[cursor:cursor + length]
                cursor += length
                s = next((c["start"] for c in chunk if c.get("start") is not None), fallback_start)
                e = next((c["end"] for c in reversed(chunk) if c.get("end") is not None), fallback_end)
                out.append({"word": surf, "start": s, "end": e})
            return out

        def fake_align(inputs, audio, lang, device, cleanup, model_name=None):
            if lang == "ja":
                # Simulate line 2 drifting slightly earlier than line 1's end
                # and line 3 failing to align completely (empty words).
                segs = []
                for idx, seg in enumerate(inputs):
                    text = seg["text"]
                    if idx == 0:
                        segs.append({"words": [{"word": ch, "start": 0.2 + i * 0.1, "end": 0.3 + i * 0.1} for i, ch in enumerate(text)]})
                    elif idx == 1:
                        segs.append({"words": [{"word": ch, "start": 10.0 + i * 0.15, "end": 10.12 + i * 0.15} for i, ch in enumerate(text)]})
                    elif idx == 2:
                        segs.append({"words": [{"word": ch, "start": 11.4 + i * 0.2, "end": 11.55 + i * 0.2} for i, ch in enumerate(text)]})
                    else:
                        segs.append({"words": []})
                return {"segments": segs}
            # English run inside line 0
            return {"segments": [{"words": [{"word": "Ignition", "start": 1.0, "end": 1.8}]}]}

        shim = types.SimpleNamespace(
            progress=lambda *_: None,
            align_device_for=lambda d: d,
            align_with_fallback=fake_align,
            get_align_backend=lambda: "wav2vec2",
        )
        stub_gpu = types.SimpleNamespace(hard_free_gpu=lambda *_: None)
        with patch.dict(sys.modules, {"analyzer_compat": shim, "gpu": stub_gpu}):
            transcribe = importlib.import_module("transcribe")
            align = importlib.import_module("align")
            try:
                lines = [
                    "あいう Ignition えお",
                    "かきくけこさしすせそたちつてと",
                    "なにぬねのはひふへほ",
                    "まみむめも",
                ]
                windows = [(0.2, 4.9), (9.63, 13.40), (11.50, 14.90), (20.0, 22.0)]
                audio = np.zeros(16000 * 25, dtype=np.float32)
                with patch.object(cjk, "tokenize_for_alignment", side_effect=fake_tokenize), \
                     patch.object(cjk, "attribute_chars_to_tokens", side_effect=fake_attribute), \
                     patch.object(cjk, "merge_punct", side_effect=lambda e: e), \
                     patch.object(cjk, "attach_reading"), \
                     patch.object(transcribe, "align_with_fallback", fake_align):
                    result = align._align_mixed_japanese_lines(
                        lines, [[] for _ in lines], windows, 25.0, audio, "cpu",
                    )
                segs = result["segments"]
                self.assertEqual(result["language"], "ja")
                self.assertEqual(result["source"], "lyrics")
                # Exact 1-to-1 line preservation in original order (no splitting/interleaving).
                self.assertEqual([s["text"] for s in segs], lines)
                # Non-overlapping segment starts/ends.
                for prev, cur in zip(segs, segs[1:]):
                    self.assertGreaterEqual(cur["start"], prev["end"])
                # Failed line keeps its supplied window instead of being dropped.
                self.assertEqual(segs[3]["start"], 20.0)
                self.assertEqual(segs[3]["end"], 22.0)
                self.assertTrue(segs[3]["words"][0].get("estimated"))

                # A bad kana anchor at the start of a mixed line previously
                # left a multiword English phrase with a 0.1-second window.
                def squeezed_align(inputs, audio, lang, device, cleanup, model_name=None):
                    if lang == "ja":
                        return {"segments": [{"words": [
                            {"word": ch, "start": 0.1 + i * .1, "end": 0.2 + i * .1}
                            for i, ch in enumerate(inputs[0]["text"])]}]}
                    self.assertGreaterEqual(inputs[0]["end"] - inputs[0]["start"], 3.0)
                    return {"segments": [{"words": [
                        {"word": word, "start": 0.1 + i * .5, "end": 0.5 + i * .5, "score": .8}
                        for i, word in enumerate(inputs[0]["text"].split())]}]}

                with patch.object(align, "align_with_fallback", squeezed_align), \
                     patch.object(cjk, "tokenize_for_alignment", side_effect=fake_tokenize), \
                     patch.object(cjk, "attribute_chars_to_tokens", side_effect=fake_attribute), \
                     patch.object(cjk, "merge_punct", side_effect=lambda e: e), \
                     patch.object(cjk, "attach_reading"):
                    repaired = align._align_mixed_japanese_lines(
                        ["This is a test あいう"], [[]], [(0., 4.)], 25., audio, "cpu",
                    )["segments"][0]
                english = repaired["words"][:4]
                self.assertGreater(english[-1]["end"] - english[0]["start"], 1.5)
                self.assertGreaterEqual(repaired["words"][4]["start"], english[-1]["end"])
            finally:
                sys.modules.pop("align", None)
                sys.modules.pop("transcribe", None)


if __name__ == "__main__":
    unittest.main()
