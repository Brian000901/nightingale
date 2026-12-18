"""Unit tests for Qwen3-ASR verification/fallback and MMS/wav2vec2/CTC alignment."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ANALYZER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ANALYZER_DIR not in sys.path:
    sys.path.insert(0, ANALYZER_DIR)

import mms_align
import qwen_asr_verify


class TestQwenAsrVerify(unittest.TestCase):
    def test_normalization_katakana_and_trad_simp(self) -> None:
        self.assertEqual(
            qwen_asr_verify.normalize_for_comparison("臺灣 櫻ノ詩！"),
            qwen_asr_verify.normalize_for_comparison("台湾 樱の诗"),
        )

    def test_kept_preserves_provider_lyrics(self) -> None:
        audio = np.zeros(16000 * 12, dtype=np.float32)
        lines = ["hello world", "singing together", "into the night"]
        windows = [
            {"start": 0.5, "end": 3.5},
            {"start": 4.0, "end": 7.0},
            {"start": 7.5, "end": 10.5},
        ]
        heard_iter = iter(["hello world", "singing together", "into the night"])

        res = qwen_asr_verify.verify_provider_lyrics(
            audio,
            lines,
            windows,
            transcribe_fn=lambda _chunk, _sr, _lang: next(heard_iter),
        )
        self.assertEqual(res["verdict"], "kept")
        self.assertTrue(res["should_use_provider"])
        self.assertEqual(res["matched"], 3)
        self.assertEqual(res["failed"], 0)

    def test_doubtful_does_not_silently_overwrite_provider(self) -> None:
        audio = np.zeros(16000 * 12, dtype=np.float32)
        lines = ["line one match", "line two", "line three", "line four"]
        windows = [{"start": i * 2.5, "end": (i + 1) * 2.5} for i in range(4)]
        # 1 out of 4 matches => 25% => doubtful (>= 20% and < 50%)
        heard_iter = iter(["line one match", "completely different", "xyz", "abc"])

        res = qwen_asr_verify.verify_provider_lyrics(
            audio,
            lines,
            windows,
            transcribe_fn=lambda _chunk, _sr, _lang: next(heard_iter),
        )
        self.assertEqual(res["verdict"], "doubtful")
        self.assertTrue(res["should_use_provider"])

    def test_wrong_song_rejects_provider_and_chunked_fallback_works(self) -> None:
        sr = 16000
        # 50 seconds with a quiet dip around 25s
        t = np.linspace(0, 50, sr * 50, endpoint=False, dtype=np.float32)
        audio = 0.2 * np.sin(2 * np.pi * 220 * t)
        audio[int(24.5 * sr) : int(25.5 * sr)] = 0.0

        lines = ["wrong song line one", "wrong song line two", "wrong song line three"]
        windows = [{"start": 1.0, "end": 4.0}, {"start": 5.0, "end": 8.0}, {"start": 9.0, "end": 12.0}]

        res = qwen_asr_verify.verify_provider_lyrics(
            audio,
            lines,
            windows,
            transcribe_fn=lambda _chunk, _sr, _lang: "totally unrelated lyrics",
        )
        self.assertEqual(res["verdict"], "wrong_song")
        self.assertFalse(res["should_use_provider"])

        chunks = qwen_asr_verify.split_quiet_chunks(audio, sr=sr)
        self.assertEqual(len(chunks), 2)
        self.assertGreaterEqual(chunks[0][1], 24.0)
        self.assertLessEqual(chunks[0][1], 26.0)

        transcript = qwen_asr_verify.transcribe_quiet_chunks(
            audio,
            sr=sr,
            language="en",
            transcribe_fn=lambda _chunk, _sr, _lang: "actual heard lyrics",
        )
        self.assertIsNotNone(transcript)
        assert transcript is not None
        self.assertEqual(transcript["source"], "qwen3_asr")
        self.assertEqual(len(transcript["segments"]), 2)

    def test_unavailable_model_returns_unchecked_and_keeps_provider(self) -> None:
        audio = np.zeros(16000 * 6, dtype=np.float32)
        res = qwen_asr_verify.verify_provider_lyrics(
            audio,
            ["good provider line"],
            [{"start": 0.5, "end": 3.0}],
            transcribe_fn=None,
            model_manager=None,
        )
        self.assertEqual(res["verdict"], "unchecked")
        self.assertTrue(res["should_use_provider"])


class TestMmsAlignmentAndCharPitch(unittest.TestCase):
    def test_ctc_viterbi_exact_decoding(self) -> None:
        # 6 frames, vocab size 4 (0=blank, 1=a, 2=b, 3=c)
        probs = np.full((6, 4), 1e-4, dtype=np.float64)
        probs[0, 0] = 0.99
        probs[1, 1] = 0.99
        probs[2, 1] = 0.99
        probs[3, 2] = 0.99
        probs[4, 0] = 0.99
        probs[5, 3] = 0.99
        log_probs = np.log(probs)

        spans = mms_align.ctc_viterbi_align(log_probs, [1, 2, 3], blank_id=0)
        self.assertEqual(len(spans), 3)
        self.assertEqual((spans[0][0], spans[0][1]), (1, 3))
        self.assertEqual((spans[1][0], spans[1][1]), (3, 4))
        self.assertEqual((spans[2][0], spans[2][1]), (5, 6))
        self.assertGreater(spans[0][2], 0.9)

    def test_best_vocal_offset_recovers_shift(self) -> None:
        sr = 16000
        audio = np.zeros(sr * 20, dtype=np.float32)
        # Vocal activity from 7.0s to 12.0s
        audio[int(7.0 * sr) : int(12.0 * sr)] = 0.25
        # LRC windows mistakenly placed at 5.0s to 10.0s (needs +2.0s shift)
        windows = [{"start": 5.0, "end": 7.5}, {"start": 7.5, "end": 10.0}]
        shift = mms_align.best_vocal_offset(audio, windows, sr=sr)
        self.assertAlmostEqual(shift, 2.0, delta=0.2)

    def test_alignment_fallback_order_mms_wav2vec2_ctc(self) -> None:
        audio = np.zeros(16000 * 6, dtype=np.float32)
        lines = ["Hi!"]
        windows = [{"start": 0.5, "end": 2.5}]

        # 1. MMS fails -> wav2vec2 succeeds
        def fail_mms(*_a, **_kw):
            raise RuntimeError("mms missing")

        def ok_w2v(ls, wins, *_a):
            return [mms_align._proportional_char_align(ls[0], wins[0][0], wins[0][1], score=0.9)]

        res1 = mms_align.align_lines_with_fallback(
            lines,
            audio,
            preferred_backend="mms",
            line_windows=windows,
            mms_fn=fail_mms,
            wav2vec2_fn=ok_w2v,
        )
        self.assertEqual(res1["backend_used"], "wav2vec2")
        self.assertEqual(res1["fallback_chain"], ["mms", "wav2vec2"])

        # 2. Both MMS and wav2vec2 fail -> CTC fallback succeeds
        def fail_w2v(*_a, **_kw):
            raise RuntimeError("w2v missing")

        res2 = mms_align.align_lines_with_fallback(
            lines,
            audio,
            preferred_backend="mms",
            line_windows=windows,
            mms_fn=fail_mms,
            wav2vec2_fn=fail_w2v,
        )
        self.assertEqual(res2["backend_used"], "ctc")
        self.assertEqual(res2["fallback_chain"], ["mms", "wav2vec2", "ctc"])

        # 3. Direct Apache-2.0 wav2vec2 selection skips MMS
        res3 = mms_align.align_lines_with_fallback(
            lines,
            audio,
            preferred_backend="wav2vec2",
            line_windows=windows,
            wav2vec2_fn=ok_w2v,
        )
        self.assertEqual(res3["backend_used"], "wav2vec2")
        self.assertEqual(res3["fallback_chain"], ["wav2vec2"])

    def test_slice_pitch_by_character_spaces_punct_unvoiced_and_melisma(self) -> None:
        # 50 Hz pitch curve for 2.0 seconds (100 frames)
        pitch: list[float | None] = [None] * 100
        # Char 'a' at [0.0, 0.4] -> voiced around MIDI 60.0 then melisma jump to 64.0 at 0.2s
        for i in range(0, 10):
            pitch[i] = 60.0
        for i in range(10, 20):
            pitch[i] = 64.0
        # Char 'b' at [0.5, 0.9] -> completely unvoiced (must NOT invent pitch)
        # Char 'c' at [1.0, 1.4] -> voiced at MIDI 67.0
        for i in range(50, 70):
            pitch[i] = 67.0

        chars = [
            {"char": "a", "start": 0.0, "end": 0.4, "score": 0.95},
            {"char": " ", "start": 0.4, "end": 0.5, "score": 0.0},
            {"char": "b", "start": 0.5, "end": 0.9, "score": 0.8},
            {"char": "!", "start": 0.9, "end": 1.0, "score": 0.0},
            {"char": "c", "start": 1.0, "end": 1.4, "score": 0.95},
        ]

        annotated, notes = mms_align.slice_pitch_by_character(chars, pitch, hz=50, line_index=0)
        # 'a' voiced + melisma split into 2 notes (60.0 and 64.0)
        self.assertTrue(annotated[0]["voiced"])
        self.assertTrue(annotated[0]["reliable"])
        # ' ' space -> no pitch
        self.assertEqual(annotated[1]["kind"], "space")
        self.assertIsNone(annotated[1]["midi"])
        self.assertFalse(annotated[1]["voiced"])
        # 'b' unvoiced -> no invented pitch
        self.assertEqual(annotated[2]["kind"], "lyric")
        self.assertIsNone(annotated[2]["midi"])
        self.assertFalse(annotated[2]["voiced"])
        self.assertFalse(annotated[2]["reliable"])
        # '!' punct -> no pitch
        self.assertEqual(annotated[3]["kind"], "punct")
        self.assertIsNone(annotated[3]["midi"])
        # 'c' voiced at 67.0
        self.assertEqual(annotated[4]["midi"], 67.0)
        self.assertTrue(annotated[4]["reliable"])

        # 2 melisma notes for 'a' + 1 note for 'c' = 3 notes
        self.assertEqual(len(notes), 3)
        self.assertAlmostEqual(notes[0]["midi"], 60.0)
        self.assertAlmostEqual(notes[1]["midi"], 64.0)
        self.assertAlmostEqual(notes[2]["midi"], 67.0)

    def test_line_sanity_check_rejects_long_and_short_bars(self) -> None:
        bad_long = [{"char": "a", "start": 0.0, "end": 7.0}]
        ok, reasons = mms_align.line_sanity_check(bad_long, line_start=0.0)
        self.assertFalse(ok)
        self.assertIn("bar_too_long", reasons)

        bad_short = [
            {"char": "a", "start": 0.0, "end": 0.02},
            {"char": "b", "start": 0.02, "end": 0.04},
        ]
        ok2, reasons2 = mms_align.line_sanity_check(bad_short, line_start=0.0)
        self.assertFalse(ok2)
        self.assertIn("too_many_short_bars", reasons2)


if __name__ == "__main__":
    unittest.main()
