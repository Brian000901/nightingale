"""No-model regression tests for the standalone wav2vec2 CTC path."""
import pathlib
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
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
        with patch("wav2vec2_align._simplifier") as simplify:
            simplify.return_value.convert.side_effect = lambda ch: {"與": "与"}.get(ch, ch)
            ids, positions = token_positions("與你", {"与": 1, "你": 2}, 0, "|", "zh")
        self.assertEqual(ids, [1, 2])
        self.assertEqual(positions, [0, 1])

    def test_window_offsets_and_unknown_char_keep_line_mapping(self):
        # Three frames cover 0.6s from the second second of the song.
        with patch("wav2vec2_align._simplifier") as simplify, patch("wav2vec2_align._emission",
                return_value=(emissions([0, 1, 0, 2, 0], 3), np.array([.06,.18,.30,.42,.54]))):
            simplify.return_value.convert.side_effect = lambda ch: ch
            result = _align_segment({"text": "你!好", "start": 1.0, "end": 1.6},
                np.zeros(32000, dtype=np.float32), None, None,
                {"你": 1, "好": 2}, 0, "|", "zh", "cpu")
        words = result["words"]
        self.assertEqual([w["word"] for w in words], ["你", "!", "好"])
        self.assertNotIn("start", words[1])
        self.assertAlmostEqual(words[0]["start"], 1.12)
        self.assertAlmostEqual(words[2]["end"], 1.48)


if __name__ == "__main__":
    unittest.main()
