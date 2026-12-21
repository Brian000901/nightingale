"""Regression checks using the same Japanese dictionaries as the analyzer."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cjk


class JapaneseIterationTests(unittest.TestCase):
    def test_dictionary_readings_and_unknown_iteration_compounds(self):
        cases = {
            "日々": "ひび", "人々": "ひとびと", "時々": "ときどき",
            "山々": "やまやま", "様々": "さまざま", "木々": "きぎ",
            "夢々見た": "ゆめゆめみた", "火々を燃やす": "ひびをもやす",
            "山々々": "やまやまやま",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                pairs = cjk.tokenize_for_alignment(text, "ja")
                self.assertEqual("".join(surface for surface, _ in pairs), text)
                self.assertEqual("".join(reading for _, reading in pairs), expected)
                self.assertEqual(cjk.to_alignment_text(text, "ja"), expected)
                self.assertTrue(all(reading for surface, reading in pairs if "々" in surface))
                chars = [{"char": char, "start": i / 10, "end": (i + 1) / 10, "score": .9}
                         for i, char in enumerate(expected)]
                words = cjk.attribute_chars_to_tokens([surface for surface, _ in pairs], chars,
                                                       cleaned_lengths=[len(reading) for _, reading in pairs])
                words = cjk.merge_punct(words)
                cjk.attach_reading(words, "ja", line=text)
                self.assertEqual("".join(word["word"] for word in words), text)
                self.assertEqual(words[0]["start"], 0)
                self.assertAlmostEqual(words[-1]["end"], len(expected) / 10)
                self.assertTrue(all(not word.get("estimated") for word in words))
                self.assertTrue(all(word.get("reading") for word in words))

    def test_explicit_reading_wins_and_isolated_mark_is_not_invented(self):
        text, spans = cjk.parse_reading_markup("{火々|ほほ}の歌")
        pairs = cjk.tokenize_for_alignment(text, "ja", spans)
        self.assertEqual(pairs[0], ("火々", "ほほ"))
        self.assertEqual(cjk.tokenize_for_alignment("々", "ja"), [("々", "")])
