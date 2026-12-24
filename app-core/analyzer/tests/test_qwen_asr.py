"""Fast regression checks that never download or execute model weights."""
import contextlib
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qwen_asr
from audio import ALIGNMENT_SAMPLE_RATE as SR, confidently_instrumental, sparse_vocal_leakage


@contextlib.contextmanager
def uncached_test_model(key, device, loader, model_of, **kwargs):
    value = loader()
    model_of(value).to(device).eval()
    yield value


class InstrumentalTests(unittest.TestCase):
    def test_silent_or_nearly_silent_stem_is_instrumental(self):
        mix = np.full(10 * SR, 0.1, dtype=np.float32)
        self.assertTrue(confidently_instrumental(np.zeros_like(mix), mix))
        self.assertTrue(confidently_instrumental(np.full_like(mix, 0.00005), mix))

    def test_quiet_mix_or_mismatched_inputs_are_inconclusive(self):
        mix = np.zeros(10 * SR, dtype=np.float32)
        self.assertFalse(confidently_instrumental(mix, mix))
        self.assertFalse(confidently_instrumental(mix, np.full(12 * SR, 0.1, dtype=np.float32)))

    def test_brief_vocal_section_vetoes_instrumental(self):
        mix = np.full(120 * SR, 0.1, dtype=np.float32)
        vocals = np.zeros_like(mix)
        vocals[30 * SR:30 * SR + SR // 4] = 0.01
        self.assertFalse(confidently_instrumental(vocals, mix))

    def test_isolated_leakage_only_qualifies_after_asr_rejects_speech(self):
        mix = np.full(120 * SR, 0.1, dtype=np.float32)
        vocals = np.zeros_like(mix)
        vocals[30*SR:30*SR+SR//2] = 0.03
        self.assertFalse(confidently_instrumental(vocals, mix))
        self.assertTrue(sparse_vocal_leakage(vocals, mix))
        vocals[40*SR:50*SR] = 0.03
        self.assertFalse(sparse_vocal_leakage(vocals, mix))


class QwenChunkTests(unittest.TestCase):
    def test_continuous_audio_is_bounded_without_gaps(self):
        samples = np.full(67 * SR, 0.05, dtype=np.float32)
        chunks = qwen_asr.vocal_chunks(samples)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], len(samples))
        self.assertTrue(all(e - s <= qwen_asr.MAX_CHUNK_SECONDS * SR for s, e in chunks))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(chunks, chunks[1:])))

    def test_silence_no_model(self):
        with patch.object(qwen_asr, "_with_cpu_retry") as model:
            self.assertEqual(qwen_asr.transcribe(np.zeros(4*SR, dtype=np.float32), "cuda"), ([], "unknown"))
            model.assert_not_called()

    def test_long_interlude_keeps_actual_positions(self):
        samples = np.zeros(65*SR, dtype=np.float32)
        samples[2*SR:8*SR] = 0.05
        samples[56*SR:62*SR] = 0.07
        chunks = qwen_asr.vocal_chunks(samples)
        self.assertTrue(any(s <= 2*SR < e for s, e in chunks))
        self.assertTrue(any(s <= 56*SR < e for s, e in chunks))
        self.assertFalse(any(s >= 12*SR and e <= 52*SR for s, e in chunks))

    def test_language_names_convert_to_existing_iso_codes(self):
        for raw, code in [("Chinese", "zh"), ("zh-TW", "zh"), ("Cantonese", "yue"),
                          ("Japanese", "ja"), ("English", "en"), ("Korean", "ko"), ("Filipino", "fil")]:
            self.assertEqual(qwen_asr.language_code(raw), code)
        self.assertIsNone(qwen_asr.language_code("unknown"))
        self.assertEqual(len(qwen_asr.LANGUAGES), 30)

    def test_oom_retries_same_engine_on_cpu_other_error_propagates(self):
        fake_gpu = types.SimpleNamespace(hard_free_gpu=Mock())
        fake_compat = types.SimpleNamespace(is_oom=lambda e: "out of memory" in str(e))
        result = ([{"text": "test", "start": 0, "end": 1}], "en")
        with patch.dict(sys.modules, {"gpu": fake_gpu, "analyzer_compat": fake_compat}):
            with patch.object(qwen_asr, "_run", side_effect=[RuntimeError("out of memory"), result]) as run:
                self.assertEqual(qwen_asr._with_cpu_retry(np.zeros(SR), [(0, SR)], "cuda", None), result)
                self.assertEqual([c.args[2] for c in run.call_args_list], ["cuda", "cpu"])
                fake_gpu.hard_free_gpu.assert_called_once()
            with patch.object(qwen_asr, "_run", side_effect=RuntimeError("download failed")) as run:
                with self.assertRaisesRegex(RuntimeError, "download failed"):
                    qwen_asr._with_cpu_retry(np.zeros(SR), [(0, SR)], "cuda", None)
                self.assertEqual(run.call_count, 1)

    def test_language_probe_uses_loud_vocals_only(self):
        samples = np.zeros(50*SR, dtype=np.float32)
        samples[:3*SR] = 0.01
        samples[45*SR:49*SR] = 0.2
        with patch.object(qwen_asr, "_with_cpu_retry", return_value=([], "zh")) as run:
            self.assertEqual(qwen_asr.detect_language(samples, "cuda"), "zh")
            first = run.call_args.args[1][0]
            self.assertGreater(first[0], 3*SR)
            self.assertTrue(run.call_args.kwargs["language_only"])

    def test_probe_covers_separate_regions_even_with_a_loud_refrain(self):
        samples = np.full(90*SR, 0.04, dtype=np.float32)
        chunks = [(s*SR, e*SR) for s, e in [(0, 12), (15, 25), (35, 45), (50, 57), (70, 82)]]
        samples[35*SR:45*SR] = 0.2
        samples[50*SR:57*SR] = 0.15
        selected = qwen_asr._language_probe_chunks(samples, chunks)
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected[0], (35*SR, 45*SR))
        self.assertTrue(any(start < 30*SR for start, _ in selected))
        self.assertTrue(any(start >= 60*SR for start, _ in selected))

    def test_long_language_samples_are_bounded_to_strong_vocals(self):
        samples = np.full(90*SR, 0.01, dtype=np.float32)
        chunks = [(s*SR, e*SR) for s, e in [(0, 25), (30, 55), (65, 90)]]
        for start in (11, 39, 76):
            samples[start*SR:(start+12)*SR] = 0.2
        selected = qwen_asr._language_probe_chunks(samples, chunks)
        self.assertEqual(sorted(selected), [(s*SR, (s+12)*SR) for s in (11, 39, 76)])

    def test_japanese_script_corroboration_is_not_a_substring_guess(self):
        for text in ["今日は日本語のテストです", "ﾃｽﾄ用の文章"]:
            self.assertEqual(qwen_asr._language_from_text(text, "en"), "ja")
        for text, code in [
            ("完全由漢字組成的中文", "zh"),
            ("This is a substantially longer English sentence with a short かな aside", "en"),
            ("Hello everyone こんにちは and welcome to our English language test", "en"),
            ("ー・！？", "en"),
        ]:
            self.assertEqual(qwen_asr._language_from_text(text, code), code)

    def test_japanese_code_switch_prior_requires_distributed_kana_and_substantial_duration(self):
        # Two Japanese verses surround a longer English chorus (40% JA).
        chunks = [(0, 10*SR), (12*SR, 42*SR), (44*SR, 54*SR)]
        votes = Counter(en=30*SR, ja=20*SR)
        self.assertEqual(qwen_asr._choose_song_language(votes, [chunks[0], chunks[2]], chunks), "ja")
        # A model-only JA marker without kana evidence cannot invoke the prior.
        self.assertEqual(qwen_asr._choose_song_language(votes, [], chunks), "en")
        # Just one Japanese verse is insufficient, regardless of its length.
        self.assertEqual(qwen_asr._choose_song_language(votes, [chunks[0]], chunks), "en")
        # Two brief, separated asides in an English song are insufficient.
        brief = [(0, 2*SR), (3*SR, 63*SR), (65*SR, 67*SR)]
        self.assertEqual(qwen_asr._choose_song_language(
            Counter(en=60*SR, ja=4*SR), [brief[0], brief[2]], brief), "en")
        # Adjacent fragments within one region do not count as distributed evidence.
        clustered = [(0, 5*SR), (6*SR, 11*SR), (20*SR, 40*SR), (70*SR, 80*SR)]
        self.assertEqual(qwen_asr._choose_song_language(
            Counter(en=30*SR, ja=10*SR), clustered[:2], clustered), "en")
        # Keep normal ranking for English-only, Chinese, or other multilingual songs.
        for mixed, expected in [(Counter(en=30*SR), "en"), (Counter(zh=30*SR, ja=20*SR), "zh"),
                                (Counter(en=30*SR, ja=20*SR, zh=5*SR), "en"),
                                (Counter(ja=30*SR, en=20*SR), "ja")]:
            self.assertEqual(qwen_asr._choose_song_language(mixed, [chunks[0], chunks[2]], chunks), expected)

    def test_code_switch_prior_is_used_in_both_asr_and_language_probe(self):
        chunks = [(0, 10*SR), (12*SR, 36*SR), (38*SR, 48*SR)]
        audio = np.zeros(48*SR, dtype=np.float32)
        stubs = {
            "torch": types.SimpleNamespace(float32="float32"),
            "transformers": types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock()),
            "gpu": types.SimpleNamespace(cached_model=uncached_test_model),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        recognized = [("日本語の確認用文章です", "en"), ("English chorus example", "en"),
                      ("こちらもテストの文章です", "ja")]
        with patch.dict(sys.modules, stubs):
            for language_only in (False, True):
                responses = recognized if language_only else recognized + [("English chorus example", "ja")]
                with patch.object(qwen_asr, "_recognize", side_effect=responses):
                    segments, code = qwen_asr._run(audio, chunks, "cpu", None, language_only=language_only)
                    self.assertEqual(code, "ja")
                    self.assertEqual(len(segments), 0 if language_only else 3)
                with patch.object(qwen_asr, "_recognize", side_effect=recognized):
                    self.assertEqual(qwen_asr._run(audio, chunks, "cpu", "en", language_only=language_only)[1], "en")

    def test_probe_records_marker_script_vote_and_abstention_without_text(self):
        chunks = [(0, 3*SR), (8*SR, 17*SR), (21*SR, 23*SR)]
        stubs = {
            "torch": types.SimpleNamespace(float32="float32"),
            "transformers": types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock()),
            "gpu": types.SimpleNamespace(cached_model=uncached_test_model),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        replies = [("English phrase", "en"), ("これは確認用の文章です", "en"), ("", "en")]
        with patch.dict(sys.modules, stubs), patch("diagnostics.event") as emit, \
             patch.object(qwen_asr, "_recognize", side_effect=replies) as recognize:
            _, language = qwen_asr._run(np.zeros(23*SR), chunks, "cpu", None, language_only=True)
        self.assertEqual((language, recognize.call_count), ("ja", 3))
        samples = [call for call in emit.call_args_list if call.args[1] == "language_probe_chunk"]
        self.assertEqual([(c.kwargs["start_seconds"], c.kwargs["end_seconds"]) for c in samples],
                         [(0, 3), (8, 17), (21, 23)])
        self.assertEqual((samples[1].kwargs["marker"], samples[1].kwargs["language"]), ("en", "ja"))
        self.assertEqual(samples[-1].args[2], "abstained")
        self.assertEqual(emit.call_args.kwargs["votes_seconds"], {"en": 3., "ja": 9.})
        self.assertNotIn("English phrase", str(emit.call_args_list))

    def test_language_only_votes_all_chunks_and_respects_manual_override(self):
        chunks = [(0, 6*SR), (8*SR, 18*SR), (20*SR, 32*SR)]
        audio = np.zeros(32*SR, dtype=np.float32)
        stubs = {
            "torch": types.SimpleNamespace(float32="float32"),
            "transformers": types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock()),
            "gpu": types.SimpleNamespace(cached_model=uncached_test_model),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        recognized = [("English test words", "en"), ("日本語のテストです", "en"), ("これも確認用です", "ja")]
        with patch.dict(sys.modules, stubs):
            with patch.object(qwen_asr, "_recognize", side_effect=recognized) as recognize:
                self.assertEqual(qwen_asr._run(audio, chunks, "cpu", None, language_only=True), ([], "ja"))
                self.assertEqual(recognize.call_count, 3)
            with patch.object(qwen_asr, "_recognize", side_effect=recognized + [("English test words", "ja")]):
                segments, code = qwen_asr._run(audio, chunks, "cpu", None)
                self.assertEqual(code, "ja")
                self.assertEqual(len(segments), 3)
                self.assertEqual(segments[1]["text"], recognized[1][0])
            with patch.object(qwen_asr, "_recognize", side_effect=recognized) as recognize:
                self.assertEqual(qwen_asr._run(audio, chunks, "cpu", "en", language_only=True), ([], "en"))
                self.assertTrue(all(call.args[-1] == "en" for call in recognize.call_args_list))
            with patch.object(qwen_asr, "_recognize", return_value=("", "en")):
                with self.assertRaisesRegex(RuntimeError, "could not identify"):
                    qwen_asr._run(audio, chunks, "cpu", None, language_only=True)
            with patch.object(qwen_asr, "_recognize", return_value=("Music fragment", None)):
                self.assertEqual(qwen_asr._run(audio, chunks, "cpu", None), ([], "unknown"))

    def test_language_votes_use_total_audio_duration_not_text_length(self):
        # Two shorter CJK chunks together outlast a single English chunk,
        # even though the English transcription contains many more characters.
        chunks = [(0, 8*SR), (10*SR, 22*SR), (24*SR, 32*SR), (34*SR, 48*SR)]
        audio = np.zeros(48*SR, dtype=np.float32)
        fake_torch = types.SimpleNamespace(float32="float32")
        fake_transformers = types.SimpleNamespace(
            AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock(),
        )
        stubs = {
            "torch": fake_torch,
            "transformers": fake_transformers,
            "gpu": types.SimpleNamespace(cached_model=uncached_test_model),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        for code, first, last in [("ja", "こんにちは", "ありがとう"), ("zh", "你好", "再見")]:
            with self.subTest(language=code), patch.dict(sys.modules, stubs):
                recognized = [(first, code), ("A much longer English transcription", "en"),
                              (last, code), ("", "en")]
                responses = recognized + [("A much longer English transcription", "ja")] if code == "ja" else recognized
                with patch.object(qwen_asr, "_recognize", side_effect=responses) as recognize:
                    segments, language = qwen_asr._run(audio, chunks, "cpu", None)
                self.assertEqual(language, code)
                self.assertEqual(recognize.call_count, len(chunks) + (code == "ja"))
                self.assertEqual([(s["start"], s["end"]) for s in segments],
                                 [(0, 8), (10, 22), (24, 32)])

    def test_japanese_retry_reuses_model_and_original_audio_windows(self):
        chunks = [(0, 20*SR), (20*SR, 40*SR), (40*SR, 60*SR), (60*SR, 80*SR)]
        audio = np.arange(80*SR, dtype=np.float32)
        fake_transformers = types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock())
        stubs = {
            "torch": types.SimpleNamespace(float32="float32"),
            "transformers": fake_transformers,
            "gpu": types.SimpleNamespace(cached_model=uncached_test_model),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        first = [("An incorrect English recognition", "en"), ("ここでは日本語を話します", "ja"),
                 ("A genuine English chorus", "en"), ("もう一度テストをします", "ja")]
        with patch.dict(sys.modules, stubs):
            with patch.object(qwen_asr, "_recognize", side_effect=first + [
                ("これは正しい日本語の文章です", "ja"), ("アジェニュインイングリッシュコーラス", "ja")
            ]) as recognize:
                segments, code = qwen_asr._run(audio, chunks, "cpu", None)
            self.assertEqual(code, "ja")
            self.assertEqual([seg["text"] for seg in segments], [
                "これは正しい日本語の文章です", first[1][0], first[2][0], first[3][0],
            ])
            self.assertEqual([(seg["start"], seg["end"]) for seg in segments], [(0,20),(20,40),(40,60),(60,80)])
            self.assertEqual([call.args[-1] for call in recognize.call_args_list], [None]*4 + ["ja","ja"])
            np.testing.assert_array_equal(recognize.call_args_list[4].args[2], audio[:20*SR])
            np.testing.assert_array_equal(recognize.call_args_list[5].args[2], audio[40*SR:60*SR])
            fake_transformers.AutoModelForMultimodalLM.from_pretrained.assert_called_once()

        # A real mixed refrain can be mostly Latin by character count, while
        # still containing meaningful Japanese lyrics.
        mixed = "An English chorus with a very long test phrase ここにもことばがあります"
        with patch.dict(sys.modules, stubs), patch.object(qwen_asr, "_recognize", side_effect=first + [
            ("", "ja"), (mixed, "ja")
        ]):
            segments, code = qwen_asr._run(audio, chunks, "cpu", None)
            self.assertEqual(segments[0]["text"], first[0][0])
            self.assertEqual(segments[2]["text"], mixed)

    def test_japanese_title_triggers_audio_retry_even_without_japanese_votes(self):
        chunks = [(0, 22*SR), (22*SR, 44*SR), (44*SR, 64*SR), (64*SR, 79*SR)]
        audio = np.zeros(79*SR, dtype=np.float32)
        title = 'TVアニメ「FX戦士くるみちゃん」スペシャルED「$・¥・€ 〜Death Hardcore Remix〜」'
        initial = [("English recognition", "en")] * 3 + [("中文辨識結果", "zh")]
        stubs = {
            "torch": types.SimpleNamespace(float32="float32"),
            "transformers": types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock()),
            "gpu": types.SimpleNamespace(cached_model=uncached_test_model),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        corrected = [("これは日本語の文章です", "ja"), ("こちらも日本語の歌です", "ja"),
                     ("English refrain", "ja"), ("別の日本語の文章です", "ja")]
        with patch.dict(sys.modules, stubs), patch.object(qwen_asr, "_recognize", side_effect=initial + corrected):
            segments, language = qwen_asr._run(audio, chunks, "cpu", None, song_title=title)
        self.assertEqual(language, "ja")
        self.assertEqual([s["text"] for s in segments], [corrected[0][0], corrected[1][0], initial[2][0], corrected[3][0]])
        with patch.dict(sys.modules, stubs), patch.object(qwen_asr, "_recognize", side_effect=initial + [("English refrain", "ja")] * 4):
            segments, language = qwen_asr._run(audio, chunks, "cpu", None, song_title=title)
        self.assertEqual(language, "en")
        self.assertEqual([s["text"] for s in segments], [text for text, _ in initial])

    def test_hf_inference_uses_generated_tokens_and_language(self):
        class Batch(dict):
            def to(self, *args):
                return self

        class Tokens:
            def __getitem__(self, index):
                self.index = index
                return self

            def cpu(self):
                return self

        inputs = Batch(input_ids=np.zeros((1, 4)))
        outputs = Tokens()
        processor = Mock()
        processor.apply_transcription_request.return_value = inputs
        processor.decode.side_effect = [[{"language": "Chinese", "transcription": "測試"}], ["test"]]
        model = Mock(device="cuda", dtype="bf16")
        model.generate.return_value = outputs
        fake_torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
        audio = np.zeros(SR, dtype=np.float32)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(qwen_asr._recognize(processor, model, audio, None), ("測試", "zh"))
            self.assertEqual(outputs.index[1].start, 4)
            self.assertEqual(qwen_asr._recognize(processor, model, audio, "en"), ("test", "en"))
            self.assertEqual(processor.decode.call_args.kwargs["return_format"], "transcription_only")


class IntegrationTests(unittest.TestCase):
    def test_transcription_restores_song_offset_and_frees_before_alignment(self):
        stub_gpu = types.SimpleNamespace(hard_free_gpu=Mock())
        stub_compat = types.SimpleNamespace(progress=Mock(), align_with_fallback=Mock(), get_align_backend=Mock())
        fake_audio = np.zeros(SR*12, dtype=np.float32)
        with patch.dict(sys.modules, {"gpu": stub_gpu, "analyzer_compat": stub_compat}):
            import transcribe
            try:
                with patch.object(transcribe, "load_audio", return_value=fake_audio), \
                     patch.object(transcribe, "detect_vocal_region", return_value=(2.5, 10)), \
                     patch.object(transcribe, "highpass_filter", side_effect=lambda x: x), \
                     patch.object(transcribe, "normalize_rms", side_effect=lambda x: x), \
                     patch.object(qwen_asr, "transcribe", return_value=([{"text": "test", "start": 1, "end": 3}], "en")), \
                     patch.object(transcribe, "_build_result_from_raw_segments") as align:
                    def check(segments, *args):
                        stub_gpu.hard_free_gpu.assert_called_with("qwen3_asr_before_alignment")
                        self.assertEqual(segments, [{"text": "test", "start": 3.5, "end": 5.5}])
                        return {"segments": [], "language": "en"}
                    align.side_effect = check
                    self.assertEqual(transcribe.transcribe_vocals("fake", "original", "cuda")["language"], "en")
            finally:
                sys.modules.pop("transcribe", None)

    def test_japanese_alignment_keeps_english_chunks_in_order_with_spaces(self):
        gpu = types.SimpleNamespace(hard_free_gpu=Mock())
        compat = types.SimpleNamespace(progress=Mock(), align_with_fallback=Mock(),
                                       get_align_backend=lambda: "wav2vec2")
        raw = [
            {"text": "テスト", "start": 0, "end": 2},
            {"text": "real English words", "start": 2, "end": 4},
            {"text": "おわり", "start": 4, "end": 6},
        ]
        def fake_align(segments, audio, lang, device, cleanup, model_name=None):
            return {"segments": [
                dict(seg, words=[{"word": word, "start": seg["start"] + index * 0.4,
                                  "end": seg["start"] + (index + 1) * 0.4}
                                 for index, word in enumerate(seg["text"].split())])
                for seg in segments
            ]}
        compat.align_with_fallback.side_effect = fake_align
        with patch.dict(sys.modules, {"gpu": gpu, "analyzer_compat": compat}):
            import transcribe
            try:
                with patch.object(transcribe.cjk, "to_alignment_text", side_effect=lambda text, lang: text), \
                     patch.object(transcribe, "_retokenize_cjk", side_effect=lambda raw, aligned, lang: [
                         word for seg in aligned for word in seg["words"]
                     ]):
                    result = transcribe._align_and_build(raw, np.zeros(6*SR), "ja", "cpu")
                self.assertEqual(result["language"], "ja")
                self.assertEqual([seg["text"] for seg in result["segments"]],
                                 ["テスト", "real English words", "おわり"])
                self.assertEqual([seg["start"] for seg in result["segments"]], [0,2,4])
                self.assertEqual([call.args[2] for call in compat.align_with_fallback.call_args_list], ["ja", "en"])
                self.assertEqual(len(compat.align_with_fallback.call_args_list[0].args[0]), 2)
                self.assertFalse(transcribe._english_only("？！42"))
                self.assertFalse(transcribe._english_only("English と日本語"))
                self.assertTrue(transcribe._english_only("Ｅｎｇｌｉｓｈ！"))
            finally:
                sys.modules.pop("transcribe", None)

    def test_mixed_chunk_english_gets_independent_acoustic_gap(self):
        gpu = types.SimpleNamespace(hard_free_gpu=Mock())
        compat = types.SimpleNamespace(progress=Mock(), align_with_fallback=Mock(),
                                       get_align_backend=lambda: "wav2vec2")
        raw = [{"text": "あい test signal\ncheck now うえ", "start": 0, "end": 10}]

        def fake_align(segments, audio, lang, device, cleanup, model_name=None):
            if lang == "ja":
                self.assertEqual(segments[0]["text"], "あいうえ")
                return {"segments": [{"words": [
                    {"word": letter, "start": start, "end": start+.5, "score": .9}
                    for letter, start in zip("あいうえ", [0., .5, 8., 8.5])]}]}
            self.assertEqual(len(segments), 1)
            self.assertEqual(segments[0]["text"], "test signal check now")
            self.assertAlmostEqual(segments[0]["start"], .65)
            self.assertAlmostEqual(segments[0]["end"], 8.35)
            return {"segments": [{"words": [
                {"word": word, "start": start, "end": start+.5, "score": .9}
                for word, start in zip(segments[0]["text"].split(), [2.,3.,4.,5.])]}]}

        compat.align_with_fallback.side_effect = fake_align
        with patch.dict(sys.modules, {"gpu": gpu, "analyzer_compat": compat}):
            import transcribe
            try:
                with patch.object(transcribe.cjk, "to_alignment_text", side_effect=lambda text, lang: text), \
                     patch.object(transcribe, "_retokenize_cjk", side_effect=lambda raw, aligned, lang: [
                         word for seg in aligned for word in seg["words"]]):
                    result = transcribe._align_and_build(raw, np.zeros(10*SR), "ja", "cpu")
                self.assertEqual([s["text"] for s in result["segments"]], ["あい", "test signal check now", "うえ"])
                self.assertEqual([s["start"] for s in result["segments"]], [0.,2.,8.])
            finally:
                sys.modules.pop("transcribe", None)

    def test_mixed_english_trims_silence_and_redistributes_collapsed_burst(self):
        raw = [{"text": "あい one two three four five six うえ", "start": 0., "end": 10.}]
        # Audio is silent during [1.0, 2.5] and [6.5, 8.0], active during [2.5, 6.5].
        audio = np.zeros(10 * SR, dtype=np.float32)
        audio[int(2.5 * SR):int(6.5 * SR)] = 0.2
        captured_en = []
        gpu = types.SimpleNamespace(hard_free_gpu=Mock())
        compat = types.SimpleNamespace(progress=Mock(), align_with_fallback=Mock(),
                                       get_align_backend=lambda: "wav2vec2")

        def fake_align(segments, _audio, lang, *_args, **_kwargs):
            if lang == "ja":
                return {"segments": [{"words": [
                    {"word": letter, "start": start, "end": start + .5, "score": .9}
                    for letter, start in zip("あいうえ", [0., .5, 8., 8.5])]}]}
            captured_en.extend(segments)
            # Simulate a collapsed early CTC burst: all 6 words crammed into 0.24s.
            words = segments[0]["text"].split()
            return {"segments": [{"words": [
                {"word": word, "start": 2.4 + idx * 0.04, "end": 2.4 + (idx + 1) * 0.04, "score": .5}
                for idx, word in enumerate(words)]}]}

        compat.align_with_fallback.side_effect = fake_align
        with patch.dict(sys.modules, {"gpu": gpu, "analyzer_compat": compat}):
            import transcribe
            try:
                with patch.object(transcribe.cjk, "to_alignment_text", side_effect=lambda text, lang: text), \
                     patch.object(transcribe, "_retokenize_cjk", side_effect=lambda raw, aligned, lang: [
                         word for seg in aligned for word in seg["words"]]):
                    result = transcribe._align_and_build(raw, audio, "ja", "cpu")
                # Window should be trimmed near [2.5, 6.5] instead of bleeding back to 0.65s.
                self.assertEqual(len(captured_en), 1)
                self.assertGreater(captured_en[0]["start"], 2.2)
                self.assertLess(captured_en[0]["end"], 6.8)
                en_seg = [s for s in result["segments"] if "one" in s["text"]][0]
                self.assertGreater(en_seg["end"] - en_seg["start"], 3.0)
                self.assertTrue(all(w.get("estimated") for w in en_seg["words"]))
            finally:
                sys.modules.pop("transcribe", None)

    def test_recognized_japanese_cannot_succeed_with_no_timed_lyrics(self):
        gpu = types.SimpleNamespace(hard_free_gpu=Mock())
        compat = types.SimpleNamespace(progress=Mock(), align_with_fallback=Mock(),
                                       get_align_backend=lambda: "wav2vec2")
        with patch.dict(sys.modules, {"gpu": gpu, "analyzer_compat": compat}):
            import transcribe
            try:
                with patch.object(transcribe.cjk, "to_alignment_text", return_value=""):
                    with self.assertRaisesRegex(RuntimeError, "No recognized lyrics"):
                        transcribe._align_and_build([{"text": "！？", "start": 0, "end": 2}],
                                                   np.zeros(2*SR), "ja", "cpu")
                compat.align_with_fallback.assert_not_called()
                compat.align_with_fallback.return_value = {"segments": [
                    {"text": "English example", "start": 0, "end": 2, "words": [{"word": "English"}]}
                ]}
                with self.assertRaisesRegex(RuntimeError, "Could not align any"):
                    transcribe._align_and_build([{"text": "English example", "start": 0, "end": 2}],
                                               np.zeros(2*SR), "ja", "cpu")
            finally:
                sys.modules.pop("transcribe", None)

    def test_existing_lyrics_are_not_transcribed(self):
        stubs = {
            "gpu": types.SimpleNamespace(hard_free_gpu=Mock(), log_vram=Mock()),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "key_detect": types.SimpleNamespace(detect_key=Mock()),
            "stems": types.SimpleNamespace(separate_stems=Mock(), separate_stems_anvuew=Mock(), ANVUEW_CACHE_ID="anvuew"),
            "transcribe": types.SimpleNamespace(transcribe_vocals=Mock()),
            "align": types.SimpleNamespace(align_lyrics=Mock()),
        }
        with patch.dict(sys.modules, stubs), tempfile.TemporaryDirectory() as tmp:
            import pipeline
            try:
                path = Path(tmp) / "lyrics.json"
                path.write_text('{"lines":["test"]}')
                pipeline.transcribe_or_align("vocals", "original", "cuda", lyrics_path=str(path))
                stubs["align"].align_lyrics.assert_called_once()
                stubs["transcribe"].transcribe_vocals.assert_not_called()
                pipeline.transcribe_or_align("vocals", "original", "cuda")
                stubs["transcribe"].transcribe_vocals.assert_called_once()
                path.write_text('{"lines":["Oh","Thank you"],"lyrics_provider":"youtube_auto",'
                                '"timed_lyrics":{"format":"youtube_cc_lines","duration":243}}')
                stubs["transcribe"].transcribe_vocals.reset_mock()
                pipeline.transcribe_or_align("vocals", "original", "cuda", lyrics_path=str(path))
                stubs["transcribe"].transcribe_vocals.assert_called_once()
                stubs["align"].align_lyrics.assert_called_once()
            finally:
                sys.modules.pop("pipeline", None)

    def test_youtube_caption_pipeline_refines_native_cues_without_realignment(self):
        native = {"language": "en", "segments": [{"text": "early cue", "start": 2., "end": 5.}], "source": "lyrics"}
        stubs = {
            "gpu": types.SimpleNamespace(hard_free_gpu=Mock(), log_vram=Mock()),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "key_detect": types.SimpleNamespace(detect_key=Mock()),
            "stems": types.SimpleNamespace(separate_stems=Mock(), separate_stems_anvuew=Mock(), ANVUEW_CACHE_ID="anvuew"),
            "transcribe": types.SimpleNamespace(transcribe_vocals=Mock()),
            "align": types.SimpleNamespace(align_lyrics=Mock()),
            "provider_timing": types.SimpleNamespace(native_youtube_captions=Mock(return_value=native)),
            "short_edit": types.SimpleNamespace(refine_timed_lines=Mock(return_value=native)),
        }
        with patch.dict(sys.modules, stubs), tempfile.TemporaryDirectory() as tmp, \
             patch("audio.load_audio", return_value=np.zeros(40 * SR)), \
             patch.object(qwen_asr, "detect_language", return_value="en") as detect:
            import pipeline
            try:
                path = Path(tmp) / "lyrics.json"
                path.write_text(json.dumps({"lines": ["early cue", "next cue", "last cue"],
                                            "lyrics_provider": "youtube_manual",
                                            "timed_lyrics": {"format": "youtube_cc_lines", "duration": 40}}))
                result = pipeline.transcribe_or_align("vocals", "original", "cpu", lyrics_path=str(path))
                self.assertEqual(result["segments"][0]["start"], 2.)
                self.assertEqual(result["lyrics_provider"], "youtube_manual")
                detect.assert_called_once()
                stubs["short_edit"].refine_timed_lines.assert_called_once()
                self.assertTrue(stubs["short_edit"].refine_timed_lines.call_args.kwargs["caption"])
                stubs["align"].align_lyrics.assert_not_called()
                stubs["transcribe"].transcribe_vocals.assert_not_called()
                # Reject legacy automatic captions regardless of coverage.
                stubs["transcribe"].transcribe_vocals.return_value = {"language": "ja", "source": "generated"}
                for provider, lines in (
                    ("youtube_auto", ["Oh", "Oh"]),
                    ("youtube_auto", ["Synthetic lyric line"] * 20),
                    (None, ["Unknown caption origin"]),
                ):
                    with self.subTest(provider=provider, lines=len(lines)):
                        payload = {"lines": lines, "timed_lyrics": {"format": "youtube_cc_lines", "duration": 40}}
                        if provider is not None:
                            payload["lyrics_provider"] = provider
                        path.write_text(json.dumps(payload))
                        result = pipeline.transcribe_or_align("vocals", "original", "cpu", lyrics_path=str(path), song_title="日本語の歌")
                        self.assertEqual(result["language"], "ja")
                self.assertEqual(stubs["transcribe"].transcribe_vocals.call_count, 3)
                stubs["short_edit"].refine_timed_lines.assert_called_once()
                stubs["provider_timing"].native_youtube_captions.assert_called_once()
                stubs["align"].align_lyrics.assert_not_called()
            finally:
                sys.modules.pop("pipeline", None)

    def test_translated_youtube_captions_trigger_alternate_lyrics(self):
        korean = {"language": "ko", "segments": [{"text": "테스트", "start": 2., "end": 5.}]}
        japanese = {"language": "ja", "segments": [{"text": "テスト", "start": 3., "end": 6.}]}
        native = Mock(side_effect=[korean, japanese])
        refine = Mock(side_effect=lambda result, *args, **kwargs: result)
        transcribe = Mock(return_value={"language": "ja", "source": "generated"})
        stubs = {
            "gpu": types.SimpleNamespace(hard_free_gpu=Mock(), log_vram=Mock()),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "key_detect": types.SimpleNamespace(detect_key=Mock()),
            "stems": types.SimpleNamespace(separate_stems=Mock(), separate_stems_anvuew=Mock(), ANVUEW_CACHE_ID="anvuew"),
            "transcribe": types.SimpleNamespace(transcribe_vocals=transcribe),
            "align": types.SimpleNamespace(align_lyrics=Mock()),
            "provider_timing": types.SimpleNamespace(native_youtube_captions=native, DISTRIBUTED_ANCHOR_MIN=5),
            "short_edit": types.SimpleNamespace(refine_timed_lines=refine),
        }
        with patch.dict(sys.modules, stubs), tempfile.TemporaryDirectory() as tmp, \
             patch("audio.load_audio", return_value=np.zeros(40 * SR)), \
             patch.object(qwen_asr, "detect_language", return_value="ja") as detect:
            import pipeline
            try:
                paths = [Path(tmp) / f"{lang}.json" for lang in ("ko", "ja")]
                for path, lang in zip(paths, ("ko", "ja")):
                    path.write_text(json.dumps({"lines": ["test"], "lyrics_provider": "youtube_manual",
                                                "timed_lyrics": {"language_hint": lang}}))
                fallback = Mock(return_value={"lyrics": str(paths[1])})
                result = pipeline.transcribe_or_align("vocals", "original", "cpu",
                                                      lyrics_path=str(paths[0]), caption_fallback=fallback)
                self.assertEqual(result["language"], "ja")
                self.assertEqual(result["segments"][0]["start"], 3.)
                fallback.assert_called_once_with("ja")
                detect.assert_called_once()
                refine.assert_called_once()
                self.assertIs(refine.call_args.args[0], japanese)
                transcribe.assert_not_called()

                # An explicit vocal language must not relabel a translated cue.
                native.side_effect = None
                native.return_value = korean
                fallback.reset_mock(return_value=True)
                fallback.return_value = {}
                result = pipeline.transcribe_or_align("vocals", "original", "cpu",
                                                      lyrics_path=str(paths[0]), caption_fallback=fallback,
                                                      language_override="ja")
                self.assertEqual(result["source"], "generated")
                fallback.assert_called_once_with("ja")
                transcribe.assert_called_once()
                detect.assert_called_once()
                refine.assert_called_once()

                transcribe.reset_mock()
                # A distributed match can contradict the automatic probe.
                # Failed verification must keep the original fallback language.
                track = {"language": "ja", "segments": [
                    {"text": f"確認用の字幕{i}", "start": 2. + i * 6, "end": 5. + i * 6,
                     "words": [{"estimated": True}]} for i in range(6)]}
                native.side_effect = None
                native.return_value = track
                refine.side_effect = lambda result, *args, **kwargs: result
                detect.return_value = "en"
                refine.reset_mock()
                fallback.reset_mock()
                recovered = pipeline.transcribe_or_align("vocals", "original", "cpu",
                                                         lyrics_path=str(paths[1]), caption_fallback=fallback)
                self.assertEqual(recovered["lyrics_provider"], "youtube_manual")
                self.assertTrue(refine.call_args.kwargs["require_caption_evidence"])
                fallback.assert_not_called()
                refine.side_effect = None
                refine.return_value = None
                fallback.return_value = {}
                pipeline.transcribe_or_align("vocals", "original", "cpu",
                                             lyrics_path=str(paths[1]), caption_fallback=fallback)
                fallback.assert_called_once_with("en")
                self.assertEqual(detect.call_count, 3)
                detect.reset_mock()
                refine.reset_mock()
                # Cached rejection and manual overrides cannot be reversed by CTC.
                pipeline.transcribe_or_align("vocals", "original", "cpu", lyrics_path=str(paths[1]),
                                             vocals_language="en", caption_fallback=fallback)
                pipeline.transcribe_or_align("vocals", "original", "cpu", lyrics_path=str(paths[1]),
                                             language_override="en", caption_fallback=fallback)
                refine.assert_not_called()
                detect.assert_not_called()
                transcribe.reset_mock()

                # A translated English track cannot bypass the probe.
                translated = dict(track, language="en")
                native.return_value = translated
                pipeline.transcribe_or_align("vocals", "original", "cpu", lyrics_path=str(paths[0]),
                                             vocals_language="ja", caption_fallback=fallback)
                refine.assert_not_called()
                fallback.assert_called_with("ja")
                transcribe.reset_mock()

                # Genuine mixed tracks retain the script-based route. No
                # override is possible for a disputed, unscored mixed track.
                mixed = {"language": "mul", "segments": [{"text": "日本語の確認文章 English sample"}]}
                native.return_value = mixed
                refine.side_effect = lambda result, *args, **kwargs: result
                accepted = pipeline.transcribe_or_align("vocals", "original", "cpu", lyrics_path=str(paths[1]),
                                                        vocals_language="ja", caption_fallback=fallback)
                self.assertIs(accepted, mixed)
                self.assertFalse(refine.call_args.kwargs["require_caption_evidence"])
            finally:
                sys.modules.pop("pipeline", None)

    def test_lyrics_failure_keeps_original_media_and_diagnostic(self):
        stubs = {
            "gpu": types.SimpleNamespace(hard_free_gpu=Mock(), log_vram=Mock()),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "key_detect": types.SimpleNamespace(detect_key=Mock(return_value="Dm")),
            "stems": types.SimpleNamespace(separate_stems=Mock(), separate_stems_anvuew=Mock(), ANVUEW_CACHE_ID="anvuew"),
            "transcribe": types.SimpleNamespace(transcribe_vocals=Mock()),
            "align": types.SimpleNamespace(align_lyrics=Mock()),
        }
        with patch.dict(sys.modules, stubs), tempfile.TemporaryDirectory() as tmp:
            import pipeline
            try:
                with patch.object(pipeline, "transcribe_or_align", side_effect=ValueError("invalid lyric payload")), \
                     patch.object(pipeline, "separate_and_cache", return_value="vocals"):
                    pipeline.run_pipeline("original.mp4", tmp, "failed", "cpu")
                result = json.loads((Path(tmp) / "failed_transcript.json").read_text())
                self.assertTrue(result["no_stems"])
                self.assertEqual(result["segments"], [])
                self.assertEqual(result["key"], "Dm")
                self.assertIn("ValueError", result["lyrics_error"])
                self.assertIn("invalid lyric payload", result["lyrics_error"])
                with patch.object(pipeline, "separate_and_cache", side_effect=RuntimeError("separator failed")):
                    pipeline.run_pipeline("original.mp4", tmp, "separation", "cpu")
                    with self.assertRaisesRegex(ValueError, "Provided transcript"):
                        pipeline.run_pipeline("original.mp4", tmp, "missing", "cpu", skip_transcription=True)
                    (Path(tmp) / "stems_only_transcript.json").write_text(
                        json.dumps({"source": "lrc", "segments": [{"text": "one line", "start": 0, "end": 1}]}),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(RuntimeError, "separator failed"):
                        pipeline.run_pipeline("original.mp4", tmp, "stems_only", "cpu", skip_transcription=True)
                result = json.loads((Path(tmp) / "separation_transcript.json").read_text())
                self.assertTrue(result["no_stems"])
                self.assertIn("Vocal separation failed", result["lyrics_error"])
                instrumental = {"language": "unknown", "segments": [], "source": "generated", "no_stems": True}
                with patch.object(pipeline, "transcribe_or_align", return_value=instrumental), \
                     patch.object(pipeline, "separate_and_cache", return_value="vocals"):
                    pipeline.run_pipeline("original.mp4", tmp, "instrumental", "cpu")
                result = json.loads((Path(tmp) / "instrumental_transcript.json").read_text())
                self.assertNotIn("lyrics_error", result)
            finally:
                sys.modules.pop("pipeline", None)


if __name__ == "__main__":
    unittest.main()
