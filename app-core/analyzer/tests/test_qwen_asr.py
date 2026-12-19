"""Fast regression checks that never download or execute model weights."""
import contextlib
from collections import Counter
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qwen_asr
from audio import ALIGNMENT_SAMPLE_RATE as SR, confidently_instrumental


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
            "gpu": types.SimpleNamespace(gpu_model=lambda _: contextlib.nullcontext([])),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        recognized = [("日本語の確認用文章です", "en"), ("English chorus example", "en"),
                      ("こちらもテストの文章です", "ja")]
        with patch.dict(sys.modules, stubs):
            for language_only in (False, True):
                with patch.object(qwen_asr, "_recognize", side_effect=recognized):
                    segments, code = qwen_asr._run(audio, chunks, "cpu", None, language_only=language_only)
                    self.assertEqual(code, "ja")
                    self.assertEqual(len(segments), 0 if language_only else 3)
                with patch.object(qwen_asr, "_recognize", side_effect=recognized):
                    self.assertEqual(qwen_asr._run(audio, chunks, "cpu", "en", language_only=language_only)[1], "en")

    def test_language_only_votes_all_chunks_and_respects_manual_override(self):
        chunks = [(0, 6*SR), (8*SR, 18*SR), (20*SR, 32*SR)]
        audio = np.zeros(32*SR, dtype=np.float32)
        stubs = {
            "torch": types.SimpleNamespace(float32="float32"),
            "transformers": types.SimpleNamespace(AutoProcessor=Mock(), AutoModelForMultimodalLM=Mock()),
            "gpu": types.SimpleNamespace(gpu_model=lambda _: contextlib.nullcontext([])),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        recognized = [("English test words", "en"), ("日本語のテストです", "en"), ("これも確認用です", "ja")]
        with patch.dict(sys.modules, stubs):
            with patch.object(qwen_asr, "_recognize", side_effect=recognized) as recognize:
                self.assertEqual(qwen_asr._run(audio, chunks, "cpu", None, language_only=True), ([], "ja"))
                self.assertEqual(recognize.call_count, 3)
            with patch.object(qwen_asr, "_recognize", side_effect=recognized):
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
            "gpu": types.SimpleNamespace(gpu_model=lambda _: contextlib.nullcontext([])),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "model_download": types.SimpleNamespace(report_hf_downloads=lambda _: contextlib.nullcontext()),
        }
        for code, first, last in [("ja", "こんにちは", "ありがとう"), ("zh", "你好", "再見")]:
            with self.subTest(language=code), patch.dict(sys.modules, stubs):
                recognized = [(first, code), ("A much longer English transcription", "en"),
                              (last, code), ("", "en")]
                with patch.object(qwen_asr, "_recognize", side_effect=recognized) as recognize:
                    segments, language = qwen_asr._run(audio, chunks, "cpu", None)
                self.assertEqual(language, code)
                self.assertEqual(recognize.call_count, len(chunks))
                self.assertEqual([(s["start"], s["end"]) for s in segments],
                                 [(0, 8), (10, 22), (24, 32)])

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

    def test_existing_lyrics_are_not_transcribed(self):
        stubs = {
            "gpu": types.SimpleNamespace(hard_free_gpu=Mock(), log_vram=Mock()),
            "analyzer_compat": types.SimpleNamespace(progress=Mock()),
            "key_detect": types.SimpleNamespace(detect_key=Mock()),
            "stems": types.SimpleNamespace(separate_stems=Mock(), separate_stems_uvr=Mock()),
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
            finally:
                sys.modules.pop("pipeline", None)


if __name__ == "__main__":
    unittest.main()
