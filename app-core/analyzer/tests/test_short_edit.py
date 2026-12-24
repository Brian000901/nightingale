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
from test_provider_timing import timing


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

    def test_timed_prefix_requires_acoustic_verification_and_retains_only_clip(self):
        modules = patch.dict(sys.modules, {"provider_timing": timing})
        modules.start()
        self.addCleanup(modules.stop)
        cues = [{"text": line, "start": start, "end": start + 3.}
                for line, start in zip(self.lines, (3., 12., 24., 35., 48., 58., 95.))]
        ref = {"provider": "netease", "variant": "short_edit", "same_recording": True,
               "lines": self.lines, "timing": {"format": "provider_line_windows", "duration": 120., "data": cues}}
        audio = np.zeros(60 * 16000)
        with patch("provider_timing._provider_line_offset", return_value=.2) as anchor:
            result = short_edit.verify_timed_prefix([ref], audio, 60., "cpu")
            self.assertEqual(result["lyrics_variant"], "verified_timed_prefix")
            self.assertEqual([s["text"] for s in result["segments"]], self.lines[:-1])
            self.assertEqual(result["segments"][-1]["end"], 60.)
            self.assertTrue(all(s["words"][0]["estimated"] for s in result["segments"]))
            self.assertTrue(anchor.call_args.kwargs["short_excerpt"])
        with patch("provider_timing._provider_line_offset", return_value=None):
            self.assertIsNone(short_edit.verify_timed_prefix([ref], audio, 60., "cpu"))
        with patch("provider_timing._provider_line_offset") as anchor:
            self.assertIsNone(short_edit.verify_timed_prefix([dict(ref, reference_audio="existing.wav")], audio, 60., "cpu"))
            self.assertIsNone(short_edit.verify_timed_prefix([dict(ref, variant="remix_original")], audio, 60., "cpu"))
            self.assertIsNone(short_edit.verify_timed_prefix([dict(ref, lines=self.lines[::-1])], audio, 60., "cpu"))
            anchor.assert_not_called()

    def test_completed_prefix_verification_avoids_asr_and_does_not_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs, output = Path(tmp) / "refs.json", Path(tmp) / "lyrics.json"
            refs.write_text(json.dumps([{"provider": "netease", "lines": self.lines}]))
            audio = np.ones(60 * 16000, dtype=np.float32)
            asr = Mock(return_value=(self.raw, "en"))
            verified = {"language": "en", "source": "lyrics", "lyrics_provider": "netease", "lyrics_variant": "verified_timed_prefix", "segments": []}
            for prefix_result in (verified, None):
                asr.reset_mock()
                with patch.dict(sys.modules, {"qwen_asr": types.SimpleNamespace(transcribe=asr)}), \
                     patch.multiple(transcribe, load_audio=Mock(return_value=audio), detect_vocal_region=Mock(return_value=(0., 60.)),
                                    normalize_rms=lambda a: a, highpass_filter=lambda a: a,
                                    _try_short_edit_lyrics=Mock(return_value=None), _build_result_from_raw_segments=Mock(return_value={"segments": []})), \
                     patch.object(short_edit, "verify_recording_excerpt", return_value=None), \
                     patch.object(short_edit, "verify_timed_prefix", return_value=prefix_result) as check, \
                     patch.object(short_edit, "refine_recording_excerpt", return_value=verified), \
                     patch.object(short_edit, "cache_recording_excerpt"):
                    result = transcribe.transcribe_vocals("vocals", "original", "cpu", detect_instrumental=False,
                                                          short_edit_references=refs, short_edit_lyrics_output=output)
                check.assert_called_once()
                self.assertEqual(asr.call_count, 0 if prefix_result else 1)
                if prefix_result:
                    self.assertEqual(result, verified)

    def test_waveform_excerpt_rejects_unrelated_and_internally_cut_audio(self):
        from scipy import signal
        rng = np.random.default_rng(42)
        recording = signal.resample_poly(rng.normal(size=50 * 4000), 4, 1)
        clip = recording[3 * 16000:33 * 16000]
        self.assertAlmostEqual(short_edit._excerpt_offset(clip, recording), 3.0, places=2)
        cut = np.concatenate([recording[3 * 16000:18 * 16000], recording[23 * 16000:38 * 16000]])
        self.assertIsNone(short_edit._excerpt_offset(cut, recording))
        self.assertIsNone(short_edit._excerpt_offset(rng.normal(size=len(clip)), recording))

    def test_nonlexical_asr_fragments_do_not_make_a_sparse_stem_vocal(self):
        self.assertTrue(transcribe._nonlexical_vocalization("嗯。 嗯。"))
        self.assertTrue(transcribe._nonlexical_vocalization("Oh, oh, oh."))
        self.assertFalse(transcribe._nonlexical_vocalization("Oh, the rain is falling."))
        self.assertFalse(transcribe._nonlexical_vocalization("これは日本語の歌です"))

    def test_recording_excerpt_restores_readings_without_changing_timing(self):
        def line(text, start, end, reading=None):
            word = {"word": text, "start": start, "end": end, "estimated": True}
            if reading:
                word["reading"] = reading
            return {"text": text, "start": start, "end": end, "words": [word]}

        result = {"language": "ja", "lyrics_variant": "matched_recording_excerpt", "segments": [
            line("カタカナ ひらがな 日本語", 1.0, 4.0),
            line("Hello world", 4.0, 6.0),
            line("テスト", 6.0, 8.0, "existing"),
        ]}
        def attach(words, language, line=None):
            self.assertEqual(language, "ja")
            self.assertEqual(line, words[0]["word"])
            words[0]["reading"] = "katakana hiragana nihongo"

        with patch.object(short_edit.cjk, "attach_reading", side_effect=attach) as annotate:
            self.assertTrue(short_edit.cjk.fill_recording_excerpt_readings(result))
            self.assertFalse(short_edit.cjk.fill_recording_excerpt_readings(result))
        annotate.assert_called_once()
        self.assertEqual(result["segments"][0]["words"][0], {
            "word": "カタカナ ひらがな 日本語", "start": 1.0, "end": 4.0,
            "estimated": True, "reading": "katakana hiragana nihongo",
        })
        self.assertNotIn("reading", result["segments"][1]["words"][0])
        self.assertEqual(result["segments"][2]["words"][0]["reading"], "existing")

    def test_excerpt_refines_only_reliable_lines_in_one_batch(self):
        lines = ["テスト　確認", "低い　信頼", "範囲　違い"]
        windows = [(1., 3.), (5., 7.), (9., 11.)]
        source = [{"text": line, "start": start, "end": end,
                   "words": [{"word": line, "start": start, "end": end, "estimated": True}]}
                  for line, (start, end) in zip(lines, windows)]
        result = {"language": "ja", "segments": source, "lyrics_variant": "matched_recording_excerpt"}
        candidates = []
        for line, (start, end), score, shift in zip(lines, windows, (.7, .02, .8), (0., 0., -1.)):
            candidates.append({"text": line, "words": [
                {"word": token, "start": start + shift + index, "end": start + shift + index + .75,
                 "score": score} for index, token in enumerate(line.split())]})
        model = Mock(return_value={"segments": []})
        with patch.dict(sys.modules, {
            "analyzer_compat": types.SimpleNamespace(align_device_for=lambda device: device,
                                                       align_with_fallback=model, progress=Mock()),
            "align": types.SimpleNamespace(_map_chars_to_lines_cjk=Mock(return_value=candidates),
                                            _trim_words_to_vocals=Mock(), _window_segments=Mock()),
        }), patch.object(short_edit.cjk, "tokenize_for_alignment", side_effect=lambda text, lang: [(text, text)]), \
             patch.object(short_edit.cjk, "attach_reading"):
            self.assertIs(short_edit.refine_recording_excerpt(result, np.zeros(16000 * 12), "cpu"), result)
            short_edit.refine_recording_excerpt(result, np.zeros(16000 * 12), "cpu")
        model.assert_called_once()
        self.assertEqual([s["text"] for s in result["segments"]], lines)
        self.assertEqual([(s["start"], s["end"]) for s in result["segments"]], windows)
        self.assertEqual([len(s["words"]) for s in result["segments"]], [2, 1, 1])
        self.assertTrue(result["segments"][1]["words"][0]["estimated"])
        self.assertTrue(result["segments"][2]["words"][0]["estimated"])

    def test_verified_yrc_excerpt_transfers_original_word_times(self):
        lines = ["Sample text", "Second line"]
        timed = [{"text": line, "start": start, "end": start + 2,
                  "words": [{"word": word, "start": start + index, "end": start + index + 1}
                            for index, word in enumerate(line.split())]}
                 for line, start in zip(lines, (4., 8.))]
        reference = {"same_recording": True, "reference_audio": "reference", "provider": "netease",
                     "lines": lines, "timing": {"format": "yrc", "duration": 60., "data": "example"}}
        with patch.dict(sys.modules, {"provider_timing": types.SimpleNamespace(
            _language=Mock(return_value="en"), _youtube_cc=Mock(), parse_timing=Mock(return_value=timed))}), \
             patch("audio.load_audio", side_effect=[np.zeros(60 * 16000), np.zeros(30 * 16000)]), \
             patch.object(short_edit, "_excerpt_offset", return_value=2.):
            result = short_edit.verify_recording_excerpt([reference], "clip", 30.)
        self.assertEqual([s["text"] for s in result["segments"]], lines)
        self.assertEqual([(w["start"], w["end"]) for w in result["segments"][0]["words"]], [(2., 3.), (3., 4.)])
        self.assertTrue(all(not w.get("estimated") for s in result["segments"] for w in s["words"]))

    def test_caption_refinement_cannot_push_intro_late_or_compress_words(self):
        def cue(text, start, end, words=None):
            return {"text": text, "start": start, "end": end, "words": words or [
                {"word": text, "start": start, "end": end, "estimated": True}]}

        native = [{"word": "Native", "start": 30.2, "end": 31.},
                  {"word": "time", "start": 31., "end": 32.}]
        segments = [cue("Hey hey hey", 2., 6.), cue("Native time", 30., 32., native),
                    cue("Fast words here", 35., 40.), cue("Clear words", 42., 44.)]
        candidates = [cue("Hey hey hey", 2., 6., [
            {"word": word, "start": 29. + index, "end": 29.4 + index, "score": .9}
            for index, word in enumerate("Hey hey hey".split())]),
            cue("Fast words here", 35., 40., [
                {"word": word, "start": 39. + .025 * index, "end": 39.025 + .025 * index, "score": .9}
                for index, word in enumerate("Fast words here".split())]),
            cue("Clear words", 42., 44., [
                {"word": "Clear", "start": 42.2, "end": 43., "score": .8},
                {"word": "words", "start": 43., "end": 44., "score": .8}])]
        model = Mock(return_value={"segments": []})
        result = {"language": "en", "segments": segments}
        with patch.dict(sys.modules, {
            "analyzer_compat": types.SimpleNamespace(align_device_for=lambda device: device,
                align_with_fallback=model, progress=Mock(), get_align_backend=lambda: "wav2vec2"),
            "align": types.SimpleNamespace(_map_chars_to_lines_cjk=Mock(), _map_words_to_lines=Mock(return_value=candidates),
                _trim_words_to_vocals=Mock(), _window_segments=Mock()),
        }):
            self.assertIs(short_edit.refine_timed_lines(result, np.zeros(16000 * 45), "cpu", caption=True), result)
        model.assert_called_once()
        self.assertEqual([(s["start"], s["end"]) for s in model.call_args.args[0]], [(2., 6.), (35., 40.), (42., 44.)])
        self.assertEqual([(s["start"], s["end"]) for s in segments], [(2., 6.), (30., 32.), (35., 40.), (42., 44.)])
        self.assertTrue(segments[0]["words"][0]["estimated"])
        self.assertEqual(segments[1]["words"], native)
        self.assertTrue(segments[2]["words"][0]["estimated"])
        self.assertEqual(len(segments[3]["words"]), 2)

    def test_overlapping_line_cues_are_preserved_without_model_or_retry(self):
        segments = [{"text": text, "start": start, "end": end, "words": [
            {"word": text, "start": start, "end": end, "estimated": True}]}
            for text, start, end in [("Long lyric", 1., 8.), ("Translated text", 1., 4.), ("Echo", 6., 7.)]]
        model = Mock()
        result = {"language": "en", "segments": segments}
        with patch.dict(sys.modules, {
            "analyzer_compat": types.SimpleNamespace(align_device_for=lambda d: d,
                align_with_fallback=model, progress=Mock(), get_align_backend=lambda: "wav2vec2"),
            "align": types.SimpleNamespace(_map_chars_to_lines_cjk=Mock(), _trim_words_to_vocals=Mock(), _window_segments=Mock()),
        }), patch("audio.load_audio") as load:
            short_edit.refine_timed_lines(result, np.zeros(16000 * 10), "cpu", caption=True, original_audio_path="original")
        model.assert_not_called()
        load.assert_not_called()
        self.assertEqual([(s["text"], s["start"], s["end"]) for s in segments],
                         [("Long lyric", 1., 8.), ("Translated text", 1., 4.), ("Echo", 6., 7.)])
        self.assertTrue(all(s["words"][0]["estimated"] for s in segments))

    def test_disputed_captions_use_primary_ctc_once_and_preserve_native_windows(self):
        starts = (1., 8., 16., 23., 31., 39.)
        lines = [f"Speech sample number {i}" for i in range(len(starts))]
        cues = [{"text": line, "start": start, "end": start + 4.,
                 "words": [{"estimated": True, "word": line, "start": start, "end": start + 4.}]}
                for line, start in zip(lines, starts)]
        audio = np.zeros(45 * 16000, dtype=np.float32)

        def aligned(score):
            return {"segments": [{"words": [{"start": start + .1, "end": start + 3.6, "score": score}]}
                                 for start in starts]}

        model = Mock(return_value=aligned(.9))
        # The same per-window outputs are used for verification and refinement.
        # A low-quality word mapping can still preserve a supported native line.
        with patch.dict(sys.modules, {
            "analyzer_compat": types.SimpleNamespace(align_device_for=lambda d: d,
                align_with_fallback=model, progress=Mock(), get_align_backend=lambda: "wav2vec2"),
            "align": types.SimpleNamespace(_map_chars_to_lines_cjk=Mock(), _trim_words_to_vocals=Mock(),
                _window_segments=Mock(), _map_words_to_lines=Mock(return_value=[dict(s, words=[]) for s in cues])),
        }):
            def check():
                return short_edit.refine_timed_lines({"language": "en", "segments": cues}, audio, "cpu",
                                                    caption=True, require_caption_evidence=True)
            self.assertEqual([seg["start"] for seg in check()["segments"]], list(starts))
            model.assert_called_once()
            model.return_value = aligned(.02)
            self.assertIsNone(check())
            self.assertEqual(model.call_count, 2)
            model.side_effect = RuntimeError("alignment unavailable")
            self.assertIsNone(check())
            self.assertEqual(model.call_count, 3)

    def test_japanese_caption_lines_use_ctc_independently_and_retry_original_audio(self):
        def cue(text, start, end, words=None):
            return {"text": text, "start": start, "end": end, "words": words or [
                {"word": text, "start": start, "end": end, "estimated": True}]}

        def timed(text, start, score):
            return cue(text, start, start + 2., [
                {"word": text[0], "start": start + .2, "end": start + .8, "score": score},
                {"word": text[1], "start": start + .9, "end": start + 1.7, "score": score},
            ])

        title = cue("Example feat. Guest", 0., 2.)
        native_words = [{"word": "既", "start": 12., "end": 13.},
                        {"word": "存", "start": 13., "end": 14.}]
        segments = [title, cue("甲乙", 3., 5.), cue("丙丁", 6., 8.),
                    cue("テスト English", 9., 11.), cue("既存", 12., 14., native_words)]
        expected_times = [(s["start"], s["end"]) for s in segments]
        ctc_candidates = Mock(side_effect=[[timed("甲乙", 3., .8), timed("丙丁", 6., .02)],
                                           [timed("丙丁", 6., .8)]])
        qwen_candidates = Mock(return_value=[cue("テスト English", 9., 11., [
            {"word": "テスト", "start": 9.1, "end": 9.8},
            {"word": "English", "start": 10., "end": 10.8}])])
        model = Mock(return_value={"segments": []})
        vocals = np.zeros(15 * 16000, dtype=np.float32)
        original = np.ones_like(vocals)
        with (
            patch.dict(sys.modules, {
                "analyzer_compat": types.SimpleNamespace(align_device_for=lambda device: device,
                    align_with_fallback=model, progress=Mock(), get_align_backend=lambda: "wav2vec2"),
                "align": types.SimpleNamespace(_map_chars_to_lines_cjk=ctc_candidates,
                    _trim_words_to_vocals=Mock(), _window_segments=Mock()),
                "qwen_align": types.SimpleNamespace(qwen_align_with_cpu_fallback=Mock()),
            }),
            patch.object(short_edit.cjk, "tokenize_for_alignment", side_effect=lambda text, lang: [(text, text)]),
            patch.object(short_edit.cjk, "attach_reading"),
            patch("audio.load_audio", return_value=original),
            patch("multilingual._align_windows", qwen_candidates),
        ):
            short_edit.refine_timed_lines({"language": "ja", "segments": segments},
                                          vocals, "cpu", caption=True, original_audio_path="original")
        self.assertEqual(model.call_count, 2)
        self.assertIs(model.call_args_list[0].args[1], vocals)
        self.assertIs(model.call_args_list[1].args[1], original)
        self.assertEqual([s["text"] for s in model.call_args_list[0].args[0]], ["甲乙", "丙丁"])
        self.assertEqual([s["text"] for s in model.call_args_list[1].args[0]], ["丙丁"])
        self.assertEqual(qwen_candidates.call_args.args[0], ["テスト English"])
        self.assertEqual([(s["start"], s["end"]) for s in segments], expected_times)
        self.assertEqual([len(s["words"]) for s in segments], [1, 2, 2, 2, 2])
        self.assertEqual(segments[-1]["words"], native_words)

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

    def test_reference_wait_uses_partial_without_waiting_and_prefers_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "references.json"
            partial = path.with_suffix(".partial.json")
            partial.write_text(json.dumps([{"provider": "lrclib", "lines": self.lines}]))
            with patch("short_edit.time.sleep") as sleep:
                self.assertEqual(short_edit.wait_for_references(path)[0]["provider"], "lrclib")
                sleep.assert_not_called()
            path.write_text(json.dumps([{"provider": "netease", "lines": self.lines}]))
            self.assertEqual(short_edit.wait_for_references(path)[0]["provider"], "netease")
            path.write_text("invalid")
            self.assertEqual(short_edit.wait_for_references(path)[0]["provider"], "lrclib")
            partial.unlink()
            with patch("short_edit.time.sleep") as sleep:
                self.assertEqual(short_edit.wait_for_references(path), [])
                sleep.assert_not_called()
            path.unlink()
            self.assertEqual(short_edit.wait_for_references(path, timeout=.01), [])

    def test_transcription_does_not_wait_twice_for_missing_references(self):
        audio = np.ones(transcribe.ALIGNMENT_SAMPLE_RATE, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            refs = Path(tmp) / "references.json"
            output = Path(tmp) / "lyrics.json"
            asr = Mock(return_value=(self.raw, "en"))
            with patch.dict(sys.modules, {"qwen_asr": types.SimpleNamespace(transcribe=asr)}), patch.multiple(
                transcribe, load_audio=Mock(return_value=audio), detect_vocal_region=Mock(return_value=(0., 1.)),
                normalize_rms=lambda a: a, highpass_filter=lambda a: a,
                _build_result_from_raw_segments=Mock(return_value={"segments": [], "language": "en"}),
            ), patch.object(short_edit, "wait_for_references", side_effect=[[], []]) as wait:
                transcribe.transcribe_vocals("vocals", "original", "cpu", detect_instrumental=False,
                                            short_edit_references=refs, short_edit_lyrics_output=output)
            self.assertEqual(wait.call_count, 2)  # One nonblocking probe, then one bounded wait.
            self.assertEqual(wait.call_args_list[0].kwargs, {"timeout": 0})
            asr.assert_called_once()

    def test_failed_alignment_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs, output = Path(tmp) / "refs.json", Path(tmp) / "lyrics.json"
            refs.write_text(json.dumps([{"provider": "netease", "lines": self.lines}]))
            with patch.multiple(transcribe, _filter_hallucinations=Mock(return_value=self.raw),
                                _align_and_build=Mock(return_value={"segments": []})):
                result = transcribe._try_short_edit_lyrics(refs, output, self.raw, None, "en", 90., "cpu", None)
            self.assertIsNone(result)
            self.assertFalse(output.exists())

    def test_contiguous_repeated_chorus_preferred_over_jump(self):
        chorus = [
            "Bright beacon lights guide the northern vessel",
            "Steady currents carry the silver signal",
            "Clear echoes answer across the quiet harbor",
        ]
        intro = [
            "Morning fog drifts over the outer breakwater",
            "Soft lanterns shimmer beside the old dockyard",
        ]
        verse = [
            "Tall cranes stand still beneath pale clouds",
            "Distant bells ring past the wooden pier",
        ]
        lines = intro + chorus + verse + chorus + intro
        # Contiguous tail block [chorus + intro] appears at the end without a jump.
        raw = [{"text": " ".join(chorus + intro), "start": 40., "end": 75.}]
        selected, _, _ = short_edit.match_reference(lines, raw, "en")
        self.assertEqual(selected, chorus + intro)
        # Verify internal indices are strictly contiguous (no jump).
        keys = [short_edit._key(l, "en") for l in lines]
        actual = short_edit._key(raw[0]["text"], "en")
        indices = [m[0] for m in short_edit._align_lines(keys, actual)]
        self.assertEqual(indices, list(range(len(lines) - len(chorus) - len(intro), len(lines))))

    def test_fragmented_many_jump_match_rejected(self):
        lines = []
        target = []
        for i in range(8):
            line = f"Diagnostic beacon pattern number {i} confirms signal"
            lines.append(line)
            lines.append(f"Unused bridge filler text section {i} skipped")
            target.append(line)
        # Every single selected line requires skipping a filler line -> 7 jumps across 8 lines.
        raw = [{"text": " ".join(target), "start": 0., "end": 50.}]
        self.assertIsNone(short_edit.match_reference(lines, raw, "en"))

    def test_near_continuation_preferred_over_distant_repeated_chorus(self):
        prefix = [
            f"Telemetry calibration segment {i} reports nominal power"
            for i in range(4)
        ]
        garbled_ref = "Katakana loanword sequence rendered differently by recognizer"
        bridge = ["Short skipped refrain marker", "Second skipped transition line"]
        repeated = [
            "Steady currents carry the silver signal across harbor",
            "Clear echoes answer beside the quiet outer breakwater",
            "Final beacon holds the northern channel open tonight",
        ]
        filler = [f"Unused second verse line number {i} stays omitted" for i in range(18)]
        lines = prefix + [garbled_ref] + bridge + repeated + filler + repeated
        asr_lines = prefix + ["completely unrelated recognized words here"] + repeated[:-1] + [
            "Final beacon holds the northern"
        ]
        raw = [{"text": " ".join(asr_lines), "start": 10., "end": 80.}]
        result = short_edit.match_reference(lines, raw, "en")
        self.assertIsNotNone(result)
        keys = [short_edit._key(l, "en") for l in lines]
        actual = short_edit._key(raw[0]["text"], "en")
        indices = [m[0] for m in short_edit._align_lines(keys, actual)]
        # Should pick the near `repeated` block right after `bridge`, NOT the distant tail copy.
        near_start = len(prefix) + 1 + len(bridge)
        self.assertIn(near_start, indices)
        self.assertTrue(max(indices) < near_start + len(repeated))


if __name__ == "__main__":
    unittest.main()
