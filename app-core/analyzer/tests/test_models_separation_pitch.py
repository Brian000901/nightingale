"""Unit tests for managed karaoke models, 2-stage RoFormer separation, and 50 Hz RMVPE pitch."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# Ensure app-core/analyzer is importable regardless of working directory.
ANALYZER_DIR = Path(__file__).resolve().parents[1]
if str(ANALYZER_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYZER_DIR))

import models
import rmvpe_pitch
import roformer_split


def _make_sine(freq_hz: float, duration_s: float, sr: int, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _write_test_wav(path: Path, audio: np.ndarray, sr: int) -> str:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[1] > 2:
        arr = arr.T
    pcm16 = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(path), int(sr), pcm16)
    return str(path)


class TestModelManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmp.name) / "models"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_registry_pinned_revisions_and_licenses(self) -> None:
        reg = models.MODEL_REGISTRY
        expected_ids = {
            "melband_roformer",
            "bs_roformer_karaoke",
            "rmvpe",
            "qwen3_asr",
            "mms_300m",
            "wav2vec2_ja",
            "wav2vec2_zh",
            "wav2vec2_en",
        }
        self.assertEqual(set(reg.keys()), expected_ids)

        # Exact pinned revisions from docs/research/miyoria-karaoke.md
        self.assertEqual(reg["melband_roformer"].repo_id, "KimberleyJSN/melbandroformer")
        self.assertEqual(
            reg["melband_roformer"].revision, "ac9b0614ab3cd7f77219e18ba494dfd93956c348"
        )
        self.assertEqual(reg["melband_roformer"].license, "MIT")
        self.assertTrue(reg["melband_roformer"].commercial_ok)

        self.assertEqual(reg["bs_roformer_karaoke"].repo_id, "becruily/bs-roformer-karaoke")
        self.assertEqual(
            reg["bs_roformer_karaoke"].revision, "0d66103c6b79c0dd0e9efd38ca70db7042f6f695"
        )
        self.assertFalse(reg["bs_roformer_karaoke"].commercial_ok)

        self.assertEqual(reg["rmvpe"].repo_id, "lj1995/VoiceConversionWebUI")
        self.assertEqual(reg["rmvpe"].revision, "main")
        self.assertFalse(reg["rmvpe"].commercial_ok)

        self.assertEqual(reg["qwen3_asr"].repo_id, "Qwen/Qwen3-ASR-1.7B")
        self.assertEqual(reg["qwen3_asr"].revision, "7278e1e70fe206f11671096ffdd38061171dd6e5")
        self.assertEqual(reg["qwen3_asr"].license, "Apache-2.0")
        self.assertTrue(reg["qwen3_asr"].commercial_ok)

        # CC-BY-NC-4.0 must be flagged non-commercial
        self.assertEqual(reg["mms_300m"].repo_id, "MahmoudAshraf/mms-300m-1130-forced-aligner")
        self.assertEqual(reg["mms_300m"].revision, "49402e9577b1158620820667c218cd494cc44486")
        self.assertIn("CC-BY-NC-4.0", reg["mms_300m"].license)
        self.assertFalse(reg["mms_300m"].commercial_ok)

        # wav2vec2 commercial-safe Apache-2.0 alternatives
        for mid in ("wav2vec2_ja", "wav2vec2_zh", "wav2vec2_en"):
            self.assertEqual(reg[mid].license, "Apache-2.0")
            self.assertTrue(reg[mid].commercial_ok)
            self.assertEqual(reg[mid].stage, "alignment")

    def test_offline_mode_raises_without_hanging(self) -> None:
        mgr = models.ModelManager(self.models_dir, offline=True)
        with self.assertRaises(models.ModelUnavailableError) as ctx:
            mgr.ensure_model("melband_roformer")
        self.assertEqual(ctx.exception.model_id, "melband_roformer")
        self.assertEqual(ctx.exception.reason, "offline")

        # Also test HF_HUB_OFFLINE=1 environment variable
        prev = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            mgr_env = models.ModelManager(self.models_dir, offline=False)
            with self.assertRaises(models.ModelUnavailableError) as ctx2:
                mgr_env.ensure_model("rmvpe")
            self.assertEqual(ctx2.exception.reason, "offline")
        finally:
            if prev is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev

    def test_cancellation_aborts_and_cleans_part_files(self) -> None:
        mgr = models.ModelManager(self.models_dir)
        cancel = threading.Event()
        cancel.set()

        with self.assertRaises(models.ModelDownloadCancelledError):
            mgr.ensure_model("rmvpe", cancel_event=cancel)
        self.assertFalse(mgr.is_installed("rmvpe"))

        # Cancel mid-download
        cancel2 = threading.Event()

        def _mid_cancel_downloader(spec, mf, part_path: Path) -> None:
            part_path.write_bytes(b"partial-weights")
            cancel2.set()

        with self.assertRaises(models.ModelDownloadCancelledError):
            mgr.ensure_model(
                "rmvpe", cancel_event=cancel2, downloader=_mid_cancel_downloader
            )
        cache_dir = mgr.cache_dir_for("rmvpe")
        self.assertFalse((cache_dir / "rmvpe.pt.part").exists())
        self.assertFalse((cache_dir / "rmvpe.pt").exists())
        self.assertFalse(mgr.is_installed("rmvpe"))

    def test_sha256_verification_pass_and_fail(self) -> None:
        good_payload = b"verified-rmvpe-weights-v1"
        good_sha = hashlib.sha256(good_payload).hexdigest()

        custom_reg = {
            "rmvpe_verified": models.ModelSpec(
                id="rmvpe_verified",
                name="RMVPE Verified",
                repo_id="lj1995/VoiceConversionWebUI",
                revision="rev-1",
                files=[models.ModelFile("rmvpe.pt", sha256=good_sha)],
                license="MIT",
                commercial_ok=True,
                attribution="test",
                optional=False,
                stage="pitch",
            )
        }
        mgr = models.ModelManager(self.models_dir, registry=custom_reg)

        # Bad checksum must fail and leave no installed marker or partial files
        with self.assertRaises(models.ModelIntegrityError):
            mgr.ensure_model(
                "rmvpe_verified",
                downloader=lambda spec, mf, part: part.write_bytes(b"corrupted-bytes"),
            )
        self.assertFalse(mgr.is_installed("rmvpe_verified"))
        self.assertFalse((mgr.cache_dir_for("rmvpe_verified") / "rmvpe.pt.part").exists())

        # Good checksum succeeds atomically
        out_dir = mgr.ensure_model(
            "rmvpe_verified",
            downloader=lambda spec, mf, part: part.write_bytes(good_payload),
        )
        self.assertTrue(mgr.is_installed("rmvpe_verified"))
        self.assertTrue(mgr.verify_sha256(out_dir / "rmvpe.pt", good_sha))
        self.assertFalse(mgr.verify_sha256(out_dir / "rmvpe.pt", "0" * 64))

    def test_atomic_install_caching_and_status_reporting(self) -> None:
        mgr = models.ModelManager(self.models_dir)
        calls = 0
        progress_events: list[tuple[int, str]] = []

        def _fake_download(spec, mf, part_path: Path) -> None:
            nonlocal calls
            calls += 1
            part_path.write_bytes(f"data:{mf.filename}".encode("utf-8"))

        # Initially not installed
        st_before = mgr.status("melband_roformer")
        self.assertFalse(st_before["installed"])
        self.assertEqual(st_before["license"], "MIT")
        self.assertTrue(st_before["commercial_ok"])

        cache_dir = mgr.ensure_model(
            "melband_roformer",
            progress_cb=lambda pct, msg: progress_events.append((pct, msg)),
            downloader=_fake_download,
        )
        self.assertEqual(calls, 2)  # ckpt + yaml
        self.assertTrue(mgr.is_installed("melband_roformer"))
        self.assertTrue((cache_dir / ".installed.json").is_file())
        self.assertEqual(progress_events[-1][0], 100)

        # Second call returns immediately without re-downloading
        cache_dir_2 = mgr.ensure_model("melband_roformer", downloader=_fake_download)
        self.assertEqual(cache_dir_2, cache_dir)
        self.assertEqual(calls, 2)

        # Snapshot model install (files=[])
        snap_dir = mgr.ensure_model(
            "qwen3_asr",
            downloader=lambda spec, mf, staging: (staging / "config.json").write_text("{}"),
        )
        self.assertTrue(mgr.is_installed("qwen3_asr"))
        self.assertTrue((snap_dir / "config.json").is_file())

        # Revision mismatch invalidates installation
        marker_path = cache_dir / ".installed.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        marker["revision"] = "old-stale-revision"
        marker_path.write_text(json.dumps(marker), encoding="utf-8")
        self.assertFalse(mgr.is_installed("melband_roformer"))

        statuses = mgr.list_statuses()
        self.assertEqual(len(statuses), len(models.MODEL_REGISTRY))
        by_id = {s["id"]: s for s in statuses}
        self.assertTrue(by_id["qwen3_asr"]["installed"])
        self.assertFalse(by_id["mms_300m"]["commercial_ok"])


class TestRoFormerSeparation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name) / "work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = Path(self._tmp.name) / "models"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_align_audio_pair_sr_channels_and_length(self) -> None:
        # Mono at 44100 Hz (0.5 s) vs Stereo at 48000 Hz (0.75 s)
        mono_44k = _make_sine(440.0, 0.5, 44100, amp=0.3)
        stereo_48k = np.stack(
            [_make_sine(220.0, 0.75, 48000, amp=0.2), _make_sine(330.0, 0.75, 48000, amp=0.2)],
            axis=0,
        )
        a_out, b_out, out_sr = roformer_split.align_audio_pair(
            mono_44k, 44100, stereo_48k, 48000
        )
        self.assertEqual(out_sr, 48000)
        self.assertEqual(a_out.dtype, np.float32)
        self.assertEqual(b_out.dtype, np.float32)
        self.assertEqual(a_out.shape, b_out.shape)
        self.assertEqual(a_out.shape[0], 2)
        self.assertEqual(a_out.shape[1], int(0.75 * 48000))
        # Trailing padded region of shorter signal must be zeros
        self.assertTrue(np.allclose(a_out[:, int(0.55 * 48000) :], 0.0, atol=1e-4))

    def test_backing_retention_and_peak_ceiling(self) -> None:
        sr = 48000
        dur = 0.5
        inst = np.stack([_make_sine(110.0, dur, sr, amp=0.3)] * 2, axis=0)
        lead = np.stack([_make_sine(440.0, dur, sr, amp=0.4)] * 2, axis=0)
        harmony = np.stack([_make_sine(660.0, dur, sr, amp=0.25)] * 2, axis=0)
        vocals = lead + harmony

        backing = roformer_split.compute_backing_stem(vocals, lead)
        # Backing should match harmony closely and cancel lead
        self.assertTrue(np.allclose(backing, harmony, atol=1e-5))

        mixed = roformer_split.mix_karaoke_track(inst, backing, sr, peak_ceiling=0.89)
        self.assertEqual(mixed.shape, (2, int(dur * sr)))
        self.assertTrue(np.all(np.isfinite(mixed)))
        self.assertLessEqual(float(np.max(np.abs(mixed))), 0.89 + 1e-6)

        # Verify 660 Hz harmony energy is retained while 440 Hz lead is absent
        fft_mag = np.abs(np.fft.rfft(mixed[0]))
        freqs = np.fft.rfftfreq(mixed.shape[1], d=1.0 / sr)
        e_harmony = fft_mag[np.argmin(np.abs(freqs - 660.0))]
        e_lead = fft_mag[np.argmin(np.abs(freqs - 440.0))]
        self.assertGreater(e_harmony, e_lead * 20.0)

        # Extreme hot + NaN/Inf input must stay finite and <= peak_ceiling
        hot = np.full((2, 1000), 5.0, dtype=np.float32)
        hot[0, 10] = np.nan
        hot[1, 20] = np.inf
        limited = roformer_split.mix_karaoke_track(hot, hot, sr, peak_ceiling=0.89)
        self.assertTrue(np.all(np.isfinite(limited)))
        self.assertLessEqual(float(np.max(np.abs(limited))), 0.89 + 1e-6)

    def test_2stage_happy_path_and_karaoke_m4a(self) -> None:
        sr = 44100
        dur = 0.4
        inst = np.stack([_make_sine(110.0, dur, sr, amp=0.2)] * 2, axis=0)
        lead = np.stack([_make_sine(440.0, dur, sr, amp=0.3)] * 2, axis=0)
        harmony = np.stack([_make_sine(660.0, dur, sr, amp=0.2)] * 2, axis=0)
        vocals = lead + harmony
        mix = inst + vocals

        mix_path = _write_test_wav(self.work_dir / "mix.wav", mix, sr)
        voc_path = _write_test_wav(self.work_dir / "s1_vocals.wav", vocals, sr)
        inst_path = _write_test_wav(self.work_dir / "s1_inst.wav", inst, sr)
        lead_path = _write_test_wav(self.work_dir / "s2_lead.wav", lead, sr)

        res = roformer_split.separate_roformer_2stage(
            mix_path,
            str(self.work_dir),
            self.models_dir,
            device="cpu",
            enable_lead_split=True,
            stage1_fn=lambda a, w, m, d: (voc_path, inst_path),
            stage2_fn=lambda a, w, m, d: lead_path,
        )
        self.assertTrue(res.lead_split_used)
        self.assertEqual(res.vocals_path, lead_path)
        self.assertEqual(res.lead_path, lead_path)
        self.assertEqual(res.instrumental_path, inst_path)
        self.assertIsNotNone(res.backing_path)
        self.assertTrue(os.path.isfile(res.backing_path))
        self.assertTrue(os.path.isfile(res.karaoke_m4a_path))
        self.assertGreater(os.path.getsize(res.karaoke_m4a_path), 0)
        self.assertIn("melband_roformer", res.separator_used)
        self.assertIn("bs_roformer_karaoke", res.separator_used)

    def test_stage1_fallback_order_demucs_then_uvr(self) -> None:
        sr = 44100
        dur = 0.3
        tone = np.stack([_make_sine(220.0, dur, sr, amp=0.2)] * 2, axis=0)
        mix_path = _write_test_wav(self.work_dir / "mix.wav", tone, sr)
        voc_path = _write_test_wav(self.work_dir / "voc.wav", tone, sr)
        inst_path = _write_test_wav(self.work_dir / "inst.wav", tone, sr)

        call_order: list[str] = []

        def _fail_melband(*args):
            call_order.append("melband")
            raise models.ModelUnavailableError("melband_roformer", "offline")

        def _ok_demucs(*args):
            call_order.append("demucs")
            return voc_path, inst_path

        res_demucs = roformer_split.separate_roformer_2stage(
            mix_path,
            str(self.work_dir / "run_demucs"),
            self.models_dir,
            enable_lead_split=False,
            stage1_fn=_fail_melband,
            demucs_fn=_ok_demucs,
        )
        self.assertEqual(call_order, ["melband", "demucs"])
        self.assertEqual(res_demucs.separator_used, "demucs")
        self.assertTrue(os.path.isfile(res_demucs.karaoke_m4a_path))

        # Now fail both Mel-Band and Demucs -> UVR must run
        call_order.clear()

        def _fail_demucs(*args):
            call_order.append("demucs")
            raise ImportError("demucs not installed")

        def _ok_uvr(*args):
            call_order.append("uvr")
            return voc_path, inst_path

        res_uvr = roformer_split.separate_roformer_2stage(
            mix_path,
            str(self.work_dir / "run_uvr"),
            self.models_dir,
            enable_lead_split=False,
            stage1_fn=_fail_melband,
            demucs_fn=_fail_demucs,
            uvr_fn=_ok_uvr,
        )
        self.assertEqual(call_order, ["melband", "demucs", "uvr"])
        self.assertEqual(res_uvr.separator_used, "uvr")
        self.assertTrue(os.path.isfile(res_uvr.karaoke_m4a_path))

    def test_stage2_failure_preserves_stage1_result(self) -> None:
        sr = 44100
        dur = 0.3
        tone = np.stack([_make_sine(330.0, dur, sr, amp=0.25)] * 2, axis=0)
        mix_path = _write_test_wav(self.work_dir / "mix.wav", tone, sr)
        voc_path = _write_test_wav(self.work_dir / "voc.wav", tone, sr)
        inst_path = _write_test_wav(self.work_dir / "inst.wav", tone, sr)

        def _fail_stage2(*args):
            raise models.ModelUnavailableError("bs_roformer_karaoke", "offline")

        res = roformer_split.separate_roformer_2stage(
            mix_path,
            str(self.work_dir / "run_s2_fail"),
            self.models_dir,
            enable_lead_split=True,
            stage1_fn=lambda a, w, m, d: (voc_path, inst_path),
            stage2_fn=_fail_stage2,
        )
        self.assertFalse(res.lead_split_used)
        self.assertEqual(res.vocals_path, voc_path)
        self.assertEqual(res.instrumental_path, inst_path)
        self.assertIsNone(res.lead_path)
        self.assertIsNone(res.backing_path)
        self.assertEqual(res.separator_used, "melband_roformer")
        self.assertTrue(any("Stage 2" in w for w in res.warnings))
        self.assertTrue(os.path.isfile(res.karaoke_m4a_path))
        self.assertGreater(os.path.getsize(res.karaoke_m4a_path), 0)


class TestRMVPEPitch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_hz_midi_roundtrip(self) -> None:
        freqs = np.array([0.0, 220.0, 440.0, 880.0], dtype=np.float64)
        midis = rmvpe_pitch.hz_to_midi(freqs)
        self.assertAlmostEqual(midis[0], 0.0)
        self.assertAlmostEqual(midis[1], 57.0, places=5)
        self.assertAlmostEqual(midis[2], 69.0, places=5)
        self.assertAlmostEqual(midis[3], 81.0, places=5)
        recovered = rmvpe_pitch.midi_to_hz(midis)
        self.assertTrue(np.allclose(recovered, freqs, atol=1e-6))

    def test_50hz_framing_and_timestamps(self) -> None:
        # 100 frames at 100 Hz = 1.0 s -> 50 frames at 50 Hz (20 ms step)
        f0_100 = np.full(100, 440.0, dtype=np.float64)
        f0_100[20:40] = 0.0
        conf_100 = np.full(100, 0.9, dtype=np.float64)
        conf_100[20:40] = 0.0

        curve = rmvpe_pitch.downsample_to_50hz(f0_100, conf_100)
        self.assertEqual(curve["hz"], 50)
        self.assertEqual(curve["frame_ms"], 20.0)
        self.assertEqual(len(curve["timestamps"]), 50)
        self.assertAlmostEqual(curve["timestamps"][0], 0.0, places=4)
        self.assertAlmostEqual(curve["timestamps"][1], 0.02, places=4)
        self.assertAlmostEqual(curve["timestamps"][49], 0.98, places=4)
        self.assertEqual(curve["midi"][0], 69.0)
        self.assertTrue(curve["voiced"][0])
        # Unvoiced slice [20:40] -> [10:20] at 50 Hz must be None / False
        self.assertTrue(all(m is None for m in curve["midi"][10:20]))
        self.assertTrue(all(v is False for v in curve["voiced"][10:20]))

    def test_rms_loudness_gate(self) -> None:
        sr = 16000
        # 0.5 s loud A4 + 0.5 s quiet bleed (-45 dB below loud)
        loud = _make_sine(440.0, 0.5, sr, amp=0.3)
        quiet_bleed = _make_sine(440.0, 0.5, sr, amp=0.3 * (10.0 ** (-45.0 / 20.0)))
        audio = np.concatenate([loud, quiet_bleed])
        f0 = np.full(100, 440.0, dtype=np.float64)

        gated, level_db, floor_db = rmvpe_pitch.gate_by_loudness(f0, audio, gate_db=30.0)
        # First ~48 frames stay voiced; last ~48 frames must be muted to 0.0
        self.assertTrue(np.all(gated[:45] > 0.0))
        self.assertTrue(np.all(gated[55:] == 0.0))
        self.assertGreater(level_db, floor_db + 20.0)

    def test_clean_f0_octave_folding_spike_filter_and_no_pitch_invention(self) -> None:
        # 2.0 s at 100 Hz = 200 frames
        f0 = np.zeros(200, dtype=np.float64)
        # Leading unvoiced: [0:20] (200 ms) -> must stay 0.0
        # Voiced phrase 1: [20:90] at 440 Hz (A4, MIDI 69)
        f0[20:90] = 440.0
        # Short gap of 3 frames (30 ms <= 40 ms) at [40:43] -> SHOULD be bridged
        f0[40:43] = 0.0
        # +12 semitone octave jump (880 Hz) at [55:58] -> SHOULD fold to 440 Hz
        f0[55:58] = 880.0
        # -12 semitone octave jump (220 Hz) at [65:67] -> SHOULD fold to 440 Hz
        f0[65:67] = 220.0
        # Single-frame non-octave spike at [75] -> SHOULD be removed by 5-frame median
        f0[75] = 520.0
        # Long unvoiced gap: [90:120] (300 ms > 40 ms) -> MUST remain 0.0 (no pitch invention!)
        # Voiced phrase 2: [120:170] at 330 Hz
        f0[120:170] = 330.0
        # Trailing unvoiced: [170:200] (300 ms) -> MUST remain 0.0

        cleaned = rmvpe_pitch.clean_f0(f0)

        # Leading, long-internal, and trailing unvoiced regions remain strictly 0.0
        self.assertTrue(np.all(cleaned[:20] == 0.0))
        self.assertTrue(np.all(cleaned[90:120] == 0.0))
        self.assertTrue(np.all(cleaned[170:] == 0.0))

        # Short 30 ms gap was bridged smoothly near 440 Hz
        self.assertTrue(np.allclose(cleaned[40:43], 440.0, atol=1.0))

        # Octave jumps folded back to 440 Hz
        self.assertTrue(np.allclose(cleaned[55:58], 440.0, atol=1.0))
        self.assertTrue(np.allclose(cleaned[65:67], 440.0, atol=1.0))

        # Single-frame spike smoothed back to 440 Hz
        self.assertAlmostEqual(cleaned[75], 440.0, delta=1.0)

        # Phrase 2 untouched near 330 Hz
        self.assertTrue(np.allclose(cleaned[125:165], 330.0, atol=1.0))

    def test_slice_pitch_runs(self) -> None:
        # 50 Hz:
        # - Note 1: 0.00-0.50 s (25 frames) at MIDI 60.0 with a 4-frame (80 ms <= 120 ms) gap bridged
        # - Note 2: 0.50-1.00 s (25 frames) at MIDI 64.0 (+4 st >= 0.65 st -> split!)
        # - Short blip: 1.40-1.44 s (2 frames = 40 ms < 80 ms -> dropped!)
        # - Long note: 2.00-7.00 s (250 frames = 5.0 s > 4.0 s -> split into <= 4.0 s chunks!)
        midi: list[float | None] = [None] * 360
        for i in range(0, 25):
            midi[i] = 60.0
        for i in range(10, 14):  # 80 ms gap inside Note 1
            midi[i] = None
        for i in range(25, 50):
            midi[i] = 64.0
        for i in range(70, 72):  # 40 ms blip (too short)
            midi[i] = 67.0
        for i in range(100, 350):  # 5.0 s held note
            midi[i] = 62.0

        notes = rmvpe_pitch.slice_pitch_runs(midi, hz=50)
        self.assertEqual(len(notes), 4)
        for n in notes:
            self.assertEqual(n["source"], "pitch-runs-1")
            dur = n["end"] - n["start"]
            self.assertGreaterEqual(dur, 0.08 - 1e-6)
            self.assertLessEqual(dur, 4.0 + 1e-6)

        self.assertAlmostEqual(notes[0]["midi"], 60.0, delta=0.1)
        self.assertAlmostEqual(notes[1]["midi"], 64.0, delta=0.1)
        self.assertAlmostEqual(notes[2]["midi"], 62.0, delta=0.1)
        self.assertAlmostEqual(notes[3]["midi"], 62.0, delta=0.1)

    def test_extract_pitch_reference_and_voice_scoring(self) -> None:
        sr = 16000
        # 1.2 s clean A4 (440 Hz, MIDI 69) flanked by 0.2 s silence on each side
        silence = np.zeros(int(0.2 * sr), dtype=np.float32)
        tone = _make_sine(440.0, 1.2, sr, amp=0.35)
        wav_data = np.concatenate([silence, tone, silence])
        lead_wav = _write_test_wav(self.work_dir / "lead.wav", wav_data, sr)

        # Pure-NumPy autocorr fallback (no torch required)
        ref = rmvpe_pitch.extract_pitch_reference(
            lead_wav, device="cpu", lead_split=True, separator_used="melband+bs"
        )
        self.assertEqual(ref["format"], "nightingale.pitch.reference")
        self.assertEqual(ref["version"], 1)
        self.assertAlmostEqual(ref["duration_s"], 1.6, delta=0.02)
        self.assertEqual(ref["pitch"]["hz"], 50)
        self.assertEqual(ref["made"]["device"], "autocorr_fallback")
        self.assertTrue(ref["quality"]["lead_split"])

        voiced_midis = [m for m in ref["pitch"]["midi"] if m is not None]
        self.assertGreater(len(voiced_midis), 40)
        self.assertAlmostEqual(float(np.median(voiced_midis)), 69.0, delta=0.25)

        # Leading and trailing silence frames must remain unvoiced
        self.assertTrue(all(m is None for m in ref["pitch"]["midi"][:5]))
        self.assertTrue(all(m is None for m in ref["pitch"]["midi"][-5:]))

        # score_voice_recording on the same WAV
        rec = rmvpe_pitch.score_voice_recording(lead_wav)
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["hz"], 50)
        self.assertEqual(rec["frame_ms"], 20.0)
        self.assertEqual(len(rec["timestamps"]), len(rec["midi"]))
        self.assertEqual(len(rec["voiced"]), len(rec["confidence"]))
        self.assertIsInstance(rec["level_db"], float)
        self.assertIsInstance(rec["floor_db"], float)
        self.assertEqual(rec["device"], "autocorr_fallback")

        # score_voice_chunk anchored at start_time_s = 12.5
        chunk_res = rmvpe_pitch.score_voice_chunk(tone[: int(0.4 * sr)], start_time_s=12.5)
        self.assertTrue(chunk_res["ok"])
        self.assertEqual(chunk_res["hz"], 50)
        self.assertAlmostEqual(chunk_res["timestamps"][0], 12.5, places=4)
        self.assertAlmostEqual(chunk_res["timestamps"][1], 12.52, places=4)
        chunk_voiced = [m for m in chunk_res["midi"] if m is not None]
        self.assertGreater(len(chunk_voiced), 10)
        self.assertAlmostEqual(float(np.median(chunk_voiced)), 69.0, delta=0.25)


if __name__ == "__main__":
    unittest.main()
