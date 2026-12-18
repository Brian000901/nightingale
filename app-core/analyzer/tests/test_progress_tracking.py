"""Automated tests for real measurement-grounded analyzer progress tracking."""

from __future__ import annotations

import hashlib
import http.server
import io
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np

ANALYZER_DIR = Path(__file__).resolve().parents[1]
if str(ANALYZER_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYZER_DIR))

import mms_align  # noqa: E402
import qwen_asr_verify  # noqa: E402
import rmvpe_pitch  # noqa: E402
from models import (  # noqa: E402
    ModelDownloadCancelledError,
    ModelFile,
    ModelManager,
    ModelSpec,
)
from progress_tracker import (  # noqa: E402
    JobProgressContext,
    RollingSpeedTracker,
    compute_overall_percent,
    compute_percent,
    emit_model_loading,
    set_active_progress_context,
)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


class TestProgressMathAndSpeedEta(unittest.TestCase):
    def test_percent_calculation_and_unknown_total(self) -> None:
        self.assertIsNone(compute_percent(1024, None))
        self.assertIsNone(compute_percent(1024, 0))
        self.assertEqual(compute_percent(0, 1000), 0.0)
        self.assertEqual(compute_percent(250, 1000), 25.0)
        self.assertEqual(compute_percent(1500, 1000), 100.0)

        # Overall percent must stay None when stage_pct is None (no fake progress).
        self.assertIsNone(compute_overall_percent("separation", None))
        self.assertEqual(compute_overall_percent("separation", 50.0), 27)
        self.assertEqual(compute_overall_percent("model", 42.6), 43)

    def test_rolling_speed_and_eta_derivation(self) -> None:
        clock = FakeClock(10.0)
        tracker = RollingSpeedTracker(window_seconds=4.0, min_window_seconds=0.2, clock=clock)

        tracker.record(0)
        self.assertIsNone(tracker.speed_bps())
        self.assertIsNone(tracker.eta_seconds(0, 10_000))

        # 2000 bytes in 1.0s => 2000 B/s, remaining 8000 B => 4.0s ETA
        clock.advance(1.0)
        tracker.record(2000)
        self.assertAlmostEqual(tracker.speed_bps() or 0.0, 2000.0, places=2)
        self.assertAlmostEqual(tracker.eta_seconds(2000, 10_000) or 0.0, 4.0, places=2)
        # Unknown total => ETA must be None
        self.assertIsNone(tracker.eta_seconds(2000, None))

        # Faster burst later in the window updates rolling speed & ETA.
        clock.advance(1.0)
        tracker.record(6000)
        self.assertAlmostEqual(tracker.speed_bps() or 0.0, 3000.0, places=2)
        self.assertAlmostEqual(tracker.eta_seconds(6000, 10_000) or 0.0, 1.33, places=2)


class TestModelDownloadSubstagesAndCancel(unittest.TestCase):
    def test_indeterminate_switches_to_determinate_and_emits_verify_extract_load(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("weights/model.bin", b"A" * 4096)
            zf.writestr("weights/config.yaml", b"sr: 44100\n")
        archive_bytes = buf.getvalue()
        archive_sha = hashlib.sha256(archive_bytes).hexdigest()

        spec = ModelSpec(
            id="test_zip_model",
            name="Test Zip Model",
            repo_id="example/test",
            revision="rev1",
            files=[ModelFile("bundle.zip", sha256=archive_sha, extract=True)],
            stage="separation",
        )

        clock = FakeClock(50.0)
        events: list[dict] = []

        def fake_downloader(_spec, _mf, part_path: Path, progress_report=None):
            # First report unknown total (indeterminate)
            assert progress_report is not None
            progress_report(0, None)
            clock.advance(0.5)
            # Then total becomes known -> determinate with real speed/ETA
            mid = len(archive_bytes) // 2
            progress_report(mid, len(archive_bytes))
            clock.advance(0.5)
            part_path.write_bytes(archive_bytes)
            progress_report(len(archive_bytes), len(archive_bytes))

        with tempfile.TemporaryDirectory() as tmp:
            mgr = ModelManager(tmp, registry={spec.id: spec})
            ctx = JobProgressContext(lambda ev: events.append(ev), mono_clock=clock)
            set_active_progress_context(ctx)
            try:
                out_dir = mgr.ensure_model(spec.id, downloader=fake_downloader, clock=clock)
                emit_model_loading(spec.id, spec.name, stage="separation")
            finally:
                set_active_progress_context(None)

            self.assertTrue(mgr.is_installed(spec.id))
            self.assertTrue((out_dir / "weights" / "model.bin").is_file())

            dl_events = [e for e in events if e.get("substage") == "downloading"]
            self.assertTrue(any(e["indeterminate"] and e["total_bytes"] is None for e in dl_events))
            determinate_dl = [
                e for e in dl_events if not e["indeterminate"] and e["total_bytes"] == len(archive_bytes)
            ]
            self.assertTrue(len(determinate_dl) >= 2)
            self.assertTrue(any(e["speed_bps"] is not None and e["speed_bps"] > 0 for e in determinate_dl))
            self.assertTrue(any(e["eta_seconds"] is not None for e in determinate_dl))

            substages = [e.get("substage") for e in events]
            self.assertIn("downloading", substages)
            self.assertIn("verifying", substages)
            self.assertIn("extracting", substages)
            self.assertIn("loading", substages)
            self.assertLess(substages.index("downloading"), substages.index("verifying"))
            self.assertLess(substages.index("verifying"), substages.index("extracting"))
            self.assertLess(substages.index("extracting"), substages.index("loading"))

    def test_real_http_streaming_known_and_unknown_total_and_cancel_retry(self) -> None:
        payload = b"0123456789abcdef" * 4096  # 64 KiB
        payload_sha = hashlib.sha256(payload).hexdigest()
        send_content_length = {"known": True}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                if send_content_length["known"]:
                    self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                step = 4096
                for off in range(0, len(payload), step):
                    try:
                        self.wfile.write(payload[off : off + step])
                        self.wfile.flush()
                    except OSError:
                        return

            def log_message(self, format, *args):  # noqa: A002
                pass

        with socketserver.TCPServer(("127.0.0.1", 0), Handler) as httpd:
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            old_endpoint = os.environ.get("HF_ENDPOINT")
            os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{port}"
            try:
                spec = ModelSpec(
                    id="http_model",
                    name="HTTP Stream Model",
                    repo_id="org/repo",
                    revision="main",
                    files=[ModelFile("weights.bin", sha256=payload_sha)],
                    stage="pitch",
                )

                with tempfile.TemporaryDirectory() as tmp:
                    # 1. Cancel mid-download leaves no corrupt/installed model
                    cancel_ev = threading.Event()
                    mgr = ModelManager(tmp, registry={spec.id: spec})
                    cancel_events: list[dict] = []

                    def _on_ev(ev: dict) -> None:
                        cancel_events.append(ev)
                        if (ev.get("downloaded_bytes") or 0) > 0:
                            cancel_ev.set()

                    with self.assertRaises(ModelDownloadCancelledError):
                        mgr.ensure_model(spec.id, cancel_event=cancel_ev, event_cb=_on_ev)

                    self.assertFalse(mgr.is_installed(spec.id))
                    cache_dir = mgr.cache_dir_for(spec.id)
                    self.assertFalse((cache_dir / "weights.bin.part").exists())
                    self.assertFalse((cache_dir / "weights.bin").exists())

                    # 2. Retry succeeds cleanly with unknown Content-Length (indeterminate)
                    send_content_length["known"] = False
                    retry_events: list[dict] = []
                    mgr.ensure_model(spec.id, event_cb=retry_events.append)
                    self.assertTrue(mgr.is_installed(spec.id))
                    dl_evs = [e for e in retry_events if e.get("substage") == "downloading"]
                    self.assertTrue(all(e["indeterminate"] for e in dl_evs))
                    self.assertTrue(all(e["total_bytes"] is None for e in dl_evs))
                    self.assertTrue(any((e.get("downloaded_bytes") or 0) == len(payload) for e in dl_evs))
            finally:
                if old_endpoint is None:
                    os.environ.pop("HF_ENDPOINT", None)
                else:
                    os.environ["HF_ENDPOINT"] = old_endpoint
                httpd.shutdown()


class TestHeartbeatAndStageTransitions(unittest.TestCase):
    def test_heartbeat_updates_elapsed_and_timestamp_without_fake_percent(self) -> None:
        wall = [1_000_000]
        mono = FakeClock(10.0)
        events: list[dict] = []

        ctx = JobProgressContext(
            events.append,
            heartbeat_interval_s=0.05,
            wall_clock_ms=lambda: wall[0],
            mono_clock=mono,
        )
        ctx.emit(
            status="running",
            stage="separation",
            msg="Separating stems...",
            stage_pct=None,
            indeterminate=True,
        )
        wall[0] += 1500
        mono.advance(1.5)
        hb = ctx.emit_heartbeat()
        self.assertIsNotNone(hb)
        assert hb is not None
        self.assertTrue(hb["heartbeat"])
        self.assertEqual(hb["elapsed_ms"], 1500)
        self.assertEqual(hb["updated_at_ms"], 1_001_500)
        self.assertTrue(hb["indeterminate"])
        self.assertIsNone(hb["pct"])
        self.assertIsNone(hb["stage_pct"])

        # Real background heartbeat thread emits periodic pulses while active.
        ctx.start_heartbeat()
        time.sleep(0.14)
        ctx.stop_heartbeat()
        heartbeats = [e for e in events if e.get("heartbeat")]
        self.assertGreaterEqual(len(heartbeats), 2)

    def test_stage_transitions_pitch_scoring_lyrics_alignment(self) -> None:
        events: list[dict] = []
        ctx = JobProgressContext(events.append)
        set_active_progress_context(ctx)
        try:
            # Pitch + Scoring stages via rmvpe_pitch.extract_pitch_reference
            sr = 16000
            t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
            tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = os.path.join(tmp, "lead.wav")
                from scipy.io import wavfile

                wavfile.write(wav_path, sr, (tone * 32767.0).astype(np.int16))
                rmvpe_pitch.extract_pitch_reference(
                    wav_path,
                    rmvpe_fn=lambda audio, _dev: (
                        np.full(100, 440.0, dtype=np.float64),
                        np.ones(100, dtype=np.float64),
                        "mock",
                    ),
                )

            # Lyrics stage via qwen_asr_verify.verify_provider_lyrics
            qwen_asr_verify.verify_provider_lyrics(
                tone,
                ["hello world", "second line"],
                [{"start": 0.0, "end": 0.5}, {"start": 0.5, "end": 1.0}],
                transcribe_fn=lambda _chunk, _sr, _lang: "hello world",
            )

            # Alignment stage via mms_align
            mms_align.align_lines_with_fallback(
                ["hello", "world"],
                tone,
                preferred_backend="ctc",
            )
        finally:
            set_active_progress_context(None)

        stages = [e.get("stage") for e in events]
        self.assertIn("pitch", stages)
        self.assertIn("scoring", stages)
        self.assertIn("lyrics", stages)
        lyrics_events = [e for e in events if e.get("stage") == "lyrics" and e.get("items_total") == 2]
        self.assertTrue(any(e.get("items_done") == 1 and e.get("stage_pct") == 50.0 for e in lyrics_events))
        self.assertTrue(any(e.get("items_done") == 2 and e.get("stage_pct") == 100.0 for e in lyrics_events))


if __name__ == "__main__":
    unittest.main()
