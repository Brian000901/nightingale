import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnostics


class DiagnosticTests(unittest.TestCase):
    def tearDown(self):
        diagnostics.set_sink(None)

    def test_events_use_measured_results_and_sink_failure_is_nonfatal(self):
        events = []
        diagnostics.set_sink(events.append)

        @diagnostics.timed("example")
        def work():
            return 42

        self.assertEqual(work(), 42)
        self.assertGreaterEqual(events[0]["data"]["seconds"], 0)
        diagnostics.transcript_quality({"segments": [{"words": [
            {"start": 0, "end": 1, "estimated": True},
            {"start": 1, "end": 2, "score": 0.5},
        ]}]})
        quality = next(event["data"] for event in events if event["name"] == "final_transcript")
        self.assertEqual(quality["timestamped_entries"], 2)
        self.assertEqual(quality["entries_with_score"], 1)
        self.assertEqual(quality["estimated_entries"], 1)
        self.assertEqual(quality["score_median"], .5)
        samples = next(event["data"]["samples"] for event in events if event["name"] == "final_line_timing")
        self.assertEqual(samples[0]["words"]["estimated"], 1)

        def broken_sink(_):
            raise ValueError("invalid event")

        diagnostics.set_sink(broken_sink)
        self.assertEqual(work(), 42)
