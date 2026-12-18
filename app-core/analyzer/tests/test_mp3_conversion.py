"""Test the libmp3lame fallback without requiring ffmpeg or model downloads."""
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import audio


class Mp3ConversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = pathlib.Path(self.tmp.name, "vocals.wav")
        self.dest = pathlib.Path(self.tmp.name, "vocals.mp3")
        self.src.write_bytes(b"source audio")

    def test_vbr_success_does_not_retry(self):
        def encode(args, label):
            self.assertIn("-q:a", args)
            self.assertFalse(self.dest.exists())
            pathlib.Path(args[-1]).write_bytes(b"vbr audio")
        with patch.object(audio, "run_ffmpeg", side_effect=encode) as ffmpeg:
            audio.encode_mp3_atomic(self.src, self.dest)
        self.assertEqual(ffmpeg.call_count, 1)
        self.assertEqual(self.dest.read_bytes(), b"vbr audio")
        self.assertTrue(self.src.exists())

    def test_lame_assertion_retries_cbr_and_discards_partial_vbr(self):
        def encode(args, label):
            candidate = pathlib.Path(args[-1])
            self.assertFalse(self.dest.exists())
            if "-q:a" in args:
                candidate.write_bytes(b"partial")
                raise RuntimeError("Assertion failed: vbrsf[sfb] >= vbrsfmin[sfb]")
            self.assertEqual(args[args.index("-b:a") + 1], "256k")
            self.assertEqual(args[args.index("-abr") + 1], "0")
            self.assertFalse(candidate.exists())
            candidate.write_bytes(b"cbr audio")
        with patch.object(audio, "run_ffmpeg", side_effect=encode) as ffmpeg:
            audio.encode_mp3_atomic(self.src, self.dest)
        self.assertEqual(ffmpeg.call_count, 2)
        self.assertEqual(self.dest.read_bytes(), b"cbr audio")
        self.assertTrue(self.src.exists())
        self.assertEqual(set(pathlib.Path(self.tmp.name).iterdir()), {self.src, self.dest})

    def test_both_failures_leave_existing_destination_untouched(self):
        self.dest.write_bytes(b"old audio")
        def encode(args, label):
            pathlib.Path(args[-1]).write_bytes(b"partial")
            raise RuntimeError(label + " failed")
        with patch.object(audio, "run_ffmpeg", side_effect=encode):
            with self.assertRaisesRegex(RuntimeError, "VBR and CBR"):
                audio.encode_mp3_atomic(self.src, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"old audio")
        self.assertEqual(self.src.read_bytes(), b"source audio")
        self.assertEqual(set(pathlib.Path(self.tmp.name).iterdir()), {self.src, self.dest})

    def test_empty_result_is_not_published(self):
        with patch.object(audio, "run_ffmpeg"):
            with self.assertRaisesRegex(RuntimeError, "produced no audio"):
                audio.encode_mp3_atomic(self.src, self.dest)
        self.assertFalse(self.dest.exists())
        self.assertTrue(self.src.exists())
