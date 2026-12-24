"""Separator compatibility without downloads, GPU inference or music fixtures."""
import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Keep imports scoped so other analyzer tests can install their own stubs.
with patch.dict(sys.modules, {
    "torch": SimpleNamespace(Tensor=object, cuda=SimpleNamespace(is_available=Mock(return_value=False))),
    "soundfile": SimpleNamespace(info=Mock()),
    "gpu": SimpleNamespace(cached_model=Mock(), gpu_model=lambda _: contextlib.nullcontext([]),
                           hard_free_gpu=Mock(), log_vram=Mock()),
    "key_detect": SimpleNamespace(detect_key=Mock()),
    "transcribe": SimpleNamespace(transcribe_vocals=Mock()),
    "align": SimpleNamespace(align_lyrics=Mock()),
    "analyzer_compat": SimpleNamespace(progress=Mock()),
}):
    import stems
    import pipeline


class StemCacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.vocals = self.root / "song_vocals_C_1.0.mp3"
        self.inst = self.root / "song_instrumental_C_1.0.mp3"
        self.vocals.write_bytes(b"old vocals")
        self.inst.write_bytes(b"old backing")
        self.anvuew = Mock(return_value=("new vocals", "new backing"))
        self.demucs = Mock(return_value=("demucs vocals", "demucs backing"))
        for key, value in (("separate_stems_anvuew", self.anvuew), ("separate_stems", self.demucs),
                           ("convert_to_mp3", lambda src, dest: Path(dest).write_bytes(src.encode()))):
            stub = patch.object(pipeline, key, value)
            stub.start()
            self.addCleanup(stub.stop)
        env = patch.dict("os.environ", {"TORCH_HOME": str(self.root / "torch")})
        env.start()
        self.addCleanup(env.stop)

    def separate(self, model):
        return pipeline.separate_and_cache("mix", str(self.root), "song", model, "cpu", "C", 1.0)

    def test_completed_legacy_song_remains_playable_without_model_load(self):
        (self.root / "song_transcript.json").write_text(json.dumps({"segments": [{}], "key": "C"}))
        with patch.object(pipeline, "_detect_key", side_effect=AssertionError("reanalysis")):
            pipeline.run_pipeline("mix", str(self.root), "song", "cpu", separator="anvuew")
        self.anvuew.assert_not_called()
        self.assertEqual(self.vocals.read_bytes(), b"old vocals")

    def test_cache_respects_model_and_pair_completeness(self):
        self.assertEqual(pipeline.DEFAULT_SEPARATOR, "demucs")
        self.separate("demucs")
        self.demucs.assert_not_called()
        self.separate("anvuew")
        self.separate("anvuew")
        self.anvuew.assert_called_once()
        self.assertEqual(self.inst.read_bytes(), b"new backing")
        self.inst.write_bytes(b"")
        self.separate("anvuew")
        self.assertEqual(self.anvuew.call_count, 2)
        self.separate("demucs")
        self.separate("demucs")
        self.demucs.assert_called_once()
        self.assertEqual(self.vocals.read_bytes(), b"demucs vocals")

    def test_legacy_and_partial_outputs_do_not_satisfy_anvuew(self):
        for stem in ("vocals", "instrumental"):
            (self.root / f"song_{stem}.mp3").write_bytes(b"legacy")
        Path(str(self.vocals) + ".model").write_text("pending")
        self.separate("anvuew")
        self.anvuew.assert_called_once()
        self.assertEqual(self.inst.read_bytes(), b"new backing")

    def test_failure_preserves_existing_stems_without_retry(self):
        self.anvuew.side_effect = RuntimeError("failed to load")
        with self.assertRaisesRegex(RuntimeError, "failed to load"):
            self.separate("anvuew")
        self.demucs.assert_not_called()
        self.anvuew.assert_called_once()
        with patch.object(pipeline, "convert_to_mp3", side_effect=[None, OSError("disk full")]):
            self.anvuew.side_effect = None
            with self.assertRaisesRegex(OSError, "disk full"):
                self.separate("anvuew")
        self.assertEqual(self.vocals.read_bytes(), b"old vocals")
        self.assertEqual(self.inst.read_bytes(), b"old backing")

    def test_incompatible_dependency_stops_before_download(self):
        with patch.object(stems, "version", return_value="0.24.0"):
            with self.assertRaisesRegex(RuntimeError, "requires audio-separator"):
                stems.separate_stems_anvuew("mix", str(self.root), str(self.root))

    def test_anvuew_does_not_import_unmarked_legacy_stems(self):
        self.vocals.unlink()
        self.inst.unlink()
        for name in ("vocals", "instrumental"):
            (self.root / f"song_{name}.mp3").write_bytes(b"legacy")
        self.separate("anvuew")
        self.anvuew.assert_called_once()

    def test_demucs_preserves_legacy_copy_without_claiming_provenance(self):
        self.vocals.unlink()
        self.inst.unlink()
        for name in ("vocals", "instrumental"):
            (self.root / f"song_{name}.mp3").write_bytes(b"cached")
        self.separate("demucs")
        self.demucs.assert_not_called()
        self.assertEqual(self.inst.read_bytes(), b"cached")
        self.assertFalse(Path(str(self.vocals) + ".model").exists())

    def test_unknown_model_is_not_routed_to_demucs(self):
        with self.assertRaisesRegex(ValueError, "separator"):
            self.separate("unknown")
        self.demucs.assert_not_called()
        self.anvuew.assert_not_called()

    def test_fixed_preset_and_single_attempt(self):
        init = Mock()
        load = Mock()
        run = Mock(side_effect=RuntimeError("inference failed"))

        class FakeSeparator:
            def __init__(self, **kwargs):
                init(**kwargs)
                self.model_instance = SimpleNamespace(overlap=kwargs["mdxc_params"]["overlap"])

            load_model = staticmethod(load)
            separate = staticmethod(run)

        with patch.dict(sys.modules, {"audio_separator.separator": SimpleNamespace(Separator=FakeSeparator)}), \
             patch.object(stems, "version", return_value="0.49.1"), \
             patch.object(stems, "_ensure_wav", return_value="mix.wav"), \
             patch.object(stems.sf, "info", return_value=SimpleNamespace(duration=10)):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                stems.separate_stems_anvuew("mix", str(self.root), str(self.root))
        self.assertEqual(init.call_args.kwargs["mdxc_params"], {"overlap": 2})
        load.assert_called_once_with("bs_roformer_karaoke_anvuew.ckpt")
        run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
