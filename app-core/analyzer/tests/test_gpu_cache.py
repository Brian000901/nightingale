"""Model reuse and accelerator eviction without model weights or Torch."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

spec = importlib.util.spec_from_file_location(
    "gpu_cache_test_module", Path(__file__).resolve().parents[1] / "gpu.py")
gpu = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"torch": types.SimpleNamespace(), spec.name: gpu}):
    spec.loader.exec_module(gpu)


class FakeModel:
    def __init__(self, size=256 * 1024 ** 2):
        self.device = "cpu"
        self.moves = []
        self.tensor = types.SimpleNamespace(numel=lambda: size, element_size=lambda: 1)

    def parameters(self):
        return [self.tensor]

    def buffers(self):
        return []

    def to(self, device):
        self.device = device
        self.moves.append(device)
        return self

    def eval(self):
        return self


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        gpu._models.clear()
        gpu._active_key = None
        self.addCleanup(gpu._models.clear)
        for name, value in (
            ("_cuda_available", Mock(return_value=False)),
            ("_mps_available", Mock(return_value=False)),
            ("_memory_status", Mock(return_value=(24 * gpu._GIB, 12 * gpu._GIB))),
        ):
            patcher = patch.object(gpu, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_repeated_inference_reuses_gpu_model_and_parks_on_switch(self):
        first = FakeModel()
        second = FakeModel()
        load_first = Mock(return_value=first)
        load_second = Mock(return_value=second)
        for _ in range(2):
            with gpu.cached_model(("first", "cuda"), "cuda", load_first, lambda model: model) as model:
                self.assertIs(model, first)
                self.assertEqual(model.device, "cuda")
        load_first.assert_called_once()
        self.assertEqual(first.moves, ["cuda"])

        with gpu.cached_model(("second", "cuda"), "cuda", load_second, lambda model: model):
            self.assertEqual(first.device, "cpu")
            self.assertEqual(second.device, "cuda")
        gpu.end_of_song_cleanup()
        self.assertEqual(second.device, "cpu")
        with gpu.cached_model(("first", "cuda"), "cuda", load_first, lambda model: model):
            self.assertEqual(model.device, "cuda")
        load_first.assert_called_once()
        self.assertEqual(first.moves, ["cuda", "cpu", "cuda"])

    def test_host_budget_evicts_old_models_and_failure_discards_weights(self):
        gpu._memory_status.return_value = (9 * gpu._GIB, 6 * gpu._GIB)
        first = FakeModel(2 * gpu._GIB)
        second = FakeModel(2 * gpu._GIB)
        with gpu.cached_model(("first",), "cuda", lambda: first, lambda model: model):
            pass
        with gpu.cached_model(("second",), "cuda", lambda: second, lambda model: model):
            pass
        gpu.end_of_song_cleanup()
        self.assertNotIn(("first",), gpu._models)
        self.assertIn(("second",), gpu._models)
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            with gpu.cached_model(("second",), "cuda", lambda: self.fail("unexpected reload"), lambda model: model):
                raise RuntimeError("inference failed")
        self.assertNotIn(("second",), gpu._models)
        self.assertIsNone(gpu._active_key)

    def test_large_model_does_not_displace_small_parked_models(self):
        gpu._memory_status.return_value = (9 * gpu._GIB, 6 * gpu._GIB)
        small = FakeModel(gpu._GIB)
        large = FakeModel(5 * gpu._GIB // 2)
        with gpu.cached_model(("small",), "cuda", lambda: small, lambda model: model):
            pass
        with gpu.cached_model(("large",), "cuda", lambda: large, lambda model: model):
            pass
        gpu.end_of_song_cleanup()
        self.assertIn(("small",), gpu._models)
        self.assertNotIn(("large",), gpu._models)
