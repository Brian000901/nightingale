"""Managed model registry and atomic downloader for Miyoria karaoke models.

Models are downloaded on demand into ``<models_dir>/karaoke/<model_id>`` with
pinned HuggingFace revisions, optional SHA-256 verification, atomic ``.part``
staging, cancellation support, and explicit license/commercial metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

ModelStage = Literal["separation", "pitch", "asr", "alignment"]

INSTALLED_MARKER = ".installed.json"


class ModelUnavailableError(RuntimeError):
    """Raised when a model is not cached and cannot be downloaded (e.g. offline)."""

    def __init__(self, model_id: str, reason: str) -> None:
        self.model_id = model_id
        self.reason = reason
        super().__init__(f"Model '{model_id}' is unavailable: {reason}")


class ModelDownloadCancelledError(RuntimeError):
    """Raised when a model download is cancelled via ``cancel_event``."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(f"Download cancelled for model '{model_id}'")


class ModelIntegrityError(RuntimeError):
    """Raised when a downloaded model file fails SHA-256 verification."""

    def __init__(self, model_id: str, filename: str, expected: str, actual: str) -> None:
        self.model_id = model_id
        self.filename = filename
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"SHA-256 mismatch for '{model_id}/{filename}': expected {expected}, got {actual}"
        )


@dataclass(frozen=True)
class ModelFile:
    """A single file within a HuggingFace model repository."""

    filename: str
    sha256: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for a managed karaoke model."""

    id: str
    name: str
    repo_id: str
    revision: str
    files: list[ModelFile] = field(default_factory=list)
    license: str = ""
    commercial_ok: bool = False
    attribution: str = ""
    optional: bool = True
    stage: ModelStage = "separation"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "melband_roformer": ModelSpec(
        id="melband_roformer",
        name="Mel-Band RoFormer (Vocal/Instrumental)",
        repo_id="KimberleyJSN/melbandroformer",
        revision="ac9b0614ab3cd7f77219e18ba494dfd93956c348",
        files=[
            ModelFile("MelBandRoformer.ckpt"),
            ModelFile("MelBandRoformer.yaml"),
        ],
        license="MIT",
        commercial_ok=True,
        attribution="KimberleyJSN (Mel-Band RoFormer vocal separation weights)",
        optional=False,
        stage="separation",
    ),
    "bs_roformer_karaoke": ModelSpec(
        id="bs_roformer_karaoke",
        name="BS-RoFormer Karaoke (Lead/Backing)",
        repo_id="becruily/bs-roformer-karaoke",
        revision="0d66103c6b79c0dd0e9efd38ca70db7042f6f695",
        files=[
            ModelFile("bs_roformer_karaoke_frazer_becruily.ckpt"),
            ModelFile("config_karaoke_frazer_becruily.yaml"),
        ],
        license="Unstated (on-demand user download only)",
        commercial_ok=False,
        attribution="becruily / Frazer (BS-RoFormer Karaoke lead/backing weights)",
        optional=True,
        stage="separation",
    ),
    "rmvpe": ModelSpec(
        id="rmvpe",
        name="RMVPE Pitch Extractor",
        repo_id="lj1995/VoiceConversionWebUI",
        revision="main",
        files=[
            ModelFile("rmvpe.pt"),
        ],
        license="Code: MIT; Weights: Unstated (on-demand user download only)",
        commercial_ok=False,
        attribution="RMVPE authors / lj1995 (VoiceConversionWebUI rmvpe.pt)",
        optional=False,
        stage="pitch",
    ),
    "qwen3_asr": ModelSpec(
        id="qwen3_asr",
        name="Qwen3-ASR-1.7B",
        repo_id="Qwen/Qwen3-ASR-1.7B",
        revision="7278e1e70fe206f11671096ffdd38061171dd6e5",
        files=[],
        license="Apache-2.0",
        commercial_ok=True,
        attribution="Alibaba Qwen Team (Qwen3-ASR-1.7B)",
        optional=True,
        stage="asr",
    ),
    "mms_300m": ModelSpec(
        id="mms_300m",
        name="MMS-300M Forced Aligner",
        repo_id="MahmoudAshraf/mms-300m-1130-forced-aligner",
        revision="49402e9577b1158620820667c218cd494cc44486",
        files=[],
        license="CC-BY-NC-4.0 (Non-Commercial Only)",
        commercial_ok=False,
        attribution="Meta AI MMS / MahmoudAshraf (mms-300m-1130-forced-aligner)",
        optional=True,
        stage="alignment",
    ),
    "wav2vec2_ja": ModelSpec(
        id="wav2vec2_ja",
        name="wav2vec2 XLSR-53 Japanese",
        repo_id="jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
        revision="main",
        files=[],
        license="Apache-2.0",
        commercial_ok=True,
        attribution="Jonatas Grosman (wav2vec2-large-xlsr-53-japanese)",
        optional=True,
        stage="alignment",
    ),
    "wav2vec2_zh": ModelSpec(
        id="wav2vec2_zh",
        name="wav2vec2 XLSR-53 Chinese",
        repo_id="jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
        revision="main",
        files=[],
        license="Apache-2.0",
        commercial_ok=True,
        attribution="Jonatas Grosman (wav2vec2-large-xlsr-53-chinese-zh-cn)",
        optional=True,
        stage="alignment",
    ),
    "wav2vec2_en": ModelSpec(
        id="wav2vec2_en",
        name="wav2vec2 Base 960h English",
        repo_id="facebook/wav2vec2-base-960h",
        revision="main",
        files=[],
        license="Apache-2.0",
        commercial_ok=True,
        attribution="Meta AI / Facebook (wav2vec2-base-960h)",
        optional=True,
        stage="alignment",
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    """Return the registered ``ModelSpec`` for ``model_id`` or raise ``KeyError``."""
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown karaoke model id: {model_id!r}")
    return MODEL_REGISTRY[model_id]


def list_model_specs() -> list[ModelSpec]:
    """Return all registered karaoke ``ModelSpec`` entries."""
    return list(MODEL_REGISTRY.values())


def _compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelManager:
    """Manages on-demand downloading, verification, and caching of karaoke models."""

    def __init__(
        self,
        models_dir: str | Path,
        offline: bool = False,
        registry: dict[str, ModelSpec] | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.offline = bool(offline)
        self.registry: dict[str, ModelSpec] = (
            dict(registry) if registry is not None else dict(MODEL_REGISTRY)
        )

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id not in self.registry:
            raise KeyError(f"Unknown karaoke model id: {model_id!r}")
        return self.registry[model_id]

    def cache_dir_for(self, model_id: str) -> Path:
        self.get_spec(model_id)
        return self.models_dir / "karaoke" / model_id

    @staticmethod
    def verify_sha256(path: str | Path, expected_sha256: str) -> bool:
        """Return True iff ``path`` exists and its SHA-256 matches ``expected_sha256``."""
        file_path = Path(path)
        if not file_path.is_file():
            return False
        expected = expected_sha256.strip().lower()
        return _compute_sha256(file_path).lower() == expected

    def _is_offline(self) -> bool:
        if self.offline:
            return True
        env_val = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
        return env_val in {"1", "true", "yes"}

    def _read_marker(self, cache_dir: Path) -> dict[str, Any] | None:
        marker_path = cache_dir / INSTALLED_MARKER
        if not marker_path.is_file():
            return None
        try:
            data = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def is_installed(self, model_id: str) -> bool:
        """Check whether ``model_id`` has a valid marker matching its pinned revision and files."""
        spec = self.get_spec(model_id)
        cache_dir = self.cache_dir_for(model_id)
        marker = self._read_marker(cache_dir)
        if not marker:
            return False
        if marker.get("revision") != spec.revision:
            return False
        if marker.get("model_id") not in (None, spec.id):
            return False

        if spec.files:
            for mf in spec.files:
                file_path = cache_dir / mf.filename
                if not file_path.is_file():
                    return False
                if mf.sha256 and not self.verify_sha256(file_path, mf.sha256):
                    return False
            return True

        # Snapshot model: ensure at least one payload file exists besides the marker.
        if not cache_dir.is_dir():
            return False
        for entry in cache_dir.iterdir():
            if entry.name != INSTALLED_MARKER and not entry.name.endswith(".part"):
                return True
        return False

    def status(self, model_id: str) -> dict[str, Any]:
        """Return a JSON-serializable status summary for ``model_id``."""
        spec = self.get_spec(model_id)
        cache_dir = self.cache_dir_for(model_id)
        marker = self._read_marker(cache_dir)
        installed = self.is_installed(model_id)
        files_info = []
        for mf in spec.files:
            fpath = cache_dir / mf.filename
            exists = fpath.is_file()
            files_info.append(
                {
                    "filename": mf.filename,
                    "sha256": mf.sha256,
                    "exists": exists,
                    "size_bytes": fpath.stat().st_size if exists else 0,
                }
            )
        return {
            "id": spec.id,
            "name": spec.name,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "license": spec.license,
            "commercial_ok": spec.commercial_ok,
            "attribution": spec.attribution,
            "optional": spec.optional,
            "stage": spec.stage,
            "installed": installed,
            "cache_dir": str(cache_dir),
            "installed_at": marker.get("installed_at") if marker and installed else None,
            "installed_revision": marker.get("revision") if marker else None,
            "files": files_info,
        }

    def list_statuses(self) -> list[dict[str, Any]]:
        """Return status summaries for all models in the registry."""
        return [self.status(model_id) for model_id in self.registry]

    @staticmethod
    def _check_cancel(model_id: str, cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelledError(model_id)

    @staticmethod
    def _default_download_file(spec: ModelSpec, mf: ModelFile, part_path: Path) -> None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ModelUnavailableError(
                spec.id, "huggingface_hub is not installed"
            ) from exc

        downloaded = hf_hub_download(
            repo_id=spec.repo_id,
            filename=mf.filename,
            revision=spec.revision,
            local_dir=str(part_path.parent),
        )
        src = Path(downloaded)
        if src.resolve() != part_path.resolve():
            shutil.copy2(src, part_path)

    @staticmethod
    def _default_download_snapshot(spec: ModelSpec, staging_dir: Path) -> None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ModelUnavailableError(
                spec.id, "huggingface_hub is not installed"
            ) from exc

        snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            local_dir=str(staging_dir),
        )

    def ensure_model(
        self,
        model_id: str,
        *,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        downloader: Callable[..., Any] | None = None,
    ) -> Path:
        """Ensure ``model_id`` is downloaded, verified, and marked installed.

        Returns the cached model directory ``<models_dir>/karaoke/<model_id>``.
        """
        spec = self.get_spec(model_id)
        cache_dir = self.cache_dir_for(model_id)

        if self.is_installed(model_id):
            if progress_cb is not None:
                progress_cb(100, f"{spec.name} already installed")
            return cache_dir

        self._check_cancel(model_id, cancel_event)

        if self._is_offline():
            raise ModelUnavailableError(model_id, "offline")

        cache_dir.mkdir(parents=True, exist_ok=True)
        recorded_files: list[str] = []

        if spec.files:
            total = len(spec.files)
            for idx, mf in enumerate(spec.files):
                self._check_cancel(model_id, cancel_event)
                final_path = cache_dir / mf.filename
                final_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = final_path.with_name(final_path.name + ".part")
                if part_path.exists():
                    part_path.unlink()

                if progress_cb is not None:
                    pct = int((idx / total) * 90)
                    progress_cb(pct, f"Downloading {mf.filename} ({idx + 1}/{total})")

                try:
                    if downloader is not None:
                        result = downloader(spec, mf, part_path)
                        if not part_path.exists():
                            if isinstance(result, (bytes, bytearray)):
                                part_path.write_bytes(result)
                            elif isinstance(result, (str, Path)) and Path(result).is_file():
                                shutil.copy2(result, part_path)
                    else:
                        self._default_download_file(spec, mf, part_path)

                    self._check_cancel(model_id, cancel_event)

                    if not part_path.is_file():
                        raise ModelUnavailableError(
                            model_id, f"download did not produce {mf.filename}"
                        )

                    if mf.sha256:
                        actual_hash = _compute_sha256(part_path)
                        if actual_hash.lower() != mf.sha256.strip().lower():
                            raise ModelIntegrityError(
                                model_id, mf.filename, mf.sha256.strip().lower(), actual_hash
                            )

                    os.replace(part_path, final_path)
                    recorded_files.append(mf.filename)
                except BaseException:
                    if part_path.exists():
                        try:
                            part_path.unlink()
                        except OSError:
                            pass
                    raise
        else:
            staging_dir = cache_dir / ".snapshot.part"
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            staging_dir.mkdir(parents=True, exist_ok=True)

            if progress_cb is not None:
                progress_cb(10, f"Downloading snapshot for {spec.name}")

            try:
                if downloader is not None:
                    downloader(spec, None, staging_dir)
                else:
                    self._default_download_snapshot(spec, staging_dir)

                self._check_cancel(model_id, cancel_event)

                staged_entries = [p for p in staging_dir.iterdir()]
                if not staged_entries:
                    raise ModelUnavailableError(model_id, "snapshot download produced no files")

                for entry in staged_entries:
                    dest = cache_dir / entry.name
                    if dest.exists():
                        if dest.is_dir():
                            shutil.rmtree(dest)
                        else:
                            dest.unlink()
                    os.replace(entry, dest)
                    recorded_files.append(entry.name)
            finally:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)

        marker_payload = {
            "model_id": spec.id,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "license": spec.license,
            "commercial_ok": spec.commercial_ok,
            "installed_at": datetime.now(timezone.utc).isoformat(),
            "files": recorded_files,
        }
        marker_path = cache_dir / INSTALLED_MARKER
        marker_part = cache_dir / (INSTALLED_MARKER + ".part")
        marker_part.write_text(json.dumps(marker_payload, indent=2), encoding="utf-8")
        os.replace(marker_part, marker_path)

        if progress_cb is not None:
            progress_cb(100, f"{spec.name} ready")
        return cache_dir
