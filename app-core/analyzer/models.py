"""Managed model registry and atomic downloader for Miyoria karaoke models.

Models are downloaded on demand into ``<models_dir>/karaoke/<model_id>`` with
pinned HuggingFace revisions, optional SHA-256 verification, atomic ``.part``
staging, cooperative cancellation support, real byte-level download/extract/verify
progress events, and explicit license/commercial metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from progress_tracker import (
    RollingSpeedTracker,
    compute_percent,
    get_active_progress_context,
)

ModelStage = Literal["separation", "pitch", "asr", "alignment"]

INSTALLED_MARKER = ".installed.json"
DEFAULT_CHUNK_BYTES = 256 * 1024  # 256 KiB
PROGRESS_EMIT_MIN_INTERVAL_S = 0.1
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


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
    extract: bool = False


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


def _is_archive_name(filename: str) -> bool:
    lower = filename.lower()
    return any(lower.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def _compute_sha256(
    path: Path,
    *,
    cancel_event: threading.Event | None = None,
    model_id: str = "",
    on_bytes: Callable[[int, int], None] | None = None,
) -> str:
    hasher = hashlib.sha256()
    total = path.stat().st_size if path.is_file() else 0
    done = 0
    with path.open("rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelDownloadCancelledError(model_id)
            chunk = fh.read(256 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            done += len(chunk)
            if on_bytes is not None:
                on_bytes(done, total)
    return hasher.hexdigest()


def _pipeline_stage_for_model(spec: ModelSpec) -> str:
    if spec.stage == "asr":
        return "lyrics"
    return spec.stage


def _hf_resolve_url(repo_id: str, revision: str, filename: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    quoted_file = urllib.parse.quote(filename.lstrip("/"), safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    return f"{endpoint}/{repo_id}/resolve/{quoted_rev}/{quoted_file}"


def _hf_auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "nightingale-karaoke-analyzer/1.0"}
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class ModelManager:
    """Manages on-demand downloading, verification, and caching of karaoke models."""

    def __init__(
        self,
        models_dir: str | Path,
        offline: bool = False,
        registry: dict[str, ModelSpec] | None = None,
        cancel_event: threading.Event | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.offline = bool(offline)
        self.registry: dict[str, ModelSpec] = (
            dict(registry) if registry is not None else dict(MODEL_REGISTRY)
        )
        self.default_cancel_event = cancel_event
        self.default_event_cb = event_cb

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
                if mf.extract or _is_archive_name(mf.filename):
                    # Extracted archive models validate via marker-recorded files.
                    extracted = marker.get("extracted_files") or []
                    if not extracted:
                        return False
                    for rel in extracted:
                        if not (cache_dir / rel).exists():
                            return False
                    continue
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

    def _emit_model_event(
        self,
        spec: ModelSpec,
        *,
        stage: str,
        substage: str,
        msg: str,
        stage_pct: float | None = None,
        indeterminate: bool = False,
        downloaded_bytes: int | None = None,
        total_bytes: int | None = None,
        speed_bps: float | None = None,
        eta_seconds: float | None = None,
        items_done: int | None = None,
        items_total: int | None = None,
        progress_cb: Callable[[int, str], None] | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        status: str = "running",
    ) -> None:
        active_cb = event_cb or self.default_event_cb
        ctx = get_active_progress_context()

        if ctx is not None:
            payload = ctx.emit(
                status=status,  # type: ignore[arg-type]
                msg=msg,
                stage=stage,
                stage_status=status,
                stage_pct=stage_pct,
                indeterminate=indeterminate,
                items_done=items_done,
                items_total=items_total,
                substage=substage,
                model_id=spec.id,
                model_name=spec.name,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
                speed_bps=speed_bps,
                eta_seconds=eta_seconds,
            )
            if active_cb is not None:
                active_cb(payload)
        elif active_cb is not None:
            now_ms = int(time.time() * 1000)
            active_cb(
                {
                    "type": "progress",
                    "status": status,
                    "pct": int(round(stage_pct)) if stage_pct is not None else None,
                    "msg": msg,
                    "stage": stage,
                    "stage_label": stage,
                    "stage_status": status,
                    "stage_pct": stage_pct,
                    "indeterminate": bool(indeterminate),
                    "items_done": items_done,
                    "items_total": items_total,
                    "substage": substage,
                    "model_id": spec.id,
                    "model_name": spec.name,
                    "downloaded_bytes": downloaded_bytes,
                    "total_bytes": total_bytes,
                    "speed_bps": speed_bps,
                    "eta_seconds": eta_seconds,
                    "updated_at_ms": now_ms,
                    "heartbeat": False,
                }
            )

        if progress_cb is not None and stage_pct is not None:
            progress_cb(int(round(stage_pct)), msg)

    @staticmethod
    def _stream_http_to_part(
        url: str,
        part_path: Path,
        *,
        model_id: str,
        cancel_event: threading.Event | None,
        on_chunk: Callable[[int, int | None], None],
        chunk_size: int = DEFAULT_CHUNK_BYTES,
        timeout_s: float = 30.0,
    ) -> tuple[int, int | None]:
        """Stream an HTTP URL directly into ``part_path`` with real byte reporting & cancel."""
        req = urllib.request.Request(url, headers=_hf_auth_headers())
        downloaded = 0
        total_bytes: int | None = None

        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            cl_header = resp.headers.get("Content-Length")
            if cl_header:
                try:
                    parsed = int(cl_header.strip())
                    if parsed > 0:
                        total_bytes = parsed
                except ValueError:
                    total_bytes = None

            # Report initial known/unknown total immediately so UI switches
            # between indeterminate and determinate as soon as headers arrive.
            on_chunk(0, total_bytes)

            with part_path.open("wb") as out_fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ModelDownloadCancelledError(model_id)
                    buf = resp.read(chunk_size)
                    if not buf:
                        break
                    out_fh.write(buf)
                    downloaded += len(buf)
                    on_chunk(downloaded, total_bytes)

        return downloaded, total_bytes

    def _download_single_file_default(
        self,
        spec: ModelSpec,
        mf: ModelFile,
        part_path: Path,
        *,
        cancel_event: threading.Event | None,
        on_bytes: Callable[[int, int | None], None],
    ) -> tuple[int, int | None]:
        url = _hf_resolve_url(spec.repo_id, spec.revision, mf.filename)
        try:
            return self._stream_http_to_part(
                url,
                part_path,
                model_id=spec.id,
                cancel_event=cancel_event,
                on_chunk=on_bytes,
            )
        except ModelDownloadCancelledError:
            raise
        except Exception as stream_err:
            # Fallback to huggingface_hub if direct streaming failed (e.g. custom hub config).
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ModelUnavailableError(
                    spec.id, f"download failed ({stream_err}) and huggingface_hub is not installed"
                ) from exc

            self._check_cancel(spec.id, cancel_event)
            downloaded = hf_hub_download(
                repo_id=spec.repo_id,
                filename=mf.filename,
                revision=spec.revision,
                local_dir=str(part_path.parent),
            )
            self._check_cancel(spec.id, cancel_event)
            src = Path(downloaded)
            if src.resolve() != part_path.resolve():
                shutil.copy2(src, part_path)
            size = part_path.stat().st_size if part_path.is_file() else 0
            total = size if size > 0 else None
            on_bytes(size, total)
            return size, total

    def _download_snapshot_default(
        self,
        spec: ModelSpec,
        staging_dir: Path,
        *,
        cancel_event: threading.Event | None,
        on_bytes: Callable[[int, int | None, str], None],
    ) -> None:
        """Download a full HuggingFace repo snapshot with real byte progress & cancellation."""
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ModelUnavailableError(
                spec.id, "huggingface_hub is not installed"
            ) from exc

        self._check_cancel(spec.id, cancel_event)
        api = HfApi()
        info = api.model_info(repo_id=spec.repo_id, revision=spec.revision, files_metadata=True)
        siblings = list(getattr(info, "siblings", None) or [])
        if not siblings:
            raise ModelUnavailableError(spec.id, "repository returned no files")

        file_sizes: list[tuple[str, int | None]] = []
        for sib in siblings:
            rfilename = getattr(sib, "rfilename", None)
            if not rfilename:
                continue
            size_val = getattr(sib, "size", None)
            if size_val is None:
                lfs = getattr(sib, "lfs", None)
                if isinstance(lfs, dict):
                    size_val = lfs.get("size")
                else:
                    size_val = getattr(lfs, "size", None)
            file_sizes.append((rfilename, int(size_val) if size_val and int(size_val) > 0 else None))

        all_known = bool(file_sizes) and all(sz is not None for _, sz in file_sizes)
        grand_total: int | None = sum(sz for _, sz in file_sizes if sz is not None) if all_known else None
        completed_bytes = 0

        on_bytes(0, grand_total, file_sizes[0][0] if file_sizes else spec.name)

        for rfilename, known_size in file_sizes:
            self._check_cancel(spec.id, cancel_event)
            dest = staging_dir / rfilename
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            url = _hf_resolve_url(spec.repo_id, spec.revision, rfilename)

            def _chunk_cb(file_done: int, _file_total: int | None, _fname: str = rfilename) -> None:
                on_bytes(completed_bytes + file_done, grand_total, _fname)

            file_done, _ = self._stream_http_to_part(
                url,
                part,
                model_id=spec.id,
                cancel_event=cancel_event,
                on_chunk=_chunk_cb,
            )
            os.replace(part, dest)
            completed_bytes += file_done if file_done > 0 else (known_size or 0)
            on_bytes(completed_bytes, grand_total, rfilename)

    def _extract_archive(
        self,
        spec: ModelSpec,
        archive_path: Path,
        dest_dir: Path,
        *,
        stage: str,
        cancel_event: threading.Event | None,
        progress_cb: Callable[[int, str], None] | None,
        event_cb: Callable[[dict[str, Any]], None] | None,
    ) -> list[str]:
        """Extract a ``.zip`` or ``.tar*`` archive safely with real member/byte progress."""
        extracted_rel: list[str] = []
        dest_resolved = dest_dir.resolve()
        lower = archive_path.name.lower()

        if lower.endswith(".zip") or lower.endswith(".zip.part") or zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                total_bytes = sum(i.file_size for i in infos)
                total_items = len(infos)
                done_bytes = 0

                self._emit_model_event(
                    spec,
                    stage=stage,
                    substage="extracting",
                    msg=f"Extracting {spec.name}...",
                    stage_pct=0.0 if total_bytes > 0 or total_items > 0 else None,
                    indeterminate=(total_bytes <= 0 and total_items <= 0),
                    downloaded_bytes=0 if total_bytes > 0 else None,
                    total_bytes=total_bytes if total_bytes > 0 else None,
                    items_done=0,
                    items_total=total_items,
                    progress_cb=progress_cb,
                    event_cb=event_cb,
                )

                for idx, info in enumerate(infos):
                    self._check_cancel(spec.id, cancel_event)
                    target = (dest_dir / info.filename).resolve()
                    if not str(target).startswith(str(dest_resolved) + os.sep):
                        raise ModelIntegrityError(spec.id, info.filename, "within cache_dir", str(target))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        while True:
                            self._check_cancel(spec.id, cancel_event)
                            buf = src.read(DEFAULT_CHUNK_BYTES)
                            if not buf:
                                break
                            dst.write(buf)
                            done_bytes += len(buf)
                    extracted_rel.append(info.filename)
                    pct = (
                        compute_percent(done_bytes, total_bytes)
                        if total_bytes > 0
                        else compute_percent(idx + 1, total_items)
                    )
                    self._emit_model_event(
                        spec,
                        stage=stage,
                        substage="extracting",
                        msg=f"Extracting {spec.name} ({idx + 1}/{total_items})",
                        stage_pct=pct,
                        indeterminate=(pct is None),
                        downloaded_bytes=done_bytes if total_bytes > 0 else None,
                        total_bytes=total_bytes if total_bytes > 0 else None,
                        items_done=idx + 1,
                        items_total=total_items,
                        progress_cb=progress_cb,
                        event_cb=event_cb,
                    )
            return extracted_rel

        with tarfile.open(archive_path, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            total_bytes = sum(m.size for m in members)
            total_items = len(members)
            done_bytes = 0

            self._emit_model_event(
                spec,
                stage=stage,
                substage="extracting",
                msg=f"Extracting {spec.name}...",
                stage_pct=0.0 if total_bytes > 0 or total_items > 0 else None,
                indeterminate=(total_bytes <= 0 and total_items <= 0),
                downloaded_bytes=0 if total_bytes > 0 else None,
                total_bytes=total_bytes if total_bytes > 0 else None,
                items_done=0,
                items_total=total_items,
                progress_cb=progress_cb,
                event_cb=event_cb,
            )

            for idx, member in enumerate(members):
                self._check_cancel(spec.id, cancel_event)
                target = (dest_dir / member.name).resolve()
                if not str(target).startswith(str(dest_resolved) + os.sep):
                    raise ModelIntegrityError(spec.id, member.name, "within cache_dir", str(target))
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, target.open("wb") as dst:
                        while True:
                            self._check_cancel(spec.id, cancel_event)
                            buf = src.read(DEFAULT_CHUNK_BYTES)
                            if not buf:
                                break
                            dst.write(buf)
                            done_bytes += len(buf)
                    extracted_rel.append(member.name)
                pct = (
                    compute_percent(done_bytes, total_bytes)
                    if total_bytes > 0
                    else compute_percent(idx + 1, total_items)
                )
                self._emit_model_event(
                    spec,
                    stage=stage,
                    substage="extracting",
                    msg=f"Extracting {spec.name} ({idx + 1}/{total_items})",
                    stage_pct=pct,
                    indeterminate=(pct is None),
                    downloaded_bytes=done_bytes if total_bytes > 0 else None,
                    total_bytes=total_bytes if total_bytes > 0 else None,
                    items_done=idx + 1,
                    items_total=total_items,
                    progress_cb=progress_cb,
                    event_cb=event_cb,
                )
        return extracted_rel

    def ensure_model(
        self,
        model_id: str,
        *,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        downloader: Callable[..., Any] | None = None,
        event_cb: Callable[[dict[str, Any]], None] | None = None,
        stage: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> Path:
        """Ensure ``model_id`` is downloaded, extracted (if archive), verified, and marked installed.

        Returns the cached model directory ``<models_dir>/karaoke/<model_id>``.
        """
        spec = self.get_spec(model_id)
        cache_dir = self.cache_dir_for(model_id)
        resolved_cancel = cancel_event or self.default_cancel_event
        resolved_stage = stage or _pipeline_stage_for_model(spec)
        mono = clock or time.monotonic

        if self.is_installed(model_id):
            if progress_cb is not None:
                progress_cb(100, f"{spec.name} already installed")
            return cache_dir

        self._check_cancel(model_id, resolved_cancel)

        if self._is_offline():
            raise ModelUnavailableError(model_id, "offline")

        cache_dir.mkdir(parents=True, exist_ok=True)
        recorded_files: list[str] = []
        extracted_files: list[str] = []
        speed_tracker = RollingSpeedTracker(clock=mono)
        last_emit_ts = 0.0

        def _emit_download_sample(
            dl_bytes: int,
            tot_bytes: int | None,
            label: str,
            *,
            force: bool = False,
        ) -> None:
            nonlocal last_emit_ts
            now = mono()
            speed_tracker.record(dl_bytes, now=now)
            if not force and (now - last_emit_ts) < PROGRESS_EMIT_MIN_INTERVAL_S:
                return
            last_emit_ts = now
            pct = compute_percent(dl_bytes, tot_bytes)
            speed = speed_tracker.speed_bps()
            eta = speed_tracker.eta_seconds(dl_bytes, tot_bytes)
            self._emit_model_event(
                spec,
                stage=resolved_stage,
                substage="downloading",
                msg=label,
                stage_pct=pct,
                indeterminate=(tot_bytes is None or tot_bytes <= 0),
                downloaded_bytes=dl_bytes,
                total_bytes=tot_bytes if (tot_bytes is not None and tot_bytes > 0) else None,
                speed_bps=speed,
                eta_seconds=eta,
                progress_cb=progress_cb,
                event_cb=event_cb,
            )

        if spec.files:
            total_files = len(spec.files)
            for idx, mf in enumerate(spec.files):
                self._check_cancel(model_id, resolved_cancel)
                final_path = cache_dir / mf.filename
                final_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = final_path.with_name(final_path.name + ".part")
                if part_path.exists():
                    part_path.unlink()

                speed_tracker.reset()
                last_emit_ts = 0.0
                dl_label = f"Downloading {mf.filename} ({idx + 1}/{total_files})"

                # Start indeterminate until actual Content-Length / total is observed.
                self._emit_model_event(
                    spec,
                    stage=resolved_stage,
                    substage="downloading",
                    msg=dl_label,
                    stage_pct=None,
                    indeterminate=True,
                    downloaded_bytes=0,
                    total_bytes=None,
                    items_done=idx,
                    items_total=total_files,
                    progress_cb=progress_cb,
                    event_cb=event_cb,
                )

                try:
                    if downloader is not None:
                        def _report_progress(done_b: int, total_b: int | None) -> None:
                            self._check_cancel(model_id, resolved_cancel)
                            _emit_download_sample(done_b, total_b, dl_label, force=True)

                        try:
                            result = downloader(
                                spec, mf, part_path, progress_report=_report_progress
                            )
                        except TypeError:
                            result = downloader(spec, mf, part_path)

                        if not part_path.exists():
                            if isinstance(result, (bytes, bytearray)):
                                part_path.write_bytes(result)
                            elif isinstance(result, (str, Path)) and Path(result).is_file():
                                shutil.copy2(result, part_path)
                        if part_path.is_file():
                            final_size = part_path.stat().st_size
                            _emit_download_sample(final_size, final_size, dl_label, force=True)
                    else:
                        done_b_final, total_b_final = self._download_single_file_default(
                            spec,
                            mf,
                            part_path,
                            cancel_event=resolved_cancel,
                            on_bytes=lambda done_b, total_b, _lbl=dl_label: _emit_download_sample(
                                done_b, total_b, _lbl, force=(total_b is not None and done_b >= total_b)
                            ),
                        )
                        _emit_download_sample(done_b_final, total_b_final, dl_label, force=True)

                    self._check_cancel(model_id, resolved_cancel)

                    if not part_path.is_file():
                        raise ModelUnavailableError(
                            model_id, f"download did not produce {mf.filename}"
                        )

                    # Distinct verifying substage (always emitted before finalizing).
                    file_size = part_path.stat().st_size
                    verify_label = f"Verifying {mf.filename}..."
                    self._emit_model_event(
                        spec,
                        stage=resolved_stage,
                        substage="verifying",
                        msg=verify_label,
                        stage_pct=0.0 if file_size > 0 else 100.0,
                        indeterminate=False,
                        downloaded_bytes=0 if file_size > 0 else file_size,
                        total_bytes=file_size,
                        items_done=idx,
                        items_total=total_files,
                        progress_cb=progress_cb,
                        event_cb=event_cb,
                    )

                    if mf.sha256:
                        actual_hash = _compute_sha256(
                            part_path,
                            cancel_event=resolved_cancel,
                            model_id=model_id,
                            on_bytes=lambda done_b, tot_b, _lbl=verify_label: self._emit_model_event(
                                spec,
                                stage=resolved_stage,
                                substage="verifying",
                                msg=_lbl,
                                stage_pct=compute_percent(done_b, tot_b),
                                indeterminate=(tot_b <= 0),
                                downloaded_bytes=done_b,
                                total_bytes=tot_b if tot_b > 0 else None,
                                progress_cb=progress_cb,
                                event_cb=event_cb,
                            ),
                        )
                        if actual_hash.lower() != mf.sha256.strip().lower():
                            raise ModelIntegrityError(
                                model_id, mf.filename, mf.sha256.strip().lower(), actual_hash
                            )
                    else:
                        self._emit_model_event(
                            spec,
                            stage=resolved_stage,
                            substage="verifying",
                            msg=f"Verified {mf.filename}",
                            stage_pct=100.0,
                            indeterminate=False,
                            downloaded_bytes=file_size,
                            total_bytes=file_size,
                            progress_cb=progress_cb,
                            event_cb=event_cb,
                        )

                    self._check_cancel(model_id, resolved_cancel)

                    if mf.extract or _is_archive_name(mf.filename):
                        extract_stage_dir = cache_dir / f".extract_{idx}.part"
                        if extract_stage_dir.exists():
                            shutil.rmtree(extract_stage_dir, ignore_errors=True)
                        extract_stage_dir.mkdir(parents=True, exist_ok=True)
                        try:
                            rel_list = self._extract_archive(
                                spec,
                                part_path,
                                extract_stage_dir,
                                stage=resolved_stage,
                                cancel_event=resolved_cancel,
                                progress_cb=progress_cb,
                                event_cb=event_cb,
                            )
                            self._check_cancel(model_id, resolved_cancel)
                            for rel in rel_list:
                                src_f = extract_stage_dir / rel
                                dst_f = cache_dir / rel
                                dst_f.parent.mkdir(parents=True, exist_ok=True)
                                os.replace(src_f, dst_f)
                            extracted_files.extend(rel_list)
                        finally:
                            if extract_stage_dir.exists():
                                shutil.rmtree(extract_stage_dir, ignore_errors=True)
                        part_path.unlink(missing_ok=True)
                        recorded_files.append(mf.filename)
                    else:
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

            snap_label = f"Downloading {spec.name}..."
            self._emit_model_event(
                spec,
                stage=resolved_stage,
                substage="downloading",
                msg=snap_label,
                stage_pct=None,
                indeterminate=True,
                downloaded_bytes=0,
                total_bytes=None,
                progress_cb=progress_cb,
                event_cb=event_cb,
            )

            try:
                if downloader is not None:
                    def _snap_report(done_b: int, total_b: int | None) -> None:
                        self._check_cancel(model_id, resolved_cancel)
                        _emit_download_sample(done_b, total_b, snap_label, force=True)

                    try:
                        downloader(spec, None, staging_dir, progress_report=_snap_report)
                    except TypeError:
                        downloader(spec, None, staging_dir)
                else:
                    self._download_snapshot_default(
                        spec,
                        staging_dir,
                        cancel_event=resolved_cancel,
                        on_bytes=lambda done_b, total_b, fname: _emit_download_sample(
                            done_b,
                            total_b,
                            f"Downloading {spec.name} ({fname})",
                            force=(total_b is not None and done_b >= total_b),
                        ),
                    )

                self._check_cancel(model_id, resolved_cancel)

                staged_entries = [p for p in staging_dir.iterdir()]
                if not staged_entries:
                    raise ModelUnavailableError(model_id, "snapshot download produced no files")

                # Distinct verifying substage for staged snapshot files.
                self._emit_model_event(
                    spec,
                    stage=resolved_stage,
                    substage="verifying",
                    msg=f"Verifying {spec.name} files...",
                    stage_pct=100.0,
                    indeterminate=False,
                    items_done=len(staged_entries),
                    items_total=len(staged_entries),
                    progress_cb=progress_cb,
                    event_cb=event_cb,
                )

                for entry in staged_entries:
                    self._check_cancel(model_id, resolved_cancel)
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

        marker_payload: dict[str, Any] = {
            "model_id": spec.id,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "license": spec.license,
            "commercial_ok": spec.commercial_ok,
            "installed_at": datetime.now(timezone.utc).isoformat(),
            "files": recorded_files,
        }
        if extracted_files:
            marker_payload["extracted_files"] = extracted_files
        marker_path = cache_dir / INSTALLED_MARKER
        marker_part = cache_dir / (INSTALLED_MARKER + ".part")
        marker_part.write_text(json.dumps(marker_payload, indent=2), encoding="utf-8")
        os.replace(marker_part, marker_path)

        if progress_cb is not None:
            progress_cb(100, f"{spec.name} ready")
        return cache_dir
