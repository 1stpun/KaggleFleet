"""Version-pinned output manager for individual Kaggle output files.

Files are selected from one exact Kaggle kernel version, installed atomically,
and never silently overwritten. ZIP archives are verified but never extracted.
The default adapter uses the official Kaggle CLI `kernels files` and selective
output commands; account-routed MCP adapters preserve the same version binding.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
import threading
import uuid
from datetime import datetime, UTC
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .kaggle_runner import KaggleRunner
from .models import JobRecord, RunOutputRecord, utc_now_iso
from .source_manager import sha256_file
from .storage import StorageEngine

_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin")


class OutputError(ValueError):
    """The requested output cannot be downloaded safely."""


@dataclass
class RemoteOutput:
    name: str
    size_bytes: int | None = None

    @property
    def is_zip(self) -> bool:
        return self.name.lower().endswith(".zip")

    @property
    def is_checkpoint(self) -> bool:
        return self.name.lower().endswith(_CHECKPOINT_SUFFIXES)

    @property
    def is_downloadable(self) -> bool:
        return bool(self.name and Path(self.name).name == self.name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "is_zip": self.is_zip,
            "is_checkpoint": self.is_checkpoint,
            "is_downloadable": self.is_downloadable,
        }


class OutputAdapter(Protocol):
    """Adapter contract always binds listing/download to one job and version."""

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        ...

    def download_output_file(
        self, job: JobRecord, version: str, remote_name: str, destination: Path,
        *, progress_callback: Any | None = None,
    ) -> Path:
        ...


class CliOutputAdapter:
    """Version-pinned selective output access through the official Kaggle CLI."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        items = self.runner.list_kernel_output_files(job.id, version)
        return [RemoteOutput(item["name"], item.get("size_bytes")) for item in items]

    def download_output_file(
        self, job: JobRecord, version: str, remote_name: str, destination: Path,
        *, progress_callback: Any | None = None,
    ) -> Path:
        if progress_callback is None:
            downloaded = self.runner.download_kernel_output_file(
                job.id, remote_name, version, destination.parent,
            )
        else:
            downloaded = self.runner.download_kernel_output_file(
                job.id, remote_name, version, destination.parent,
                progress_callback=progress_callback,
            )
        return Path(downloaded)

    def download_output_zip(
        self, job: JobRecord, version: str, remote_name: str, destination: Path
    ) -> Path:
        return self.download_output_file(job, version, remote_name, destination)


class AccountRoutedOutputAdapter:
    """Route output requests to an explicitly configured backend per account.

    No backend is inferred and no fallback occurs when an account is absent
    from the map. Callers may map accounts to MCP, CLI, or another adapter.
    """

    def __init__(
        self,
        adapters_by_account: Mapping[str, OutputAdapter],
        external_adapters_by_account: Mapping[str, OutputAdapter] | None = None,
    ) -> None:
        self.adapters_by_account = dict(adapters_by_account)
        self.external_adapters_by_account = dict(external_adapters_by_account or {})
        if not self.adapters_by_account or any(
            not str(account_id).strip() for account_id in self.adapters_by_account
        ):
            raise ValueError("At least one non-empty account id and output adapter are required.")

    def _adapter_for(self, job: JobRecord) -> OutputAdapter:
        if job.run_origin == "external":
            adapter = self.external_adapters_by_account.get(job.account_id)
            if adapter is None:
                raise OutputError(
                    "No external-run output backend is configured for this account."
                )
            return adapter
        adapter = self.adapters_by_account.get(job.account_id)
        if adapter is None:
            raise OutputError(
                "No output backend is configured for this run's KaggleFleet account."
            )
        return adapter

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        return self._adapter_for(job).list_outputs(job, version)

    def download_output_file(
        self, job: JobRecord, version: str, remote_name: str, destination: Path,
        *, progress_callback: Any | None = None,
    ) -> Path:
        adapter = self._adapter_for(job)
        method = getattr(adapter, "download_output_file", None)
        if not callable(method):
            # Compatibility for adapters built against the former ZIP-only contract.
            method = getattr(adapter, "download_output_zip", None)
        if not callable(method):
            raise OutputError("The configured output adapter cannot download files.")
        try:
            import inspect
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "progress_callback" in parameters:
            return method(
                job, version, remote_name, destination,
                progress_callback=progress_callback,
            )
        return method(job, version, remote_name, destination)

    def download_output_zip(
        self, job: JobRecord, version: str, remote_name: str, destination: Path
    ) -> Path:
        return self.download_output_file(job, version, remote_name, destination)


class OutputDownloadTaskManager:
    """Run output downloads in background threads and expose in-memory progress snapshots."""

    def __init__(self, output_manager: ZipOutputManager) -> None:
        self.output_manager = output_manager
        self._lock = threading.RLock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def start(
        self,
        job_id: str,
        file_names: list[str],
        destination_dir: str | Path,
        *,
        overwrite: bool = False,
        version: str | None = None,
    ) -> dict[str, Any]:
        task_id = "dl_" + uuid.uuid4().hex[:20]
        task = {
            "id": task_id,
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "current_file": None,
            "file_index": 0,
            "files_completed": 0,
            "files_total": len(file_names),
            "downloaded_bytes": 0,
            "total_bytes": None,
            "percent": None,
            "result": None,
            "error": None,
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        with self._lock:
            self._tasks[task_id] = task
            # Keep the in-memory task registry bounded.
            if len(self._tasks) > 200:
                finished = [
                    key for key, value in self._tasks.items()
                    if value.get("status") in {"complete", "partial", "failed"}
                ]
                for key in finished[: max(0, len(self._tasks) - 150)]:
                    self._tasks.pop(key, None)

        try:
            thread = threading.Thread(
                target=self._run,
                args=(task_id, job_id, list(file_names), str(destination_dir), overwrite, version),
                name=f"kfleet-download-{task_id}",
                daemon=True,
            )
            thread.start()
        except Exception as exc:
            # Never leave a task permanently queued when the background worker
            # could not be constructed or scheduled.
            self._update(
                task_id,
                status="failed",
                stage="failed",
                error=f"Output download could not start ({type(exc).__name__}).",
            )
        return self.get(task_id) or task

    def _update(self, task_id: str, **values: Any) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task.update(values)
            task["updated_at"] = datetime.now(UTC).isoformat()

    def _run(
        self,
        task_id: str,
        job_id: str,
        file_names: list[str],
        destination_dir: str,
        overwrite: bool,
        version: str | None,
    ) -> None:
        self._update(task_id, status="running", stage="preparing")

        def progress(event: dict[str, Any]) -> None:
            self._update(task_id, **event)

        try:
            result = self.output_manager.download_files(
                job_id,
                file_names,
                destination_dir,
                overwrite=overwrite,
                version=version,
                progress_callback=progress,
            )
            downloaded_count = len(result.get("downloaded_files", []))
            failed_count = len(result.get("failed_files", []))
            status = (
                "complete" if not failed_count
                else "partial" if downloaded_count
                else "failed"
            )
            self._update(
                task_id,
                status=status,
                stage=status,
                files_completed=downloaded_count,
                result=result,
                percent=100.0 if status == "complete" else None,
            )
        except Exception as exc:
            self._update(
                task_id,
                status="failed",
                stage="failed",
                error=f"Output download failed ({type(exc).__name__}).",
            )

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return dict(task) if task is not None else None


class ZipOutputManager:
    """List and download selected files from one exact Kaggle run version."""

    def __init__(
        self,
        runner: KaggleRunner,
        storage: StorageEngine | None = None,
        adapter: OutputAdapter | None = None,
    ) -> None:
        self.runner = runner
        self.storage = storage or runner.storage
        self.adapter = adapter or CliOutputAdapter(runner)

    # -- destinations ------------------------------------------------------
    def default_destination_dir(self, job_id: str, *, create: bool = False) -> Path:
        """Return this run's output folder, refusing paths outside outputs_dir."""
        job = self._job(job_id)
        root = Path(self.runner.outputs_dir).expanduser()
        root_abs = Path(os.path.abspath(root))
        if root_abs.is_symlink():
            raise OutputError("The configured outputs directory is a symbolic link.")

        preferred = Path(job.download_dir).expanduser() if job.download_dir else root_abs / job.kernel_slug
        if not preferred.is_absolute():
            preferred = root_abs / preferred
        destination = Path(os.path.abspath(preferred))
        try:
            destination.relative_to(root_abs)
        except ValueError:
            raise OutputError(
                "The run's configured output directory is outside KaggleFleet outputs_dir."
            ) from None

        current = destination
        while current != root_abs:
            if current.is_symlink():
                raise OutputError(
                    f"Refusing a symbolic link in the output destination: {current}"
                )
            current = current.parent
        if destination.exists() and not destination.is_dir():
            raise OutputError("The run's output destination exists but is not a directory.")
        if create:
            destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        return destination

    def resolve_api_destination_dir(
        self, job_id: str, requested: str | Path | None, *, create: bool = True
    ) -> Path:
        """Resolve a browser/API destination strictly beneath ``outputs_dir``.

        The public API accepts user-controlled JSON. Never let that input turn
        the KaggleFleet service into an arbitrary file-write primitive. Absolute
        paths are accepted only when they are inside the configured output root;
        relative paths are interpreted beneath that root.
        """
        if requested is None or (isinstance(requested, str) and not requested.strip()):
            return self.default_destination_dir(job_id, create=create)
        if not isinstance(requested, (str, Path)):
            raise OutputError("The download destination must be a path string.")

        raw = str(requested).strip()
        if not raw or "\x00" in raw:
            raise OutputError("The download destination is invalid.")

        root = Path(os.path.abspath(Path(self.runner.outputs_dir).expanduser()))

        def reject_symlink_components(path: Path, stop: Path | None = None) -> None:
            current = path
            while True:
                if current.is_symlink():
                    raise OutputError(
                        f"Refusing a symbolic link in the download destination: {current}"
                    )
                if stop is not None and current == stop:
                    break
                if current.parent == current:
                    break
                current = current.parent

        reject_symlink_components(root)
        if create:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not root.exists() or not root.is_dir():
            raise OutputError("The configured KaggleFleet outputs directory is unavailable.")
        reject_symlink_components(root)
        root_real = root.resolve(strict=True)

        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        candidate = Path(os.path.abspath(candidate))
        try:
            candidate.relative_to(root)
        except ValueError:
            raise OutputError(
                "The download destination must be inside KaggleFleet outputs_dir. "
                "Use a relative folder or an absolute path beneath the output root."
            ) from None

        reject_symlink_components(candidate, stop=root)
        if candidate.exists() and not candidate.is_dir():
            raise OutputError("The download destination exists but is not a directory.")
        if create:
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
        reject_symlink_components(candidate, stop=root)
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root_real)
        except (OSError, ValueError):
            raise OutputError(
                "The download destination resolves outside KaggleFleet outputs_dir."
            ) from None
        return resolved

    # -- listing -----------------------------------------------------------
    def list_outputs(
        self, job_id: str, version: str | int | None = None
    ) -> dict[str, Any]:
        job = self._job(job_id)
        self._assert_output_ready(job)
        selected_version = self._select_version(job, version)

        try:
            remote = self.adapter.list_outputs(job, selected_version)
        except Exception as exc:
            raise OutputError(f"Could not list outputs for Kaggle version {selected_version}: {exc}") from exc

        return {
            "job_id": job.id,
            "kernel_id": job.kernel_id,
            "remote_version": selected_version,
            "version_source": (
                "external_latest"
                if job.run_origin == "external"
                else job.remote_version_source
                if job.remote_version_source in {"push_ack", "operator_attestation"}
                and job.remote_version_after == selected_version
                else "operator_selected"
            ),
            "source": "adapter",
            "destination_directory": str(self.default_destination_dir(job_id)),
            "supported": bool(remote),
            "listing_error": None if remote else "No output files were returned for this version.",
            "outputs": [o.to_dict() for o in remote],
            "zip_files": [o.name for o in remote if o.is_zip],
            "checkpoint_files": [o.name for o in remote if o.is_checkpoint],
            "note": "Select one or more files. ZIP archives are saved as-is and are not extracted.",
        }

    @staticmethod
    def _assert_output_ready(job: JobRecord) -> None:
        if job.status_uncertain or job.status == "UNKNOWN":
            raise OutputError(
                "The run status is uncertain. Reconcile the run with Kaggle before accessing outputs."
            )
        if job.status not in ("COMPLETE", "DOWNLOADED"):
            raise OutputError(
                f"Outputs are available only after a confirmed COMPLETE run; current status is {job.status}."
            )

    def _select_version(self, job: JobRecord, requested: str | int | None) -> str:
        if job.run_origin == "external":
            if not job.external_run_key:
                raise OutputError(
                    "The external run has no lastRunTime identity; outputs are unavailable."
                )
            selector = f"external-latest:{job.external_run_key}"
            if requested not in (None, "", selector):
                raise OutputError(
                    "External runs can expose outputs only while the discovered latest run "
                    "still matches this job; numeric historical versions are not available here."
                )
            return selector

        run_version = (
            str(job.remote_version_after or "").strip()
            if job.remote_version_source in {"push_ack", "operator_attestation"} else ""
        )
        output_version = str(job.output_version_selected or "").strip()

        if requested is None or str(requested).strip() == "":
            selected = run_version or output_version
        else:
            selected = str(requested).strip()

            if not selected.isascii() or not selected.isdigit() or int(selected) < 1:
                raise OutputError("Kaggle version must be a positive integer.")

            if run_version and selected != run_version:
                raise OutputError(
                    f"Requested version {selected} differs from the run's recorded "
                    f"version {run_version}."
                )

            if not run_version and output_version != selected:
                job.output_version_selected = selected
                self.runner.save_job(job)

        if not selected or not selected.isascii() or not selected.isdigit() or int(selected) < 1:
            raise OutputError(
                "The exact Kaggle version is not recorded. Supply --version from the "
                "Kaggle run page; KaggleFleet will not use the latest version implicitly."
            )

        return selected

    # -- selection ---------------------------------------------------------
    @staticmethod
    def select_zip(outputs: list[RemoteOutput], chosen: str | None = None) -> RemoteOutput:
        zips = [o for o in outputs if o.is_zip]
        if chosen:
            for output in outputs:
                if output.name == chosen:
                    if not output.is_zip:
                        raise OutputError(f"'{chosen}' is not a ZIP file.")
                    if output.is_checkpoint:
                        raise OutputError("Checkpoint files are never downloaded.")
                    return output
            raise OutputError(f"'{chosen}' is not in the run output list.")
        if not zips:
            raise OutputError("The run has no ZIP output.")
        if len(zips) > 1:
            raise OutputError(
                "The run has multiple ZIP files; choose one explicitly: "
                + ", ".join(o.name for o in zips)
            )
        return zips[0]

    def download_zips(
        self,
        job_id: str,
        remote_names: list[str] | tuple[str, ...],
        destination_dir: str | Path,
        overwrite: bool = False,
        version: str | None = None,
    ) -> dict[str, Any]:
        """Compatibility wrapper for downloading selected ZIP files."""
        if not isinstance(remote_names, (list, tuple)) or any(
            not isinstance(name, str) or not name.lower().endswith(".zip")
            for name in remote_names
        ):
            raise OutputError("'zips' must contain only ZIP file names.")
        return self.download_files(
            job_id, list(remote_names), destination_dir,
            overwrite=overwrite, version=version,
        )

    def download_files(
        self,
        job_id: str,
        remote_names: list[str] | tuple[str, ...],
        destination_dir: str | Path,
        overwrite: bool = False,
        version: str | None = None,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        """Download explicitly selected files from one exact Kaggle version.

        The remote listing is verified once before transfer. Each file is
        installed independently; partial success is preserved and reported.
        Progress callbacks receive actual byte counts when the adapter exposes
        them, together with the current file and batch position.
        """
        if not isinstance(remote_names, (list, tuple)):
            raise OutputError("'files' must be a list of file names.")
        if not remote_names:
            raise OutputError("Select at least one output file.")
        if len(remote_names) > 100:
            raise OutputError("A maximum of 100 output files can be selected per request.")
        if any(not isinstance(name, str) or not name.strip() for name in remote_names):
            raise OutputError("Every selected output name must be a non-empty string.")
        names = [name.strip() for name in remote_names]
        if len(set(names)) != len(names):
            raise OutputError("The selected file list contains duplicate names.")

        listing = self.list_outputs(job_id, version=version)
        selected_version = str(listing["remote_version"])
        available = {
            item["name"]: item for item in listing["outputs"]
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
        for name in names:
            item = available.get(name)
            if item is None:
                raise OutputError(f"'{name}' is not in the selected Kaggle version output list.")
            if not item.get("is_downloadable", True):
                raise OutputError(f"'{name}' is not a downloadable regular file.")
            if item.get("is_checkpoint"):
                raise OutputError(f"Checkpoint files such as '{name}' are excluded from downloads.")

        results: list[dict[str, Any]] = []
        for index, name in enumerate(names, start=1):
            def report_progress(done: int, total: int | None, *, _name=name, _index=index):
                if progress_callback is None:
                    return
                try:
                    progress_callback({
                        "stage": "downloading",
                        "current_file": _name,
                        "file_index": _index,
                        "files_total": len(names),
                        "downloaded_bytes": max(0, int(done)),
                        "total_bytes": (max(0, int(total)) if total is not None else None),
                        "percent": (
                            min(100.0, max(0.0, 100.0 * done / total))
                            if total and total > 0 else None
                        ),
                    })
                except Exception:
                    pass

            if progress_callback is not None:
                report_progress(0, available[name].get("size_bytes"))
            try:
                result = self.download_file(
                    job_id, name, destination_dir,
                    overwrite=overwrite, version=selected_version,
                    progress_callback=report_progress,
                )
                results.append({"name": name, **result})
            except OutputError as exc:
                results.append({
                    "name": name, "success": False, "status": "error", "error": str(exc),
                })
            if progress_callback is not None:
                try:
                    completed_item = results[-1]
                    succeeded = bool(completed_item.get("success"))
                    progress_callback({
                        "stage": "file_complete" if succeeded else "file_failed",
                        "current_file": name,
                        "file_index": index,
                        "files_completed": index,
                        "files_total": len(names),
                        "downloaded_bytes": (
                            available[name].get("size_bytes") if succeeded else None
                        ),
                        "total_bytes": available[name].get("size_bytes"),
                        "percent": 100.0 if succeeded else None,
                        "error": completed_item.get("error"),
                    })
                except Exception:
                    pass

        downloaded = [item["name"] for item in results if item.get("success")]
        failed = [
            {"name": item["name"], "status": item.get("status"), "error": item.get("error")}
            for item in results if not item.get("success")
        ]
        return {
            "success": not failed,
            "status": "downloaded" if not failed else "partial",
            "job_id": job_id,
            "remote_version": selected_version,
            "destination_directory": str(Path(destination_dir).expanduser()),
            "downloaded_files": downloaded,
            "failed_files": failed,
            "results": results,
            "extracted": False,
            "note": "Files are saved individually; ZIP archives are not extracted.",
        }

    # -- download ----------------------------------------------------------
    def download_file(
        self,
        job_id: str,
        remote_name: str,
        destination_dir: str | Path,
        overwrite: bool = False,
        version: str | None = None,
        progress_callback: Any | None = None,
    ) -> dict[str, Any]:
        job = self._job(job_id)
        self._assert_output_ready(job)
        selected_version = self._select_version(job, version)
        name = Path(remote_name).name
        if name != remote_name or "/" in name or "\\" in name:
            raise OutputError("remote_name must be a plain file name.")

        destination = Path(destination_dir).expanduser()
        unresolved_destination = Path(os.path.abspath(destination))
        # Reject symlinks in the selected directory path instead of resolving
        # them silently to a different destination.
        for component in (unresolved_destination, *unresolved_destination.parents):
            if component.is_symlink():
                raise OutputError(
                    f"Refusing a symbolic link in the destination path: {component}"
                )
        if not unresolved_destination.is_dir():
            raise OutputError(
                f"Destination directory does not exist: {unresolved_destination}"
            )
        dest_dir = unresolved_destination.resolve(strict=True)
        dest = dest_dir / name

        if dest.is_symlink():
            raise OutputError(f"Refusing to write through a symbolic link: {dest}")
        if dest.exists() and not overwrite:
            return self._exists_result(dest, selected_version)

        with tempfile.TemporaryDirectory(prefix="kfleet_output_") as tmp:
            tmp_path = Path(tmp)
            try:
                download_method = getattr(self.adapter, "download_output_file", None)
                if not callable(download_method):
                    download_method = getattr(self.adapter, "download_output_zip", None)
                if not callable(download_method):
                    raise OutputError("The configured output adapter cannot download files.")
                try:
                    import inspect
                    accepts_progress = "progress_callback" in inspect.signature(
                        download_method
                    ).parameters
                except (TypeError, ValueError):
                    accepts_progress = False
                if accepts_progress:
                    source = download_method(
                        job, selected_version, name, tmp_path / name,
                        progress_callback=progress_callback,
                    )
                else:
                    source = download_method(
                        job, selected_version, name, tmp_path / name
                    )
            except Exception as exc:
                raise OutputError(
                    f"Could not fetch {name} from Kaggle version {selected_version}: {type(exc).__name__}"
                ) from exc

            source = Path(source)
            if source.is_symlink() or not source.is_file():
                raise OutputError(f"Kaggle did not return a regular file for '{name}'.")
            try:
                source_resolved = source.resolve()
                source_resolved.relative_to(tmp_path.resolve())
            except (OSError, ValueError) as exc:
                raise OutputError("Downloaded output escaped its temporary directory.") from exc
            if name.lower().endswith(".zip") and not zipfile.is_zipfile(source):
                raise OutputError(
                    f"Downloaded artifact '{name}' has a .zip extension but is not a valid ZIP archive."
                )

            try:
                installed = self._install_download(source, dest, overwrite=overwrite)
            except OSError as exc:
                raise OutputError(f"Could not safely install '{name}': {exc}") from exc
            if not installed:
                return self._exists_result(dest, selected_version)

        record = RunOutputRecord(
            run_id=job.id,
            remote_file_name=name,
            remote_version=selected_version,
            destination_directory=str(dest_dir),
            local_file_path=str(dest),
            file_size=dest.stat().st_size,
            checksum=sha256_file(dest),
            download_status="DOWNLOADED",
            downloaded_at=utc_now_iso(),
        )
        self._save_record(record)
        return {
            "success": True,
            "status": "downloaded",
            "record": record.to_dict(),
            "warning": None,
            "extracted": False,
            "note": (
                "ZIP saved as-is; KaggleFleet does not extract it."
                if name.lower().endswith(".zip") else "Output file saved as-is."
            ),
        }

    def download_zip(
        self,
        job_id: str,
        remote_name: str,
        destination_dir: str | Path,
        overwrite: bool = False,
        version: str | None = None,
    ) -> dict[str, Any]:
        if not str(remote_name).lower().endswith(".zip"):
            raise OutputError("download_zip accepts ZIP files only; use download_file for other outputs.")
        return self.download_file(
            job_id, remote_name, destination_dir,
            overwrite=overwrite, version=version,
        )

    @staticmethod
    def _exists_result(dest: Path, version: str) -> dict[str, Any]:
        suggested = ZipOutputManager._suggest_name(dest, version)
        return {
            "success": False,
            "status": "exists",
            "error": (
                f"{dest} already exists. Pass overwrite=True or use the "
                f"suggested name {suggested.name}."
            ),
            "suggested_name": suggested.name,
            "destination_directory": str(dest.parent),
        }

    @staticmethod
    def _install_download(source: Path, dest: Path, *, overwrite: bool) -> bool:
        """Install a downloaded file atomically; return False on no-overwrite race."""
        if dest.is_symlink():
            raise OutputError(f"Refusing to replace a symbolic link: {dest}")

        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as target, source.open("rb") as source_file:
                shutil.copyfileobj(source_file, target)
                target.flush()
                os.fsync(target.fileno())
            os.chmod(temporary, 0o644)

            if overwrite:
                # os.replace swaps the directory entry atomically and does not
                # follow an existing symlink at the destination.
                if dest.is_symlink():
                    raise OutputError(f"Refusing to replace a symbolic link: {dest}")
                os.replace(temporary, dest)
                return True

            try:
                # A same-filesystem hard link is an atomic no-clobber install.
                # It fails if any file, directory, or symlink appeared at dest.
                os.link(temporary, dest)
            except FileExistsError:
                return False
            return True
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def history(self, run_id: str | None = None) -> list[RunOutputRecord]:
        doc = self.storage.load_run_outputs()
        records = [RunOutputRecord.from_dict(d) for d in doc.get("outputs", [])]
        if run_id:
            records = [r for r in records if r.run_id == run_id]
        records.sort(key=lambda r: r.downloaded_at, reverse=True)
        return records

    # -- helpers -----------------------------------------------------------
    def _job(self, job_id: str) -> JobRecord:
        job = self.runner.get_job(job_id)
        if not job:
            raise OutputError(f"Job '{job_id}' not found.")
        return job

    def _save_record(self, record: RunOutputRecord) -> None:
        with self.storage.transaction():
            doc = self.storage.load_run_outputs()
            items = doc.get("outputs", [])
            items.append(record.to_dict())
            doc["outputs"] = items[-1000:]
            self.storage.save_run_outputs(doc)

    @staticmethod
    def _suggest_name(dest: Path, version: str) -> Path:
        safe_version = "".join(c for c in str(version) if c.isalnum() or c in "-_")[:24]
        return dest.with_name(f"{dest.stem}-{safe_version or 'new'}{dest.suffix}")
