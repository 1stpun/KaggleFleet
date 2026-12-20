"""
Thread- and process-safe JSON storage engine for KaggleFleet.

Strict security permissions: directories 0700, credential files 0600.
The CLI, the web server and its watcher threads may all write at once, so
read-modify-write sequences run inside `transaction()`, which holds both a
thread lock and an advisory file lock (fcntl) on `<base_dir>/.lock`.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from collections.abc import Iterator

try:  # POSIX only; on other platforms the file lock is a no-op
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from . import config


_FALLBACK_LOCKS: dict[str, threading.Lock] = {}
_FALLBACK_LOCKS_GUARD = threading.Lock()


def _fallback_lock(path: str) -> threading.Lock:
    with _FALLBACK_LOCKS_GUARD:
        return _FALLBACK_LOCKS.setdefault(path, threading.Lock())


class StorageEngine:
    """Thread-safe persistent JSON store for accounts and jobs history."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir or config.KAGGLE_FLEET_DIR).resolve()
        self.accounts_file = self.base_dir / "accounts.json"
        self.jobs_file = self.base_dir / "jobs.json"
        self.registry_file = self.base_dir / "notebooks.json"
        self.pending_runs_file = self.base_dir / "pending_runs.json"
        self.run_outputs_file = self.base_dir / "run_outputs.json"
        self.queue_file = self.base_dir / "queue.json"
        self.pipelines_file = self.base_dir / "pipelines.json"
        self._lock = threading.RLock()
        self._depth = 0
        self._lock_fh: Any = None
        self._ensure_init()

    def _open_transaction_lock(self) -> Any:
        """Open the process lock without following symlinks or accepting aliases."""
        if self.base_dir.is_symlink() or not self.base_dir.is_dir():
            raise RuntimeError("State directory must be a real directory, not a symlink.")
        lock_path = self.base_dir / ".lock"
        if lock_path.is_symlink():
            raise RuntimeError("State lock file must not be a symbolic link.")

        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW

        try:
            fd = os.open(lock_path, flags, 0o600)
        except OSError as exc:
            raise RuntimeError(f"Cannot safely open state lock file: {exc}") from exc

        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError("State lock path is not a regular file.")
            if info.st_nlink != 1:
                raise RuntimeError("State lock file must not have additional hard links.")
            os.fchmod(fd, 0o600)
            return os.fdopen(fd, "a+")
        except Exception:
            os.close(fd)
            raise

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Exclusive, re-entrant lock across threads AND processes sharing base_dir."""
        with self._lock:
            if self._depth == 0 and fcntl is not None:
                self._lock_fh = self._open_transaction_lock()
                try:
                    fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX)
                except Exception:
                    self._lock_fh.close()
                    self._lock_fh = None
                    raise
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0 and self._lock_fh is not None:
                    try:
                        fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        self._lock_fh.close()
                        self._lock_fh = None

    @contextmanager
    def _named_lock(
        self,
        namespace: str,
        key: str,
        *,
        blocking: bool = True,
    ) -> Iterator[bool]:
        """Acquire a safe, process-wide lock identified by a hashed key."""
        if namespace not in {"reservation", "target", "notification"}:
            raise ValueError("Unsupported lock namespace.")
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("Lock key must not be empty.")

        if self.base_dir.is_symlink() or not self.base_dir.is_dir():
            raise RuntimeError("State directory must be a real directory, not a symlink.")
        digest = hashlib.sha256(clean_key.encode("utf-8")).hexdigest()
        lock_dir = self.base_dir / f".{namespace}-locks"
        if lock_dir.is_symlink():
            raise RuntimeError(f"{namespace.title()} lock directory must not be a symbolic link.")
        lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if lock_dir.is_symlink() or not lock_dir.is_dir():
            raise RuntimeError(f"{namespace.title()} lock directory is not trusted.")
        try:
            os.chmod(lock_dir, 0o700)
        except OSError:
            pass

        lock_path = lock_dir / f"{digest}.lock"
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW

        fd = os.open(lock_path, flags, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError("Lock path is not a regular file.")
            if info.st_nlink != 1:
                raise RuntimeError("Lock file must not have additional hard links.")
            os.fchmod(fd, 0o600)

            if fcntl is not None:
                operation = fcntl.LOCK_EX
                if not blocking:
                    operation |= fcntl.LOCK_NB
                try:
                    fcntl.flock(fd, operation)
                except BlockingIOError:
                    yield False
                    return
                try:
                    yield True
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            else:  # pragma: no cover - non-POSIX process locking
                fallback = _fallback_lock(str(lock_path))
                acquired = fallback.acquire(blocking=blocking)
                if not acquired:
                    yield False
                    return
                try:
                    yield True
                finally:
                    fallback.release()
        finally:
            os.close(fd)

    @contextmanager
    def reservation_lock(
        self,
        reservation_id: str,
        *,
        blocking: bool = True,
    ) -> Iterator[bool]:
        """Lease one confirmation across threads and processes."""
        with self._named_lock("reservation", reservation_id, blocking=blocking) as acquired:
            yield acquired

    @contextmanager
    def target_lock(
        self,
        account_id: str,
        kernel_id: str,
        *,
        blocking: bool = True,
    ) -> Iterator[bool]:
        """Serialize submissions targeting the same account/kernel pair."""
        if not isinstance(account_id, str) or not account_id.strip():
            raise ValueError("account_id must not be empty.")
        if not isinstance(kernel_id, str) or not kernel_id.strip():
            raise ValueError("kernel_id must not be empty.")
        key = json.dumps(
            [account_id.strip().casefold(), kernel_id.strip().casefold()],
            separators=(",", ":"),
        )
        with self._named_lock("target", key, blocking=blocking) as acquired:
            yield acquired

    @contextmanager
    def notification_lock(
        self,
        event_key: str,
        *,
        blocking: bool = True,
    ) -> Iterator[bool]:
        """Serialize delivery attempts for one notification across processes."""
        clean_key = str(event_key or "").strip()
        if not clean_key:
            raise ValueError("Notification event key must not be empty.")
        with self._named_lock("notification", clean_key, blocking=blocking) as acquired:
            yield acquired

    def _ensure_init(self) -> None:
        """Create base directory with strict 0700 permissions."""
        with self._lock:
            self.base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Ensure permissions are 0700 even if directory previously existed
            try:
                os.chmod(self.base_dir, 0o700)
            except OSError:
                pass

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        """Persist a directory entry update after atomic rename on POSIX."""
        if os.name != "posix":  # pragma: no cover - directory fsync is POSIX-specific
            return

        flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            flags |= os.O_DIRECTORY
        fd = os.open(directory, flags)
        try:
            try:
                os.fsync(fd)
            except OSError as exc:
                unsupported = {
                    errno.EINVAL,
                    getattr(errno, "ENOTSUP", errno.EINVAL),
                    getattr(errno, "EOPNOTSUPP", errno.EINVAL),
                }
                if exc.errno not in unsupported:
                    raise
        finally:
            os.close(fd)

    def _atomic_write(self, file_path: Path, data: dict[str, Any], mode: int = 0o600) -> None:
        """Atomically write JSON, using a private temp file and durable rename."""
        if file_path.parent.is_symlink():
            raise RuntimeError("State directory must not be a symbolic link.")
        file_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if file_path.parent.is_symlink() or not file_path.parent.is_dir():
            raise RuntimeError("State directory must be a real directory, not a symlink.")
        if file_path.is_symlink():
            raise RuntimeError(f"State file must not be a symbolic link: {file_path.name}")
        if file_path.exists() and not stat.S_ISREG(file_path.lstat().st_mode):
            raise RuntimeError(f"State path is not a regular file: {file_path.name}")

        tmp_name = f".{file_path.name}.{uuid.uuid4().hex}.tmp"
        tmp_path = file_path.parent / tmp_name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW

        fd = os.open(tmp_path, flags, mode)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), mode)
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())

            # Re-check immediately before publishing. os.replace() replaces a
            # symlink itself (it does not follow it), but a pre-existing link is
            # considered an unsafe state and must be reported, not hidden.
            if file_path.is_symlink():
                raise RuntimeError(
                    f"State file became a symbolic link before replacement: {file_path.name}"
                )
            os.replace(tmp_path, file_path)
            self._fsync_directory(file_path.parent)
        finally:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

    @staticmethod
    def _keep_corrupt(file_path: Path, content: str) -> None:
        """Keep a private backup of corrupt JSON before a later save replaces it."""
        import sys

        digest = hashlib.sha1(
            content.encode("utf-8", "replace")
        ).hexdigest()[:8]
        backup = file_path.with_name(
            f"{file_path.name}.corrupt-{digest}"
        )
        if backup.exists():
            return
        try:
            fd = os.open(
                backup,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            print(
                f"[kaggle_fleet] {file_path} is not valid JSON; "
                f"kept a copy as {backup.name}",
                file=sys.stderr,
            )
        except OSError:
            pass

    def _safe_read(
        self,
        file_path: Path,
        default_factory: Any,
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Read JSON state; critical documents use no-follow descriptor checks."""
        if strict:
            try:
                path_info = file_path.lstat()
            except FileNotFoundError:
                return default_factory()
            except OSError as exc:
                raise RuntimeError(
                    f"State file is unreadable: {file_path.name}"
                ) from exc
            if stat.S_ISLNK(path_info.st_mode):
                raise RuntimeError(
                    f"State file must not be a symbolic link: {file_path.name}"
                )

        try:
            if strict:
                flags = os.O_RDONLY
                if hasattr(os, "O_NONBLOCK"):
                    flags |= os.O_NONBLOCK
                if hasattr(os, "O_CLOEXEC"):
                    flags |= os.O_CLOEXEC
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                elif file_path.is_symlink():  # pragma: no cover - fallback platforms
                    raise RuntimeError(
                        f"State file must not be a symbolic link: {file_path.name}"
                    )

                fd = os.open(file_path, flags)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode):
                        raise RuntimeError(
                            f"State path is not a regular file: {file_path.name}"
                        )
                    if info.st_nlink != 1:
                        raise RuntimeError(
                            f"State file must not have additional hard links: {file_path.name}"
                        )
                    with os.fdopen(fd, "r", encoding="utf-8") as handle:
                        fd = -1
                        content = handle.read().strip()
                finally:
                    if fd >= 0:
                        os.close(fd)
            else:
                if file_path.is_symlink():
                    return default_factory()
                if not file_path.exists():
                    return default_factory()
                with open(file_path, encoding="utf-8") as handle:
                    content = handle.read().strip()
        except FileNotFoundError as exc:
            if strict:
                raise RuntimeError(
                    f"State file disappeared while being opened: {file_path.name}"
                ) from exc
            return default_factory()
        except (OSError, UnicodeDecodeError) as exc:
            if strict:
                if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
                    raise RuntimeError(
                        f"State file must not be a symbolic link: {file_path.name}"
                    ) from exc
                raise RuntimeError(
                    f"State file is unreadable: {file_path.name}"
                ) from exc
            return default_factory()

        if not content:
            if strict:
                raise RuntimeError(
                    f"State file is empty and cannot be trusted: {file_path.name}"
                )
            return default_factory()

        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            self._keep_corrupt(file_path, content)
            if strict:
                raise RuntimeError(
                    f"State file contains invalid JSON: {file_path.name}"
                ) from exc
            return default_factory()

        if not isinstance(data, dict):
            self._keep_corrupt(file_path, content)
            if strict:
                raise RuntimeError(
                    f"State file has an invalid root structure: {file_path.name}"
                )
            return default_factory()

        return data

    def _load_list_document(
        self,
        file_path: Path,
        key: str,
        default_factory: Any,
    ) -> dict[str, Any]:
        """Load a critical list document and validate its persisted shape."""
        document = self._safe_read(file_path, default_factory, strict=True)
        items = document.get(key)
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise RuntimeError(
                f"State file has an invalid '{key}' collection: {file_path.name}"
            )
        return document

    def load_accounts(self) -> dict[str, Any]:
        """Load accounts document."""
        with self._lock:
            return self._safe_read(
                self.accounts_file,
                lambda: {"active_account_id": None, "accounts": []},
            )

    def save_accounts(self, data: dict[str, Any]) -> None:
        """Save accounts document atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.accounts_file, data, mode=0o600)

    def load_jobs(self) -> dict[str, Any]:
        """Load jobs for history/display with legacy corruption fallback.

        Do not use this method to make submission, recovery, or active-job
        decisions. Those paths must use :meth:`load_jobs_strict` so damaged
        state cannot be mistaken for an empty job history.
        """
        with self._lock:
            return self._safe_read(
                self.jobs_file,
                lambda: {"jobs": []},
            )

    def load_jobs_strict(self) -> dict[str, Any]:
        """Load and validate job state, refusing damaged or unsafe documents.

        A missing file is treated as a fresh installation with no jobs. Once
        present, the document must be readable JSON with a list of object
        records. Corrupt, empty, symlinked, or malformed state raises
        ``RuntimeError`` instead of returning an empty list.
        """
        with self._lock:
            document = self._load_list_document(
                self.jobs_file,
                "jobs",
                lambda: {"jobs": []},
            )
            valid_statuses = {
                "SUBMITTED", "STAGING", "QUEUED", "RUNNING", "COMPLETE",
                "ERROR", "CANCELLED", "DOWNLOADED", "UNKNOWN",
            }
            for index, job in enumerate(document["jobs"]):
                for field in ("id", "account_id", "kernel_id"):
                    value = job.get(field)
                    if not isinstance(value, str) or not value.strip():
                        raise RuntimeError(
                            f"State file has an invalid job record at index {index}: "
                            f"'{field}' must be a non-empty string."
                        )

                status = job.get("status", "SUBMITTED")
                if not isinstance(status, str) or status not in valid_statuses:
                    raise RuntimeError(
                        f"State file has an invalid job record at index {index}: "
                        "'status' is not a recognized job state."
                    )

                run_origin = job.get("run_origin", "kagglefleet")
                if run_origin not in ("kagglefleet", "external"):
                    raise RuntimeError(
                        f"State file has an invalid job record at index {index}: "
                        "'run_origin' is not recognized."
                    )
                external_run_key = job.get("external_run_key")
                if external_run_key is not None and not isinstance(external_run_key, str):
                    raise RuntimeError(
                        f"State file has an invalid job record at index {index}: "
                        "'external_run_key' must be text or null."
                    )

                notebook_id = job.get("notebook_id")
                if notebook_id is not None and not isinstance(notebook_id, str):
                    raise RuntimeError(
                        f"State file has an invalid job record at index {index}: "
                        "'notebook_id' must be text or null."
                    )
            return document

    def save_jobs(self, data: dict[str, Any]) -> None:
        """Save jobs document atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.jobs_file, data, mode=0o600)

    def load_document(self, name: str, default_factory: Any) -> dict[str, Any]:
        """Load an auxiliary JSON document from the state directory."""
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("Document name must be a plain filename.")
        with self._lock:
            return self._safe_read(self.base_dir / name, default_factory)

    def save_document(
        self,
        name: str,
        data: dict[str, Any],
        mode: int = 0o600,
    ) -> None:
        """Atomically save an auxiliary JSON document."""
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("Document name must be a plain filename.")
        with self._lock:
            self._atomic_write(self.base_dir / name, data, mode=mode)

    def load_registry(self) -> dict[str, Any]:
        with self._lock:
            return self._load_list_document(
                self.registry_file, "notebooks", lambda: {"notebooks": []}
            )

    def save_registry(self, data: dict[str, Any]) -> None:
        self.save_document("notebooks.json", data)

    def load_pending_runs(self) -> dict[str, Any]:
        """Load confirmations strictly; corruption must never permit a new run."""
        with self._lock:
            return self._load_list_document(
                self.pending_runs_file,
                "confirmations",
                lambda: {"confirmations": []},
            )

    def save_pending_runs(self, data: dict[str, Any]) -> None:
        self.save_document("pending_runs.json", data)

    def load_run_outputs(self) -> dict[str, Any]:
        with self._lock:
            return self._load_list_document(
                self.run_outputs_file, "outputs", lambda: {"outputs": []}
            )

    def save_run_outputs(self, data: dict[str, Any]) -> None:
        self.save_document("run_outputs.json", data)

    def load_queue(self) -> dict[str, Any]:
        """Load the run queue document (see `kaggle_fleet.scheduler`)."""
        with self._lock:
            return self._safe_read(self.queue_file, lambda: {"items": []})

    def save_queue(self, data: dict[str, Any]) -> None:
        """Save the run queue atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.queue_file, data, mode=0o600)

    def load_pipelines(self) -> dict[str, Any]:
        """Load pipeline run records (see `kaggle_fleet.pipelines`)."""
        with self._lock:
            return self._safe_read(self.pipelines_file, lambda: {"pipelines": []})

    def save_pipelines(self, data: dict[str, Any]) -> None:
        """Save pipeline run records atomically with 0600 permissions."""
        with self._lock:
            self._atomic_write(self.pipelines_file, data, mode=0o600)
