"""
Source manager: immutable local snapshots, remote source descriptors,
and source conflict detection.

Remote notebook content is not fetched or verified by this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from datetime import datetime, UTC
from pathlib import Path

from . import config
from .models import RegisteredNotebook, SourceMode, SourceSnapshot
from .registry import parse_kaggle_notebook_url


class SourceError(ValueError):
    """The requested source cannot be used safely."""


class SourceConflict(SourceError):
    """Local and remote sources disagree, or the choice is ambiguous."""


def sha256_file(path: str | Path) -> str:
    """Hash a regular file without following a symlink."""
    source = Path(path)

    if source.is_symlink():
        raise SourceError(f"Refusing to hash a symlink: {source}")

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    try:
        fd = os.open(source, flags)
    except OSError as exc:
        raise SourceError(f"Cannot safely open source file: {source}: {exc}") from exc

    digest = hashlib.sha256()
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SourceError(f"Expected a regular file: {source}")

        with os.fdopen(fd, "rb", closefd=False) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    finally:
        os.close(fd)

    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SourceManager:
    """Captures the exact source of a run and detects source conflicts."""

    def __init__(self, snapshot_root: str | Path | None = None) -> None:
        root = Path(
            snapshot_root or (config.STAGING_DIR / "sources")
        ).expanduser()

        # Keep the lexical path so a symlink at the configured root is detectable.
        self.snapshot_root = Path(os.path.abspath(root))

    def _ensure_snapshot_root(self) -> None:
        root = self.snapshot_root

        if root.is_symlink():
            raise SourceError(f"Refusing to use a symlinked snapshot root: {root}")

        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise SourceError(f"Cannot create snapshot root {root}: {exc}") from exc

        if root.is_symlink():
            raise SourceError(f"Refusing to use a symlinked snapshot root: {root}")

        try:
            info = root.lstat()
        except OSError as exc:
            raise SourceError(f"Cannot inspect snapshot root {root}: {exc}") from exc

        if not stat.S_ISDIR(info.st_mode):
            raise SourceError(f"Snapshot root is not a directory: {root}")

    @staticmethod
    def _folder_name(run_id: str | None, digest: str) -> str:
        if run_id is None:
            return f"src_{digest}"

        if (
            not isinstance(run_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id)
        ):
            raise SourceError("run_id must contain only letters, digits, '_' or '-'.")

        return run_id

    def _create_snapshot_folder(self, folder_name: str) -> Path:
        root = self.snapshot_root
        folder = root / folder_name

        if folder.parent != root:
            raise SourceError("Snapshot folder escapes the configured snapshot root.")

        if folder.is_symlink():
            raise SourceError(f"Refusing to use a symlinked snapshot directory: {folder}")

        try:
            folder.mkdir(mode=0o700, exist_ok=True)
        except OSError as exc:
            raise SourceError(f"Cannot create snapshot directory {folder}: {exc}") from exc

        if folder.is_symlink():
            raise SourceError(f"Refusing to use a symlinked snapshot directory: {folder}")

        try:
            info = folder.lstat()
        except OSError as exc:
            raise SourceError(f"Cannot inspect snapshot directory {folder}: {exc}") from exc

        if not stat.S_ISDIR(info.st_mode):
            raise SourceError(f"Snapshot path is not a directory: {folder}")

        return folder

    @staticmethod
    def _copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
        """
        Copy through a temporary file and publish atomically without replacing
        an existing destination.
        """
        if destination.is_symlink():
            raise SourceError(f"Refusing to overwrite a symlinked snapshot: {destination}")

        if destination.exists():
            if not destination.is_file():
                raise SourceError(f"Snapshot destination is not a regular file: {destination}")
            if sha256_file(destination) != expected_hash:
                raise SourceConflict(
                    f"Snapshot already exists with different content: {destination}"
                )
            return

        fd, temporary_name = tempfile.mkstemp(
            prefix=".snapshot-",
            suffix=".tmp",
            dir=destination.parent,
        )
        temporary = Path(temporary_name)

        try:
            with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
                os.fchmod(output.fileno(), 0o600)

            copied_hash = sha256_file(temporary)
            if copied_hash != expected_hash:
                raise SourceConflict(
                    f"Snapshot content does not match source: {destination}"
                )

            try:
                # Hard-link publication fails rather than replacing an existing
                # destination, including a destination created by another process.
                os.link(temporary, destination)
            except FileExistsError:
                if destination.is_symlink() or not destination.is_file():
                    raise SourceError(
                        f"Snapshot destination was replaced by an unsafe path: {destination}"
                    )
                if sha256_file(destination) != expected_hash:
                    raise SourceConflict(
                        f"Snapshot already exists with different content: {destination}"
                    )

            if destination.is_symlink() or not destination.is_file():
                raise SourceError(f"Unsafe snapshot destination: {destination}")

            destination.chmod(0o600)

        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    # -- local -------------------------------------------------------------

    def local_snapshot(
        self,
        local_path: str | Path,
        run_id: str | None = None,
        copy: bool = True,
    ) -> SourceSnapshot:
        path = Path(local_path).expanduser()

        if path.is_symlink():
            raise SourceError(f"Refusing to snapshot a symlinked notebook: {path}")

        try:
            path = path.resolve(strict=True)
        except OSError as exc:
            raise SourceError(f"Notebook file not found: {path}") from exc

        if not path.is_file():
            raise SourceError(f"Notebook file not found: {path}")

        if path.suffix.lower() != ".ipynb":
            raise SourceError(f"Not a .ipynb notebook: {path}")

        digest = sha256_file(path)
        snapshot_path: str | None = None

        if copy:
            folder_name = self._folder_name(run_id, digest)
            self._ensure_snapshot_root()
            folder = self._create_snapshot_folder(folder_name)
            destination = folder / path.name

            self._copy_verified(path, destination, digest)

            # Detect source edits that occurred during the copy.
            if sha256_file(path) != digest:
                raise SourceConflict(
                    f"Source notebook changed while its snapshot was being created: {path}"
                )

            if sha256_file(destination) != digest:
                raise SourceConflict(
                    f"Snapshot verification failed: {destination}"
                )

            snapshot_path = str(destination)

        return SourceSnapshot(
            mode=SourceMode.LOCAL_WORKSPACE,
            source_hash=digest,
            snapshot_path=snapshot_path,
            local_path=str(path),
            content_verified=True,
            note=(
                "Local .ipynb copied to a verified snapshot; "
                "original notebook remains untouched."
            ),
        )

    # -- remote ------------------------------------------------------------

    def remote_snapshot(
        self,
        notebook_url: str,
        version: str | None = None,
    ) -> SourceSnapshot:
        parsed = parse_kaggle_notebook_url(notebook_url)
        chosen_version = version or parsed.get("version")

        descriptor = {
            "mode": SourceMode.KAGGLE_REMOTE,
            "kaggle_username": parsed["kaggle_username"],
            "kernel_slug": parsed["kernel_slug"],
            "version": chosen_version,
        }

        canonical = json.dumps(
            descriptor,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest = sha256_text(canonical)

        return SourceSnapshot(
            mode=SourceMode.KAGGLE_REMOTE,
            source_hash=digest,
            kaggle_username=str(parsed["kaggle_username"]),
            kernel_slug=str(parsed["kernel_slug"]),
            version=chosen_version,
            content_verified=False,
            note=(
                "Remote source descriptor only. Notebook content and saved "
                "version have not been fetched or verified."
            ),
        )

    # -- selection ---------------------------------------------------------

    @staticmethod
    def available_sources(entry: RegisteredNotebook) -> list[str]:
        sources: list[str] = []

        if entry.local_path:
            sources.append(SourceMode.LOCAL_WORKSPACE)

        if entry.notebook_url:
            sources.append(SourceMode.KAGGLE_REMOTE)

        return sources

    def choose_source(
        self,
        entry: RegisteredNotebook,
        requested: str | None = None,
    ) -> str:
        available = self.available_sources(entry)

        if not available:
            raise SourceError(
                f"Notebook '{entry.notebook_id}' has no local file or Kaggle URL."
            )

        if requested:
            requested = requested.upper()
            if requested not in available:
                raise SourceError(
                    f"Source {requested} is not available for '{entry.notebook_id}'."
                )
            return requested

        if len(available) == 1:
            return available[0]

        raise SourceConflict(
            f"'{entry.notebook_id}' has both a local file and a Kaggle URL; "
            "choose LOCAL_WORKSPACE or KAGGLE_REMOTE explicitly."
        )

    def snapshot_for_entry(
        self,
        entry: RegisteredNotebook,
        run_id: str | None = None,
        source_mode: str | None = None,
        version: str | None = None,
    ) -> SourceSnapshot:
        mode = self.choose_source(entry, source_mode)

        if mode == SourceMode.LOCAL_WORKSPACE:
            if not entry.local_path:
                raise SourceError("Local source selected but no local_path is registered.")
            return self.local_snapshot(entry.local_path, run_id=run_id)

        if not entry.notebook_url:
            raise SourceError("Remote source selected but no Kaggle URL is registered.")

        return self.remote_snapshot(
            entry.notebook_url,
            version=version or entry.remote_version,
        )

    # -- conflicts ---------------------------------------------------------

    def detect_conflict(self, entry: RegisteredNotebook) -> dict[str, object]:
        """Read-only comparison of the registered local/remote state."""
        reasons: list[str] = []
        available = self.available_sources(entry)

        if len(available) > 1:
            reasons.append("both local and Kaggle remote sources are configured")

        if entry.local_path:
            path = Path(entry.local_path)

            if path.is_symlink():
                reasons.append("registered local notebook is a symlink")
            elif not path.is_file():
                reasons.append("registered local notebook is missing")
            elif entry.last_local_hash:
                try:
                    if sha256_file(path) != entry.last_local_hash:
                        reasons.append(
                            "local notebook changed since the last recorded run"
                        )
                except SourceError:
                    reasons.append("registered local notebook cannot be read safely")

        if entry.notebook_url:
            try:
                parsed = parse_kaggle_notebook_url(entry.notebook_url)
            except ValueError as exc:
                reasons.append(f"invalid Kaggle URL: {exc}")
            else:
                url_version = parsed.get("version")
                if (
                    entry.remote_version
                    and url_version
                    and entry.remote_version != url_version
                ):
                    reasons.append(
                        "Kaggle URL version differs from the registered version"
                    )

                if (
                    entry.kaggle_username
                    and entry.kaggle_username != parsed["kaggle_username"]
                ):
                    reasons.append(
                        "Kaggle URL owner differs from the registered owner"
                    )

                if (
                    entry.kernel_slug
                    and entry.kernel_slug != parsed["kernel_slug"]
                ):
                    reasons.append(
                        "Kaggle URL slug differs from the registered slug"
                    )

        return {
            "notebook_id": entry.notebook_id,
            "conflict": bool(reasons),
            "reasons": reasons,
            "requires_explicit_source": len(available) > 1,
            "checked_at": datetime.now(UTC).isoformat(),
        }
