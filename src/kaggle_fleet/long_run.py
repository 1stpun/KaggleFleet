"""Validation helpers for the opt-in KaggleFleet Long-Run output contract.

The notebook remains responsible for serializing/restoring model state. Fleet
only validates the manifest and checkpoint bundle before allowing the next
segment to be pushed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_FILENAME = "kagglefleet_longrun_manifest.json"
BUNDLE_FILENAME = "kagglefleet_checkpoint.zip"
PROTOCOL_NAME = "kagglefleet.longrun.v1"
SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_MANIFEST_BYTES = 1 * 1024 * 1024
_MAX_ARCHIVE_MEMBERS = 10_000
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 20 * 1024 * 1024 * 1024


class LongRunValidationError(ValueError):
    """A Long-Run parent output cannot safely authorize its successor."""


@dataclass(frozen=True)
class LongRunManifest:
    """Validated metadata needed to configure the next segment."""

    verdict: str  # "yielded" or "completed"
    experiment_id: str
    config_hash: str
    segment: int
    queue_item_id: str
    source_sha256: str
    manifest: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    """Hash a regular file without following symlinks."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise LongRunValidationError(f"Expected a regular, non-symlink file: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_name(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name:
        raise LongRunValidationError("Checkpoint bundle contains an invalid member path.")
    # Validate raw components before PurePosixPath normalizes repeated separators
    # and dot components away. This also rejects drive-like and absolute paths.
    raw_parts = name.split("/")
    if name.startswith("/") or any(part in ("", ".", "..") for part in raw_parts):
        raise LongRunValidationError(f"Unsafe checkpoint bundle member: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute():
        raise LongRunValidationError(f"Unsafe checkpoint bundle member: {name!r}")
    return path.as_posix()


def _find_manifest(output_dir: Path) -> Path:
    candidates: list[Path] = []
    for current, dirs, files in os.walk(output_dir, followlinks=False):
        base = Path(current)
        dirs[:] = [d for d in dirs if not (base / d).is_symlink()]
        if MANIFEST_FILENAME in files:
            candidate = base / MANIFEST_FILENAME
            if not candidate.is_symlink() and candidate.is_file():
                candidates.append(candidate)
    if len(candidates) != 1:
        raise LongRunValidationError(
            f"Expected exactly one {MANIFEST_FILENAME}; found {len(candidates)}."
        )
    return candidates[0]


def _assert_fresh(path: Path, started_at: str | None, label: str) -> None:
    """Reject stale files left in a reused Kaggle output directory."""
    if not started_at:
        raise LongRunValidationError(
            f"Cannot verify that the parent {label} belongs to this run: started_at is missing."
        )
    try:
        from datetime import datetime

        started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        if started.tzinfo is None:
            from datetime import UTC
            started = started.replace(tzinfo=UTC)
        mtime = path.stat().st_mtime
    except (OSError, ValueError) as exc:
        raise LongRunValidationError(f"Cannot verify parent {label} freshness: {exc}") from exc
    if mtime < started.timestamp() - 5:
        raise LongRunValidationError(
            f"Parent {label} is older than the current Kaggle run; refusing stale output."
        )


def validate_long_run_output(
    output_dir: str | Path,
    *,
    expected_segment: int,
    expected_queue_item_id: str,
    expected_source_sha256: str,
    expected_experiment_id: str | None = None,
    expected_config_hash: str | None = None,
    parent_started_at: str | None = None,
) -> LongRunManifest:
    """Validate a downloaded parent segment before Fleet dispatches its child.

    This is intentionally fail-closed. Missing, stale, malformed or mismatched
    outputs never cause an automatic fresh training run.
    """
    root = Path(output_dir)
    if root.is_symlink() or not root.is_dir():
        raise LongRunValidationError("Parent output directory is missing or unsafe.")

    manifest_path = _find_manifest(root)
    _assert_fresh(manifest_path, parent_started_at, "manifest")
    try:
        if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
            raise LongRunValidationError("Long-Run manifest exceeds 1 MB.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LongRunValidationError(f"Cannot read Long-Run manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise LongRunValidationError("Long-Run manifest root must be a JSON object.")

    if manifest.get("protocol") != PROTOCOL_NAME:
        raise LongRunValidationError("Unsupported or missing Long-Run protocol identifier.")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise LongRunValidationError("Unsupported Long-Run manifest schema_version.")

    try:
        segment = int(manifest.get("segment"))
    except (TypeError, ValueError) as exc:
        raise LongRunValidationError("Manifest segment must be an integer.") from exc
    if segment != int(expected_segment):
        raise LongRunValidationError(
            f"Manifest segment mismatch: expected {expected_segment}, got {segment}."
        )

    queue_item_id = manifest.get("queue_item_id")
    if not isinstance(queue_item_id, str) or queue_item_id != expected_queue_item_id:
        raise LongRunValidationError("Manifest queue_item_id does not match the parent queue item.")

    experiment_id = manifest.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise LongRunValidationError("Manifest is missing experiment_id.")
    if expected_experiment_id and experiment_id != expected_experiment_id:
        raise LongRunValidationError("Manifest experiment_id changed between segments.")

    source_hash = manifest.get("source_sha256")
    if not isinstance(source_hash, str) or not _SHA256_RE.fullmatch(source_hash):
        raise LongRunValidationError("Manifest source_sha256 is missing or invalid.")
    if source_hash != expected_source_sha256:
        raise LongRunValidationError("Notebook source hash changed between Long-Run segments.")

    config_hash = manifest.get("config_hash")
    if not isinstance(config_hash, str) or not _SHA256_RE.fullmatch(config_hash):
        raise LongRunValidationError("Manifest config_hash is missing or invalid.")
    if expected_config_hash and config_hash != expected_config_hash:
        raise LongRunValidationError("Training configuration changed between Long-Run segments.")

    segment_status = manifest.get("segment_status")
    experiment_status = manifest.get("experiment_status")
    if segment_status == "failed" or experiment_status == "failed":
        raise LongRunValidationError("Parent segment marked the experiment as failed.")
    if segment_status == "completed" and experiment_status == "completed":
        verdict = "completed"
    elif segment_status == "yielded" and experiment_status == "running":
        verdict = "yielded"
    else:
        raise LongRunValidationError(
            "Manifest status combination is invalid; expected yielded/running or completed/completed."
        )

    bundle = manifest.get("checkpoint_bundle")
    if not isinstance(bundle, dict):
        raise LongRunValidationError("Manifest is missing checkpoint_bundle metadata.")
    filename = bundle.get("filename")
    if filename != BUNDLE_FILENAME:
        raise LongRunValidationError(f"Checkpoint bundle filename must be {BUNDLE_FILENAME}.")
    bundle_path = manifest_path.parent / BUNDLE_FILENAME
    if bundle_path.is_symlink() or not bundle_path.is_file():
        raise LongRunValidationError("Checkpoint bundle is missing or is a symlink.")
    _assert_fresh(bundle_path, parent_started_at, "checkpoint bundle")

    expected_bundle_hash = bundle.get("sha256")
    if not isinstance(expected_bundle_hash, str) or not _SHA256_RE.fullmatch(expected_bundle_hash):
        raise LongRunValidationError("Checkpoint bundle SHA-256 is missing or invalid.")
    actual_bundle_hash = sha256_file(bundle_path)
    if actual_bundle_hash != expected_bundle_hash:
        raise LongRunValidationError("Checkpoint bundle SHA-256 mismatch.")

    file_hashes = bundle.get("files")
    if not isinstance(file_hashes, dict) or not file_hashes:
        raise LongRunValidationError("Checkpoint bundle must list file SHA-256 hashes.")
    safe_hashes: dict[str, str] = {}
    for raw_name, digest in file_hashes.items():
        name = _safe_member_name(raw_name)
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise LongRunValidationError(f"Invalid SHA-256 for checkpoint member {name}.")
        safe_hashes[name] = digest
    if "last_state.pt" not in safe_hashes:
        raise LongRunValidationError("Checkpoint bundle does not contain required last_state.pt.")

    try:
        with zipfile.ZipFile(bundle_path, "r") as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_ARCHIVE_MEMBERS:
                raise LongRunValidationError("Checkpoint bundle contains too many files.")
            if sum(info.file_size for info in infos) > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise LongRunValidationError("Checkpoint bundle uncompressed size exceeds 20 GiB.")
            seen: set[str] = set()
            for info in infos:
                name = _safe_member_name(info.filename.rstrip("/")) if not info.is_dir() else None
                if name is None:
                    continue
                if name in seen:
                    raise LongRunValidationError(f"Duplicate checkpoint member: {name}.")
                seen.add(name)
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise LongRunValidationError(f"Symlink in checkpoint bundle: {name}.")
            if archive.testzip() is not None:
                raise LongRunValidationError("Checkpoint bundle failed ZIP CRC validation.")
            if seen != set(safe_hashes):
                missing = sorted(set(safe_hashes) - seen)
                unexpected = sorted(seen - set(safe_hashes))
                raise LongRunValidationError(
                    f"Checkpoint bundle member list mismatch (missing={missing[:3]}, unexpected={unexpected[:3]})."
                )
            for name, expected_hash in safe_hashes.items():
                digest = hashlib.sha256()
                with archive.open(name) as member:
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected_hash:
                    raise LongRunValidationError(f"Checkpoint member checksum mismatch: {name}.")
    except zipfile.BadZipFile as exc:
        raise LongRunValidationError("Checkpoint bundle is not a valid ZIP archive.") from exc

    return LongRunManifest(
        verdict=verdict,
        experiment_id=experiment_id,
        config_hash=config_hash,
        segment=segment,
        queue_item_id=queue_item_id,
        source_sha256=source_hash,
        manifest=manifest,
    )
