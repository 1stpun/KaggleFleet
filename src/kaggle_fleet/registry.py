"""
Notebook registry: personal local/remote notebooks and member notebooks.

A registry entry is metadata only. It never copies, edits or moves the source
notebook. Member notebooks are registered by Kaggle URL only; a URL is not
evidence of read/write access to the notebook or its outputs.

Persisted in `<state dir>/notebooks.json` with 0600 permissions.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, UTC
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .models import OwnerType, RegisteredNotebook, SourceMode
from .storage import StorageEngine

_KAGGLE_HOSTS = {"kaggle.com", "www.kaggle.com"}
_CODE_PATH = re.compile(r"^/code/(?P<owner>[^/]+)/(?P<slug>[^/]+)(?:/versions?/(?P<version>[^/]+))?/?$")


class RegistryError(ValueError):
    """Invalid registry operation (bad URL, duplicate id, wrong owner type)."""


def parse_kaggle_notebook_url(url: str) -> dict[str, str | None]:
    """
    Parse a Kaggle notebook URL without any network call.

    Supported shapes:
      https://www.kaggle.com/code/<owner>/<slug>
      https://www.kaggle.com/code/<owner>/<slug>/versions/<n>
      https://www.kaggle.com/code/<owner>/<slug>?scriptVersionId=<id>
      https://www.kaggle.com/<owner>/<slug>            (legacy)
    """
    raw = (url or "").strip()
    if not raw:
        raise RegistryError("Kaggle notebook URL is required.")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in _KAGGLE_HOSTS:
        raise RegistryError("Not a kaggle.com notebook URL.")

    version: str | None = None
    query = parse_qs(parsed.query)
    if query.get("scriptVersionId"):
        version = query["scriptVersionId"][0]

    match = _CODE_PATH.match(parsed.path)
    if match:
        owner, slug = match.group("owner"), match.group("slug")
        version = match.group("version") or version
    else:
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) != 2:
            raise RegistryError("Kaggle URL must look like /code/<owner>/<slug>.")
        owner, slug = parts
    return {"kaggle_username": owner, "kernel_slug": slug, "version": version}


class NotebookRegistry:
    """CRUD for registered notebooks, backed by the shared JSON store."""

    def __init__(self, storage: StorageEngine | None = None) -> None:
        self.storage = storage or StorageEngine()

    @staticmethod
    def _entries(doc: dict[str, Any]) -> list[dict[str, Any]]:
        entries = doc.get("notebooks")
        if not isinstance(entries, list):
            raise RegistryError("Registry document has an invalid notebooks collection.")

        seen: set[str] = set()
        for item in entries:
            if not isinstance(item, dict):
                raise RegistryError("Registry contains a non-object notebook entry.")
            notebook_id = item.get("notebook_id")
            if not isinstance(notebook_id, str) or not notebook_id:
                raise RegistryError("Registry contains an entry without a valid notebook_id.")
            if notebook_id in seen:
                raise RegistryError(f"Registry contains duplicate notebook ID: {notebook_id}")
            seen.add(notebook_id)
        return entries

    @staticmethod
    def _local_file(value: str | Path) -> str:
        candidate = Path(value).expanduser()
        if candidate.is_symlink():
            raise RegistryError(f"Refusing to register a symlinked notebook: {candidate}")
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise RegistryError(f"Notebook file not found: {candidate}") from exc
        if not resolved.is_file():
            raise RegistryError(f"Notebook file not found: {resolved}")
        if resolved.suffix.lower() != ".ipynb":
            raise RegistryError(f"Expected an .ipynb notebook: {resolved}")
        return str(resolved)

    @staticmethod
    def _validate_modes(owner_type: str, source_mode: str) -> None:
        if owner_type not in (OwnerType.PERSONAL, OwnerType.MEMBER):
            raise RegistryError("owner_type must be PERSONAL or MEMBER.")
        if source_mode not in (SourceMode.LOCAL_WORKSPACE, SourceMode.KAGGLE_REMOTE):
            raise RegistryError("source_mode must be LOCAL_WORKSPACE or KAGGLE_REMOTE.")
        if owner_type == OwnerType.MEMBER and source_mode != SourceMode.KAGGLE_REMOTE:
            raise RegistryError("Member notebooks can only be registered by Kaggle URL.")

    def list(
        self,
        owner_type: str | None = None,
        source_mode: str | None = None,
    ) -> list[RegisteredNotebook]:
        doc = self.storage.load_registry()
        entries = [RegisteredNotebook.from_dict(d) for d in self._entries(doc)]
        if owner_type:
            entries = [e for e in entries if e.owner_type == owner_type.upper()]
        if source_mode:
            entries = [e for e in entries if e.source_mode == source_mode.upper()]
        entries.sort(key=lambda e: (e.owner_type, e.experiment_code, e.notebook_id))
        return entries

    def get(self, notebook_id: str) -> RegisteredNotebook | None:
        for entry in self.list():
            if entry.notebook_id == notebook_id:
                return entry
        return None

    def find_by_url(self, url: str) -> RegisteredNotebook | None:
        normalized = (url or "").strip()
        for entry in self.list():
            if entry.notebook_url and entry.notebook_url == normalized:
                return entry
        return None

    def register(
        self,
        *,
        owner_type: str = OwnerType.PERSONAL,
        source_mode: str = SourceMode.LOCAL_WORKSPACE,
        notebook_url: str = "",
        local_path: str | Path | None = None,
        account_id: str | None = None,
        dataset: str = "",
        experiment_code: str = "",
        seed: int | None = None,
        monitoring_enabled: bool = True,
        notes: str = "",
        notebook_id: str | None = None,
        remote_version: str | None = None,
    ) -> RegisteredNotebook:
        owner_type = str(owner_type or OwnerType.PERSONAL).upper()
        source_mode = str(source_mode or SourceMode.LOCAL_WORKSPACE).upper()
        self._validate_modes(owner_type, source_mode)

        notebook_url = (notebook_url or "").strip()
        parsed = parse_kaggle_notebook_url(notebook_url) if notebook_url else {}

        if owner_type == OwnerType.MEMBER and not parsed:
            raise RegistryError("Member notebooks need a Kaggle notebook URL.")
        if source_mode == SourceMode.KAGGLE_REMOTE and not parsed:
            raise RegistryError("Remote source requires a Kaggle notebook URL.")
        if source_mode == SourceMode.LOCAL_WORKSPACE and not local_path:
            raise RegistryError("Local workspace notebooks need a local_path.")

        resolved_local = self._local_file(local_path) if local_path else None

        hint = parsed.get("kernel_slug") or Path(resolved_local or "nb").stem
        nid = notebook_id or self._make_id(str(hint))
        if not isinstance(nid, str) or not nid.strip():
            raise RegistryError("notebook_id must be a non-empty string.")

        now = datetime.now(UTC).isoformat()
        entry = RegisteredNotebook(
            notebook_id=nid,
            owner_type=owner_type,
            source_mode=source_mode,
            kaggle_username=str(parsed.get("kaggle_username") or ""),
            kernel_slug=str(parsed.get("kernel_slug") or ""),
            notebook_url=notebook_url,
            account_id=account_id,
            local_path=resolved_local,
            dataset=dataset or "",
            experiment_code=experiment_code or "",
            seed=seed,
            monitoring_enabled=bool(monitoring_enabled),
            remote_version=remote_version or parsed.get("version"),
            notes=notes or "",
            created_at=now,
            updated_at=now,
        )
        self._insert_entry(entry)
        return entry

    def update(self, entry_id: str, **fields: Any) -> RegisteredNotebook:
        allowed = {
            "owner_type", "source_mode", "notebook_url", "local_path",
            "account_id", "dataset", "experiment_code", "seed",
            "monitoring_enabled", "remote_version", "last_local_hash", "notes",
        }

        with self.storage.transaction():
            doc = self.storage.load_registry()
            entries = self._entries(doc)
            indexes = [
                i for i, item in enumerate(entries)
                if item["notebook_id"] == entry_id
            ]
            if not indexes:
                raise RegistryError(f"Notebook '{entry_id}' is not registered.")
            if len(indexes) != 1:
                raise RegistryError(f"Registry contains duplicate notebook ID: {entry_id}")

            index = indexes[0]
            entry = RegisteredNotebook.from_dict(entries[index])

            for key, value in fields.items():
                if key in allowed and key not in {"notebook_url", "local_path"}:
                    setattr(entry, key, value)

            if "local_path" in fields:
                value = fields["local_path"]
                entry.local_path = self._local_file(value) if value else None

            if "notebook_url" in fields:
                entry.notebook_url = (fields["notebook_url"] or "").strip()
                parsed = (
                    parse_kaggle_notebook_url(entry.notebook_url)
                    if entry.notebook_url else {}
                )
                entry.kaggle_username = str(parsed.get("kaggle_username") or "")
                entry.kernel_slug = str(parsed.get("kernel_slug") or "")
                if "remote_version" not in fields and parsed.get("version"):
                    entry.remote_version = parsed["version"]

            entry.owner_type = str(entry.owner_type or "").upper()
            entry.source_mode = str(entry.source_mode or "").upper()
            self._validate_modes(entry.owner_type, entry.source_mode)

            if entry.source_mode == SourceMode.LOCAL_WORKSPACE and not entry.local_path:
                raise RegistryError("Local workspace notebooks need a local_path.")
            if entry.source_mode == SourceMode.KAGGLE_REMOTE and not entry.notebook_url:
                raise RegistryError("Remote source requires a Kaggle notebook URL.")
            if entry.owner_type == OwnerType.MEMBER and not entry.notebook_url:
                raise RegistryError("Member notebooks need a Kaggle notebook URL.")

            entry.updated_at = datetime.now(UTC).isoformat()
            entries[index] = entry.to_dict()
            doc["notebooks"] = entries
            self.storage.save_registry(doc)
            return entry

    def remove(self, notebook_id: str) -> bool:
        with self.storage.transaction():
            doc = self.storage.load_registry()
            entries = self._entries(doc)
            remaining = [
                item for item in entries
                if item["notebook_id"] != notebook_id
            ]
            if len(remaining) == len(entries):
                return False
            doc["notebooks"] = remaining
            self.storage.save_registry(doc)
            return True

    def _insert_entry(self, entry: RegisteredNotebook) -> None:
        with self.storage.transaction():
            doc = self.storage.load_registry()
            entries = self._entries(doc)
            if any(item["notebook_id"] == entry.notebook_id for item in entries):
                raise RegistryError(
                    f"Notebook '{entry.notebook_id}' is already registered."
                )
            entries.append(entry.to_dict())
            doc["notebooks"] = entries
            self.storage.save_registry(doc)

    def _save_entry(self, entry: RegisteredNotebook) -> None:
        """Atomically update an existing entry; never silently insert or duplicate it."""
        with self.storage.transaction():
            doc = self.storage.load_registry()
            entries = self._entries(doc)
            indexes = [
                i for i, item in enumerate(entries)
                if item["notebook_id"] == entry.notebook_id
            ]
            if not indexes:
                raise RegistryError(f"Notebook '{entry.notebook_id}' is not registered.")
            if len(indexes) != 1:
                raise RegistryError(
                    f"Registry contains duplicate notebook ID: {entry.notebook_id}"
                )
            entries[indexes[0]] = entry.to_dict()
            doc["notebooks"] = entries
            self.storage.save_registry(doc)

    @staticmethod
    def _make_id(hint: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", hint or "notebook").strip("-").lower()
        return f"nb_{cleaned[:48] or 'notebook'}_{uuid.uuid4().hex[:6]}"
