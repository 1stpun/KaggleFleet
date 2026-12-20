"""
Read-only preflight checks before a Save & Run All submission.

This module never submits or mutates a Kaggle kernel. For a valid local
notebook using automatic account routing, it may make read-only Kaggle quota
queries through the account manager so candidate accounts can be ranked using
fresh authoritative quota snapshots. Invalid or empty local notebooks do not
trigger those queries. The remaining checks read local state, notebook files,
and job history.

Quota numbers estimated from Fleet job history are advisory only; Kaggle's
quota page remains authoritative. A preflight check must never invent a quota
value or treat an estimate as a hard limit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from . import config
from .account_manager import AccountManager
from .kaggle_runner import KaggleRunner
from .models import (
    Account,
    JobStatus,
    OwnerType,
    RegisteredNotebook,
    SourceMode,
    SourceSnapshot,
    has_acknowledged_kernel_version,
)
from .notebook_manager import NotebookManager
from .registry import NotebookRegistry, RegistryError, parse_kaggle_notebook_url
from .source_manager import SourceConflict, SourceError, SourceManager, sha256_file

_ACTIVE = (
    JobStatus.SUBMITTED, JobStatus.STAGING, JobStatus.QUEUED,
    JobStatus.RUNNING, JobStatus.UNKNOWN,
)
_TERMINAL = (
    JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED,
)
_DATASET_REF = re.compile(r"^[^/\s]+/[^/\s]+$")


def _has_nonempty_code_cell(cell: dict[str, Any]) -> bool:
    source = cell.get("source", "")
    text = "".join(source) if isinstance(source, list) else str(source or "")
    return bool(text.strip())


class PreflightError(ValueError):
    """The notebook reference or account cannot be resolved."""


def normalize_dataset_sources(
    entry: RegisteredNotebook,
    requested: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Return the exact, de-duplicated dataset list used by preflight and the run."""
    if requested is None:
        values: list[str] = []
    elif isinstance(requested, (list, tuple)):
        values = list(requested)
    else:
        raise PreflightError("dataset_sources must be a list of owner/slug references.")

    refs: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise PreflightError("Every dataset source must be a string owner/slug reference.")
        value = value.strip()
        if value and value not in refs:
            refs.append(value)

    registered = (entry.dataset or "").strip()
    if registered and registered not in refs:
        refs.append(registered)
    return refs


@dataclass
class Check:
    name: str
    status: str          # "pass" | "warn" | "fail"
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass
class PreflightResult:
    notebook_id: str
    owner_type: str
    source_mode: str
    account_id: str | None
    kernel_id: str
    accelerator: str
    checks: list[Check] = field(default_factory=list)
    dataset_sources: list[str] = field(default_factory=list)
    source: SourceSnapshot | None = None
    existing_run_id: str | None = None
    local_path: str | None = None
    auto_routed: bool = False

    @property
    def blocking(self) -> list[Check]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.status == "warn"]

    @property
    def can_run(self) -> bool:
        return not self.blocking

    def to_dict(self) -> dict[str, Any]:
        return {
            "notebook_id": self.notebook_id,
            "owner_type": self.owner_type,
            "source_mode": self.source_mode,
            "account_id": self.account_id,
            "auto_routed": self.auto_routed,
            "kernel_id": self.kernel_id,
            "accelerator": self.accelerator,
            "can_run": self.can_run,
            "checks": [c.to_dict() for c in self.checks],
            "dataset_sources": list(self.dataset_sources),
            "blocking": [c.to_dict() for c in self.blocking],
            "warnings": [c.to_dict() for c in self.warnings],
            "source": self.source.to_dict() if self.source else None,
            "existing_run_id": self.existing_run_id,
            "local_path": self.local_path,
            "checked_at": datetime.now(UTC).isoformat(),
        }


class PreflightChecker:
    """Builds a read-only report for one notebook/account/accelerator choice."""

    def __init__(
        self,
        registry: NotebookRegistry | None = None,
        source_manager: SourceManager | None = None,
        runner: KaggleRunner | None = None,
        account_manager: AccountManager | None = None,
        notebook_manager: NotebookManager | None = None,
    ) -> None:
        self.runner = runner or KaggleRunner()
        self.account_manager = account_manager or self.runner.account_manager
        self.notebook_manager = notebook_manager or self.runner.notebook_manager
        self.registry = registry or NotebookRegistry(storage=self.runner.storage)
        self.source_manager = source_manager or SourceManager()

    # -- resolution --------------------------------------------------------
    def resolve(self, notebook_ref: str) -> tuple[RegisteredNotebook, str | None]:
        ref = (notebook_ref or "").strip()
        if not ref:
            raise PreflightError("A notebook id, Kaggle URL or local notebook is required.")

        entry = self.registry.get(ref)
        if entry:
            return entry, entry.local_path

        if ref.startswith("http://") or ref.startswith("https://"):
            try:
                parsed = parse_kaggle_notebook_url(ref)
            except RegistryError as exc:
                raise PreflightError(str(exc)) from exc
            return RegisteredNotebook(
                notebook_id=f"remote:{parsed['kaggle_username']}/{parsed['kernel_slug']}",
                owner_type=OwnerType.PERSONAL,
                source_mode=SourceMode.KAGGLE_REMOTE,
                kaggle_username=str(parsed["kaggle_username"]),
                kernel_slug=str(parsed["kernel_slug"]),
                notebook_url=ref,
                remote_version=parsed.get("version"),
            ), None

        try:
            info, _ = self.notebook_manager.inspect_notebook(ref)
        except Exception as exc:
            raise PreflightError(
                f"Notebook '{ref}' is neither registered nor found locally."
            ) from exc
        # `inspect_notebook()` does not populate relative_path; it is only
        # attached by `list_notebooks()`. Use the canonical path relative to
        # the active workspace so two nested files with the same basename do
        # not collapse to the same local notebook identity. Files outside the
        # workspace use their absolute canonical path.
        resolved_path = Path(info.path).expanduser().resolve()
        workspace_root = Path(self.notebook_manager.notebooks_dir).expanduser().resolve()
        try:
            identity_path = resolved_path.relative_to(workspace_root).as_posix()
        except ValueError:
            identity_path = resolved_path.as_posix()

        entry = RegisteredNotebook(
            notebook_id=f"local:{identity_path}",
            owner_type=OwnerType.PERSONAL,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=str(resolved_path),
            kernel_slug=info.slug,
        )
        return entry, str(resolved_path)

    # -- checks ------------------------------------------------------------
    def run(
        self,
        notebook_ref: str,
        account_id: str | None = None,
        source_mode: str | None = None,
        accelerator: str | None = None,
        dataset_sources: list[str] | None = None,
        slug: str | None = None,
        allow_parallel_variants: bool = False,
        legacy_slug: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> PreflightResult:
        entry, local_path = self.resolve(notebook_ref)
        requested_acc = config.normalize_accelerator(accelerator or "NvidiaTeslaT4")
        checks: list[Check] = []

        requested_account = account_id or entry.account_id
        auto_routed = bool(
            isinstance(requested_account, str)
            and requested_account.strip().lower() in ("auto", "__auto__")
        )
        # Auto-routing may refresh quota for every candidate account. Only do
        # that after a local notebook has been inspected and has executable
        # code; invalid/empty notebooks must fail locally without Kaggle calls.
        allow_quota_refresh = False
        if local_path:
            try:
                _, local_data = self.notebook_manager.inspect_notebook(local_path)
                local_cells = local_data.get("cells") if isinstance(local_data, dict) else None
                allow_quota_refresh = bool(
                    isinstance(local_cells, list)
                    and any(
                        isinstance(cell, dict)
                        and cell.get("cell_type") == "code"
                        and _has_nonempty_code_cell(cell)
                        for cell in local_cells
                    )
                )
            except Exception:
                allow_quota_refresh = False
        account_error = None
        try:
            account = self._resolve_account(
                requested_account,
                requested_acc,
                use_actual_quota=allow_quota_refresh,
            )
        except ValueError as exc:
            account = None
            account_error = str(exc)

        if account is None:
            checks.append(Check(
                "account",
                "fail",
                account_error or "No account is available for this run.",
            ))
            account_id = None
            username = entry.kaggle_username or "unknown"
        else:
            account_id = account.id
            username = account.username
            self._check_account(account, checks)

        self._check_ownership(entry, checks)
        mode = self._check_source(entry, source_mode, checks)
        snapshot = self._snapshot(entry, mode, checks)
        self._check_accelerator(account, requested_acc, checks)
        effective_datasets = normalize_dataset_sources(entry, dataset_sources)
        self._check_datasets(effective_datasets, checks)

        effective_slug = slug or entry.kernel_slug or (
            self.notebook_manager.derive_slug(Path(local_path).name) if local_path else ""
        )
        kernel_id = f"{username}/{effective_slug}" if effective_slug else ""

        active = self._active_run(
            kernel_id,
            entry,
            checks,
            allow_parallel_variants=allow_parallel_variants,
            legacy_kernel_id=(f"{username}/{legacy_slug}" if legacy_slug else None),
            source_hash=snapshot.source_hash if snapshot is not None else None,
            params=params or {},
        )
        self._check_quota(account_id, checks)

        if entry.owner_type == OwnerType.MEMBER:
            checks.append(Check(
                "member_access", "warn",
                "Kaggle URL does not prove read/write access to logs or outputs; "
                "the member must grant access or deliver the ZIP through an agreed channel.",
            ))
        if mode == SourceMode.KAGGLE_REMOTE:
            checks.append(Check(
                "remote_schema", "warn",
                "Kaggle MCP schema for saved-version submission is not verified; "
                "remote submission stays disabled until it is confirmed.",
            ))

        return PreflightResult(
            notebook_id=entry.notebook_id,
            owner_type=entry.owner_type,
            source_mode=mode,
            account_id=account_id,
            kernel_id=kernel_id,
            accelerator=requested_acc,
            checks=checks,
            dataset_sources=effective_datasets,
            source=snapshot,
            existing_run_id=active,
            local_path=local_path,
            auto_routed=auto_routed,
        )

    def _resolve_account(
        self,
        ref: str | None,
        accelerator: str = "NvidiaTeslaT4",
        *,
        use_actual_quota: bool = True,
    ) -> Account | None:
        if ref and ref.strip().lower() in ("auto", "__auto__"):
            return self.runner.select_best_account(
                accelerator, use_actual_quota=use_actual_quota
            )
        if ref:
            return self.account_manager.get_account(ref)
        return self.account_manager.get_active_account()

    @staticmethod
    def _check_account(account: Account, checks: list[Check]) -> None:
        if not account.enabled:
            checks.append(Check("account", "fail", f"Account '{account.username}' is disabled."))
        elif account.status == "valid":
            checks.append(Check("account", "pass", f"Account '{account.username}' is enabled and marked valid."))
        elif account.status == "untested":
            checks.append(Check(
                "account", "warn",
                f"Account '{account.username}' has not been tested; run `kfleet account test`.",
            ))
        else:
            checks.append(Check(
                "account", "fail",
                f"Account '{account.username}' status is '{account.status}'; renew credentials first.",
            ))

    @staticmethod
    def _check_ownership(entry: RegisteredNotebook, checks: list[Check]) -> None:
        if entry.owner_type == OwnerType.MEMBER:
            if entry.notebook_url:
                checks.append(Check(
                    "ownership", "pass",
                    "Member notebook registered by Kaggle URL (metadata only).",
                ))
            else:
                checks.append(Check("ownership", "fail", "Member notebook has no Kaggle URL."))
            return
        if entry.source_mode == SourceMode.LOCAL_WORKSPACE and not entry.local_path:
            checks.append(Check("ownership", "fail", "Personal local notebook has no local path."))
            return
        checks.append(Check("ownership", "pass", "Personal notebook ownership recorded."))

    def _check_source(
        self,
        entry: RegisteredNotebook,
        requested: str | None,
        checks: list[Check],
    ) -> str:
        try:
            mode = self.source_manager.choose_source(entry, requested)
        except SourceConflict as exc:
            checks.append(Check("source_selection", "fail", str(exc)))
            return entry.source_mode
        except SourceError as exc:
            checks.append(Check("source_selection", "fail", str(exc)))
            return entry.source_mode
        checks.append(Check("source_selection", "pass", f"Source: {mode}."))
        return mode

    def _snapshot(
        self,
        entry: RegisteredNotebook,
        mode: str,
        checks: list[Check],
    ) -> SourceSnapshot | None:
        try:
            if mode == SourceMode.LOCAL_WORKSPACE:
                if not entry.local_path:
                    checks.append(Check("source_hash", "fail", "Local source has no file."))
                    return None
                path = Path(entry.local_path)
                if not path.is_file():
                    checks.append(Check("source_hash", "fail", f"Local notebook missing: {path}"))
                    return None
                # Hash only: preflight is read-only, no snapshot copy yet.
                snapshot = SourceSnapshot(
                    mode=SourceMode.LOCAL_WORKSPACE,
                    source_hash=sha256_file(path),
                    local_path=str(path),
                    content_verified=True,
                    note="Hash computed read-only; snapshot copy happens only on confirm.",
                )
            else:
                snapshot = self.source_manager.remote_snapshot(
                    entry.notebook_url, version=entry.remote_version
                )
        except (SourceError, OSError) as exc:
            checks.append(Check("source_hash", "fail", str(exc)))
            return None

        if snapshot.content_verified:
            checks.append(Check("source_hash", "pass", f"Source hash {snapshot.source_hash[:12]}…"))
        else:
            checks.append(Check(
                "source_hash", "warn",
                f"Descriptor hash {snapshot.source_hash[:12]}… (content not verified).",
            ))
        return snapshot

    @staticmethod
    def _check_accelerator(account: Account | None, accelerator: str, checks: list[Check]) -> None:
        if accelerator not in config.ACCELERATOR_CHOICES:
            checks.append(Check(
                "accelerator", "warn",
                f"Accelerator '{accelerator}' is not in the verified list; Kaggle may reject it.",
            ))
        elif accelerator == "None":
            checks.append(Check("accelerator", "pass", "CPU-only run; no GPU quota is used."))
        else:
            checks.append(Check("accelerator", "pass", f"Accelerator: {accelerator}."))
        if account and account.quota_notes:
            checks.append(Check("quota_note", "pass", f"Account quota note: {account.quota_notes}."))

    @staticmethod
    def _check_datasets(
        dataset_sources: list[str],
        checks: list[Check],
    ) -> None:
        refs = list(dataset_sources)
        invalid = [d for d in refs if not _DATASET_REF.match(d)]
        if invalid:
            checks.append(Check(
                "dataset_references", "fail",
                "Dataset references must look like owner/slug: " + ", ".join(invalid),
            ))
        elif refs:
            checks.append(Check(
                "dataset_references", "pass",
                f"{len(refs)} dataset reference(s) recorded; access is checked by Kaggle at run time.",
            ))
        else:
            checks.append(Check("dataset_references", "pass", "No dataset sources attached."))

    def _active_run(
        self,
        kernel_id: str,
        entry: RegisteredNotebook,
        checks: list[Check],
        *,
        allow_parallel_variants: bool = False,
        legacy_kernel_id: str | None = None,
        source_hash: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> str | None:
        try:
            jobs = self.runner.list_jobs_strict(limit=10_000)
            pending = self.runner.storage.load_pending_runs().get("confirmations", [])
        except Exception as exc:  # fail closed when reservation state cannot be read
            checks.append(Check(
                "active_run", "fail",
                f"Could not verify active runs or in-flight reservations: {exc}",
            ))
            return "unavailable"

        for job in jobs:
            # A later acknowledged push on this exact account/kernel gives the
            # older run a separate version identity. It remains in GPU
            # capacity accounting until that exact version is observed terminal;
            # this check only avoids a stale same-target fence.
            if self.runner._superseded(job, jobs=jobs):
                continue
            active = job.status in _ACTIVE or (
                job.status_uncertain and job.status not in _TERMINAL
            )
            if not active:
                continue
            same_kernel = bool(kernel_id and job.kernel_id == kernel_id)
            same_notebook = bool(
                entry.notebook_id and job.notebook_id == entry.notebook_id
            )
            legacy_notebook_match = same_notebook and not job.kernel_id
            same_legacy_target = bool(
                legacy_kernel_id and job.kernel_id == legacy_kernel_id
            )
            same_legacy_configuration = same_legacy_target and (
                not job.source_hash
                or not source_hash
                or (
                    job.source_hash == source_hash
                    and dict(job.params or {}) == dict(params or {})
                )
            )
            parallel_same_kernel = bool(
                allow_parallel_variants
                and same_notebook
                and same_kernel
                and has_acknowledged_kernel_version(job)
            )
            if (
                (same_kernel and not parallel_same_kernel)
                or legacy_notebook_match
                or same_legacy_configuration
                or (same_notebook and not allow_parallel_variants)
            ):
                checks.append(Check(
                    "active_run", "fail",
                    f"Job '{job.id}' is {job.status}"
                    f"{' (uncertain)' if job.status_uncertain else ''} for this notebook/kernel; "
                    "one batch run at a time. Inspect Kaggle before retrying.",
                ))
                return job.id

        for reservation in pending:
            if reservation.get("status") != "submitting":
                continue
            reservation_kernel = str(reservation.get("kernel_id") or "").strip()
            same_kernel = bool(kernel_id and reservation_kernel == kernel_id)
            same_notebook = bool(
                entry.notebook_id
                and reservation.get("notebook_id") == entry.notebook_id
            )
            legacy_notebook_match = same_notebook and not reservation_kernel
            same_legacy_target = bool(
                legacy_kernel_id and reservation_kernel == legacy_kernel_id
            )
            reservation_source_hash = reservation.get("source_hash")
            reservation_params = (reservation.get("options") or {}).get("params") or {}
            same_legacy_configuration = same_legacy_target and (
                not reservation_source_hash
                or not source_hash
                or (
                    reservation_source_hash == source_hash
                    and dict(reservation_params) == dict(params or {})
                )
            )
            if (
                same_kernel
                or legacy_notebook_match
                or same_legacy_configuration
                or (same_notebook and not allow_parallel_variants)
            ):
                confirmation_id = str(reservation.get("confirmation_id", "unknown"))
                checks.append(Check(
                    "active_run", "fail",
                    f"Confirmation '{confirmation_id}' is already submitting for this "
                    "notebook/kernel. Wait for it to resolve; do not start another run.",
                ))
                return confirmation_id

        checks.append(Check("active_run", "pass", "No active run or in-flight submission for this notebook."))
        return None

    def _check_quota(self, account_id: str | None, checks: list[Check]) -> None:
        if not account_id:
            return
        try:
            usage = self.runner.gpu_usage_by_account().get(account_id)
        except Exception:
            usage = None
        if usage is None:
            checks.append(Check(
                "quota", "warn",
                "No quota estimate available. Kaggle's quota page is authoritative.",
            ))
            return
        checks.append(Check(
            "quota", "warn",
            f"Estimated {usage.get('gpu_hours', 0):.1f} GPU h and "
            f"{usage.get('tpu_hours', 0):.1f} TPU h used this week, "
            f"{usage.get('active_jobs', 0)} active job(s). Estimate only; Kaggle is authoritative.",
        ))
