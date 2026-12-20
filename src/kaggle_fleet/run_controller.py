"""
Save & Run All controller with an explicit confirmation boundary.

Flow:
    prepare()  -> read-only preflight, returns a single-use confirmation id
    confirm()  -> the ONLY function that submits a run

Rules:
  * `confirm()` is called only after a human explicitly confirms.
  * A confirmation is single-use, expires, and reserves its notebook/kernel
    atomically before any staging or Kaggle call. A second confirmation for the
    same target cannot submit concurrently.
  * No automatic retry. An ambiguous push result is stored as UNKNOWN and keeps
    the notebook/kernel blocked until a successful status query resolves it.
  * Remote (Kaggle URL) submission is refused until the Kaggle MCP schema has
    been verified. The CLI adapter only supports local snapshots.
"""

from __future__ import annotations

import re
import secrets
import uuid
from datetime import datetime, timedelta, UTC
from typing import Any, Protocol

from . import config
from .kaggle_runner import KaggleRunner
from .models import (
    ExecutionMode,
    JobRecord,
    JobStatus,
    RunOptions,
    has_acknowledged_kernel_version,
    SourceMode,
    utc_now_iso,
)
from .preflight import Check, PreflightChecker
from .registry import NotebookRegistry
from .source_manager import SourceManager, sha256_file
from .notebook_manager import validate_params
from .storage import StorageEngine

CONFIRMATION_TTL_SECONDS = 900
NOT_SUBMITTED_ACKNOWLEDGEMENT = "I_VERIFIED_NO_RUN_ON_KAGGLE"
SUBMITTED_ACKNOWLEDGEMENT = "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE"
_RECONCILED_REMOTE_STATUSES = {
    JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING,
    JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED,
}
_ACTIVE = (
    JobStatus.SUBMITTED, JobStatus.STAGING, JobStatus.QUEUED,
    JobStatus.RUNNING, JobStatus.UNKNOWN,
)
_TERMINAL = (
    JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED,
)


class ControllerError(RuntimeError):
    """The confirmation is invalid, expired, used, or submission is unsafe."""


class AdapterUnverified(ControllerError):
    """The adapter/schema has not been verified against the real Kaggle API."""


class SubmissionOutcomeUncertain(ControllerError):
    """The adapter was invoked, but its persisted job record cannot be recovered."""

    def __init__(
        self,
        confirmation_id: str,
        message: str,
        job_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.confirmation_id = confirmation_id
        self.job_id = job_id


class KaggleAdapter(Protocol):
    name: str

    def submit(self, job_id: str, accelerator: str | None, max_runtime: int | None) -> JobRecord:
        ...


class CliKaggleAdapter:
    """Verified path: `kaggle kernels push` through the existing runner."""

    name = "cli"

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner

    def submit(self, job_id: str, accelerator: str | None, max_runtime: int | None) -> JobRecord:
        return self.runner.push_job(job_id, accelerator=accelerator, timeout=max_runtime)


class McpKaggleAdapter:
    """
    Placeholder for the Kaggle MCP adapter.

    Public Kaggle MCP documentation has been reviewed and a read-only adapter
    exists in ``kaggle_mcp.py``. Authenticated runtime ``tools/list`` has not
    been inspected, and the accepted ``save_notebook.text`` serialization is
    unverified. Submission remains disabled instead of guessing either detail.
    """

    name = "mcp"

    def submit(self, job_id: str, accelerator: str | None, max_runtime: int | None) -> JobRecord:
        raise AdapterUnverified(
            "Kaggle MCP adapter is not implemented: inspect tools/list and verify "
            "save_notebook/session schemas before enabling remote submission."
        )


class SaveAndRunAllController:
    """Two-step controller: read-only preflight, then one confirmed submit."""

    def __init__(
        self,
        storage: StorageEngine | None = None,
        runner: KaggleRunner | None = None,
        registry: NotebookRegistry | None = None,
        source_manager: SourceManager | None = None,
        preflight: PreflightChecker | None = None,
        adapter: KaggleAdapter | None = None,
    ) -> None:
        self.runner = runner or KaggleRunner(storage=storage)
        if storage is not None and storage is not self.runner.storage:
            raise ValueError(
                "SaveAndRunAllController and KaggleRunner must share the same StorageEngine "
                "instance for atomic run reservations."
            )
        self.storage = self.runner.storage
        self.registry = registry or NotebookRegistry(storage=self.storage)
        self.source_manager = source_manager or SourceManager()
        self.preflight = preflight or PreflightChecker(
            registry=self.registry,
            source_manager=self.source_manager,
            runner=self.runner,
            account_manager=self.runner.account_manager,
            notebook_manager=self.runner.notebook_manager,
        )
        self.adapter = adapter or CliKaggleAdapter(self.runner)
        # Recover only reservations whose process lease is no longer held. A
        # crash after push invocation remains UNKNOWN or manually fenced.
        self.recovery_report = self.recover_stale_confirmations()

    # -- step 1 ------------------------------------------------------------
    def prepare(
        self,
        notebook_ref: str,
        account_id: str | None = None,
        source_mode: str | None = None,
        accelerator: str | None = None,
        dataset_sources: list[str] | None = None,
        max_runtime: int | None = None,
        title: str | None = None,
        slug: str | None = None,
        version_label: str | None = None,
        enable_internet: bool = True,
        competition_sources: list[str] | None = None,
        kernel_sources: list[str] | None = None,
        model_sources: list[str] | None = None,
        params: dict[str, Any] | None = None,
        strip_outputs: bool = False,
        auto_download: bool = False,
    ) -> dict[str, Any]:
        """Build a read-only preflight report and single-use confirmation."""

        self.recover_stale_confirmations()

        def normalize_sources(value: Any, field_name: str) -> list[str]:
            if value is None:
                return []
            if not isinstance(value, (list, tuple)):
                raise ControllerError(f"{field_name} must be a list of strings.")
            if any(not isinstance(item, str) for item in value):
                raise ControllerError(f"{field_name} must contain only strings.")
            return [item.strip() for item in value if item.strip()]

        dataset_sources = normalize_sources(dataset_sources, "dataset_sources")
        competition_sources = normalize_sources(
            competition_sources, "competition_sources"
        )
        kernel_sources = normalize_sources(kernel_sources, "kernel_sources")
        model_sources = normalize_sources(model_sources, "model_sources")

        try:
            params = validate_params(params)
        except ValueError as exc:
            raise ControllerError(str(exc)) from exc

        if not isinstance(strip_outputs, bool):
            raise ControllerError("strip_outputs must be a boolean.")
        if not isinstance(enable_internet, bool):
            raise ControllerError("enable_internet must be a boolean.")
        if not isinstance(auto_download, bool):
            raise ControllerError("auto_download must be a boolean.")
        if version_label is not None:
            if not isinstance(version_label, str):
                raise ControllerError("version_label must be a string.")
            version_label = version_label.strip() or None
            if version_label and len(version_label) > 50:
                raise ControllerError("Version label must be 50 characters or fewer.")
            has_control_chars = version_label and any(
                ord(ch) < 32 or ord(ch) == 127 for ch in version_label
            )
            if has_control_chars:
                raise ControllerError(
                    "Version label must not contain control characters."
                )
        if auto_download:
            raise ControllerError(
                "Automatic output download is not available in this Controller flow. "
                "Disable auto_download; output selection must remain explicit."
            )

        if max_runtime is not None:
            if (
                isinstance(max_runtime, bool)
                or not isinstance(max_runtime, int)
                or not 1 <= max_runtime <= config.KAGGLE_SESSION_LIMIT_SECONDS
            ):
                raise ControllerError(
                    "max_runtime must be an integer number of seconds between "
                    f"1 and {config.KAGGLE_SESSION_LIMIT_SECONDS}."
                )

        requested_slug = slug
        if requested_slug is None and title:
            requested_slug = self.runner.notebook_manager.derive_slug(title)

        # A local notebook is a reusable Kaggle kernel identity. Launches with
        # different parameters or source snapshots create new Kaggle versions
        # on this same slug; the Job ID and version acknowledgement identify
        # each execution independently.
        variant_source_hash: str | None = None
        default_title: str | None = None
        effective_slug: str | None = None
        effective_title: str | None = None
        allow_parallel_variants = False
        try:
            resolved_entry, resolved_path = self.preflight.resolve(notebook_ref)
            selected_source = self.preflight.source_manager.choose_source(
                resolved_entry, source_mode
            )
            if selected_source == SourceMode.LOCAL_WORKSPACE and resolved_path:
                variant_source_hash = sha256_file(resolved_path)
                source_info, _ = self.runner.notebook_manager.inspect_notebook(resolved_path)
                default_title = source_info.title
                allow_parallel_variants = True
                custom_title = bool(
                    isinstance(title, str)
                    and title.strip()
                    and title.strip() != default_title
                )
                if slug is None:
                    base_title = title if custom_title else (default_title or title)
                    if base_title:
                        effective_slug = self.runner.notebook_manager.derive_slug(base_title)
                        effective_title = base_title
                        requested_slug = effective_slug
        except Exception:
            # Let the normal preflight path report source/registry errors. A
            # failed source resolution must not be hidden by slug handling.
            variant_source_hash = None
            allow_parallel_variants = False

        report = self.preflight.run(
            notebook_ref,
            account_id=account_id,
            source_mode=source_mode,
            accelerator=accelerator,
            dataset_sources=dataset_sources,
            slug=requested_slug,
            allow_parallel_variants=allow_parallel_variants,
            params=params,
        )

        if (
            variant_source_hash
            and report.source is not None
            and report.source.source_hash != variant_source_hash
        ):
            raise ControllerError(
                "The notebook changed while preflight was being prepared. "
                "Run preflight again so the kernel identity matches the confirmed source."
            )

        if report.local_path and report.source_mode != SourceMode.KAGGLE_REMOTE:
            source_info, _ = self.runner.notebook_manager.inspect_notebook(report.local_path)
            default_title = source_info.title
        else:
            default_title = (
                report.kernel_id.rsplit("/", 1)[-1]
                if report.kernel_id else "kaggle-notebook"
            )
        # The notebook title/slug remains stable across Save & Run All versions.
        if effective_slug is None:
            effective_title = title or (slug if slug else default_title)
            effective_slug = requested_slug or self.runner.notebook_manager.derive_slug(effective_title)

        options = RunOptions(
            notebook=report.local_path or "",
            account_id=report.account_id,
            title=effective_title,
            slug=effective_slug,
            version_label=version_label,
            accelerator=report.accelerator,
            enable_gpu=report.accelerator != "None",
            enable_tpu=report.accelerator.startswith("Tpu"),
            enable_internet=enable_internet,
            dataset_sources=list(report.dataset_sources),
            competition_sources=competition_sources,
            kernel_sources=kernel_sources,
            model_sources=model_sources,
            auto_download=False,
            watch=False,
            timeout=max_runtime or config.KAGGLE_SESSION_LIMIT_SECONDS,
            strip_outputs=strip_outputs,
            force=False,
            params=params,
        )

        # Reuse the Runner's notebook/parameter checks during preflight.
        # Account/quota checks are already represented by PreflightChecker;
        # only notebook and transformation checks are copied to this report.
        if report.local_path and report.source_mode != SourceMode.KAGGLE_REMOTE:
            try:
                _, notebook_data = self.runner.notebook_manager.inspect_notebook(
                    report.local_path
                )
                account = (
                    self.runner.account_manager.get_account(report.account_id)
                    if report.account_id else None
                )
                runner_checks = self.runner.preflight_check(
                    options,
                    account=account,
                    nb_data=notebook_data,
                )
            except Exception as exc:
                runner_checks = [{
                    "level": "error",
                    "code": "notebook_invalid",
                    "message": f"Notebook preflight failed: {exc}",
                }]

            relevant_codes = {
                "notebook_invalid",
                "no_code",
                "large_outputs",
                "params_invalid",
                "kernel_identity_mismatch",
                "slug_collision",
                "account_busy",
                "accelerator_hardware_unknown",
                "quota_exhausted",
                "quota_low",
                "quota_unverified",
            }
            for item in runner_checks:
                if item.get("code") not in relevant_codes:
                    continue
                report.checks.append(Check(
                    f"runner_{item.get('code', 'check')}",
                    "fail" if item.get("level") == "error" else "warn",
                    str(item.get("message", "Runner preflight check.")),
                ))

        payload: dict[str, Any] = {
            "ok": False,
            "preflight": report.to_dict(),
        }
        if not report.can_run:
            payload["error"] = "Preflight found blocking problems."
            return payload
        if report.source_mode == SourceMode.KAGGLE_REMOTE:
            payload["error"] = (
                "Remote (Kaggle URL) submission is disabled until the Kaggle MCP "
                "schema is verified. No run was created."
            )
            return payload
        if not report.source or not report.local_path:
            payload["error"] = "No verified local source snapshot is available."
            return payload

        now = datetime.now(UTC)
        record = {
            "confirmation_id": f"cfm_{uuid.uuid4().hex[:16]}",
            "token": f"kf_{secrets.token_urlsafe(24)}",
            "status": "pending",
            "notebook_id": report.notebook_id,
            "notebook_ref": notebook_ref,
            "account_id": report.account_id,
            "auto_routed": report.auto_routed,
            "kernel_id": report.kernel_id,
            "allow_parallel_versions": allow_parallel_variants,
            "source_mode": report.source_mode,
            "source_hash": report.source.source_hash,
            "local_path": report.local_path,
            "options": options.to_dict(),
            "max_runtime": max_runtime,
            "created_at": now.isoformat(),
            "expires_at": (
                now + timedelta(seconds=CONFIRMATION_TTL_SECONDS)
            ).isoformat(),
            "job_id": None,
        }
        self._save(record)
        payload.update({
            "ok": True,
            "confirmation_id": record["confirmation_id"],
            "token": record["token"],
            "expires_at": record["expires_at"],
            "requires_confirmation": True,
            "message": (
                "Review the preflight report, then confirm to submit exactly one run."
            ),
        })
        return payload

    def confirm(
        self,
        confirmation_id: str,
        token: str | None = None,
    ) -> JobRecord:
        """Submit under a per-confirmation OS lock, released automatically on crash."""
        self.recover_stale_confirmations()
        with self.storage.reservation_lock(confirmation_id, blocking=False) as acquired:
            if not acquired:
                raise ControllerError(
                    "This confirmation is already being processed by another request."
                )
            return self._confirm_locked(confirmation_id, token)

    def _confirm_locked(
        self,
        confirmation_id: str,
        token: str | None = None,
    ) -> JobRecord:
        # The same transaction validates the token, checks active jobs and
        # other in-flight reservations, and claims this confirmation. This is
        # the serialization point for different confirmation IDs targeting
        # the same notebook/kernel.
        record = self._claim_confirmation(confirmation_id, token)
        job: JobRecord | None = None
        adapter_invoked = False
        try:
            options = RunOptions.from_dict(record.get("options", {}))

            # Create and verify the immutable source snapshot BEFORE staging.
            snapshot = self.source_manager.local_snapshot(
                record["local_path"],
                run_id=confirmation_id,
            )

            if snapshot.source_hash != record.get("source_hash"):
                raise ControllerError(
                    "Local notebook changed after preflight; run preflight again."
                )

            if not snapshot.snapshot_path:
                raise ControllerError(
                    "Unable to create a verified local source snapshot."
                )

            # Staging must be created from the verified snapshot, never
            # directly from the mutable workspace notebook.
            options.notebook = snapshot.snapshot_path

            job = self.runner.submit_job(
                options,
                expected_source_hash=snapshot.source_hash,
                notebook_id=record.get("notebook_id"),
                reservation_id=confirmation_id,
            )
            job.notebook_id = record.get("notebook_id")
            job.auto_routed = bool(record.get("auto_routed", False))
            job.source_mode = record.get("source_mode", SourceMode.LOCAL_WORKSPACE)
            job.source_hash = snapshot.source_hash
            job.local_snapshot_path = snapshot.snapshot_path
            job.remote_version_before = None
            job.execution_mode = ExecutionMode.SAVE_AND_RUN_ALL
            job.confirmed_at = utc_now_iso()
            self.runner.save_job(job)

            # Persist the job id and phase BEFORE entering the adapter. A crash
            # from this point onward must be treated as potentially submitted.
            self._mark(
                record,
                "submitting",
                job_id=job.id,
                submission_phase="push_invoked",
                push_invocation_started_at=utc_now_iso(),
            )

            # From this point onward the adapter may have sent a remote request
            # before raising, so its exception must be treated as ambiguous.
            adapter_invoked = True
            job = self.adapter.submit(
                job.id,
                accelerator=record.get("options", {}).get("accelerator"),
                max_runtime=record.get("max_runtime"),
            )
            if job.submission_phase == "blocked_account_capacity":
                message = job.error_message or (
                    "The Kaggle account has no free accelerator session. "
                    "This run was not submitted; prepare a new confirmation after "
                    "a session becomes available."
                )
                self._mark(
                    record,
                    "failed",
                    job_id=job.id,
                    submission_status=JobStatus.ERROR,
                    outcome_uncertain=False,
                    error=message,
                )
                return job
        except Exception as exc:
            # Once a JobRecord exists, an adapter exception may have happened
            # after the remote CLI request was sent. Fail closed: preserve an
            # UNKNOWN job and consume this confirmation instead of allowing a
            # second confirmation to push the same kernel again.
            persisted_job = None
            try:
                persisted_job = self.runner.get_job(job.id if job else "")
            except Exception:
                persisted_job = None

            if persisted_job is not None and adapter_invoked and (
                persisted_job.status_uncertain or persisted_job.status not in _TERMINAL
            ):
                persisted_job.status = JobStatus.UNKNOWN
                persisted_job.status_uncertain = True
                persisted_job.error_message = (
                    "Submission outcome is uncertain; inspect Kaggle before retrying. "
                    f"Local error: {exc}"
                )
                persisted_job.last_log_snippet = persisted_job.error_message
                self.runner.save_job(persisted_job)
                self._mark(
                    record,
                    "consumed",
                    job_id=persisted_job.id,
                    submission_status=JobStatus.UNKNOWN,
                    outcome_uncertain=True,
                    error=str(exc),
                )
                # The caller must receive the persisted UNKNOWN record rather
                # than a generic exception: APIs can return 202 and CLI callers
                # can exit with an explicit non-retryable uncertainty result.
                return persisted_job
            elif persisted_job is not None and not adapter_invoked:
                # Local snapshot/staging/persistence failed before the adapter
                # was called. This is a definite local failure, not an UNKNOWN
                # remote push, so the target reservation can be released.
                persisted_job.status = JobStatus.ERROR
                persisted_job.status_uncertain = False
                persisted_job.error_message = f"Local submission preparation failed: {exc}"
                persisted_job.last_log_snippet = persisted_job.error_message
                self.runner.save_job(persisted_job)
                self._mark(record, "failed", job_id=persisted_job.id, error=str(exc))
            elif persisted_job is not None and adapter_invoked:
                # The adapter raised after persisting a known terminal outcome.
                # Preserve that authoritative state and consume the token.
                self._mark(
                    record,
                    "consumed",
                    job_id=persisted_job.id,
                    submission_status=persisted_job.status,
                    outcome_uncertain=False,
                    error=str(exc),
                )
                return persisted_job
            elif adapter_invoked:
                # The adapter may have reached Kaggle, but the local job record
                # could not be recovered. Never release the target reservation:
                # that would make an automatic second submission possible.
                message = (
                    "Submission outcome is uncertain and the local job record "
                    "could not be recovered. The confirmation remains reserved; "
                    "inspect Kaggle and local job storage before retrying. "
                    f"Local error: {exc}"
                )
                try:
                    self._mark(
                        record,
                        "submitting",
                        outcome_uncertain=True,
                        job_id=job.id if job else None,
                        error=str(exc),
                    )
                except Exception:
                    # The original `submitting` reservation was committed before
                    # invoking the adapter. Preserve it even if diagnostics cannot
                    # be written now.
                    pass
                raise SubmissionOutcomeUncertain(
                    confirmation_id,
                    message,
                    job_id=job.id if job else None,
                ) from exc
            else:
                self._mark(record, "failed", error=str(exc))
            raise

        self._mark(
            record,
            "consumed",
            job_id=job.id,
            submission_status=job.status,
            outcome_uncertain=bool(
                job.status_uncertain or job.status == JobStatus.UNKNOWN
            ),
        )
        return job

    def _claim_confirmation(
        self,
        confirmation_id: str,
        token: str | None = None,
    ) -> dict[str, Any]:
        """Atomically validate and claim a pending confirmation.

        The storage transaction ends before any Kaggle/network operation.
        """
        error: ControllerError | None = None
        claimed: dict[str, Any] | None = None

        with self.storage.transaction():
            doc = self.storage.load_pending_runs()
            items = doc.get("confirmations", [])

            record = next(
                (
                    item
                    for item in items
                    if item.get("confirmation_id") == confirmation_id
                ),
                None,
            )

            if record is None:
                error = ControllerError(
                    f"Confirmation '{confirmation_id}' not found."
                )
            elif record.get("status") != "pending":
                error = ControllerError(
                    f"Confirmation '{confirmation_id}' is "
                    f"'{record.get('status')}'; it cannot be reused."
                )
            elif (
                not isinstance(token, str)
                or not token.isascii()
                or not isinstance(record.get("token"), str)
                or not secrets.compare_digest(token, record["token"])
            ):
                error = ControllerError("Confirmation token is missing or does not match.")
            elif self._expired(record):
                record["status"] = "expired"
                record["updated_at"] = utc_now_iso()
                self.storage.save_pending_runs(doc)
                error = ControllerError(
                    "Confirmation expired; run preflight again."
                )
            elif record.get("source_mode") == SourceMode.KAGGLE_REMOTE:
                record["status"] = "blocked"
                record["updated_at"] = utc_now_iso()
                self.storage.save_pending_runs(doc)
                error = AdapterUnverified(
                    "Remote submission is disabled until the Kaggle MCP "
                    "schema is verified."
                )
            else:
                conflict = self._active_target_conflict(record, confirmation_id, items)
                if conflict:
                    error = ControllerError(conflict)
                else:
                    record["status"] = "submitting"
                    record["submission_phase"] = "preparing"
                    record["claimed_at"] = utc_now_iso()
                    record["updated_at"] = record["claimed_at"]
                    self.storage.save_pending_runs(doc)
                    claimed = dict(record)

        if error is not None:
            raise error

        if claimed is None:
            raise ControllerError("Failed to claim confirmation.")

        return claimed

    def recover_stale_confirmations(self) -> dict[str, int]:
        """Recover reservations whose worker no longer holds its OS lock.

        The per-confirmation lock prevents this method from interfering with a
        live confirm request. A crash in `preparing` is a definite local failure
        because the adapter is not invoked until `push_invoked` is durably saved.
        A crash after that phase is ambiguous: an existing queued job becomes
        UNKNOWN, and a missing job record keeps the reservation fenced.
        """
        snapshot = self.storage.load_pending_runs()
        candidates = [
            str(item.get("confirmation_id"))
            for item in snapshot.get("confirmations", [])
            if item.get("status") == "submitting" and item.get("confirmation_id")
        ]
        counts = {
            "skipped_active": 0,
            "recovered_preparing": 0,
            "recovered_push": 0,
            "orphaned": 0,
        }

        for confirmation_id in candidates:
            with self.storage.reservation_lock(
                confirmation_id, blocking=False
            ) as acquired:
                if not acquired:
                    counts["skipped_active"] += 1
                    continue

                with self.storage.transaction():
                    pending_doc = self.storage.load_pending_runs()
                    confirmations = pending_doc.get("confirmations", [])
                    record = next(
                        (
                            item for item in confirmations
                            if item.get("confirmation_id") == confirmation_id
                        ),
                        None,
                    )
                    if not record or record.get("status") != "submitting":
                        continue

                    # Older records lack this field. Treat them as possibly
                    # pushed; never release them based on age alone.
                    phase = record.get("submission_phase") or "push_invoked"
                    jobs_doc = self.storage.load_jobs_strict()
                    jobs = jobs_doc["jobs"]
                    job = None

                    job_id = record.get("job_id")
                    if job_id:
                        raw_job = next(
                            (item for item in jobs if item.get("id") == job_id),
                            None,
                        )
                        if raw_job is not None:
                            job = JobRecord.from_dict(raw_job)

                    # The process may die after submit_job persisted one or more
                    # local QUEUED records but before controller wrote job_id to
                    # the confirmation. In `preparing`, none can have been pushed,
                    # so every matching non-terminal local record is safe to fail.
                    preparation_jobs: list[JobRecord] = []
                    if phase == "preparing":
                        claimed_at = str(record.get("claimed_at") or "")
                        for raw_job in jobs:
                            candidate = JobRecord.from_dict(raw_job)
                            same_target = self._same_target(
                                record,
                                {
                                    "notebook_id": candidate.notebook_id,
                                    "kernel_id": candidate.kernel_id,
                                },
                            )
                            is_newer = bool(
                                claimed_at and candidate.created_at
                                and candidate.created_at >= claimed_at
                            )
                            if same_target and is_newer:
                                preparation_jobs.append(candidate)

                        if job is not None and all(
                            candidate.id != job.id for candidate in preparation_jobs
                        ):
                            preparation_jobs.append(job)

                    if phase == "preparing":
                        # No Kaggle adapter call can have started in this phase.
                        updated_job_ids: list[str] = []
                        for candidate in preparation_jobs:
                            if candidate.status in _TERMINAL:
                                continue
                            candidate.status = JobStatus.ERROR
                            candidate.status_uncertain = False
                            candidate.completed_at = utc_now_iso()
                            candidate.error_message = (
                                "Recovered after process crash before Kaggle "
                                "submission; the adapter was not invoked."
                            )
                            candidate.last_log_snippet = candidate.error_message
                            for index, raw_job in enumerate(jobs):
                                if raw_job.get("id") == candidate.id:
                                    jobs[index] = candidate.to_dict()
                                    updated_job_ids.append(candidate.id)
                                    break
                        if updated_job_ids:
                            jobs_doc["jobs"] = jobs
                            self.storage.save_jobs(jobs_doc)

                        recovered_job_id = (
                            job.id if job is not None
                            else updated_job_ids[0] if len(updated_job_ids) == 1
                            else None
                        )
                        record.update({
                            "status": "failed",
                            "job_id": recovered_job_id,
                            "recovered_job_ids": updated_job_ids,
                            "submission_phase": "recovered_before_push",
                            "recovered_at": utc_now_iso(),
                            "recovery_required": False,
                            "error": (
                                "The previous controller process stopped before "
                                "invoking the Kaggle adapter. No remote push was sent."
                            ),
                            "updated_at": utc_now_iso(),
                        })
                        self.storage.save_pending_runs(pending_doc)
                        counts["recovered_preparing"] += 1
                        continue

                    if phase == "push_invoked":
                        if job is None:
                            # The result cannot be proved locally. Keep blocking.
                            record.update({
                                "recovery_required": True,
                                "recovered_at": utc_now_iso(),
                                "error": (
                                    "The submit worker stopped after push invocation "
                                    "began, but the local job record is missing. "
                                    "Inspect Kaggle before manually resolving this reservation."
                                ),
                                "updated_at": utc_now_iso(),
                            })
                            self.storage.save_pending_runs(pending_doc)
                            counts["orphaned"] += 1
                            continue

                        if job.status in (
                            JobStatus.SUBMITTED, JobStatus.STAGING, JobStatus.QUEUED
                        ):
                            job.status = JobStatus.UNKNOWN
                            job.status_uncertain = True
                            job.error_message = (
                                "Recovered after the submit process stopped while the "
                                "Kaggle push outcome was not durably recorded. Inspect "
                                "Kaggle before retrying."
                            )
                            job.last_log_snippet = job.error_message
                            for index, raw_job in enumerate(jobs):
                                if raw_job.get("id") == job.id:
                                    jobs[index] = job.to_dict()
                                    jobs_doc["jobs"] = jobs
                                    self.storage.save_jobs(jobs_doc)
                                    break

                        uncertain = bool(
                            job.status_uncertain or job.status == JobStatus.UNKNOWN
                        )
                        record.update({
                            "status": "consumed",
                            "job_id": job.id,
                            "submission_status": job.status,
                            "outcome_uncertain": uncertain,
                            "submission_phase": "recovered_after_push",
                            "recovered_at": utc_now_iso(),
                            "recovery_required": False,
                            "updated_at": utc_now_iso(),
                        })
                        self.storage.save_pending_runs(pending_doc)
                        counts["recovered_push"] += 1
                        continue

                    # Unknown phases are fail-closed and require an operator.
                    record.update({
                        "recovery_required": True,
                        "recovered_at": utc_now_iso(),
                        "error": (
                            f"Unrecognized submission phase '{phase}'. "
                            "Manual reconciliation is required; reservation retained."
                        ),
                        "updated_at": utc_now_iso(),
                    })
                    self.storage.save_pending_runs(pending_doc)
                    counts["orphaned"] += 1

        return counts

    # -- records -----------------------------------------------------------
    def get(self, confirmation_id: str) -> dict[str, Any] | None:
        doc = self.storage.load_pending_runs()
        for item in doc.get("confirmations", []):
            if item.get("confirmation_id") == confirmation_id:
                return item
        return None

    def list(self) -> list[dict[str, Any]]:
        return list(self.storage.load_pending_runs().get("confirmations", []))

    def reconcile_not_submitted(
        self,
        confirmation_id: str,
        *,
        acknowledgement: str,
        note: str,
    ) -> dict[str, Any]:
        """Release a reservation after a verified no-submission outcome.

        Supports the original orphan-recovery flow and one narrow legacy case:
        a consumed confirmation whose linked UNKNOWN job contains the exact
        Kaggle SaveKernel HTTP 400 title/slug rejection response.

        This method never queries Kaggle and never makes a new submission.
        """
        if acknowledgement != NOT_SUBMITTED_ACKNOWLEDGEMENT:
            raise ControllerError(
                "Manual reconciliation requires the exact no-run acknowledgement."
            )
        if not isinstance(note, str):
            raise ControllerError("A reconciliation note must be text.")
        clean_note = note.strip()
        if len(clean_note) < 8 or len(clean_note) > 500:
            raise ControllerError(
                "A reconciliation note of 8 to 500 characters is required."
            )

        with self.storage.reservation_lock(
            confirmation_id, blocking=False
        ) as acquired:
            if not acquired:
                raise ControllerError(
                    "This confirmation still has a live worker. Reconciliation is blocked."
                )

            with self.storage.transaction():
                pending_doc = self.storage.load_pending_runs()
                confirmations = pending_doc.get("confirmations", [])
                record = next(
                    (
                        item for item in confirmations
                        if item.get("confirmation_id") == confirmation_id
                    ),
                    None,
                )
                if record is None:
                    raise ControllerError(
                        f"Confirmation '{confirmation_id}' not found."
                    )

                legacy_recovery = (
                    record.get("status") == "submitting"
                    and record.get("recovery_required") is True
                )
                consumed_candidate = (
                    record.get("status") == "consumed"
                    and record.get("outcome_uncertain") is True
                    and record.get("submission_phase") == "push_invoked"
                )
                if not legacy_recovery and not consumed_candidate:
                    raise ControllerError(
                        "Only a submitting confirmation marked recovery_required "
                        "or a consumed confirmation with a verifiable SaveKernel "
                        "HTTP 400 rejection can be manually reconciled."
                    )

                jobs_doc = self.storage.load_jobs_strict()
                jobs = list(jobs_doc.get("jobs", []))
                rejected_job = None
                rejected_job_index = None

                if consumed_candidate:
                    linked_job_id = record.get("job_id")
                    if not isinstance(linked_job_id, str) or not linked_job_id:
                        raise ControllerError(
                            "Consumed confirmation has no linked local job."
                        )

                    rejected_job_index = next(
                        (
                            index for index, raw in enumerate(jobs)
                            if raw.get("id") == linked_job_id
                        ),
                        None,
                    )
                    if rejected_job_index is None:
                        raise ControllerError(
                            "The linked local job is missing; rejection evidence "
                            "cannot be verified."
                        )

                    rejected_job = JobRecord.from_dict(
                        jobs[rejected_job_index]
                    )
                    log_text = rejected_job.last_log_snippet or ""
                    log_lower = log_text.casefold()

                    exact_rejection_evidence = (
                        "400 client error: bad request" in log_lower
                        and (
                            "api.kaggle.com/v1/kernels.kernelsapiservice/savekernel"
                            in log_lower
                        )
                        and "title does not resolve to the specified id" in log_lower
                    )
                    expected_job_state = (
                        (
                            rejected_job.status == "UNKNOWN"
                            and rejected_job.status_uncertain is True
                            and rejected_job.submission_phase == "outcome_unknown"
                        )
                        or (
                            rejected_job.status == "ERROR"
                            and rejected_job.status_uncertain is False
                            and rejected_job.submission_phase == "rejected"
                        )
                    )
                    same_target = self._same_target(
                        record,
                        {
                            "notebook_id": rejected_job.notebook_id,
                            "kernel_id": rejected_job.kernel_id,
                        },
                    )
                    same_account = (
                        not record.get("account_id")
                        or rejected_job.account_id == record.get("account_id")
                    )

                    if not (
                        rejected_job.id == linked_job_id
                        and rejected_job.reservation_id == confirmation_id
                        and same_target
                        and same_account
                        and expected_job_state
                        and rejected_job.push_invoked_at is not None
                        and rejected_job.exit_code not in (None, 0)
                        and rejected_job.remote_version_after is None
                        and rejected_job.remote_version_source is None
                        and exact_rejection_evidence
                    ):
                        raise ControllerError(
                            "The linked job does not contain the exact, verifiable "
                            "Kaggle SaveKernel HTTP 400 title/slug rejection evidence. "
                            "The uncertain outcome remains fenced."
                        )

                    # Normalize the old misclassified UNKNOWN job to a definite
                    # rejection. Preserve the original Kaggle response in the log.
                    rejected_job.status = "ERROR"
                    rejected_job.status_uncertain = False
                    rejected_job.submission_phase = "rejected"
                    rejected_job.completed_at = utc_now_iso()
                    rejected_job.error_message = (
                        "Kaggle explicitly rejected SaveKernel with HTTP 400: "
                        "the notebook title does not resolve to the specified "
                        "kernel id. Correct the title/slug before a new preflight."
                    )
                    jobs[rejected_job_index] = rejected_job.to_dict()

                # A different active/uncertain job for this target remains a
                # separate fence, even when the linked job has rejection proof.
                for raw_job in jobs:
                    if (
                        rejected_job is not None
                        and raw_job.get("id") == rejected_job.id
                    ):
                        continue

                    job = JobRecord.from_dict(raw_job)
                    identity = {
                        "notebook_id": job.notebook_id,
                        "kernel_id": job.kernel_id,
                    }
                    if (
                        self._job_is_active(job)
                        and self._same_target(record, identity)
                    ):
                        raise ControllerError(
                            f"Local job '{job.id}' is {job.status} for this target; "
                            "resolve that job before releasing the reservation."
                        )

                resolved_at = utc_now_iso()

                if rejected_job is not None:
                    jobs_doc["jobs"] = jobs
                    self.storage.save_jobs(jobs_doc)

                method = (
                    "kaggle_save_kernel_http_400_evidence"
                    if rejected_job is not None
                    else "operator_attestation"
                )
                manual_reconciliation = {
                    "resolution": "not_submitted",
                    "method": method,
                    "acknowledgement": NOT_SUBMITTED_ACKNOWLEDGEMENT,
                    "note": clean_note,
                    "resolved_at": resolved_at,
                }
                if rejected_job is not None:
                    manual_reconciliation["job_id"] = rejected_job.id
                    manual_reconciliation["evidence"] = (
                        "HTTP 400 from Kaggle KernelsApiService/SaveKernel; "
                        "title does not resolve to the specified id."
                    )

                record.update({
                    "status": "reconciled_not_submitted",
                    "recovery_required": False,
                    "outcome_uncertain": False,
                    "submission_phase": "manually_reconciled_not_submitted",
                    "manual_reconciliation": manual_reconciliation,
                    "updated_at": resolved_at,
                })
                self.storage.save_pending_runs(pending_doc)
                return dict(record)

    def reconcile_submitted(
        self,
        confirmation_id: str,
        *,
        acknowledgement: str,
        remote_version_id: str,
        observed_status: str,
        note: str,
    ) -> JobRecord:
        """Attach an operator-verified Kaggle version to an ambiguous local job.

        This is an attestation workflow, not an automatic Kaggle lookup. The
        exact remote version and its observed state must be inspected by the
        operator on the matching ``kernel_id`` page. After attachment, Kaggle
        CLI status/log/output commands can use the exact numeric version
        selector; stop/delete remains disabled because deletion is kernel-wide.
        """
        if acknowledgement != SUBMITTED_ACKNOWLEDGEMENT:
            raise ControllerError(
                "Manual submitted reconciliation requires the exact version acknowledgement."
            )
        if not isinstance(remote_version_id, str) or not re.fullmatch(
            r"[1-9][0-9]{0,31}", remote_version_id
        ):
            raise ControllerError("remote_version_id must be the numeric Kaggle version ID.")
        if (
            not isinstance(observed_status, str)
            or observed_status not in _RECONCILED_REMOTE_STATUSES
        ):
            raise ControllerError(
                "observed_status must be SUBMITTED, QUEUED, RUNNING, COMPLETE, ERROR, or CANCELLED."
            )
        if not isinstance(note, str):
            raise ControllerError("A reconciliation note must be text.")
        clean_note = note.strip()
        if len(clean_note) < 8 or len(clean_note) > 500:
            raise ControllerError(
                "A reconciliation note of 8 to 500 characters is required."
            )

        with self.storage.reservation_lock(
            confirmation_id, blocking=False
        ) as acquired:
            if not acquired:
                raise ControllerError(
                    "This confirmation still has a live worker. Reconciliation is blocked."
                )

            with self.storage.transaction():
                pending_doc = self.storage.load_pending_runs()
                confirmations = pending_doc.get("confirmations", [])
                record = next(
                    (
                        item for item in confirmations
                        if item.get("confirmation_id") == confirmation_id
                    ),
                    None,
                )
                if record is None:
                    raise ControllerError(
                        f"Confirmation '{confirmation_id}' not found."
                    )

                record_status = record.get("status")
                first_attestation = (
                    record_status == "consumed"
                    and record.get("outcome_uncertain") is True
                ) or (
                    record_status == "submitting"
                    and record.get("recovery_required") is True
                )
                repeated_attestation = record_status == "reconciled_submitted"
                if not first_attestation and not repeated_attestation:
                    raise ControllerError(
                        "Only an uncertain, consumed/submitting confirmation or an "
                        "already reconciled submitted confirmation can be resolved."
                    )

                job_id = record.get("job_id")
                if not isinstance(job_id, str) or not job_id:
                    raise ControllerError(
                        "No local job ID is attached to this confirmation. Keep the target "
                        "blocked; an orphaned submission cannot be attached automatically."
                    )

                jobs_doc = self.storage.load_jobs_strict()
                jobs = jobs_doc.get("jobs", [])
                job_index = next(
                    (index for index, item in enumerate(jobs) if item.get("id") == job_id),
                    None,
                )
                if job_index is None:
                    raise ControllerError(
                        "The local job record is missing. Keep the reservation blocked and "
                        "restore or inspect job storage before reconciliation."
                    )

                job = JobRecord.from_dict(jobs[job_index])
                if (
                    job.reservation_id != confirmation_id
                    or job.kernel_id != record.get("kernel_id")
                    or job.account_id != record.get("account_id")
                    or job.notebook_id != record.get("notebook_id")
                ):
                    raise ControllerError(
                        "The local job target or reservation does not match this confirmation."
                    )

                if first_attestation:
                    if job.status != JobStatus.UNKNOWN or not job.status_uncertain:
                        raise ControllerError(
                            "The linked local job is not in an uncertain UNKNOWN state."
                        )
                elif job.remote_version_source != "operator_attestation":
                    # The confirmation is written before the job document. If
                    # the process stopped between those two atomic writes, the
                    # same version may safely finish the interrupted update.
                    partial_write_recovery = (
                        job.status == JobStatus.UNKNOWN
                        and job.status_uncertain
                        and record.get("remote_version_id") == remote_version_id
                    )
                    if not partial_write_recovery:
                        raise ControllerError(
                            "The linked job does not have an operator-attested Kaggle version."
                        )

                if (
                    repeated_attestation
                    and record.get("remote_version_id") != remote_version_id
                ):
                    raise ControllerError(
                        "A different remote version is already attached to this confirmation; "
                        "the version ID cannot be replaced."
                    )

                previous_version = job.remote_version_after
                if previous_version and previous_version != remote_version_id:
                    raise ControllerError(
                        "A different remote version is already attached to this job; "
                        "the version ID cannot be replaced."
                    )

                if job.status in _TERMINAL and job.status != observed_status:
                    raise ControllerError(
                        f"A terminal job state ({job.status}) cannot be changed to {observed_status}."
                    )

                for index, raw in enumerate(jobs):
                    if index == job_index:
                        continue
                    other = JobRecord.from_dict(raw)
                    same_target = (
                        other.account_id == job.account_id
                        and other.kernel_id.casefold() == job.kernel_id.casefold()
                    )
                    if (
                        same_target
                        and self._job_is_active(other)
                        and not self._has_distinct_pinned_version(other, remote_version_id)
                    ):
                        raise ControllerError(
                            f"Another local job '{other.id}' is {other.status} for the same "
                            "account/kernel without a distinct verified version identity. "
                            "Resolve that job before attaching this remote version."
                        )
                    if same_target and other.remote_version_after == remote_version_id:
                        raise ControllerError(
                            f"Remote version {remote_version_id} is already attached to job '{other.id}'."
                        )

                now = utc_now_iso()
                attestation = {
                    "resolution": "submitted",
                    "method": "operator_attestation",
                    "acknowledgement": SUBMITTED_ACKNOWLEDGEMENT,
                    "kernel_id": job.kernel_id,
                    "remote_version_id": remote_version_id,
                    "observed_status": observed_status,
                    "note": clean_note,
                    "resolved_at": now,
                }
                history = record.get("manual_reconciliation_history")
                if not isinstance(history, list):
                    history = []
                history = [*history, attestation]

                job.remote_version_after = remote_version_id
                job.remote_version_source = "operator_attestation"
                job.status = observed_status
                job.status_uncertain = False
                job.submission_phase = "operator_reconciled_submitted"
                job.last_checked_at = now
                job.last_log_snippet = (
                    f"Operator verified Kaggle version {remote_version_id} "
                    f"for {job.kernel_id} as {observed_status}. {clean_note}"
                )
                if observed_status == JobStatus.ERROR:
                    job.error_message = job.last_log_snippet
                else:
                    job.error_message = None
                if observed_status in _TERMINAL and not job.completed_at:
                    job.completed_at = now

                record.update({
                    "status": "reconciled_submitted",
                    "recovery_required": False,
                    "outcome_uncertain": False,
                    "submission_status": observed_status,
                    "submission_phase": "operator_reconciled_submitted",
                    "remote_version_id": remote_version_id,
                    "manual_reconciliation": attestation,
                    "manual_reconciliation_history": history,
                    "updated_at": now,
                })

                # Persist the confirmation fence first. If the process stops
                # before the job write, retrying this same attestation can finish
                # the job update; the job remains UNKNOWN and continues fencing
                # the target in the meantime.
                self.storage.save_pending_runs(pending_doc)
                jobs[job_index] = job.to_dict()
                jobs_doc["jobs"] = jobs
                self.storage.save_jobs(jobs_doc)
                return job

    def reconcile_acknowledged_status(
        self,
        confirmation_id: str,
        *,
        acknowledgement: str,
        remote_version_id: str,
        observed_status: str,
        note: str,
    ) -> JobRecord:
        """Record an operator-observed status for an already push-acknowledged version.

        This is intentionally distinct from ``reconcile_submitted``: the
        submission and exact version are already known from Kaggle's push
        acknowledgement. Only the later status poll is uncertain. The
        acknowledged version is immutable and its ``push_ack`` provenance is
        preserved.
        """
        if acknowledgement != SUBMITTED_ACKNOWLEDGEMENT:
            raise ControllerError(
                "Status verification requires the exact Kaggle version acknowledgement."
            )
        if not isinstance(remote_version_id, str) or not re.fullmatch(
            r"[1-9][0-9]{0,31}", remote_version_id
        ):
            raise ControllerError("remote_version_id must be the numeric Kaggle version ID.")
        if (
            not isinstance(observed_status, str)
            or observed_status not in _RECONCILED_REMOTE_STATUSES
        ):
            raise ControllerError(
                "observed_status must be SUBMITTED, QUEUED, RUNNING, COMPLETE, ERROR, or CANCELLED."
            )
        if not isinstance(note, str):
            raise ControllerError("A reconciliation note must be text.")
        clean_note = note.strip()
        if len(clean_note) < 8 or len(clean_note) > 500:
            raise ControllerError(
                "A reconciliation note of 8 to 500 characters is required."
            )

        with self.storage.reservation_lock(
            confirmation_id, blocking=False
        ) as acquired:
            if not acquired:
                raise ControllerError(
                    "This confirmation still has a live worker. Reconciliation is blocked."
                )

            with self.storage.transaction():
                pending_doc = self.storage.load_pending_runs()
                confirmations = pending_doc.get("confirmations", [])
                record = next(
                    (
                        item for item in confirmations
                        if item.get("confirmation_id") == confirmation_id
                    ),
                    None,
                )
                if record is None:
                    raise ControllerError(
                        f"Confirmation '{confirmation_id}' not found."
                    )
                if not (
                    record.get("status") == "consumed"
                    and record.get("outcome_uncertain") is False
                ):
                    raise ControllerError(
                        "Status verification is only available for a consumed confirmation "
                        "whose push outcome was already acknowledged."
                    )

                job_id = record.get("job_id")
                if not isinstance(job_id, str) or not job_id:
                    raise ControllerError(
                        "No local job ID is attached to this confirmation."
                    )

                jobs_doc = self.storage.load_jobs_strict()
                jobs = jobs_doc.get("jobs", [])
                job_index = next(
                    (index for index, item in enumerate(jobs) if item.get("id") == job_id),
                    None,
                )
                if job_index is None:
                    raise ControllerError("The linked local job record is missing.")

                job = JobRecord.from_dict(jobs[job_index])
                if (
                    job.reservation_id != confirmation_id
                    or job.kernel_id != record.get("kernel_id")
                    or job.account_id != record.get("account_id")
                    or job.notebook_id != record.get("notebook_id")
                ):
                    raise ControllerError(
                        "The local job target or reservation does not match this confirmation."
                    )
                unresolved_unknown = (
                    job.status == JobStatus.UNKNOWN
                    and job.status_uncertain is True
                )
                stale_same_version_observation = (
                    job.status_uncertain is True
                    and job.status in _RECONCILED_REMOTE_STATUSES
                    and job.status_observed_source in {
                        "operator", "mcp", "kaggle_cli_guarded", "kaggle_cli_pinned"
                    }
                    and str(job.status_observed_version or "") == remote_version_id
                )
                if not (
                    (unresolved_unknown or stale_same_version_observation)
                    and job.submission_phase == "acknowledged"
                    and job.remote_version_source == "push_ack"
                    and str(job.remote_version_after or "") == remote_version_id
                ):
                    raise ControllerError(
                        "The linked job is not an unresolved or stale status for the same "
                        "push-acknowledged Kaggle version."
                    )

                for index, raw in enumerate(jobs):
                    if index == job_index:
                        continue
                    other = JobRecord.from_dict(raw)
                    same_target = (
                        other.account_id == job.account_id
                        and other.kernel_id.casefold() == job.kernel_id.casefold()
                    )
                    if (
                        same_target
                        and self._job_is_active(other)
                        and not self._has_distinct_pinned_version(other, remote_version_id)
                    ):
                        raise ControllerError(
                            f"Another local job '{other.id}' is {other.status} for the same "
                            "account/kernel without a distinct verified version identity. "
                            "Resolve that job before verifying this version's status."
                        )
                    if same_target and other.remote_version_after == remote_version_id:
                        raise ControllerError(
                            f"Remote version {remote_version_id} is already attached to job '{other.id}'."
                        )

                now = utc_now_iso()
                attestation = {
                    "resolution": "acknowledged_status",
                    "method": "operator_status_observation",
                    "acknowledgement": SUBMITTED_ACKNOWLEDGEMENT,
                    "kernel_id": job.kernel_id,
                    "remote_version_id": remote_version_id,
                    "observed_status": observed_status,
                    "note": clean_note,
                    "resolved_at": now,
                }
                history = record.get("status_reconciliation_history")
                if not isinstance(history, list):
                    history = []
                history = [*history, attestation]

                job.status = observed_status
                job.status_uncertain = False
                job.last_checked_at = now
                job.status_observed_at = now
                job.status_observed_source = "operator"
                job.status_observed_version = remote_version_id
                job.status_poll_error = None
                job.status_poll_failures = 0
                job.status_poll_next_at = None
                if observed_status == JobStatus.ERROR:
                    job.error_message = (
                        f"Operator verified Kaggle version {remote_version_id} as ERROR. "
                        f"{clean_note}"
                    )
                else:
                    job.error_message = None
                if observed_status == JobStatus.QUEUED and not job.queued_at:
                    job.queued_at = now
                if observed_status == JobStatus.RUNNING and not job.started_at:
                    job.started_at = now
                if observed_status in _TERMINAL and not job.completed_at:
                    job.completed_at = now

                record.update({
                    "last_observed_status": observed_status,
                    "status_reconciliation": attestation,
                    "status_reconciliation_history": history,
                    "updated_at": now,
                })

                # Keep the consumed confirmation and push-ack version provenance
                # unchanged. Job status controls active-session accounting: a
                # terminal observation releases this job's active accelerator
                # slot, while SUBMITTED/QUEUED/RUNNING continues to reserve one.
                # The single-use confirmation itself is never reset or reused.
                self.storage.save_pending_runs(pending_doc)
                jobs[job_index] = job.to_dict()
                jobs_doc["jobs"] = jobs
                self.storage.save_jobs(jobs_doc)
                return job

    def recovery_required(self) -> list[dict[str, Any]]:
        """Return redacted-by-caller recovery records without confirmation tokens."""
        records = []
        for record in self.list():
            if record.get("recovery_required") or record.get("outcome_uncertain") is True:
                safe = dict(record)
                safe.pop("token", None)
                records.append(safe)
        records.sort(
            key=lambda item: str(
                item.get("recovered_at") or item.get("updated_at") or ""
            )
        )
        return records

    def cancel(self, confirmation_id: str) -> bool:
        """Atomically cancel a pending confirmation."""
        with self.storage.transaction():
            doc = self.storage.load_pending_runs()
            items = doc.get("confirmations", [])

            record = next(
                (
                    item
                    for item in items
                    if item.get("confirmation_id") == confirmation_id
                ),
                None,
            )

            if not record or record.get("status") != "pending":
                return False

            record["status"] = "cancelled"
            record["updated_at"] = utc_now_iso()
            self.storage.save_pending_runs(doc)

        return True

    @staticmethod
    def _same_target(left: dict[str, Any], right: dict[str, Any]) -> bool:
        left_kernel = str(left.get("kernel_id") or "").strip()
        right_kernel = str(right.get("kernel_id") or "").strip()
        if left_kernel and right_kernel:
            return left_kernel == right_kernel
        # Older records without a kernel id retain a fail-closed notebook fence.
        notebook_id = left.get("notebook_id")
        return bool(notebook_id and notebook_id == right.get("notebook_id"))

    @staticmethod
    def _has_distinct_pinned_version(job: JobRecord, version_id: str) -> bool:
        """Whether another active record is independently tied to a different Kaggle version."""
        other_version = str(job.remote_version_after or "").strip()
        is_pinned = has_acknowledged_kernel_version(job) or (
            job.remote_version_source == "operator_attestation"
            and other_version.isascii()
            and other_version.isdigit()
            and int(other_version or "0") > 0
        )
        return bool(is_pinned and other_version != str(version_id))

    @staticmethod
    def _job_is_active(job: JobRecord) -> bool:
        return job.status in _ACTIVE or (
            job.status_uncertain and job.status not in _TERMINAL
        )

    def _active_target_conflict(
        self,
        record: dict[str, Any],
        confirmation_id: str,
        confirmations: list[dict[str, Any]],
    ) -> str | None:
        # Read jobs directly while holding the storage transaction. Calling
        # runner.list_jobs() here would invert the runner/storage lock order.
        jobs_doc = self.storage.load_jobs_strict()
        job_records = [
            JobRecord.from_dict(raw_job) for raw_job in jobs_doc.get("jobs", [])
        ]
        for job in job_records:
            if self.runner._superseded(job, jobs=job_records):
                continue
            job_identity = {
                "notebook_id": job.notebook_id,
                "kernel_id": job.kernel_id,
            }
            same_target = self._same_target(record, job_identity)
            parallel_version = bool(
                record.get("allow_parallel_versions")
                and record.get("notebook_id")
                and job.notebook_id == record.get("notebook_id")
                and str(job.kernel_id or "").casefold()
                    == str(record.get("kernel_id") or "").casefold()
                and has_acknowledged_kernel_version(job)
            )
            if self._job_is_active(job) and same_target and not parallel_version:
                return (
                    f"Job '{job.id}' is {job.status}"
                    f"{' (uncertain)' if job.status_uncertain else ''} for this "
                    "notebook/kernel without a safe version acknowledgement. "
                    "Inspect Kaggle before starting another run."
                )

        for other in confirmations:
            if other.get("confirmation_id") == confirmation_id:
                continue
            if other.get("status") != "submitting":
                continue
            if self._same_target(record, other):
                return (
                    f"Confirmation '{other.get('confirmation_id')}' is already "
                    "submitting for this notebook/kernel. Wait for it to resolve; "
                    "do not start another run."
                )
        return None

    def _save(self, record: dict[str, Any]) -> None:
        with self.storage.transaction():
            doc = self.storage.load_pending_runs()
            items = doc.get("confirmations", [])
            for idx, item in enumerate(items):
                if item.get("confirmation_id") == record["confirmation_id"]:
                    items[idx] = record
                    break
            else:
                items.append(record)
            if len(items) > 200:
                submitting = [item for item in items if item.get("status") == "submitting"]
                submitting_ids = {item.get("confirmation_id") for item in submitting}
                ordinary = [
                    item for item in items
                    if item.get("confirmation_id") not in submitting_ids
                ]
                slots = max(0, 200 - len(submitting))
                recent = ordinary[-slots:] if slots else []
                doc["confirmations"] = recent + submitting
            else:
                doc["confirmations"] = items
            self.storage.save_pending_runs(doc)

    def _mark(self, record: dict[str, Any], status: str, **extra: Any) -> None:
        record["status"] = status
        record.update(extra)
        record["updated_at"] = utc_now_iso()
        self._save(record)

    @staticmethod
    def _expired(record: dict[str, Any]) -> bool:
        try:
            return datetime.fromisoformat(record["expires_at"]) < datetime.now(UTC)
        except (KeyError, ValueError):
            return True

def default_controller(
    storage: StorageEngine | None = None,
    runner: KaggleRunner | None = None,
) -> SaveAndRunAllController:
    """Convenience factory used by CLI/API wiring."""
    runner = runner or KaggleRunner(storage=storage)
    return SaveAndRunAllController(storage=storage or runner.storage, runner=runner)


__all__ = [
    "AdapterUnverified",
    "CliKaggleAdapter",
    "ControllerError",
    "KaggleAdapter",
    "McpKaggleAdapter",
    "SaveAndRunAllController",
    "SubmissionOutcomeUncertain",
    "default_controller",
]
