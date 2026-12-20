"""Safe, exact-version restart handling for Kaggle QUEUED notebook sessions.

Restart never uses ``kaggle kernels delete``. It requests cancellation of the
exact push-acknowledged version through Kaggle MCP, waits for Kaggle's explicit
``CANCEL_ACKNOWLEDGED`` status, and only then creates a normal queue item for
the same account and notebook slug. The normal scheduler remains responsible
for account-wide accelerator admission and submission.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timedelta, UTC
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .models import JobRecord, JobStatus, QueueItem, RunOptions, has_acknowledged_kernel_version, utc_now_iso
from .scheduler import JobQueue

AUTO_RESTART_AFTER = timedelta(minutes=10)
MAX_AUTO_RESTARTS = 3
CANCEL_ACK_TIMEOUT = timedelta(minutes=3)
# If the exact latest version is still QUEUED after a cancellation request was
# left unconfirmed, wait before issuing another cancellation request. Retries
# are bounded and only automatic for restart requests that were auto-initiated.
CANCEL_UNCONFIRMED_RETRY_AFTER = timedelta(minutes=10)
MAX_CANCEL_REQUEST_ATTEMPTS = 3  # initial request plus at most two retries
AUTO_RESTART_SETTINGS_FILE = "restart_settings.json"
AUTO_RESTART_ENABLED_AT_KEY = "auto_restart_enabled_at"
_RESTARTABLE_REMOTE_STATUSES = {"QUEUED", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}
_CLI_STATUS_PATTERN = re.compile(
    r'status\s+"(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', re.IGNORECASE
)
_CLI_STATUS_MAP = {
    "QUEUED": JobStatus.QUEUED,
    "CANCEL_REQUESTED": JobStatus.QUEUED,
    "CANCEL_ACKNOWLEDGED": JobStatus.CANCELLED,
    "RUNNING": JobStatus.RUNNING,
    "COMPLETE": JobStatus.COMPLETE,
    "ERROR": JobStatus.ERROR,
    "CANCELLED": JobStatus.CANCELLED,
}


def _has_durable_push_ack(job: JobRecord) -> bool:
    """Validate the persisted push acknowledgement without trusting local status."""
    version = str(job.remote_version_after or "").strip()
    return bool(
        job.submission_phase == "acknowledged"
        and job.remote_version_source == "push_ack"
        and version.isascii()
        and version.isdigit()
        and int(version) > 0
)


class RestartError(RuntimeError):
    """A requested queued-session restart cannot be performed safely."""


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _submission_started_at(job: JobRecord) -> datetime | None:
    """Return when KaggleFleet actually submitted this job to Kaggle.

    ``submitted_at`` is written after ``kernels push`` is acknowledged. It is
    shared by direct CLI launches and submissions dispatched by ``kfleet
    serve`` / the background worker. ``push_invoked_at`` is a conservative
    fallback for older or recovered records that have a durable push marker
    but no persisted acknowledgement timestamp. Do not use ``queued_at``:
    that field is only the first later poll that observed Kaggle's QUEUED state
    and would make the ten-minute timer depend on worker polling frequency.
    """
    return _parse_time(job.submitted_at) or _parse_time(job.push_invoked_at)


class QueuedJobRestarter:
    """Coordinate exact Kaggle session cancellation and normal queue resubmission.

    ``session_controllers`` is keyed by KaggleFleet account ID. Each value must
    expose ``get_notebook_info(owner, slug)``, ``get_status_for_version`` and
    ``cancel_session_for_version(owner, slug, version)``. A controller must also
    explicitly set ``supports_exact_session_cancellation = True``. The public
    Kaggle MCP adapter leaves this false because it cannot resolve a notebook
    version to the distinct ``kernelSessionId`` required by cancellation. Live
    status comes from that account's Kaggle CLI, guarded by MCP current-version
    checks before and after each read. No CLI delete fallback exists.
    """

    def __init__(
        self,
        runner: Any,
        *,
        queue: JobQueue | None = None,
        session_controllers: Mapping[str, Any] | None = None,
    ) -> None:
        self.runner = runner
        self.storage = runner.storage
        self.queue = queue or JobQueue(runner)
        self.session_controllers = {
            str(key).strip(): value
            for key, value in (session_controllers or {}).items()
            if str(key).strip() and value is not None
        }
        # Persist a one-time activation cutoff. Jobs submitted before this
        # feature was activated remain manual-only, even across service restarts.
        self.auto_restart_enabled_at = self._load_or_initialize_auto_restart_cutoff()

    def _load_or_initialize_auto_restart_cutoff(self) -> datetime:
        """Load the persistent auto-restart activation time, creating it once.

        The first process that constructs a restarter records the activation
        boundary under the storage transaction lock. All later Worker/API
        instances and service restarts reuse the same timestamp. A missing or
        malformed value is reset to now, which is conservative: it excludes
        all already-submitted jobs rather than making them eligible.
        """
        transaction = getattr(self.storage, "transaction", None)
        load_document = getattr(self.storage, "load_document", None)
        save_document = getattr(self.storage, "save_document", None)
        if (
            not callable(transaction)
            or not callable(load_document)
            or not callable(save_document)
        ):
            # Lightweight test doubles and embedding adapters may expose only
            # the job API. Production StorageEngine always provides all three.
            return datetime.now(UTC)

        with transaction():
            settings = load_document(
                AUTO_RESTART_SETTINGS_FILE, lambda: {"schema_version": 1}
            )
            activated_at = _parse_time(settings.get(AUTO_RESTART_ENABLED_AT_KEY))
            if activated_at is None:
                activated_at = datetime.now(UTC)
                settings[AUTO_RESTART_ENABLED_AT_KEY] = activated_at.isoformat()
                settings.setdefault("schema_version", 1)
                save_document(AUTO_RESTART_SETTINGS_FILE, settings)
            return activated_at

    def _auto_restart_is_enabled_for(self, job: JobRecord) -> bool:
        submitted_at = _submission_started_at(job)
        return (
            submitted_at is not None
            and submitted_at >= self.auto_restart_enabled_at
        )

    def _controller(self, job: JobRecord) -> Any | None:
        return self.session_controllers.get(job.account_id)

    def _queue_item_for(self, job: JobRecord) -> QueueItem | None:
        return self.queue.get(job.queue_item_id) if job.queue_item_id else None

    def _unsupported_group_reason(self, job: JobRecord) -> str | None:
        item = self._queue_item_for(job)
        if job.chain_index is not None:
            return "Chained jobs cannot be restarted individually; restart the chain from its owner."
        if item and (item.group or item.stage or item.max_chains > 1):
            return "Pipeline, sweep, and chained queue items cannot be restarted individually."
        return None

    def availability(
        self,
        job: JobRecord,
        *,
        allow_unconfirmed_retry: bool = True,
        allow_uncertain_push_ack: bool = False,
    ) -> tuple[bool, str | None]:
        """Return whether an exact-version restart may be attempted.

        A locally UNKNOWN job with a durable push acknowledgement can be
        offered for manual restart only. request() must still independently
        verify the exact latest version and its remote status before claiming it.
        """
        if job.run_origin == "external":
            return False, "External Kaggle runs cannot be restarted by KaggleFleet."

        retrying_uncertain_cancel = job.restart_state == "cancel_unconfirmed"
        allowed_statuses = (
            {JobStatus.QUEUED, JobStatus.CANCELLED}
            if retrying_uncertain_cancel
            else {JobStatus.QUEUED}
        )
        uncertain_pushed_candidate = (
            allow_uncertain_push_ack
            and not retrying_uncertain_cancel
            and job.status == JobStatus.UNKNOWN
            and bool(job.status_uncertain)
            and _has_durable_push_ack(job)
        )

        if not uncertain_pushed_candidate:
            if job.status not in allowed_statuses or job.status_uncertain:
                return False, "Only jobs currently confirmed QUEUED by Kaggle can be restarted."
            if not has_acknowledged_kernel_version(job):
                return False, "The exact Kaggle version is not safely acknowledged."

        if job.started_at:
            return False, "This job has already been observed running and cannot be restarted."
        controller = self._controller(job)
        if controller is None:
            return False, "Exact-version cancellation is unavailable; enable Kaggle MCP for this account."
        if getattr(controller, "supports_exact_session_cancellation", False) is not True:
            return False, (
                "Safe cancellation is unavailable: this controller cannot provide a verified "
                "kernelSessionId. A notebook version number is not a session ID."
            )
        group_reason = self._unsupported_group_reason(job)
        if group_reason:
            return False, group_reason
        if job.restart_state == "cancel_unconfirmed" and allow_unconfirmed_retry:
            return True, None
        if job.restart_state:
            return False, f"A restart is already in progress or finished ({job.restart_state})."
        return True, None

    def describe(self, job: JobRecord) -> dict[str, Any]:
        available, reason = self.availability(job, allow_uncertain_push_ack=True)
        return {
            "restart_available": available,
            "restart_reason": reason,
            "restart_state": job.restart_state,
            "restart_mode": job.restart_mode,
            "restart_job_id": job.restart_job_id,
            "restart_queue_item_id": job.restart_queue_item_id,
            "restart_error": job.restart_error,
            "auto_restart_count": job.auto_restart_count,
            "auto_restart_limit": MAX_AUTO_RESTARTS,
            "restart_cancel_attempts": job.restart_cancel_attempts,
            "restart_cancel_attempt_limit": MAX_CANCEL_REQUEST_ATTEMPTS,
            "auto_restart_enabled_at": self.auto_restart_enabled_at.isoformat(),
            "auto_restart_eligible": self._auto_restart_is_enabled_for(job),
        }

    def _auto_cancel_retry_due(self, job: JobRecord, *, now: datetime) -> bool:
        """Return whether an auto-initiated unconfirmed cancellation may retry.

        A retry is allowed only after this tick has re-read and synchronized
        QUEUED for the exact push-acknowledged version. The first cancellation
        request and each retry are separated by a cooldown. Manual restarts,
        external jobs, uncertain statuses, and exhausted attempts never retry
        automatically.
        """
        if (
            job.restart_state != "cancel_unconfirmed"
            or job.restart_mode != "auto"
            or job.run_origin == "external"
            or job.status != JobStatus.QUEUED
            or job.status_uncertain
            or job.started_at
            or not _has_durable_push_ack(job)
            or not self._auto_restart_is_enabled_for(job)
            or job.auto_restart_count >= MAX_AUTO_RESTARTS
            or job.restart_cancel_attempts >= MAX_CANCEL_REQUEST_ATTEMPTS
            or job.status_observed_source != "kaggle_cli_guarded"
            or str(job.status_observed_version or "")
            != str(job.remote_version_after or "")
            or (
                getattr(self._controller(job), "supports_exact_session_cancellation", False)
                is not True
            )
        ):
            return False

        last_request_at = (
            _parse_time(job.restart_cancel_request_started_at)
            or _parse_time(job.restart_cancel_request_accepted_at)
        )
        return bool(
            last_request_at
            and now - last_request_at >= CANCEL_UNCONFIRMED_RETRY_AFTER
        )

    def _mark_cancel_retry_limit(self, job: JobRecord) -> bool:
        """Keep the cancellation fence and explain why automatic retries stop.

        Return True only when the explanatory state was newly persisted, so a
        long-lived QUEUED job does not emit the same worker event every minute.
        """
        message = (
            f"Automatic cancellation retry limit reached "
            f"({MAX_CANCEL_REQUEST_ATTEMPTS} exact-version requests). "
            "The exact Kaggle version is still QUEUED; automatic replacement "
            "is paused. Verify the notebook on Kaggle before using Retry cancel."
        )
        if job.restart_error == message:
            return False
        current = self.runner.get_job(job.id)
        if current is None or current.restart_state != "cancel_unconfirmed":
            return False
        current.restart_error = message
        self.runner.save_job(current)
        return True

    def _assert_current_version(self, controller: Any, job: JobRecord) -> None:
        """Fail closed if the notebook has a newer version than this job."""
        getter = getattr(controller, "get_notebook_info", None)
        if not callable(getter):
            raise RestartError(
                "This Kaggle MCP connection cannot verify the current notebook version."
            )
        info = getter(job.username, job.kernel_slug)
        if (
            str(getattr(info, "owner", "")).casefold() != job.username.casefold()
            or str(getattr(info, "slug", "")) != job.kernel_slug
            or int(getattr(info, "current_version", 0) or 0)
            != int(job.remote_version_after)
        ):
            raise RestartError(
                "The notebook now has a different latest version. The older job was not cancelled."
            )

    def _get_remote_status(self, controller: Any, job: JobRecord) -> Any:
        """Read the exact latest version status through that account's Kaggle CLI.

        Kaggle MCP currently returns an empty object for some uncommitted QUEUED
        sessions, although the public CLI reports their status. The CLI status
        endpoint addresses only the latest version, so guard it with MCP notebook
        metadata checks both before and after the request. This keeps the result
        tied to the push-acknowledged version and fails closed on a version race.
        """
        self._assert_current_version(controller, job)
        account = self.runner.account_manager.get_account(job.account_id)
        if account is None or account.username.casefold() != job.username.casefold():
            raise RestartError("The Kaggle account identity for this job could not be verified.")

        try:
            proc = self.runner.account_manager.run_kaggle(
                account, ["kernels", "status", job.kernel_id], timeout=30
            )
        except Exception as exc:
            raise RestartError(
                f"Kaggle CLI status request failed ({type(exc).__name__})."
            ) from None

        output = "\n".join(
            part for part in (getattr(proc, "stdout", ""), getattr(proc, "stderr", ""))
            if part
        ).strip()
        if getattr(proc, "returncode", 1) != 0:
            raise RestartError(
                f"Kaggle CLI could not confirm the session status (exit {getattr(proc, 'returncode', 1)})."
            )
        if job.kernel_id.casefold() not in output.casefold():
            raise RestartError("Kaggle CLI status response did not identify the requested notebook.")

        match = _CLI_STATUS_PATTERN.search(output)
        if match is None:
            raise RestartError("Kaggle CLI status response omitted a recognized session status.")
        raw_status = match.group(1).strip().upper()

        # Recheck after the status read: `kaggle kernels status` reports only
        # the latest notebook version, not an arbitrary historical version.
        self._assert_current_version(controller, job)
        normalized = _CLI_STATUS_MAP.get(raw_status, JobStatus.UNKNOWN)
        return SimpleNamespace(
            owner=job.username,
            slug=job.kernel_slug,
            version=int(job.remote_version_after),
            raw_status=raw_status,
            status=normalized,
            uncertain=normalized == JobStatus.UNKNOWN,
            failure_message=None,
            scope="kaggle_cli_latest_version_guarded_by_mcp_metadata",
        )

    def _claim_restart(self, job_id: str, *, mode: str, remote_status: str) -> JobRecord:
        now = utc_now_iso()
        remote_status = str(remote_status or "").strip().upper()
        if remote_status not in _RESTARTABLE_REMOTE_STATUSES:
            raise RestartError("Kaggle did not confirm a restartable exact-version status.")

        with self.storage.transaction():
            doc = self.storage.load_jobs_strict()
            jobs = doc["jobs"]
            index = next((i for i, raw in enumerate(jobs) if raw.get("id") == job_id), None)
            if index is None:
                raise RestartError(f"Job '{job_id}' not found.")
            job = JobRecord.from_dict(jobs[index])
            retrying_uncertain_cancel = job.restart_state == "cancel_unconfirmed"
            allowed_statuses = (
                {JobStatus.QUEUED, JobStatus.CANCELLED}
                if retrying_uncertain_cancel
                else {JobStatus.QUEUED}
            )
            uncertain_pushed_candidate = (
                not retrying_uncertain_cancel
                and job.status == JobStatus.UNKNOWN
                and bool(job.status_uncertain)
                and _has_durable_push_ack(job)
            )

            if not uncertain_pushed_candidate:
                if job.status not in allowed_statuses or job.status_uncertain:
                    raise RestartError("The job is no longer in a confirmed QUEUED state.")
                if not has_acknowledged_kernel_version(job):
                    raise RestartError("The job is not eligible for exact-version restart.")

            if job.started_at or job.run_origin == "external":
                raise RestartError("The job is not eligible for exact-version restart.")
            if job.restart_state not in (None, "cancel_unconfirmed"):
                raise RestartError(f"Restart is already in progress ({job.restart_state}).")
            reason = self._unsupported_group_reason(job)
            if reason:
                raise RestartError(reason)

            # The caller has just checked the exact notebook version before
            # and after reading this remote status. Only now clear local uncertainty.
            job.status = JobStatus.QUEUED
            job.status_uncertain = False
            job.restart_state = "cancel_requested"
            job.restart_mode = mode
            job.restart_requested_at = now
            job.restart_cancel_request_started_at = now if remote_status == "QUEUED" else None
            job.restart_cancel_request_accepted_at = (
                now if remote_status in {"CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"} else None
            )
            if remote_status == "QUEUED":
                job.restart_cancel_attempts = max(0, job.restart_cancel_attempts) + 1
            job.restart_error = None
            jobs[index] = job.to_dict()
            doc["jobs"] = jobs
            self.storage.save_jobs(doc)
            return job

    def request(self, job_id: str, *, mode: str = "manual") -> dict[str, Any]:
        """Request exact cancellation; replacement is queued only after acknowledgement."""
        if mode not in {"manual", "auto"}:
            raise ValueError("mode must be 'manual' or 'auto'.")
        job = self.runner.get_job(job_id)
        if job is None:
            raise RestartError(f"Job '{job_id}' not found.")
        available, reason = self.availability(
            job,
            allow_unconfirmed_retry=True,
            allow_uncertain_push_ack=(mode == "manual"),
        )
        if not available:
            raise RestartError(reason or "This job cannot be restarted.")
        if mode == "auto" and job.auto_restart_count >= MAX_AUTO_RESTARTS:
            raise RestartError("The automatic restart limit has been reached for this run lineage.")
        controller = self._controller(job)
        if controller is None:  # guarded above; retain fail-closed behavior
            raise RestartError("Exact-version cancellation is not configured for this account.")

        # Serialize restart against any concurrent push to this same account/kernel.
        with self.storage.target_lock(job.account_id, job.kernel_id, blocking=False) as acquired:
            if not acquired:
                raise RestartError("This notebook is currently being submitted; retry after that operation finishes.")
            current = self.runner.get_job(job_id)
            if current is None:
                raise RestartError(f"Job '{job_id}' not found.")
            available, reason = self.availability(
                current,
                allow_unconfirmed_retry=True,
                allow_uncertain_push_ack=(mode == "manual"),
            )
            if not available:
                raise RestartError(reason or "This job can no longer be restarted.")

            remote = self._get_remote_status(controller, current)
            if bool(getattr(remote, "uncertain", True)):
                raise RestartError("Kaggle could not confirm the exact version status; no cancellation was sent.")
            raw_status = str(getattr(remote, "raw_status", "")).strip().upper()
            if raw_status not in _RESTARTABLE_REMOTE_STATUSES:
                raise RestartError(
                    f"Kaggle reports {raw_status or 'an unknown status'} for this version; "
                    "the restart was not submitted."
                )

            claimed = self._claim_restart(job_id, mode=mode, remote_status=raw_status)
            if raw_status == "QUEUED":
                try:
                    controller.cancel_session_for_version(
                        claimed.username, claimed.kernel_slug, claimed.remote_version_after
                    )
                except Exception as exc:
                    self._set_restart_error(
                        job_id,
                        f"Cancellation request could not be confirmed ({type(exc).__name__}). "
                        "Kaggle status will be reconciled before any replacement is submitted.",
                    )
                    raise RestartError(
                        "Kaggle cancellation could not be confirmed. No replacement was submitted; "
                        "the worker will reconcile the exact version before proceeding."
                    ) from None
                self._set_cancel_accepted(job_id)
            # CANCEL_REQUESTED is already in flight; CANCEL_ACKNOWLEDGED will be
            # finalized by the worker without sending another cancellation call.
            return {
                "success": True,
                "job_id": job_id,
                "restart_state": "cancel_requested",
                "remote_status": raw_status,
                "message": (
                    "Waiting for Kaggle to acknowledge cancellation. The replacement will be "
                    "queued only after the exact version is confirmed cancelled."
                ),
            }

    def _set_cancel_accepted(self, job_id: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            return
        job.restart_cancel_request_accepted_at = utc_now_iso()
        job.restart_error = None
        self.runner.save_job(job)

    def _set_restart_error(self, job_id: str, message: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            return
        job.restart_error = str(message)[:1000]
        self.runner.save_job(job)

    def _build_replacement(self, job: JobRecord) -> tuple[RunOptions, int | None, int]:
        original_item = self._queue_item_for(job)
        confirmation: dict[str, Any] | None = None
        if job.reservation_id:
            pending = self.storage.load_pending_runs()
            confirmation = next(
                (row for row in pending.get("confirmations", [])
                 if row.get("confirmation_id") == job.reservation_id),
                None,
            )

        if original_item is not None:
            options = RunOptions.from_dict(original_item.options)
            max_runtime = original_item.max_runtime
            priority = original_item.priority
        elif confirmation and isinstance(confirmation.get("options"), dict):
            options = RunOptions.from_dict(confirmation["options"])
            max_runtime = confirmation.get("max_runtime")
            priority = 0
        else:
            options = RunOptions(
                notebook=job.notebook_path,
                account_id=job.account_id,
                title=job.title,
                slug=job.kernel_slug,
                accelerator=job.accelerator,
                enable_gpu=job.enable_gpu,
                enable_tpu=str(job.accelerator or "").lower().startswith("tpu"),
                enable_internet=job.enable_internet,
                dataset_sources=list(job.dataset_sources),
                competition_sources=list(job.competition_sources),
                kernel_sources=list(job.kernel_sources),
                model_sources=list(job.model_sources),
                auto_download=job.auto_download,
                strip_outputs=job.strip_outputs,
                params=dict(job.params or {}),
                version_label=job.version_label,
            )
            max_runtime = None
            priority = 0

        source = job.local_snapshot_path or job.notebook_path
        source_path = Path(source).expanduser()
        if job.source_hash:
            if not job.local_snapshot_path or not source_path.is_file():
                raise RestartError(
                    "The immutable source snapshot for this run is missing; "
                    "restart was cancelled but no replacement was queued."
                )
        if source_path.is_symlink() or not source_path.is_file():
            raise RestartError("The original notebook source is missing or invalid.")

        options.notebook = str(source_path.resolve())
        options.account_id = job.account_id
        options.title = job.title
        options.slug = job.kernel_slug
        options.watch = False
        # Preserve the exact resolved sources/configuration stored on the job,
        # including dependencies injected when the original queue item dispatched.
        options.accelerator = job.accelerator
        options.enable_gpu = job.enable_gpu
        options.enable_tpu = str(job.accelerator or "").lower().startswith("tpu")
        options.enable_internet = job.enable_internet
        options.dataset_sources = list(job.dataset_sources)
        options.competition_sources = list(job.competition_sources)
        options.kernel_sources = list(job.kernel_sources)
        options.model_sources = list(job.model_sources)
        options.auto_download = job.auto_download
        options.strip_outputs = job.strip_outputs
        options.params = dict(job.params or {})
        options.version_label = job.version_label
        return options, int(max_runtime) if max_runtime else None, int(priority or 0)

    def _finalize_cancelled(self, job_id: str) -> dict[str, Any]:
        job = self.runner.get_job(job_id)
        if job is None:
            return {"event": "missing", "job_id": job_id}
        if job.restart_state == "queued_for_restart" and job.restart_queue_item_id:
            return {"event": "already_queued", "job_id": job_id,
                    "queue_item_id": job.restart_queue_item_id}
        if job.restart_state not in ("cancel_requested", "cancel_unconfirmed"):
            return {"event": "skipped", "job_id": job_id}

        try:
            options, max_runtime, priority = self._build_replacement(job)
            item = self.queue.prepare(
                options,
                depends_on=[],
                priority=priority,
                max_runtime=max_runtime,
            )
            item.notebook_id = job.notebook_id
            item.expected_source_hash = job.source_hash
            item.restart_parent_job_id = job.id
            item.restart_root_job_id = job.restart_root_job_id or job.id
            item.restart_generation = int(job.restart_generation or 0) + 1
            item.auto_restart_count = int(job.auto_restart_count or 0) + (
                1 if job.restart_mode == "auto" else 0
            )
        except Exception as exc:
            self._mark_cancelled_without_replacement(
                job_id,
                f"Kaggle cancelled the exact queued version, but replacement preparation failed: "
                f"{type(exc).__name__}: {str(exc)[:500]}",
            )
            return {"event": "failed", "job_id": job_id, "reason": type(exc).__name__}

        now = utc_now_iso()
        with self.storage.transaction():
            jobs_doc = self.storage.load_jobs_strict()
            jobs = jobs_doc["jobs"]
            index = next((i for i, raw in enumerate(jobs) if raw.get("id") == job_id), None)
            if index is None:
                return {"event": "missing", "job_id": job_id}
            current = JobRecord.from_dict(jobs[index])
            if current.restart_state == "queued_for_restart" and current.restart_queue_item_id:
                return {"event": "already_queued", "job_id": job_id,
                        "queue_item_id": current.restart_queue_item_id}
            if current.restart_state not in ("cancel_requested", "cancel_unconfirmed"):
                return {"event": "skipped", "job_id": job_id}

            current.status = JobStatus.CANCELLED
            current.status_uncertain = False
            current.completed_at = current.completed_at or now
            current.restart_state = "queued_for_restart"
            current.restart_cancel_acknowledged_at = now
            current.restart_queue_item_id = item.id
            current.restart_error = None
            current.error_message = (
                f"Kaggle acknowledged cancellation of queued version "
                f"{current.remote_version_after}; replacement is queued as {item.id}."
            )
            current.last_log_snippet = current.error_message
            jobs[index] = current.to_dict()
            jobs_doc["jobs"] = jobs
            self.storage.save_jobs(jobs_doc)

            queue_doc = self.storage.load_queue()
            queue_items = list(queue_doc.get("items") or [])
            if not any(raw.get("id") == item.id for raw in queue_items):
                queue_items.append(item.to_dict())
            queue_doc["items"] = queue_items
            self.storage.save_queue(queue_doc)

        self.queue._notify_added([item])
        return {"event": "queued", "job_id": job_id, "queue_item_id": item.id}

    def _mark_cancelled_without_replacement(self, job_id: str, message: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            return
        job.status = JobStatus.CANCELLED
        job.status_uncertain = False
        job.completed_at = job.completed_at or utc_now_iso()
        job.restart_state = "failed"
        job.restart_error = str(message)[:1000]
        job.error_message = job.restart_error
        job.last_log_snippet = job.restart_error
        self.runner.save_job(job)

    def _sync_verified_remote_status(
        self,
        job_id: str,
        remote: Any,
        raw_status: str,
    ) -> bool:
        """Sync a status from an exact version guarded by MCP metadata.

        QUEUED is accepted only for a ``cancel_unconfirmed`` restart fence;
        it restores observability without acknowledging cancellation or
        creating a replacement. Terminal states remain recoverable for failed
        restart records.
        """
        raw_status = str(raw_status or "").strip().upper()
        normalized = _CLI_STATUS_MAP.get(raw_status, JobStatus.UNKNOWN)
        if normalized not in {
            JobStatus.QUEUED,
            JobStatus.RUNNING,
            JobStatus.COMPLETE,
            JobStatus.ERROR,
            JobStatus.CANCELLED,
        }:
            return False

        job = self.runner.get_job(job_id)
        if job is None:
            return False

        expected_version = str(job.remote_version_after or "").strip()
        if (
            str(getattr(remote, "owner", "")).casefold()
            != job.username.casefold()
            or str(getattr(remote, "slug", "")) != job.kernel_slug
            or str(getattr(remote, "version", "")).strip() != expected_version
        ):
            return False

        controller = self._controller(job)
        if controller is None:
            return False

        # Serialize the local status update against another push to this kernel.
        with self.storage.target_lock(
            job.account_id, job.kernel_id, blocking=False
        ) as acquired:
            if not acquired:
                return False

            current = self.runner.get_job(job_id)
            if current is None:
                return False
            if normalized == JobStatus.QUEUED:
                # QUEUED is a valid recovery observation only while a prior
                # cancellation is explicitly unconfirmed. It must not clear
                # that fence or enqueue a replacement.
                if current.restart_state != "cancel_unconfirmed":
                    return False
                allowed_local_statuses = {JobStatus.UNKNOWN, JobStatus.QUEUED}
            else:
                if current.restart_state != "failed":
                    return False
                allowed_local_statuses = {
                    JobStatus.UNKNOWN,
                    JobStatus.QUEUED,
                    JobStatus.RUNNING,
                }
            if current.status not in allowed_local_statuses:
                return False
            if not _has_durable_push_ack(current):
                return False
            if str(current.remote_version_after or "").strip() != expected_version:
                return False

            # Final MCP metadata check immediately before changing local state.
            self._assert_current_version(controller, current)

            observed_at = utc_now_iso()
            current.status = normalized
            current.status_uncertain = False
            current.status_observed_at = observed_at
            current.status_observed_source = "kaggle_cli_guarded"
            current.status_observed_version = expected_version
            current.last_checked_at = observed_at
            if normalized == JobStatus.QUEUED:
                # Keep the MCP-specific exponential retry deadline/counter:
                # this CLI observation confirms the visible status, but does
                # not prove that the MCP status endpoint has recovered.
                current.queued_at = current.queued_at or observed_at
            else:
                current.status_poll_error = None
                current.status_poll_failures = 0
                current.status_poll_next_at = None
            if normalized == JobStatus.RUNNING:
                current.started_at = current.started_at or observed_at
            else:
                current.completed_at = current.completed_at or observed_at

            if normalized == JobStatus.COMPLETE:
                previous_error = current.error_message or ""
                if previous_error.startswith((
                    "Kaggle MCP could not provide a version-safe status",
                    "Kaggle MCP status lookup failed (",
                )):
                    current.error_message = None
            elif normalized == JobStatus.ERROR:
                failure = getattr(remote, "failure_message", None)
                current.error_message = (
                    str(failure)[:1000]
                    if failure
                    else "Kaggle reports ERROR for this exact notebook version."
                )
            elif normalized == JobStatus.CANCELLED:
                current.error_message = (
                    current.error_message
                    or "Kaggle reports CANCELLED for this exact notebook version."
                )

            current.last_log_snippet = (
                f'{current.kernel_id} has status '
                f'"KernelWorkerStatus.{raw_status}"'
            )
            self.runner.save_job(current)
            return True

    def tick(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Reconcile in-flight cancellations, then request stale-queue restarts."""
        now = now or datetime.now(UTC)
        summary: dict[str, Any] = {
            "cancellation_checks": 0,
            "replacements_queued": [],
            "auto_restart_requests": [],
            "auto_cancel_retries": [],
            "cancel_retry_exhausted": [],
            "terminal_status_reconciled": [],
            "errors": [],
        }
        for job in self.runner.list_jobs_strict(limit=100_000):
            if job.restart_state not in ("cancel_requested", "cancel_unconfirmed"):
                continue
            controller = self._controller(job)
            if controller is None:
                continue
            try:
                remote = self._get_remote_status(controller, job)
                summary["cancellation_checks"] += 1
            except Exception as exc:
                summary["errors"].append(f"{job.id}: cancel status {type(exc).__name__}")
                continue
            if bool(getattr(remote, "uncertain", True)):
                continue
            raw_status = str(getattr(remote, "raw_status", "")).strip().upper()
            if raw_status == "CANCEL_ACKNOWLEDGED":
                if job.restart_state == "cancel_unconfirmed":
                    self._set_restart_state(job.id, "cancel_requested", "")
                with self.storage.target_lock(job.account_id, job.kernel_id, blocking=False) as acquired:
                    if acquired:
                        result = self._finalize_cancelled(job.id)
                        if result.get("event") == "queued":
                            summary["replacements_queued"].append(result)
                        elif result.get("event") == "failed":
                            summary["errors"].append(f"{job.id}: replacement preparation failed")
            elif raw_status == "CANCEL_REQUESTED":
                if job.restart_state == "cancel_unconfirmed":
                    self._set_cancel_accepted(job.id)
                    self._set_restart_state(job.id, "cancel_requested", "")
                continue
            elif raw_status == "QUEUED":
                if job.restart_state == "cancel_unconfirmed":
                    if self._sync_verified_remote_status(job.id, remote, raw_status):
                        summary.setdefault("queued_status_reconciled", []).append({
                            "job_id": job.id,
                            "status": JobStatus.QUEUED,
                            "restart_state": "cancel_unconfirmed",
                        })
                        current = self.runner.get_job(job.id)
                        if current is not None:
                            if (
                                current.restart_mode == "auto"
                                and current.restart_cancel_attempts
                                >= MAX_CANCEL_REQUEST_ATTEMPTS
                            ):
                                if self._mark_cancel_retry_limit(current):
                                    summary["cancel_retry_exhausted"].append({
                                        "job_id": job.id,
                                        "attempts": current.restart_cancel_attempts,
                                        "limit": MAX_CANCEL_REQUEST_ATTEMPTS,
                                    })
                            elif self._auto_cancel_retry_due(current, now=now):
                                try:
                                    result = self.request(job.id, mode="auto")
                                    summary["auto_cancel_retries"].append(result)
                                except Exception as exc:
                                    summary["errors"].append(
                                        f"{job.id}: automatic cancellation retry "
                                        f"{type(exc).__name__}"
                                    )
                    continue
                started = (
                    _parse_time(job.restart_cancel_request_started_at)
                    or _parse_time(job.restart_cancel_request_accepted_at)
                    or _parse_time(job.restart_requested_at)
                )
                if started and now - started >= CANCEL_ACK_TIMEOUT:
                    self._set_restart_state(
                        job.id,
                        "cancel_unconfirmed",
                        "Kaggle still reports QUEUED after the cancellation request; "
                        "no replacement was submitted. Inspect Kaggle before retrying.",
                    )
            else:
                self._set_restart_state(
                    job.id,
                    "failed",
                    f"Kaggle reports {raw_status or 'an unknown status'}; "
                    "the version was not confirmed cancelled, so no replacement was submitted.",
                )
                if raw_status in {"RUNNING", "COMPLETE", "ERROR", "CANCELLED"}:
                    try:
                        if self._sync_verified_remote_status(job.id, remote, raw_status):
                            summary["terminal_status_reconciled"].append({
                                "job_id": job.id,
                                "status": _CLI_STATUS_MAP[raw_status],
                            })
                    except Exception as exc:
                        summary["errors"].append(
                            f"{job.id}: terminal status sync {type(exc).__name__}"
                        )

        # Recover old failed restart records whose exact version was previously
        # observed in a non-restartable state, but whose local status remained UNKNOWN.
        for job in self.runner.list_jobs_strict(limit=100_000):
            if (
                job.restart_state != "failed"
                or job.status != JobStatus.UNKNOWN
                or not job.status_uncertain
                or not _has_durable_push_ack(job)
                or not (job.restart_error or "").startswith("Kaggle reports ")
            ):
                continue

            controller = self._controller(job)
            if controller is None:
                continue

            try:
                remote = self._get_remote_status(controller, job)
                summary["cancellation_checks"] += 1
                if bool(getattr(remote, "uncertain", True)):
                    continue

                raw_status = str(
                    getattr(remote, "raw_status", "")
                ).strip().upper()

                if raw_status not in {
                    "RUNNING", "COMPLETE", "ERROR", "CANCELLED"
                }:
                    continue

                if self._sync_verified_remote_status(job.id, remote, raw_status):
                    summary["terminal_status_reconciled"].append({
                        "job_id": job.id,
                        "status": _CLI_STATUS_MAP[raw_status],
                    })
            except Exception as exc:
                summary["errors"].append(
                    f"{job.id}: failed restart status reconciliation {type(exc).__name__}"
                )

        for job in self.runner.list_jobs_strict(limit=100_000):
            if job.status != JobStatus.QUEUED or job.restart_state:
                continue
            if job.auto_restart_count >= MAX_AUTO_RESTARTS:
                continue
            submitted_at = _submission_started_at(job)
            if (
                submitted_at is None
                or submitted_at < self.auto_restart_enabled_at
                or now - submitted_at < AUTO_RESTART_AFTER
            ):
                continue
            available, _ = self.availability(job, allow_unconfirmed_retry=False)
            if not available:
                continue
            try:
                result = self.request(job.id, mode="auto")
                summary["auto_restart_requests"].append(result)
            except Exception as exc:
                summary["errors"].append(f"{job.id}: auto restart {type(exc).__name__}")
        return summary

    def _set_restart_state(self, job_id: str, state: str, message: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            return
        job.restart_state = state
        job.restart_error = str(message)[:1000]
        self.runner.save_job(job)
