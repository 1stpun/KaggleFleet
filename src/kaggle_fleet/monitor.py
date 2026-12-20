"""
Live monitor helpers.

Polling is deliberately thin: `KaggleRunner.check_status` already keeps the
last known status when a query fails. This module classifies responses and
exposes a stable snapshot for the CLI/API, including an `uncertain` flag.
A network error is never interpreted as COMPLETE.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
from typing import Any, Protocol

from .kaggle_runner import KaggleRunner
from .kaggle_mcp import MCPVersionError
from .models import JobRecord, JobStatus, utc_now_iso

KNOWN_STATUSES = {
    JobStatus.SUBMITTED,
    JobStatus.STAGING,
    JobStatus.QUEUED,
    JobStatus.RUNNING,
    JobStatus.COMPLETE,
    JobStatus.ERROR,
    JobStatus.CANCELLED,
    JobStatus.DOWNLOADED,
    JobStatus.UNKNOWN,
}


def classify_status_text(text: str) -> str | None:
    """Map a `kaggle kernels status` line to a JobStatus, or None if unknown."""
    lower = (text or "").lower()
    if "complete" in lower or "has completed" in lower:
        return JobStatus.COMPLETE
    if "running" in lower or "is running" in lower:
        return JobStatus.RUNNING
    if "queue" in lower or "is queued" in lower:
        return JobStatus.QUEUED
    if "fail" in lower or "error" in lower:
        return JobStatus.ERROR
    if "cancel" in lower:
        return JobStatus.CANCELLED
    return None


@dataclass
class MonitorSnapshot:
    job_id: str
    status: str
    uncertain: bool
    last_checked_at: str | None
    last_log_snippet: str | None
    error_message: str | None
    is_terminal: bool
    remote_version: str | None = None
    remote_version_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "uncertain": self.uncertain,
            "last_checked_at": self.last_checked_at,
            "last_log_snippet": self.last_log_snippet,
            "error_message": self.error_message,
            "is_terminal": self.is_terminal,
            "remote_version": self.remote_version,
            "remote_version_source": self.remote_version_source,
            "version_pinned": bool(
                self.remote_version and self.remote_version_source == "push_ack"
            ),
            "note": (
                "Status is uncertain: the last Kaggle query failed or returned "
                "an unrecognized answer. Inspect Kaggle before retrying."
                if self.uncertain else None
            ),
        }


def snapshot_job(job: JobRecord) -> MonitorSnapshot:
    return MonitorSnapshot(
        job_id=job.id,
        status=job.status,
        uncertain=bool(job.status_uncertain or job.status == JobStatus.UNKNOWN),
        last_checked_at=job.last_checked_at,
        last_log_snippet=job.last_log_snippet,
        error_message=job.error_message,
        is_terminal=job.status in (
            JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED
        ),
        remote_version=job.remote_version_after,
        remote_version_source=job.remote_version_source,
    )


class MonitorStatusProvider(Protocol):
    """Injectable monitor backend; implementations must not guess unknown status."""

    def check_status(self, job_id: str) -> JobRecord:
        ...


class RunnerStatusProvider:
    """Explicit provider wrapper for the existing Kaggle CLI status path."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner

    def check_status(self, job_id: str) -> JobRecord:
        return self.runner.check_status(job_id)


class AccountRoutedStatusProvider:
    """Route monitor calls by the run's stored account id, without fallback."""

    def __init__(
        self,
        runner: KaggleRunner,
        providers_by_account: Mapping[str, MonitorStatusProvider],
    ) -> None:
        self.runner = runner
        self.providers_by_account = dict(providers_by_account)
        if not self.providers_by_account or any(
            not str(account_id).strip() for account_id in self.providers_by_account
        ):
            raise ValueError("At least one non-empty account id and status provider are required.")

    def supports_uncertain_retry(self, job: JobRecord) -> bool:
        """Retry only when this account has a safe backend for this run identity."""
        provider = self.providers_by_account.get(job.account_id)
        if (
            provider is not None
            and job.remote_version_source in {"push_ack", "operator_attestation"}
            and str(job.remote_version_after or "").isdigit()
            and int(str(job.remote_version_after or "0")) > 0
        ):
            return True
        if job.run_origin == "external":
            # External runs have no push-ack version, but a durable lastRunTime
            # is an identity fence for the latest-only CLI status endpoint.
            return bool(
                provider is not None
                and job.external_run_key
                and not getattr(job, "external_run_superseded", False)
            )
        if job.run_origin != "kagglefleet":
            return False
        supports = getattr(provider, "supports_uncertain_retry", None)
        return bool(callable(supports) and supports(job))

    def check_status(self, job_id: str) -> JobRecord:
        job = self.runner.get_job(job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")
        provider = self.providers_by_account.get(job.account_id)
        if provider is not None and job.run_origin == "external":
            # External jobs have no push acknowledgement to bind an MCP
            # version. Use the same account-isolated Kaggle CLI status path
            # used for other non-MCP accounts; internal MCP jobs stay pinned.
            return RunnerStatusProvider(self.runner).check_status(job_id)
        if provider is None:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.error_message = (
                "No monitor backend is configured for this run's KaggleFleet account. "
                "Select the matching account connection before polling."
            )
            job.last_checked_at = utc_now_iso()
            self.runner.save_job(job)
            return job
        return provider.check_status(job_id)


class MCPStatusProvider:
    """Persist read-only MCP status behind the exact push-acknowledged version.

    A failed refresh never erases a prior status observation for this exact
    version. Instead the last observation is retained with ``status_uncertain``
    set, a safe diagnostic, and an exponential retry time. UNKNOWN jobs are
    retryable only when this provider can prove the account and push-ack version.
    """

    RETRY_BASE_SECONDS = 60
    RETRY_MAX_SECONDS = 15 * 60

    def __init__(self, runner: KaggleRunner, client: Any, *, account_id: str) -> None:
        if not str(account_id).strip():
            raise ValueError("MCP status provider requires an explicit KaggleFleet account_id.")
        self.runner = runner
        self.client = client
        self.account_id = str(account_id)

    @staticmethod
    def _positive_version(value: Any) -> bool:
        text = str(value or "").strip()
        return bool(text.isascii() and text.isdigit() and int(text or "0") > 0)

    def supports_uncertain_retry(self, job: JobRecord) -> bool:
        """Return true only for this account's internally submitted push-ack run."""
        return bool(
            job.account_id == self.account_id
            and job.run_origin == "kagglefleet"
            and job.remote_version_source in {"push_ack", "operator_attestation"}
            and self._positive_version(job.remote_version_after)
        )

    @staticmethod
    def _next_retry_at(now: datetime, failures: int) -> str:
        exponent = min(max(int(failures) - 1, 0), 8)
        delay = min(
            MCPStatusProvider.RETRY_BASE_SECONDS * (2 ** exponent),
            MCPStatusProvider.RETRY_MAX_SECONDS,
        )
        return (now + timedelta(seconds=delay)).isoformat()

    @staticmethod
    def _retry_is_due(job: JobRecord, now: datetime) -> bool:
        raw = job.status_poll_next_at
        if not raw:
            return True
        try:
            retry_at = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return now >= retry_at.astimezone(UTC)
        except (TypeError, ValueError):
            # Malformed old retry metadata must not permanently suppress polling.
            return True

    def _operator_attestation(self, job: JobRecord) -> dict[str, Any] | None:
        """Recover a manual acknowledged-version observation written before a crash.

        Older status-recovery builds stored the attestation in pending_runs.json
        but did not copy it onto JobRecord. Read it only when all identity and
        version fields still match the consumed push-acknowledged confirmation.
        """
        if not job.reservation_id or not self._positive_version(job.remote_version_after):
            return None
        try:
            pending = self.runner.storage.load_pending_runs()
        except Exception:
            return None
        confirmations = pending.get("confirmations", [])
        for record in confirmations:
            if (
                record.get("confirmation_id") != job.reservation_id
                or record.get("job_id") != job.id
                or record.get("status") != "consumed"
                or record.get("outcome_uncertain") is not False
                or record.get("account_id") != job.account_id
                or record.get("kernel_id") != job.kernel_id
            ):
                continue
            raw_history = record.get("status_reconciliation_history")
            candidates = list(raw_history) if isinstance(raw_history, list) else []
            current = record.get("status_reconciliation")
            if isinstance(current, dict):
                candidates.append(current)
            for attestation in reversed(candidates):
                if not isinstance(attestation, dict):
                    continue
                observed = attestation.get("observed_status")
                version = str(attestation.get("remote_version_id") or "")
                if (
                    attestation.get("resolution") == "acknowledged_status"
                    and attestation.get("method") == "operator_status_observation"
                    and attestation.get("acknowledgement")
                    == "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE"
                    and attestation.get("kernel_id") == job.kernel_id
                    and version == str(job.remote_version_after)
                    and observed in KNOWN_STATUSES - {JobStatus.UNKNOWN, JobStatus.DOWNLOADED}
                    and isinstance(attestation.get("resolved_at"), str)
                    and attestation.get("resolved_at")
                ):
                    return attestation
        return None

    def _has_same_version_observation(self, job: JobRecord) -> bool:
        return bool(
            job.status in KNOWN_STATUSES - {JobStatus.UNKNOWN}
            and job.status_observed_at
            and str(job.status_observed_version or "") == str(job.remote_version_after or "")
            and job.status_observed_source in {
                "operator", "mcp", "legacy", "kaggle_cli_guarded", "kaggle_cli_pinned"
            }
        )

    def _restore_operator_attestation(self, job: JobRecord) -> bool:
        if self._has_same_version_observation(job):
            return False
        attestation = self._operator_attestation(job)
        if attestation is None:
            return False
        job.status = str(attestation["observed_status"])
        job.status_uncertain = True
        job.status_observed_at = str(attestation["resolved_at"])
        job.status_observed_source = "operator"
        job.status_observed_version = str(attestation["remote_version_id"])
        if not job.status_poll_error:
            job.status_poll_error = (
                "The last manually verified status was restored from the durable confirmation; "
                "the latest automatic refresh has not yet succeeded."
            )
        return True

    def _record_poll_failure(self, job: JobRecord, error_kind: str, now: datetime) -> None:
        """Retain a same-version observation and schedule a bounded retry."""
        job.status_poll_failures = min(int(job.status_poll_failures or 0) + 1, 32)
        retryable = self.supports_uncertain_retry(job)
        job.status_poll_next_at = (
            self._next_retry_at(now, job.status_poll_failures) if retryable else None
        )
        has_observation = self._has_same_version_observation(job)
        if has_observation:
            # The old state is still useful evidence, but no longer represents
            # a successful current refresh. Keep it visible and mark it stale.
            job.status_uncertain = True
            job.error_message = None if job.status != JobStatus.ERROR else job.error_message
            job.status_poll_error = (
                f"Latest Kaggle MCP status refresh failed ({error_kind}); retaining last "
                f"verified {job.status} for version {job.remote_version_after} from "
                f"{job.status_observed_source} observation at {job.status_observed_at}."
            )
        else:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.error_message = (
                "Kaggle MCP status lookup failed "
                f"({error_kind}). The exact push-acknowledged version remains fenced; "
                "status will be retried automatically when eligible."
            )
            job.status_poll_error = job.error_message
        if job.status_poll_next_at:
            job.status_poll_error += f" Next retry is scheduled at {job.status_poll_next_at}."

    def check_status(self, job_id: str) -> JobRecord:
        job = self.runner.get_job(job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")
        previous_status = job.status
        now = datetime.now(UTC)

        if (
            job.account_id == self.account_id
            and job.run_origin == "kagglefleet"
            and job.remote_version_source == "operator_attestation"
        ):
            # Kaggle CLI accepts an explicit owner/kernel/version selector for
            # status. Use it for manually attested versions instead of freezing
            # the operator's last observation forever.
            return RunnerStatusProvider(self.runner).check_status(job_id)

        # Restore attestations written by the previous status-recovery code. This
        # preserves a valid manual observation even if an earlier MCP poll changed
        # the JobRecord back to UNKNOWN before this code was deployed.
        restored_attestation = False
        if (
            job.account_id == self.account_id
            and job.run_origin == "kagglefleet"
            and job.submission_phase == "acknowledged"
            and job.remote_version_source == "push_ack"
        ):
            restored_attestation = self._restore_operator_attestation(job)
            if (
                not restored_attestation
                and not self._has_same_version_observation(job)
                and not job.status_uncertain
                and job.status in {JobStatus.STAGING, JobStatus.QUEUED, JobStatus.RUNNING}
                and job.last_checked_at
                and self._positive_version(job.remote_version_after)
            ):
                # Migrate a previously successful legacy status snapshot. Older
                # versions did not persist observation provenance, but an active,
                # non-uncertain state with last_checked_at is better evidence than
                # discarding it after the first transient poll error.
                job.status_observed_at = job.last_checked_at
                job.status_observed_source = "legacy"
                job.status_observed_version = str(job.remote_version_after)
                restored_attestation = True

        if job.account_id != self.account_id:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.status_poll_error = (
                "The configured Kaggle MCP connection does not belong to this run's account."
            )
            job.error_message = job.status_poll_error
        elif not job.remote_version_after:
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.status_poll_error = "MCP monitoring requires the exact Kaggle version recorded for this run."
            job.error_message = job.status_poll_error
        elif job.remote_version_source != "push_ack":
            # Unverified/legacy manually selected versions are output-only.
            # Explicit operator_attestation has already returned through the
            # exact-version Kaggle CLI path above.
            if not job.output_version_selected:
                job.output_version_selected = str(job.remote_version_after)
            job.remote_version_after = None
            job.remote_version_source = None
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.status_poll_error = (
                "MCP monitoring requires a version confirmed by Kaggle push acknowledgement."
            )
            job.error_message = job.status_poll_error
        elif not self._positive_version(job.remote_version_after):
            job.status = JobStatus.UNKNOWN
            job.status_uncertain = True
            job.status_poll_error = "MCP monitoring requires a positive numeric Kaggle version."
            job.error_message = job.status_poll_error
        elif not self._retry_is_due(job, now):
            # A browser refresh and the background worker may both ask at once.
            # Respect the same durable retry deadline at every polling boundary.
            if restored_attestation:
                self.runner.save_job(job)
            return job
        else:
            try:
                result = self.client.get_status_for_version(
                    job.username, job.kernel_slug, job.remote_version_after
                )
            except MCPVersionError:
                # The MCP session-status operation is latest-session guarded.
                # A newer notebook version makes that route unavailable, but
                # Kaggle CLI supports status for owner/kernel/version directly.
                return RunnerStatusProvider(self.runner).check_status(job_id)
            except Exception as exc:
                # Never echo transport payloads, headers, tokens or signed URLs.
                self._record_poll_failure(job, type(exc).__name__, now)
            else:
                if result.uncertain or result.status == JobStatus.UNKNOWN:
                    self._record_poll_failure(
                        job,
                        "unrecognized_remote_status",
                        now,
                    )
                else:
                    job.status = result.status
                    job.status_uncertain = False
                    job.status_observed_at = now.isoformat()
                    job.status_observed_source = "mcp"
                    job.status_observed_version = str(job.remote_version_after)
                    job.status_poll_error = None
                    job.status_poll_failures = 0
                    job.status_poll_next_at = None
                    if result.failure_message:
                        job.error_message = str(result.failure_message)[:1000]
                    elif result.status != JobStatus.ERROR:
                        job.error_message = None
                    if getattr(result, "raw_status", "") == "QUEUED" and not job.queued_at:
                        job.queued_at = now.isoformat()
                    if result.status == JobStatus.RUNNING and not job.started_at:
                        job.started_at = now.isoformat()
                    if result.status in (
                        JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED
                    ) and not job.completed_at:
                        job.completed_at = now.isoformat()

        job.last_checked_at = now.isoformat()
        self.runner.save_job(job)
        self.runner.notify_status_transition(
            previous_status, job, output=job.status_poll_error or job.error_message or ""
        )
        return job


class LiveMonitor:
    """Polls one job and returns a stable, uncertainty-aware snapshot."""

    def __init__(
        self,
        runner: KaggleRunner,
        status_provider: MonitorStatusProvider | None = None,
    ) -> None:
        self.runner = runner
        self.status_provider = status_provider

    def poll(self, job_id: str) -> MonitorSnapshot:
        if self.status_provider is None:
            job = self.runner.check_status(job_id)
        else:
            job = self.status_provider.check_status(job_id)
        return snapshot_job(job)

    def poll_many(self, job_ids: list[str]) -> list[MonitorSnapshot]:
        return [self.poll(job_id) for job_id in job_ids]
