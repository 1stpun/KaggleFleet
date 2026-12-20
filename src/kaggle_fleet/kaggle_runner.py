"""
Headless Kaggle kernel runner, status monitor, and output downloader.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timedelta, UTC
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from . import config
from .account_manager import AccountManager
from .models import (Account, JobRecord, JobStatus, RunOptions,
                     has_acknowledged_kernel_version, utc_now_iso)
from .notebook_manager import NotebookManager, inject_parameters
from .storage import StorageEngine
from .source_manager import sha256_file

_FINISHED = (JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED)
_ACTIVE = (
    JobStatus.SUBMITTED, JobStatus.STAGING, JobStatus.QUEUED,
    JobStatus.RUNNING, JobStatus.UNKNOWN,
)
_PUSH_VERSION = re.compile(
    r"\bKernel version\s+(\d+)\s+successfully pushed\b", re.IGNORECASE
)
# Runs `stop_job` may end: the ones live on Kaggle.
STOPPABLE = (JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING)
_LOG_TIME = re.compile(r'"time"\s*:\s*([0-9]+(?:\.[0-9]+)?)')
_QUOTA_NOTE = re.compile(r"(\d+(?:\.\d+)?)\s*h", re.IGNORECASE)
_NOTIFICATION_OUTBOX_FILE = "notification_outbox.json"
_NOTIFICATION_OUTBOX_SCHEMA_VERSION = 1


class ExternalRunSupersededError(RuntimeError):
    """The current Kaggle latest-run identity no longer matches an imported run."""


# `kaggle kernels status` prints: <user>/<slug> has status "KernelWorkerStatus.RUNNING"
_STATUS_TOKEN = re.compile(r'status\s+"(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', re.IGNORECASE)
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,49}$")


def kernel_state(output: str, kernel_id: str = "") -> str | None:
    """
    JobStatus from `kaggle kernels status` output, or None when it can't be
    told. Only the status token is read: the kernel id at the start of the
    line (e.g. "alice/autocomplete-bert") must never decide the state.
    """
    m = _STATUS_TOKEN.search(output or "")
    if m:
        token = m.group(1).upper()
        if token.startswith("CANCEL"):
            return JobStatus.CANCELLED
        return {"COMPLETE": JobStatus.COMPLETE, "RUNNING": JobStatus.RUNNING,
                "QUEUED": JobStatus.QUEUED, "NEW_SCRIPT": JobStatus.QUEUED,
                "ERROR": JobStatus.ERROR}.get(token)
    # Unknown output format: fall back to keywords, with the kernel id removed.
    text = (output or "").replace(kernel_id, "").lower() if kernel_id else (output or "").lower()
    for word, status in (("complete", JobStatus.COMPLETE), ("running", JobStatus.RUNNING),
                         ("queue", JobStatus.QUEUED), ("cancel", JobStatus.CANCELLED),
                         ("fail", JobStatus.ERROR), ("error", JobStatus.ERROR)):
        if word in text:
            return status
    return None


def validate_slug(slug: str | None) -> str | None:
    """Kernel slugs end up in file paths and kernel ids: lowercase letters, digits and dashes."""
    if slug is None or slug == "":
        return None
    if not _SLUG.match(slug):
        raise ValueError(f"Invalid kernel slug '{slug}': use 2-50 lowercase letters, digits and "
                         "dashes, starting with a letter or digit.")
    return slug

# Values of --account / "account_id" that ask KaggleFleet to pick the account.
AUTO_ACCOUNT_VALUES = ("auto", "__auto__")
# Preflight warns when fewer estimated quota hours than this are left.
QUOTA_LOW_HOURS = 2.0


class PreflightError(ValueError):
    """A push was blocked by preflight checks. `checks` holds every result."""

    def __init__(self, checks: list[dict[str, str]]) -> None:
        self.checks = checks
        errors = [c["message"] for c in checks if c["level"] == "error"]
        super().__init__("Preflight failed: " + " ".join(errors) +
                         " Pass --force (or \"force\": true) to push anyway.")


def empty_usage() -> dict[str, Any]:
    return {
        "gpu_hours": 0.0,
        "tpu_hours": 0.0,
        "active_jobs": 0,
        "active_accelerator_jobs": 0,
        "active_unknown_hardware_jobs": 0,
    }


def run_kind(options: RunOptions | None) -> str | None:
    """'gpu', 'tpu' or None (CPU-only) for a run that has not been created yet."""
    if options is None:
        return "gpu"
    acc = config.normalize_accelerator(options.accelerator).lower()
    if acc.startswith("tpu"):
        return "tpu"
    if not options.enable_gpu or acc in ("", "none"):
        return None
    return "gpu"


def quota_hours(account: Account, kind: str) -> float:
    """Weekly quota estimate for `kind` ('gpu'/'tpu'); `quota_notes` like '40h' overrides GPU."""
    if kind == "tpu":
        return config.DEFAULT_TPU_QUOTA_HOURS
    m = _QUOTA_NOTE.search(account.quota_notes or "")
    return float(m.group(1)) if m else config.DEFAULT_GPU_QUOTA_HOURS


def _source_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src or "")


def accelerator_kind(job: JobRecord) -> str | None:
    """'gpu', 'tpu' or None (CPU-only run) -- Kaggle meters GPU and TPU separately."""
    acc = (job.accelerator or "").lower()
    if acc.startswith("tpu"):
        return "tpu"
    if not job.enable_gpu or acc in ("", "none"):
        return None
    return "gpu"


def has_unknown_external_hardware_session(job: JobRecord) -> bool:
    """Return true for an active external run whose accelerator is unverified.

    These runs remain visible in ``active_jobs`` and in a separate uncertainty
    counter. They are deliberately not classified as confirmed accelerator
    sessions: treating every unknown CPU/GPU setting as GPU can falsely block
    an account that is running CPU-only notebooks. The caller must surface the
    uncertainty so operators know that Kaggle may still count the session.
    """
    if job.run_origin != "external" or getattr(job, "external_run_superseded", False):
        return False
    if job.status not in _ACTIVE and not job.status_uncertain:
        return False
    accelerator = (job.accelerator or "").strip().lower()
    return accelerator in {"", "unknown"}


def occupies_accelerator_session(job: JobRecord) -> bool:
    """Whether a job must reserve one of the account's batch-session slots.

    A locally staged QUEUED job is not a Kaggle session until the push marker
    or Kaggle acknowledgement exists. A push-invoked or UNKNOWN job is counted
    conservatively because Kaggle may already have accepted it. External runs
    with known GPU/TPU metadata reserve a slot. External runs with unknown
    metadata are tracked separately and surfaced as a warning; they are not
    silently promoted to confirmed accelerator sessions.
    """
    if job.status in _FINISHED:
        return False
    if job.run_origin == "external":
        if getattr(job, "external_run_superseded", False):
            return False
        # Unknown hardware is handled through the separate uncertainty counter.
        if has_unknown_external_hardware_session(job):
            return False
        # Known CPU-only external runs must not consume a GPU/TPU reservation.
        if accelerator_kind(job) is None:
            return False
        return job.status in _ACTIVE or job.status_uncertain
    if accelerator_kind(job) is None:
        return False
    if job.status_uncertain or job.status == JobStatus.UNKNOWN:
        return True
    if job.status in (JobStatus.SUBMITTED, JobStatus.RUNNING):
        return True
    if job.status == JobStatus.QUEUED:
        return bool(job.submitted_at or job.started_at or job.push_invoked_at)
    if job.status == JobStatus.STAGING:
        return bool(job.push_invoked_at)
    return False


def quota_info(now: Any = None) -> dict[str, Any]:
    """When the current Kaggle quota week started and when it next resets (UTC)."""
    from datetime import datetime, UTC

    now = now or datetime.now(UTC)
    start, reset = config.quota_window(now)
    return {
        "quota_window_start": start.isoformat(),
        "quota_reset_at": reset.isoformat(),
        "quota_resets_in_seconds": int((reset - now).total_seconds()),
    }


def runtime_from_logs(logs: str) -> float | None:
    """
    Execution time in seconds from `kaggle kernels logs` output.

    Each log entry carries "time": seconds since the session started, so the
    largest one is how long the kernel ran (queue time is excluded).
    """
    times = [float(m) for m in _LOG_TIME.findall(logs or "")]
    return max(times) if times else None


class KaggleRunner:
    """Manages Kaggle CLI execution, tracking job status, logs, and artifacts."""

    def __init__(
        self,
        account_manager: AccountManager | None = None,
        notebook_manager: NotebookManager | None = None,
        storage: StorageEngine | None = None,
        outputs_dir: str | Path | None = None,
        notifier: Any | None = None,
    ) -> None:
        self.storage = storage or StorageEngine()
        self.outputs_dir = Path(outputs_dir or config.DEFAULT_OUTPUTS_DIR).resolve()
        self.account_manager = account_manager or AccountManager(storage=self.storage)
        self.notebook_manager = notebook_manager or NotebookManager()
        self._lock = threading.RLock()
        self.notifier = notifier

    # -- smart account selection -----------------------------------------------

    def resolve_account(
        self,
        account_id: str | None,
        options: RunOptions | None = None,
        *,
        use_actual_quota: bool | None = None,
    ) -> tuple[Account, bool]:
        """
        (account, auto_routed) for a run. ``account_id`` may be an id, a
        username, ``"auto"`` (see `select_best_account`) or empty for the
        active account. An id that matches nothing is an error, never a
        silent fallback to another person's account.
        """
        if account_id and account_id.strip().lower() in AUTO_ACCOUNT_VALUES:
            allow_quota_refresh = (
                self._options_have_executable_code(options)
                if use_actual_quota is None else bool(use_actual_quota)
            )
            return self.select_best_account(
                options, use_actual_quota=allow_quota_refresh
            ), True
        if account_id:
            account = self.account_manager.get_account(account_id)
            if not account:
                raise ValueError(f"Account '{account_id}' not found.")
            return account, False
        account = self.account_manager.get_active_account()
        if not account:
            raise ValueError("No Kaggle account found. Please add or activate an account first.")
        return account, False

    def _options_have_executable_code(self, options: RunOptions | None) -> bool:
        """Whether a local RunOptions notebook is safe to quota-route against.

        Invalid or empty local notebooks must fail locally without querying
        Kaggle quota for every account. Non-RunOptions callers (for example a
        scheduler that already validated its source) retain live quota ranking.
        """
        if options is None or not options.notebook:
            return True
        try:
            _, data = self.notebook_manager.inspect_notebook(options.notebook)
        except Exception:
            return False
        cells = data.get("cells") if isinstance(data, dict) else None
        return bool(
            isinstance(cells, list)
            and any(
                isinstance(cell, dict)
                and cell.get("cell_type") == "code"
                and _source_text(cell).strip()
                for cell in cells
            )
        )

    def select_best_account(
        self,
        options: RunOptions | str | None = None,
        *,
        use_actual_quota: bool | None = None,
    ) -> Account:
        """
        Pick the account for a new run: `status == "valid"`, fewer than
        `MAX_ACCELERATOR_SESSIONS` confirmed accelerator sessions (for GPU/TPU
        runs), preferring accounts with fewer unknown-hardware external runs,
        then fresh Kaggle quota remaining (when enabled), Fleet-estimated quota
        otherwise, fewer active jobs, and least recently used. Fresh snapshots
        reporting zero remaining hours exclude that account for this run kind.

        Raises ``ValueError`` if no account qualifies.
        """
        if use_actual_quota is None:
            use_actual_quota = (
                self._options_have_executable_code(options)
                if isinstance(options, RunOptions) else True
            )
        kind = run_kind(options) if not isinstance(options, str) else run_kind(
            RunOptions(notebook="", accelerator=options))
        valid = [a for a in self.account_manager.list_accounts() if a.status == "valid"]
        if not valid:
            raise ValueError("No valid accounts available for --account auto. "
                             "Run `kfleet account test` or sign in again.")
        usage = self.gpu_usage_by_account()
        candidates = []
        capacity_eligible = 0
        fresh_quota_exhausted = 0
        resource_name = (kind or "gpu").upper()
        for a in valid:
            u = usage.get(a.id, empty_usage())
            active_accelerator_jobs = u.get(
                "active_accelerator_jobs", u.get("active_jobs", 0)
            )
            if kind and active_accelerator_jobs >= config.MAX_ACCELERATOR_SESSIONS:
                continue
            capacity_eligible += 1
            unknown_hardware_jobs = (
                int(u.get("active_unknown_hardware_jobs", 0) or 0) if kind else 0
            )
            estimated_left = quota_hours(a, kind or "gpu") - float(
                u.get(f"{kind or 'gpu'}_hours", 0.0) or 0.0
            )
            quota_is_fresh = False
            remaining = None
            if kind and use_actual_quota:
                try:
                    snapshot = self.account_manager.get_actual_quota(a.id)
                except Exception:
                    snapshot = {"status": "unavailable", "resources": {}}
                if not isinstance(snapshot, dict):
                    snapshot = {"status": "unavailable", "resources": {}}
                resources = snapshot.get("resources")
                resource = resources.get(resource_name) if isinstance(resources, dict) else None
                if (
                    str(snapshot.get("status", "")).lower() == "fresh"
                    and isinstance(resource, dict)
                ):
                    raw_remaining = resource.get("remaining_hours")
                    try:
                        parsed_remaining = float(raw_remaining)
                        if (
                            not isinstance(raw_remaining, bool)
                            and math.isfinite(parsed_remaining)
                            and parsed_remaining >= 0
                        ):
                            quota_is_fresh = True
                            remaining = parsed_remaining
                    except (TypeError, ValueError, OverflowError):
                        pass

            if quota_is_fresh and remaining is not None:
                if remaining <= 0:
                    fresh_quota_exhausted += 1
                    continue
                quota_remaining_for_rank = remaining
                quota_confidence_rank = 0
            else:
                # Stale/unavailable Kaggle data is not authoritative. Keep the
                # account eligible and rank it using Fleet's estimate only.
                quota_remaining_for_rank = estimated_left
                quota_confidence_rank = 1

            candidates.append((
                unknown_hardware_jobs,
                active_accelerator_jobs,
                quota_confidence_rank,
                -quota_remaining_for_rank,
                u["active_jobs"],
                a.last_used_at or "",
                a,
            ))
        if not candidates:
            if capacity_eligible == 0:
                raise ValueError(
                    f"Every valid account already has {config.MAX_ACCELERATOR_SESSIONS} active "
                    "sessions. Wait for one to finish (refresh with `kfleet run status <job>`)."
                )
            if fresh_quota_exhausted == capacity_eligible:
                raise ValueError(
                    f"Kaggle reports no remaining {resource_name} quota for any account "
                    "with available session capacity. Refresh quota or wait for the next reset."
                )
            raise ValueError("No account is currently eligible for this accelerator run.")
        candidates.sort(key=lambda t: t[:6])
        return candidates[0][6]

    # -- preflight checks ------------------------------------------------------

    def preflight_check(
        self,
        options: RunOptions,
        account: Account | None = None,
        nb_data: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        """
        Checks to run before spending a push. Returns a list of
        ``{"level": "error" | "warning", "code": ..., "message": ...}``.
        Errors block the push unless ``options.force``; warnings never do.
        """
        checks: list[dict[str, str]] = []

        def add(level: str, code: str, message: str) -> None:
            checks.append({"level": level, "code": code, "message": message})

        notebook_info = None
        try:
            notebook_info, inspected_data = self.notebook_manager.inspect_notebook(options.notebook)
            if nb_data is None:
                nb_data = inspected_data
        except (OSError, ValueError) as e:
            if nb_data is None:
                add("error", "notebook_invalid", str(e))
                nb_data = None

        if notebook_info is not None:
            # Default: filename stem drives both values. If a caller explicitly
            # overrides only the slug, mirror it as the title. If both are
            # supplied, the identity guard below requires them to agree.
            effective_title = options.title or options.slug or notebook_info.title
            effective_slug = options.slug or self.notebook_manager.derive_slug(effective_title)
            try:
                title_slug = self.notebook_manager.derive_slug(effective_title)
            except ValueError as exc:
                title_slug = None
                add("error", "kernel_identity_mismatch", str(exc))

            if title_slug is not None and effective_slug != title_slug:
                add(
                    "error",
                    "kernel_identity_mismatch",
                    f"Kernel title '{effective_title}' maps to slug '{title_slug}', "
                    f"but the selected slug is '{effective_slug}'. Use the notebook filename "
                    "as the title and its filename-derived slug.",
                )
            elif title_slug is not None:
                collisions = self.notebook_manager.find_slug_collisions(
                    effective_slug, options.notebook
                )
                if collisions:
                    locations = ", ".join(
                        item.relative_path or item.name for item in collisions[:5]
                    )
                    add(
                        "error",
                        "slug_collision",
                        f"Kernel slug '{effective_slug}' is shared by another local notebook: "
                        f"{locations}. Rename one notebook file before submitting; titles are "
                        "kept equal to their filename stems.",
                    )

        if nb_data is not None:
            cells = nb_data.get("cells")
            if not isinstance(cells, list):
                add("error", "notebook_invalid", "Notebook JSON has no 'cells' list.")
                cells = []
            code = [c for c in cells if isinstance(c, dict) and c.get("cell_type") == "code"]
            if not any(_source_text(c).strip() for c in code):
                add("error", "no_code", "Notebook has no non-empty code cells; nothing would run.")
            out_bytes = sum(len(json.dumps(c.get("outputs") or [])) for c in code)
            if out_bytes >= config.LARGE_OUTPUTS_BYTES and not options.strip_outputs:
                add("warning", "large_outputs",
                    f"Notebook carries {out_bytes / 1e6:.1f} MB of saved cell outputs. "
                    "Use --strip-outputs to upload a copy without them.")

        if options.params:
            from .notebook_manager import validate_params
            try:
                validate_params(options.params)
            except ValueError as e:
                add("error", "params_invalid", str(e))

        kind = run_kind(options)
        if account is not None:
            if account.status == "invalid":
                add("error", "account_invalid",
                    f"Account '{account.username}' failed its last sign-in test.")
            u = self.gpu_usage_by_account().get(account.id, empty_usage())
            active_accelerator_jobs = u.get(
                "active_accelerator_jobs", u.get("active_jobs", 0)
            )
            if kind and active_accelerator_jobs >= config.MAX_ACCELERATOR_SESSIONS:
                add("error", "account_busy",
                    f"Account '{account.username}' already has "
                    f"{active_accelerator_jobs} active accelerator runs "
                    f"(Kaggle allows {config.MAX_ACCELERATOR_SESSIONS}). Use --account auto, wait, "
                    "or refresh stale jobs with `kfleet run status <job>`." )

            unknown_hardware_jobs = int(u.get("active_unknown_hardware_jobs", 0) or 0)
            if kind and unknown_hardware_jobs > 0:
                add(
                    "warning",
                    "accelerator_hardware_unknown",
                    f"{unknown_hardware_jobs} active external run(s) on '{account.username}' "
                    "have unknown accelerator metadata. They are not counted as confirmed "
                    "GPU/TPU sessions to avoid falsely blocking CPU-only runs, but Kaggle may "
                    "still count them if they use an accelerator. Connect this account's "
                    "Kaggle MCP metadata or verify the runs in Kaggle before relying on the "
                    "remaining session capacity.",
                )

            # Do not call Kaggle just to inspect quota when another preflight
            # error has already made this submission impossible. In
            # particular, a notebook with no executable code must fail
            # locally without invoking the Kaggle CLI.
            has_blocking_error = any(item["level"] == "error" for item in checks)
            if kind and not has_blocking_error and account.status != "invalid":
                label = kind.upper()
                estimated_used = float(u.get(f"{kind}_hours", 0.0) or 0.0)
                configured_quota = quota_hours(account, kind)
                estimated_remaining = configured_quota - estimated_used

                # Fresh Kaggle quota is authoritative. Fleet history is only
                # a warning signal when it approaches or exceeds the
                # configured quota; it must never create a hard block.
                try:
                    quota_snapshot = self.account_manager.get_actual_quota(account.id)
                except Exception:
                    quota_snapshot = {"status": "unavailable", "resources": {}}
                quota_status = str(quota_snapshot.get("status", "unavailable")).lower()
                resource = (quota_snapshot.get("resources") or {}).get(label)
                remaining = None
                if isinstance(resource, dict):
                    try:
                        candidate = float(resource.get("remaining_hours"))
                        if candidate >= 0 and candidate < float("inf"):
                            remaining = candidate
                    except (TypeError, ValueError):
                        remaining = None

                if quota_status == "fresh" and remaining is not None:
                    total = resource.get("total_hours")
                    total_text = (
                        f" of {float(total):.1f} {label} hours"
                        if isinstance(total, (int, float)) and total >= 0
                        else f" {label} hours"
                    )
                    if remaining <= 0:
                        add(
                            "error", "quota_exhausted",
                            f"Kaggle reports no {label} quota remaining for account "
                            f"'{account.username}' (0.0 remaining{total_text}).",
                        )
                    elif remaining < QUOTA_LOW_HOURS:
                        add(
                            "warning", "quota_low",
                            f"Kaggle reports {remaining:.1f} {label} hours remaining for "
                            f"'{account.username}'.",
                        )
                else:
                    stale_remaining_is_low = (
                        quota_status == "stale"
                        and remaining is not None
                        and remaining < QUOTA_LOW_HOURS
                    )
                    if estimated_remaining < 0 or stale_remaining_is_low:
                        detail = (
                            f"Fleet history estimates {estimated_used:.1f} {label} h used "
                            f"against a configured {configured_quota:.1f} h allowance. "
                        )
                        if stale_remaining_is_low:
                            detail += (
                                f"The last Kaggle snapshot is stale ({remaining:.1f} h remaining). "
                            )
                        else:
                            detail += "Kaggle's current quota could not be verified. "
                        add(
                            "warning", "quota_unverified",
                            f"{detail}This estimate is informational only and will not block the run.",
                        )
                    elif estimated_remaining < QUOTA_LOW_HOURS:
                        add(
                            "warning", "quota_low",
                            f"Fleet history estimates only {max(0.0, estimated_remaining):.1f} "
                            f"{label} hours remaining for '{account.username}'. Kaggle's quota "
                            "page is authoritative; this is not a hard limit.",
                        )

        if options.force:
            for c in checks:
                if c["level"] == "error" and c["code"] not in (
                    "notebook_invalid", "params_invalid",
                    "kernel_identity_mismatch", "slug_collision",
                ):
                    c["level"] = "warning"
                    c["message"] += " (ignored: --force)"
        return checks

    def _notify(self, event_type: str, job: JobRecord, message: str) -> None:
        """Queue a once-only notification; delivery failures are retried by the worker."""
        self._notify_once(event_type, job, message)

    def _send_notification_event(
        self,
        event: Any,
        only_channels: list[str] | None = None,
    ) -> tuple[bool, list[str] | None]:
        """Return delivery success and the channels that need another attempt."""
        if not self.notifier:
            return False, None
        try:
            if only_channels is None:
                results = self.notifier.send(event)
            else:
                results = self.notifier.send(event, only_channels=set(only_channels))
            failed_channels: list[str] = []
            for result in list(results or []):
                if not isinstance(result, dict) or not result.get("ok", False):
                    channel = result.get("channel") if isinstance(result, dict) else None
                    if not isinstance(channel, str) or not channel:
                        return False, None
                    failed_channels.append(channel)
            if failed_channels:
                return False, list(dict.fromkeys(failed_channels))
            # An empty result means that the event was filtered out or that
            # no destination remains configured; it is not a delivery error.
            return True, []
        except Exception:
            return False, None

    def _notify_once(self, event_type: str, job: JobRecord, message: str) -> None:
        """Persist a per-job notification before sending; failed sends stay retryable."""
        if not self.notifier:
            return
        try:
            from .notifications import NotificationEvent, job_version_context

            event = NotificationEvent(
                event_type=event_type,
                message=message,
                job_id=job.id,
                kernel_slug=job.kernel_slug,
                username=job.username,
                kernel_url=f"https://www.kaggle.com/code/{job.kernel_id}" if job.kernel_id else None,
                **job_version_context(job),
            )
            event_id = hashlib.sha256(
                f"{job.id}\0{event_type}".encode()
            ).hexdigest()

            # This named lock prevents two KaggleFleet processes from sending
            # the same pending event concurrently. The outbox itself remains
            # durable if this process exits while the laptop is offline.
            with self.storage.notification_lock(event_id, blocking=False) as acquired:
                if not acquired:
                    return
                with self._lock, self.storage.transaction():
                    jobs_doc = self.storage.load_jobs_strict()
                    raw_job = next(
                        (raw for raw in jobs_doc["jobs"] if raw.get("id") == job.id),
                        None,
                    )
                    if raw_job is None:
                        return
                    sent_events = raw_job.get("notification_events")
                    sent_events = sent_events if isinstance(sent_events, list) else []
                    job.notification_events = list(sent_events)
                    if event_type in sent_events:
                        return

                    outbox = self.storage.load_document(
                        _NOTIFICATION_OUTBOX_FILE,
                        lambda: {
                            "schema_version": _NOTIFICATION_OUTBOX_SCHEMA_VERSION,
                            "events": [],
                        },
                    )
                    if (
                        outbox.get("schema_version") != _NOTIFICATION_OUTBOX_SCHEMA_VERSION
                        or not isinstance(outbox.get("events"), list)
                    ):
                        raise RuntimeError("Notification outbox has an invalid structure.")
                    pending = next(
                        (item for item in outbox["events"] if item.get("id") == event_id),
                        None,
                    )
                    if pending is None:
                        outbox["events"].append({
                            "id": event_id,
                            "job_id": job.id,
                            "event_type": event_type,
                            "event": event.to_dict(),
                            "failed_channels": None,
                            "attempts": 0,
                        })
                        self.storage.save_document(_NOTIFICATION_OUTBOX_FILE, outbox)

                if self._deliver_notification_outbox_event_locked(event_id):
                    refreshed = self.get_job(job.id)
                    if refreshed is not None:
                        job.notification_events = list(refreshed.notification_events)
        except Exception:
            pass

    def _deliver_notification_outbox_event_locked(self, event_id: str) -> bool:
        """Deliver one outbox item; caller must hold its notification lock."""
        if not self.notifier:
            return False
        from .notifications import NotificationEvent

        with self._lock, self.storage.transaction():
            outbox = self.storage.load_document(
                _NOTIFICATION_OUTBOX_FILE,
                lambda: {
                    "schema_version": _NOTIFICATION_OUTBOX_SCHEMA_VERSION,
                    "events": [],
                },
            )
            if (
                outbox.get("schema_version") != _NOTIFICATION_OUTBOX_SCHEMA_VERSION
                or not isinstance(outbox.get("events"), list)
            ):
                return False
            item = next(
                (entry for entry in outbox["events"] if entry.get("id") == event_id),
                None,
            )
            if item is None:
                return False
            jobs_doc = self.storage.load_jobs_strict()
            raw_job = next(
                (raw for raw in jobs_doc["jobs"] if raw.get("id") == item.get("job_id")),
                None,
            )
            if raw_job is None:
                outbox["events"] = [
                    entry for entry in outbox["events"] if entry.get("id") != event_id
                ]
                self.storage.save_document(_NOTIFICATION_OUTBOX_FILE, outbox)
                return True
            existing_events = raw_job.get("notification_events")
            if isinstance(existing_events, list) and item.get("event_type") in existing_events:
                # A previous process may have committed the job receipt just
                # before stopping, leaving only the outbox cleanup unfinished.
                outbox["events"] = [
                    entry for entry in outbox["events"] if entry.get("id") != event_id
                ]
                self.storage.save_document(_NOTIFICATION_OUTBOX_FILE, outbox)
                return True
            event_data = item.get("event")
            if not isinstance(event_data, dict):
                return False
            event = NotificationEvent(**event_data)
            failed_channels = item.get("failed_channels")
            failed_channels = (
                [value for value in failed_channels if isinstance(value, str)]
                if isinstance(failed_channels, list) else None
            )

        success, next_failed_channels = self._send_notification_event(
            event, only_channels=failed_channels
        )

        with self._lock, self.storage.transaction():
            outbox = self.storage.load_document(
                _NOTIFICATION_OUTBOX_FILE,
                lambda: {
                    "schema_version": _NOTIFICATION_OUTBOX_SCHEMA_VERSION,
                    "events": [],
                },
            )
            if (
                outbox.get("schema_version") != _NOTIFICATION_OUTBOX_SCHEMA_VERSION
                or not isinstance(outbox.get("events"), list)
            ):
                return False
            item = next(
                (entry for entry in outbox["events"] if entry.get("id") == event_id),
                None,
            )
            if item is None:
                return False

            if success:
                jobs_doc = self.storage.load_jobs_strict()
                raw_job = next(
                    (raw for raw in jobs_doc["jobs"] if raw.get("id") == item.get("job_id")),
                    None,
                )
                if raw_job is not None:
                    events = raw_job.get("notification_events")
                    events = list(events) if isinstance(events, list) else []
                    if item.get("event_type") not in events:
                        events.append(item["event_type"])
                    raw_job["notification_events"] = events
                    self.storage.save_jobs(jobs_doc)
                outbox["events"] = [
                    entry for entry in outbox["events"] if entry.get("id") != event_id
                ]
                self.storage.save_document(_NOTIFICATION_OUTBOX_FILE, outbox)
                return True

            item["attempts"] = int(item.get("attempts", 0)) + 1
            item["failed_channels"] = next_failed_channels
            self.storage.save_document(_NOTIFICATION_OUTBOX_FILE, outbox)
            return False

    def retry_pending_notifications(self, limit: int = 200) -> int:
        """Retry durable notification events left by failed or interrupted sends."""
        if not self.notifier or limit < 1:
            return 0
        try:
            with self.storage.transaction():
                outbox = self.storage.load_document(
                    _NOTIFICATION_OUTBOX_FILE,
                    lambda: {
                        "schema_version": _NOTIFICATION_OUTBOX_SCHEMA_VERSION,
                        "events": [],
                    },
                )
                if (
                    outbox.get("schema_version") != _NOTIFICATION_OUTBOX_SCHEMA_VERSION
                    or not isinstance(outbox.get("events"), list)
                ):
                    return 0
                event_ids = [
                    item.get("id") for item in outbox["events"][:limit]
                    if isinstance(item, dict) and isinstance(item.get("id"), str)
                ]
        except Exception:
            return 0

        delivered = 0
        for event_id in event_ids:
            try:
                with self.storage.notification_lock(event_id, blocking=False) as acquired:
                    if acquired and self._deliver_notification_outbox_event_locked(event_id):
                        delivered += 1
            except Exception:
                continue

        # Move events that remain pending behind entries that have not yet
        # been attempted in this batch, so a long-lived channel outage cannot
        # starve later notifications when the per-tick limit is reached.
        if event_ids:
            try:
                attempted = set(event_ids)
                with self.storage.transaction():
                    outbox = self.storage.load_document(
                        _NOTIFICATION_OUTBOX_FILE,
                        lambda: {
                            "schema_version": _NOTIFICATION_OUTBOX_SCHEMA_VERSION,
                            "events": [],
                        },
                    )
                    if (
                        outbox.get("schema_version") == _NOTIFICATION_OUTBOX_SCHEMA_VERSION
                        and isinstance(outbox.get("events"), list)
                    ):
                        pending = outbox["events"]
                        outbox["events"] = (
                            [item for item in pending if item.get("id") not in attempted]
                            + [item for item in pending if item.get("id") in attempted]
                        )
                        self.storage.save_document(_NOTIFICATION_OUTBOX_FILE, outbox)
            except Exception:
                pass
        return delivered

    def notify_status_transition(
        self,
        previous_status: str | None,
        job: JobRecord,
        output: str = "",
    ) -> None:
        """Emit once-only notifications for internal and externally observed run transitions."""
        if job.run_origin == "external":
            self._notify_once(
                "EXTERNAL_RUN_DETECTED",
                job,
                f"Detected a notebook run started directly on Kaggle.com: {job.kernel_id} "
                f"under linked account @{job.username}.",
            )

        if job.submission_phase == "acknowledged":
            self._notify_once(
                "PUSHED",
                job,
                f"Kaggle accepted the notebook push for {job.kernel_id}. "
                "Waiting for Kaggle to schedule execution.",
            )

        if (
            job.status == JobStatus.UNKNOWN
            and job.status_uncertain
            and job.submission_phase == "outcome_unknown"
        ):
            self._notify_once(
                "SUBMISSION_UNKNOWN",
                job,
                f"KaggleFleet could not confirm whether the push for {job.kernel_id} "
                "was accepted. Inspect Kaggle before retrying; this submission will "
                "not be retried automatically.",
            )

        if previous_status is None or previous_status == job.status:
            return
        if previous_status == JobStatus.DOWNLOADED:
            return

        messages = {
            JobStatus.QUEUED: (
                "KAGGLE_QUEUED",
                f"Kaggle placed {job.kernel_id} in its execution queue.",
            ),
            JobStatus.RUNNING: (
                "RUNNING",
                f"Kernel {job.kernel_id} is now running on Kaggle.",
            ),
            JobStatus.COMPLETE: (
                "COMPLETE",
                f"Kernel {job.kernel_id} finished successfully.",
            ),
            JobStatus.ERROR: (
                "ERROR",
                f"Kernel {job.kernel_id} failed: {(output or job.error_message or '')[:500]}",
            ),
            JobStatus.CANCELLED: (
                "CANCELLED",
                f"Kernel {job.kernel_id} was cancelled.",
            ),
        }
        event = messages.get(job.status)
        if event:
            self._notify_once(event[0], job, event[1])

    def query_jobs(
        self,
        account_id: str | None = None,
        statuses: list[str] | None = None,
        search: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Return a filtered page of job history and counts before status filtering."""
        with self._lock:
            doc = self.storage.load_jobs()
            jobs = [JobRecord.from_dict(item) for item in doc.get("jobs", [])]

        if account_id:
            jobs = [job for job in jobs if job.account_id == account_id]

        needle = str(search or "").strip().casefold()
        if needle:
            def searchable_text(job: JobRecord) -> str:
                fields = (
                    job.id,
                    job.kernel_id,
                    job.kernel_slug,
                    getattr(job, "title", ""),
                    getattr(job, "username", ""),
                    job.account_id,
                    job.error_message,
                )
                return " ".join(str(value or "") for value in fields).casefold()

            jobs = [job for job in jobs if needle in searchable_text(job)]

        counts: dict[str, int] = {}
        for job in jobs:
            status = str(getattr(job.status, "value", job.status)).upper()
            counts[status] = counts.get(status, 0) + 1

        if statuses:
            wanted = {str(status).strip().upper() for status in statuses if str(status).strip()}
            jobs = [
                job for job in jobs
                if str(getattr(job.status, "value", job.status)).upper() in wanted
            ]

        jobs.sort(key=lambda job: job.created_at or "", reverse=True)
        offset = max(0, int(offset))
        limit = max(0, int(limit))

        return {
            "jobs": jobs[offset:offset + limit],
            "total": len(jobs),
            "counts": counts,
        }

    def list_jobs(self, account_id: str | None = None, limit: int = 50) -> list[JobRecord]:
        """List past and current jobs for display, newest first.

        This retains the legacy corruption fallback for history views. Use
        ``list_jobs_strict`` when the result controls whether a run may start.
        """
        with self._lock:
            doc = self.storage.load_jobs()
            jobs = [JobRecord.from_dict(j) for j in doc.get("jobs", [])]
            if account_id:
                jobs = [j for j in jobs if j.account_id == account_id]
            jobs.sort(key=lambda j: j.created_at or "", reverse=True)
            return jobs[:limit]

    def list_jobs_strict(
        self,
        account_id: str | None = None,
        limit: int = 50,
    ) -> list[JobRecord]:
        """List jobs for safety decisions; damaged state raises an error."""
        with self._lock:
            doc = self.storage.load_jobs_strict()
            jobs = [JobRecord.from_dict(j) for j in doc["jobs"]]
            if account_id:
                jobs = [job for job in jobs if job.account_id == account_id]
            jobs.sort(key=lambda job: job.created_at or "", reverse=True)
            return jobs[:limit]

    def gpu_usage_by_account(self, now: Any = None) -> dict[str, dict[str, Any]]:
        """
        Accelerator hours per account in the current Kaggle quota week.

        Kaggle's weekly quota resets at a fixed moment (see
        `config.quota_window`), so only time since the last reset counts.
        A run's length is the execution time from its Kaggle logs when known
        (`runtime_seconds`); otherwise it is push -> observed end, capped at
        Kaggle's 12 h session limit, so a hub that was offline when a run
        finished can no longer bill it for the whole gap. GPU and TPU quotas
        are separate. Active session accounting also includes discovered
        external runs with known GPU/TPU metadata. Active external runs with
        unavailable accelerator metadata are tracked separately as uncertain
        sessions; preflight warns rather than falsely treating them as a
        confirmed accelerator slot.
        """
        from datetime import datetime, timedelta, UTC

        now = now or datetime.now(UTC)
        since, _ = config.quota_window(now)
        cap = timedelta(seconds=config.KAGGLE_SESSION_LIMIT_SECONDS)
        usage: dict[str, dict[str, Any]] = {}

        def parse(ts: str | None):
            if not ts:
                return None
            try:
                value = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                return None
            if value.tzinfo is None:
                value = value.replace(tzinfo=UTC)
            return value.astimezone(UTC)

        all_jobs = self.list_jobs_strict(limit=10_000)
        seen_external_runs: set[tuple[str, str, str]] = set()
        for job in all_jobs:
            u = usage.setdefault(job.account_id, empty_usage())
            u.setdefault("active_accelerator_jobs", 0)
            u.setdefault("active_unknown_hardware_jobs", 0)
            if getattr(job, "external_run_superseded", False):
                continue

            # Older databases may already contain duplicate external records
            # for one Kaggle execution. Count that identity once for quota and
            # session accounting, even before records are manually compacted.
            if job.run_origin == "external" and job.external_run_key:
                identity = (
                    job.account_id,
                    job.kernel_id.casefold(),
                    job.external_run_key,
                )
                if identity in seen_external_runs:
                    continue
                seen_external_runs.add(identity)

            # A later version fences status/log queries for the previous
            # version, but does not prove that its accelerator session stopped.
            # Keep active/uncertain internal versions in capacity accounting;
            # only duplicate external rows for one exact Kaggle execution are
            # collapsed above.
            if job.status in _ACTIVE or (
                job.status_uncertain and job.status not in _FINISHED
            ):
                u["active_jobs"] += 1
            if has_unknown_external_hardware_session(job):
                u["active_unknown_hardware_jobs"] += 1
            if occupies_accelerator_session(job):
                u["active_accelerator_jobs"] += 1
            kind = accelerator_kind(job)
            if kind is None:
                continue
            start = parse(job.started_at)
            if start is None and job.runtime_seconds is not None:
                completed = parse(job.completed_at)
                if completed is not None:
                    start = completed - timedelta(
                        seconds=max(0.0, float(job.runtime_seconds))
                    )
            if start is None:
                continue
            if job.runtime_seconds is not None:
                end = start + timedelta(seconds=max(0.0, float(job.runtime_seconds)))
                observed = parse(job.completed_at)
                if observed is not None:
                    # The hub sees a run end at or after its real end, so a
                    # longer log time belongs to some other run.
                    end = min(end, observed)
            elif job.status in (JobStatus.SUBMITTED, JobStatus.QUEUED):
                continue                          # not using quota yet
            else:
                end = parse(job.completed_at)
                if end is None:
                    if job.status != JobStatus.RUNNING:
                        continue                  # finished but never observed
                    end = now
            end = min(end, start + cap, now)
            start = max(start, since)
            if end > start:
                u[f"{kind}_hours"] += (end - start).total_seconds() / 3600
        for u in usage.values():
            u["gpu_hours"] = round(u["gpu_hours"], 2)
            u["tpu_hours"] = round(u["tpu_hours"], 2)
        return usage

    def refresh_runtimes(self) -> int:
        """
        Fill in `runtime_seconds` from Kaggle logs for finished accelerator
        jobs in the current quota week that don't have it yet. Makes one
        `kaggle kernels logs` call per such job. Returns how many were updated.
        """
        since, _ = config.quota_window()
        updated = 0
        jobs = self.list_jobs_strict(limit=10_000)  # newest first
        latest = {}
        for job in jobs:
            latest.setdefault(job.kernel_id, job.id)
        for job in jobs:
            pinned_version = (
                job.remote_version_source in {"push_ack", "operator_attestation"}
                and str(job.remote_version_after or "").isdigit()
                and int(str(job.remote_version_after or "0")) > 0
            )
            # Exact-version selectors let acknowledged/manual-attested runs
            # be measured independently. Legacy rows without a pinned version
            # remain latest-only and must never consume a newer run's logs.
            if (job.runtime_seconds is not None or not (job.started_at or job.submitted_at)
                    or (not pinned_version and latest[job.kernel_id] != job.id)
                    or accelerator_kind(job) is None
                    or job.status not in _FINISHED
                    or (job.completed_at or job.started_at or job.submitted_at) < since.isoformat()):
                continue
            if self._record_runtime(job):
                self.save_job(job)
                updated += 1
        return updated

    def _record_runtime(self, job: JobRecord, logs: str | None = None) -> bool:
        """Set job.runtime_seconds from its Kaggle logs. Returns True if set."""
        if logs is None:
            account = self.account_manager.get_account(job.account_id)
            if not account:
                return False
            if job.run_origin == "external":
                try:
                    self._assert_external_run_is_latest(job)
                except ExternalRunSupersededError:
                    raise
                except Exception:
                    return False
            kernel_ref = job.kernel_id
            if job.run_origin != "external" and job.remote_version_source in {
                "push_ack", "operator_attestation"
            }:
                try:
                    version = self._validated_kernel_version(job.remote_version_after or "")
                except ValueError:
                    return False
                kernel_ref = f"{job.kernel_id}/{version}"
            elif job.run_origin != "external" and self._superseded(job):
                # Do not attribute a newer version's log duration to a legacy
                # row whose exact Kaggle version was never recorded.
                return False
            try:
                proc = self.account_manager.run_kaggle(
                    account, ["kernels", "logs", kernel_ref], timeout=60,
                )
            except Exception:
                return False
            if proc.returncode != 0:
                return False
            logs = proc.stdout or ""
            if job.run_origin == "external":
                try:
                    self._assert_external_run_is_latest(job)
                except ExternalRunSupersededError:
                    raise
                except Exception:
                    return False
        runtime = runtime_from_logs(logs)
        if runtime is None:
            return False
        job.runtime_seconds = round(runtime, 1)
        return True

    def get_job(self, job_id: str) -> JobRecord | None:
        """
        A job by id or, failing that, by kernel slug or kernel id. A slug that
        was pushed several times (re-runs, chunks of a chained run) means its
        newest job.
        """
        with self._lock:
            jobs = self.storage.load_jobs_strict()["jobs"]
            for j in jobs:
                if j.get("id") == job_id:
                    return JobRecord.from_dict(j)
            matches = [j for j in jobs if job_id and job_id in (j.get("kernel_slug"), j.get("kernel_id"))]
            if not matches:
                return None
            return JobRecord.from_dict(max(matches, key=lambda j: j.get("created_at") or ""))

    def _superseded_at(
        self,
        job: JobRecord,
        *,
        jobs: list[JobRecord] | None = None,
    ) -> datetime | None:
        """Return the first later push time that supersedes this kernel run.

        A prior push may be outcome-unknown and therefore have no
        ``submitted_at`` or ``started_at``. A subsequently acknowledged version
        still proves the old latest-version endpoint has been overwritten.
        Compare execution markers rather than row creation order because jobs
        may spend time in the queue before they are actually pushed.
        """
        if not job.kernel_id:
            return None

        def parse_utc(value: str | None) -> datetime | None:
            if not value:
                return None
            try:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                return None
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC)

        old_marker = parse_utc(
            job.submitted_at or job.started_at or job.push_invoked_at or job.created_at
        )
        if old_marker is None:
            return None

        candidates = jobs if jobs is not None else self.list_jobs_strict(limit=10_000)
        later_pushes: list[datetime] = []
        for candidate in candidates:
            if (
                candidate.id == job.id
                or candidate.account_id != job.account_id
                or candidate.kernel_id.casefold() != job.kernel_id.casefold()
            ):
                continue
            candidate_marker = parse_utc(candidate.submitted_at or candidate.started_at)
            if candidate_marker is not None and candidate_marker > old_marker:
                later_pushes.append(candidate_marker)

        return min(later_pushes) if later_pushes else None

    def _superseded(
        self,
        job: JobRecord,
        *,
        jobs: list[JobRecord] | None = None,
    ) -> bool:
        """True when a later submitted record supersedes this kernel execution."""
        return self._superseded_at(job, jobs=jobs) is not None

    def _annotate_internal_run_superseded(self, job: JobRecord) -> JobRecord:
        """Annotate an old version without replacing its last verified status.

        Legacy rows without an exact recorded version cannot safely use the
        latest-version endpoint after a later push. Preserve their last
        observation and reservation; never copy the newer version's status.
        """
        if job.status in _FINISHED:
            return job
        message = (
            "A newer version of this Kaggle kernel was acknowledged, but this legacy row "
            "has no exact version identity. KaggleFleet cannot safely query the latest "
            "version on its behalf; the last observation and accelerator reservation "
            "remain until this run is reconciled."
        )
        if job.status_poll_error == message:
            return job
        job.status_poll_next_at = None
        job.status_poll_error = message
        job.last_log_snippet = message
        self.save_job(job)
        return job

    def _assert_external_run_is_latest(self, job: JobRecord) -> None:
        """Fail closed unless Kaggle still lists this exact external run as latest."""
        if getattr(job, "external_run_superseded", False):
            raise ExternalRunSupersededError(
                "This external execution was already superseded by a newer run."
            )
        if job.run_origin != "external" or not job.external_run_key:
            raise RuntimeError("External run has no verified lastRunTime identity.")
        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise RuntimeError("The linked Kaggle account for this external run is unavailable.")
        from .external_runs import list_owned_kernels

        rows = list_owned_kernels(self.account_manager, account, page_size=100)
        current = next((row for row in rows if row["ref"] == job.kernel_id), None)
        if current is None or current["last_run_time"] != job.external_run_key:
            raise ExternalRunSupersededError(
                "A newer Kaggle run may have replaced this external run. "
                "Refresh the Dashboard to track the latest run before reading logs or outputs."
            )

    def verify_external_run_identity(self, job_id: str) -> JobRecord:
        """Verify that an external job still matches the kernel's latest Kaggle run.

        When Kaggle reports a newer lastRunTime, mark the old record uncertain
        before propagating the error so callers can stop a live log stream.
        """
        job = self.get_job(job_id)
        if job is None:
            raise ValueError(f"Job '{job_id}' not found")
        if job.run_origin != "external":
            return job
        try:
            self._assert_external_run_is_latest(job)
        except ExternalRunSupersededError as exc:
            self._mark_external_run_superseded(job, str(exc))
            raise
        return job

    def _mark_external_run_superseded(self, job: JobRecord, message: str) -> JobRecord:
        """Retain an external history record without treating it as a live run."""
        previous = job.status
        job.status = JobStatus.UNKNOWN
        job.status_uncertain = True
        job.external_run_superseded = True
        job.status_poll_next_at = None
        job.status_poll_error = (
            "This external execution has been superseded by a newer run of the same Kaggle kernel. "
            "Its historical status cannot be refreshed through Kaggle's latest-run endpoint."
        )
        job.error_message = message
        job.last_checked_at = utc_now_iso()
        self.save_job(job)
        self.notify_status_transition(previous, job, output=message)
        return job

    def save_job(self, job: JobRecord) -> None:
        """Persist updated job record to storage."""
        with self._lock, self.storage.transaction():
            doc = self.storage.load_jobs_strict()
            jobs_list = doc["jobs"]
            updated = False
            for idx, item in enumerate(jobs_list):
                if item.get("id") == job.id:
                    record = job.to_dict()
                    old_events = item.get("notification_events")
                    old_events = old_events if isinstance(old_events, list) else []
                    new_events = job.notification_events or []
                    record["notification_events"] = list(dict.fromkeys(
                        old_events + list(new_events)
                    ))
                    job.notification_events = record["notification_events"]
                    if item.get("stopped_at") and not job.stopped_at:
                        # `run stop` deleted the kernel while this copy was being
                        # polled; a stale RUNNING must not bring the job back.
                        for key in ("status", "stopped_at", "completed_at", "error_message"):
                            record[key] = item.get(key)
                    jobs_list[idx] = record
                    updated = True
                    break
            if not updated:
                jobs_list.append(job.to_dict())
            doc["jobs"] = jobs_list
            self.storage.save_jobs(doc)

    def _save_new_job_if_target_available(
        self,
        job: JobRecord,
        *,
        reservation_id: str | None = None,
    ) -> None:
        """Atomically check target conflicts and persist a new job."""
        with self._lock, self.storage.transaction():
            jobs_doc = self.storage.load_jobs_strict()
            jobs = jobs_doc["jobs"]
            job_records = [JobRecord.from_dict(raw) for raw in jobs]

            for existing in job_records:
                # If a newer acknowledged push already replaced this same
                # kernel version, its old UNKNOWN/RUNNING row is history, not
                # an unresolved target reservation.
                if self._superseded(existing, jobs=job_records):
                    continue
                if job.kernel_id and existing.kernel_id:
                    same_target = job.kernel_id == existing.kernel_id
                else:
                    # Fail closed for legacy records with no kernel identity.
                    same_target = bool(
                        job.notebook_id
                        and job.notebook_id == existing.notebook_id
                    )

                # Preserve 0.4.0's legacy same-kernel rerun behavior.
                # Strict target fencing applies whenever either record belongs
                # to the Experiment Controller or carries source provenance.
                strict_target = bool(
                    job.notebook_id
                    or job.source_hash
                    or job.reservation_id
                    or existing.notebook_id
                    or existing.source_hash
                    or existing.reservation_id
                )
                active = existing.status in _ACTIVE or (
                    existing.status_uncertain
                    and existing.status not in _FINISHED
                )
                parallel_version = bool(
                    job.reservation_id
                    and job.notebook_id
                    and job.notebook_id == existing.notebook_id
                    and job.kernel_id.casefold() == existing.kernel_id.casefold()
                    and has_acknowledged_kernel_version(existing)
                )
                if strict_target and same_target and active and not parallel_version:
                    raise ValueError(
                        f"Job '{existing.id}' is {existing.status}"
                        f"{' (uncertain)' if existing.status_uncertain else ''} "
                        "for this notebook/kernel without a safe version acknowledgement; "
                        "inspect Kaggle before starting another run."
                    )

            # Strict loading is intentional: corrupt confirmation state must
            # never be interpreted as an empty reservation list.
            pending = self.storage.load_pending_runs().get("confirmations", [])
            for confirmation in pending:
                if confirmation.get("status") != "submitting":
                    continue
                if (
                    reservation_id
                    and confirmation.get("confirmation_id") == reservation_id
                ):
                    continue

                confirmation_kernel = str(confirmation.get("kernel_id") or "").strip()
                if job.kernel_id and confirmation_kernel:
                    same_target = job.kernel_id == confirmation_kernel
                else:
                    same_target = bool(
                        job.notebook_id
                        and job.notebook_id == confirmation.get("notebook_id")
                    )
                if same_target:
                    raise ValueError(
                        f"Confirmation '{confirmation.get('confirmation_id')}' "
                        "is already submitting for this notebook/kernel; "
                        "wait for it to resolve."
                    )

            jobs.append(job.to_dict())
            jobs_doc["jobs"] = jobs
            self.storage.save_jobs(jobs_doc)

    def submit_job(
        self,
        options: RunOptions,
        queue_item_id: str | None = None,
        chain_index: int | None = None,
        *,
        expected_source_hash: str | None = None,
        notebook_id: str | None = None,
        reservation_id: str | None = None,
    ) -> JobRecord:
        """
        Resolve the account, run preflight, prepare staging and atomically
        register the job after checking for active target conflicts.

        Raises PreflightError when a check fails and options.force is off.
        """
        # Controller-created runs must stage from the exact confirmed snapshot.
        # Validate it before inspection and before any job is registered.
        if expected_source_hash is not None:
            if (
                not isinstance(expected_source_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_source_hash)
            ):
                raise ValueError("Invalid expected source hash.")

            source_candidate = Path(options.notebook).expanduser()
            if source_candidate.is_symlink() or not source_candidate.is_file():
                raise ValueError("Confirmed source snapshot is missing or invalid.")

            if sha256_file(source_candidate) != expected_source_hash:
                raise ValueError(
                    "Source snapshot hash does not match the confirmed preflight."
                )

        nb_info, nb_data = self.notebook_manager.inspect_notebook(options.notebook)
        # Re-check immediately after inspection to detect changes that occurred
        # between the initial hash verification and reading the notebook.
        if expected_source_hash is not None:
            if source_candidate.is_symlink() or not source_candidate.is_file():
                raise ValueError("Confirmed source snapshot changed during inspection.")
            if sha256_file(source_candidate) != expected_source_hash:
                raise ValueError(
                    "Source snapshot hash changed during notebook inspection."
                )

        cells = nb_data.get("cells") if isinstance(nb_data, dict) else None
        has_executable_code = bool(
            isinstance(cells, list)
            and any(
                isinstance(cell, dict)
                and cell.get("cell_type") == "code"
                and _source_text(cell).strip()
                for cell in cells
            )
        )
        account, auto_routed = self.resolve_account(
            options.account_id,
            options,
            use_actual_quota=has_executable_code,
        )
        checks = self.preflight_check(options, account, nb_data)
        if any(c["level"] == "error" for c in checks):
            raise PreflightError(checks)

        title = options.title or options.slug or nb_info.title
        slug = validate_slug(options.slug) or self.notebook_manager.derive_slug(title)
        # Persist the resolved pair so staging metadata, JobRecord and later
        # monitoring all refer to the same Kaggle kernel identity.
        options.title = title
        options.slug = slug
        kernel_id = f"{account.username}/{slug}"

        job_ts = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"job_{job_ts}_{slug[:12]}_{uuid.uuid4().hex[:4]}"

        staging_path = self.notebook_manager.prepare_staging(
            job_id=job_id,
            notebook_path=nb_info.path,
            options=options,
            account=account,
        )

        try:
            staged_hash = None
            staged_metadata_hash = None
            expected_staged_hash = expected_source_hash

            if expected_source_hash is not None:
                if staging_path.is_symlink() or not staging_path.is_dir():
                    raise ValueError("Invalid staging directory.")

                staged_notebook = staging_path / Path(nb_info.path).name
                if staged_notebook.is_symlink() or not staged_notebook.is_file():
                    raise ValueError("Staged notebook is missing or invalid.")

                # Reproduce the intended transformations independently from
                # the file written by prepare_staging(). This allows approved
                # strip_outputs/params changes without accepting arbitrary
                # staging mutations.
                if options.strip_outputs or options.params:
                    expected_data = nb_data
                    if options.strip_outputs:
                        expected_data = self.notebook_manager.strip_cell_outputs(
                            expected_data
                        )
                    if options.params:
                        expected_data = inject_parameters(
                            expected_data,
                            options.params,
                        )

                    expected_bytes = json.dumps(
                        expected_data,
                        indent=1,
                    ).encode("utf-8")
                    expected_staged_hash = hashlib.sha256(
                        expected_bytes
                    ).hexdigest()

                staged_hash = sha256_file(staged_notebook)
                if staged_hash != expected_staged_hash:
                    raise ValueError(
                        "Staged notebook hash does not match the expected "
                        "source snapshot and approved transformations."
                    )

                metadata_path = staging_path / "kernel-metadata.json"
                if metadata_path.is_symlink() or not metadata_path.is_file():
                    raise ValueError("Staged kernel metadata is missing or invalid.")
                try:
                    staged_metadata = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError("Staged kernel metadata is not valid JSON.") from exc

                expected_metadata = self.notebook_manager.generate_kernel_metadata(
                    options, account, staged_notebook
                )
                if staged_metadata != expected_metadata:
                    raise ValueError(
                        "Staged kernel metadata does not match the approved run configuration."
                    )
                staged_metadata_hash = sha256_file(metadata_path)

            # Ensure the confirmed snapshot remained intact throughout staging.
            if expected_source_hash is not None:
                if source_candidate.is_symlink() or not source_candidate.is_file():
                    raise ValueError("Confirmed source snapshot changed during staging.")
                if sha256_file(source_candidate) != expected_source_hash:
                    raise ValueError("Source snapshot hash changed during staging.")

            accelerator = config.normalize_accelerator(options.accelerator)
            download_dir = self.outputs_dir / slug
            if reservation_id:
                download_dir = download_dir / job_id

            job = JobRecord(
                id=job_id,
                account_id=account.id,
                username=account.username,
                kernel_slug=slug,
                kernel_id=kernel_id,
                title=title,
                notebook_path=nb_info.path,
                staging_path=str(staging_path),
                version_label=options.version_label,
                accelerator=accelerator,
                enable_gpu=options.enable_gpu,
                enable_internet=options.enable_internet,
                dataset_sources=options.dataset_sources,
                competition_sources=options.competition_sources,
                kernel_sources=options.kernel_sources,
                model_sources=options.model_sources,
                status=JobStatus.QUEUED,
                created_at=utc_now_iso(),
                auto_routed=auto_routed,
                preflight_warnings=[c["message"] for c in checks],
                auto_download=options.auto_download,
                download_dir=str(download_dir),
                queue_item_id=queue_item_id,
                params=dict(options.params or {}),
                strip_outputs=options.strip_outputs,
                chain_index=chain_index,
                notebook_id=notebook_id,
                source_hash=expected_source_hash,
                staged_notebook_hash=staged_hash,
                staged_metadata_hash=staged_metadata_hash,
                local_snapshot_path=(
                    str(Path(options.notebook).expanduser().resolve())
                    if expected_source_hash is not None else None
                ),
                reservation_id=reservation_id,
            )

            self._save_new_job_if_target_available(
                job,
                reservation_id=reservation_id,
            )
            return job

        except Exception:
            shutil.rmtree(staging_path, ignore_errors=True)
            raise

    def push_job(
        self,
        job_id: str,
        timeout: int | None = None,
        accelerator: str | None = None,
        notify_rejection: bool = True,
    ) -> JobRecord:
        """
        Push one prepared job with durable submission intent.

        The target lock serializes pushes for the same Kaggle account/kernel.
        Inside the process-wide storage transaction, account-wide accelerator
        capacity is checked atomically with the durable invocation marker, so
        pushes for different kernels cannot overbook the same account. A
        persisted invocation marker makes retries fail closed after crashes.
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        # Controller source and metadata integrity is verified after the
        # process-wide target lock is acquired, immediately before the
        # durable push marker is written.
        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' for job not found")

        target_acc = config.normalize_accelerator(accelerator or job.accelerator)
        cmd = ["kernels", "push", "-p", str(job.staging_path)]
        if target_acc and target_acc != "None":
            cmd.extend(["--accelerator", target_acc])
        if timeout:
            cmd.extend(["-t", str(int(timeout))])

        with self.storage.target_lock(job.account_id, job.kernel_id):
            # Re-read after acquiring the process-wide target lock.
            with self._lock, self.storage.transaction():
                doc = self.storage.load_jobs_strict()
                jobs = doc["jobs"]
                index = next(
                    (i for i, item in enumerate(jobs) if item.get("id") == job_id),
                    None,
                )
                if index is None:
                    raise ValueError(f"Job '{job_id}' not found")

                job = JobRecord.from_dict(jobs[index])

                # A previously invoked push must never be repeated for this
                # same JobRecord. A stale invocation is conservatively UNKNOWN.
                if job.push_invoked_at and job.submission_phase != "rejected":
                    if job.submission_phase == "push_invoked":
                        job.status = JobStatus.UNKNOWN
                        job.status_uncertain = True
                        job.submission_phase = "outcome_unknown"
                        job.error_message = (
                            "A previous process stopped after recording push "
                            "invocation. Inspect Kaggle before retrying."
                        )
                        job.last_log_snippet = job.error_message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                    return job

                # Verify the latest persisted controller provenance while the
                # target lock is held. This closes the pre-lock mutation window.
                if (
                    job.source_hash is not None
                    or job.local_snapshot_path is not None
                ):
                    try:
                        self._verify_controller_source_integrity(job)
                    except (OSError, ValueError, TypeError) as exc:
                        job.status = JobStatus.ERROR
                        job.status_uncertain = False
                        job.error_message = (
                            f"Source integrity verification failed: {exc}"
                        )
                        job.last_log_snippet = job.error_message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                        return job

                # Legacy jobs already acknowledged before durable markers were
                # introduced must not be pushed again under the same job ID.
                if job.started_at:
                    return job

                # An unresolved push for this target fences every other job.
                job_records = [JobRecord.from_dict(raw) for raw in jobs]
                for existing in job_records:
                    if existing.id == job.id:
                        continue
                    if (
                        existing.account_id != job.account_id
                        or existing.kernel_id.casefold() != job.kernel_id.casefold()
                    ):
                        continue
                    # A later acknowledged/submitted version already proves
                    # that Kaggle moved this target forward. Historical UNKNOWN
                    # rows from the previous version must not block this push.
                    if self._superseded(existing, jobs=job_records):
                        continue

                    unresolved = (
                        existing.status == JobStatus.UNKNOWN
                        or (
                            existing.status_uncertain
                            and existing.status not in _FINISHED
                        )
                        or (
                            existing.push_invoked_at is not None
                            and existing.submission_phase not in (
                                "acknowledged",
                                "rejected",
                            )
                        )
                    )
                    if unresolved:
                        job.status = JobStatus.ERROR
                        job.status_uncertain = False
                        job.submission_phase = "blocked_by_uncertain_target"
                        job.error_message = (
                            f"Job '{existing.id}' has an uncertain push outcome "
                            "for this account/kernel. Inspect Kaggle before "
                            "starting another run."
                        )
                        job.last_log_snippet = job.error_message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                        return job

                # Capacity check and the write-ahead marker below share this
                # process-wide storage transaction. Different kernels may
                # hold different target locks, but they cannot both observe
                # the same last free account slot before either reservation
                # is persisted.
                if accelerator_kind(job) is not None:
                    active_slots = 0
                    seen_external_slots: set[tuple[str, str, str]] = set()
                    for existing in job_records:
                        if existing.id == job.id or existing.account_id != job.account_id:
                            continue
                        if existing.run_origin == "external" and existing.external_run_key:
                            external_identity = (
                                existing.account_id,
                                existing.kernel_id.casefold(),
                                existing.external_run_key,
                            )
                            if external_identity in seen_external_slots:
                                continue
                            seen_external_slots.add(external_identity)
                        if occupies_accelerator_session(existing):
                            active_slots += 1
                    if active_slots >= config.MAX_ACCELERATOR_SESSIONS:
                        message = (
                            f"Account '{account.username}' already has {active_slots} "
                            f"active accelerator sessions (Kaggle limit: "
                            f"{config.MAX_ACCELERATOR_SESSIONS}). This job was not "
                            "submitted and can be retried when a session is free."
                        )
                        job.status = JobStatus.ERROR
                        job.status_uncertain = False
                        job.completed_at = utc_now_iso()
                        job.submission_phase = "blocked_account_capacity"
                        job.error_message = message
                        job.last_log_snippet = message
                        jobs[index] = job.to_dict()
                        doc["jobs"] = jobs
                        self.storage.save_jobs(doc)
                        return job

                # Durable write-ahead marker: if the process dies from this
                # point onward, recovery must assume Kaggle may have received
                # the request.
                job.remote_version_before = job.remote_version_after
                job.remote_version_after = None
                job.remote_version_source = None
                job.output_version_selected = None
                job.status_uncertain = False
                job.submission_phase = "push_invoked"
                job.push_invoked_at = utc_now_iso()
                job.exit_code = None
                job.error_message = None
                jobs[index] = job.to_dict()
                doc["jobs"] = jobs
                self.storage.save_jobs(doc)

            try:
                proc = self.account_manager.run_kaggle(
                    account, cmd, timeout=300,
                )

                stdout = (proc.stdout or "").strip()
                stderr = (proc.stderr or "").strip()
                output = "\n".join(
                    part for part in (stdout, stderr) if part
                ).strip()

                # Kaggle can report an explicit rejection while returning 0.
                lower_output = output.casefold()
                save_kernel_title_rejected = (
                    proc.returncode != 0
                    and "400 client error: bad request" in lower_output
                    and (
                        "api.kaggle.com/v1/kernels.kernelsapiservice/savekernel"
                        in lower_output
                    )
                    and "title does not resolve to the specified id" in lower_output
                )
                rejected = (
                    "kernel push error" in lower_output
                    or save_kernel_title_rejected
                )

                if proc.returncode == 0 and not rejected:
                    job.status = JobStatus.SUBMITTED
                    job.submitted_at = utc_now_iso()
                    job.started_at = None
                    job.exit_code = 0
                    job.error_message = None
                    job.status_uncertain = False
                    job.submission_phase = "acknowledged"

                    version_match = _PUSH_VERSION.search(output)
                    if version_match:
                        job.remote_version_after = version_match.group(1)
                        job.remote_version_source = "push_ack"

                    job.last_log_snippet = output

                elif rejected:
                    job.status = JobStatus.ERROR
                    job.exit_code = proc.returncode
                    job.error_message = (
                        output or "Kaggle explicitly rejected the kernel push."
                    )
                    job.status_uncertain = False
                    job.submission_phase = "rejected"
                    job.last_log_snippet = job.error_message

                    if notify_rejection:
                        self._notify_once(
                            "ERROR",
                            job,
                            f"Kaggle rejected the push: {job.error_message}",
                        )

                else:
                    # A non-zero exit without an explicit rejection does not
                    # prove that Kaggle failed to accept the request.
                    job.status = JobStatus.UNKNOWN
                    job.exit_code = proc.returncode
                    job.status_uncertain = True
                    job.submission_phase = "outcome_unknown"
                    job.error_message = (
                        "Push outcome is unknown (uncertain): Kaggle may have received "
                        "the request. Inspect Kaggle before retrying."
                    )
                    job.last_log_snippet = output or job.error_message

            except Exception as exc:
                # Timeout, process interruption, and transport errors after
                # invocation begins are ambiguous, never safe-to-retry errors.
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                job.error_message = (
                    "Push outcome is unknown (uncertain): the local client did not "
                    "receive a reliable result. Inspect Kaggle before retrying. "
                    f"Details: {exc}"
                )
                job.last_log_snippet = job.error_message

            self.save_job(job)
            self.notify_status_transition(None, job)
            return job

    def _verify_controller_source_integrity(
        self,
        job: JobRecord,
    ) -> None:
        """Verify the confirmed snapshot and the exact staged Kaggle notebook."""

        if not job.source_hash or not job.local_snapshot_path:
            raise ValueError("Incomplete source provenance.")

        snapshot_path = Path(job.local_snapshot_path).expanduser()

        if snapshot_path.is_symlink() or not snapshot_path.is_file():
            raise ValueError("Source snapshot is missing or invalid.")

        snapshot_hash = sha256_file(snapshot_path)
        if snapshot_hash != job.source_hash:
            raise ValueError("Source snapshot hash has changed.")

        staging_dir = Path(job.staging_path).expanduser()

        if staging_dir.is_symlink() or not staging_dir.is_dir():
            raise ValueError("Staging directory is missing or invalid.")

        metadata_path = staging_dir / "kernel-metadata.json"

        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise ValueError("Staging metadata is missing or invalid.")

        if (
            not isinstance(job.staged_metadata_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", job.staged_metadata_hash)
        ):
            raise ValueError("Confirmed staging metadata hash is missing or invalid.")

        metadata_hash = sha256_file(metadata_path)
        if metadata_hash != job.staged_metadata_hash:
            raise ValueError("Staging metadata integrity hash has changed.")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if not isinstance(metadata, dict):
            raise ValueError("Invalid Kaggle kernel metadata.")

        is_tpu = str(job.accelerator).startswith("Tpu")
        expected_metadata_fields = {
            "id": job.kernel_id,
            "is_private": "false",
            "language": "python",
            "kernel_type": "notebook",
            "enable_gpu": "true" if job.enable_gpu and not is_tpu and job.accelerator != "None" else "false",
            "enable_tpu": "true" if is_tpu else "false",
            "enable_internet": "true" if job.enable_internet else "false",
            "dataset_sources": job.dataset_sources or [],
            "competition_sources": job.competition_sources or [],
            "kernel_sources": job.kernel_sources or [],
            "model_sources": job.model_sources or [],
        }
        for field, expected_value in expected_metadata_fields.items():
            if metadata.get(field) != expected_value:
                raise ValueError(
                    f"Staging metadata field {field!r} differs from the confirmed run."
                )

        code_file = metadata.get("code_file")

        if (
            not isinstance(code_file, str)
            or not code_file
            or "/" in code_file
            or "\\" in code_file
            or Path(code_file).name != code_file
            or Path(code_file).suffix.lower() != ".ipynb"
        ):
            raise ValueError("Invalid notebook filename in staging metadata.")

        if code_file != snapshot_path.name:
            raise ValueError(
                "Staging metadata points to a different notebook filename."
            )

        staged_notebook = staging_dir / code_file

        if staged_notebook.is_symlink() or not staged_notebook.is_file():
            raise ValueError("Staged notebook is missing or invalid.")

        staged_hash = sha256_file(staged_notebook)
        expected_staged_hash = job.staged_notebook_hash or job.source_hash

        if not expected_staged_hash or staged_hash != expected_staged_hash:
            raise ValueError("Staged notebook hash has changed.")

    def check_status(self, job_id: str) -> JobRecord:
        """Refresh a pinned internal version or a timestamp-guarded external latest run."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        pinned_version: str | None = None
        if job.run_origin != "external" and job.remote_version_source in {
            "push_ack", "operator_attestation"
        }:
            try:
                pinned_version = self._validated_kernel_version(job.remote_version_after or "")
            except ValueError:
                job.status_uncertain = True
                job.status_poll_error = (
                    "The recorded Kaggle version identity is invalid; exact-version status "
                    "cannot be queried safely."
                )
                job.last_checked_at = utc_now_iso()
                self.save_job(job)
                return job

        # A later push only supersedes unpinned legacy rows. Kaggle's CLI accepts
        # owner/kernel-slug/version for status, logs and output, so a verified old
        # version can continue to be polled without reading the newer version.
        if job.run_origin != "external" and pinned_version is None and self._superseded(job):
            return self._annotate_internal_run_superseded(job)

        if (
            job.status == JobStatus.UNKNOWN
            and job.status_uncertain
            and not pinned_version
            and not (
                job.run_origin == "external"
                and bool(job.external_run_key)
                and not getattr(job, "external_run_superseded", False)
            )
        ):
            # An unacknowledged submission has no trustworthy version selector.
            # External runs have a durable lastRunTime identity and are checked below.
            return job
        if getattr(job, "external_run_superseded", False):
            return job

        account = self.account_manager.get_account(job.account_id)
        if not account:
            return job
        if job.run_origin == "external":
            try:
                self._assert_external_run_is_latest(job)
            except ExternalRunSupersededError as exc:
                return self._mark_external_run_superseded(
                    job,
                    "Kaggle no longer confirms this external run as the latest version. "
                    "A newer run may have started; refresh discovery before polling it again. "
                    f"Details: {exc}",
                )
            except Exception as exc:
                job.last_log_snippet = (
                    f"External run identity check failed: {type(exc).__name__}"
                )
                self.save_job(job)
                return job

        if job.status in _FINISHED and not (
            pinned_version and job.status_uncertain and job.status != JobStatus.DOWNLOADED
        ):
            return job

        kernel_ref = f"{job.kernel_id}/{pinned_version}" if pinned_version else job.kernel_id
        now = utc_now_iso()

        def mark_poll_failure(message: str) -> None:
            job.status_uncertain = True
            job.status_poll_failures = min(int(job.status_poll_failures or 0) + 1, 32)
            delay = min(60 * (2 ** min(job.status_poll_failures - 1, 8)), 15 * 60)
            job.status_poll_next_at = (
                datetime.now(UTC) + timedelta(seconds=delay)
            ).isoformat()
            job.status_poll_error = message
            job.last_checked_at = now

        try:
            proc = self.account_manager.run_kaggle(
                account, ["kernels", "status", kernel_ref], timeout=30,
            )
            output = (proc.stdout or proc.stderr or "").strip()

            # A failed query says nothing about the session. Preserve the last
            # state and keep the accelerator reservation while the exact version
            # remains unverified.
            if proc.returncode != 0:
                job.last_log_snippet = f"Status check failed: {output[:300]}"
                if pinned_version:
                    mark_poll_failure(
                        f"Kaggle exact-version status refresh failed for version {pinned_version}."
                    )
                elif job.run_origin == "external":
                    mark_poll_failure("External run status refresh failed; retry scheduled.")
                self.save_job(job)
                return job

            # External runs have no numeric version identity in the list CSV.
            # Re-check lastRunTime after the latest-only query to prevent a newer
            # run racing this request. Internal versioned runs do not need this
            # latest-run fence because their CLI selector is explicitly pinned.
            if job.run_origin == "external":
                try:
                    self._assert_external_run_is_latest(job)
                except ExternalRunSupersededError as exc:
                    return self._mark_external_run_superseded(
                        job,
                        "A newer Kaggle run replaced this external run while its status "
                        "was being checked. Refresh discovery to track the new run. "
                        f"Details: {exc}",
                    )
                except Exception as exc:
                    job.last_log_snippet = (
                        f"External run identity check failed after status query: {type(exc).__name__}"
                    )
                    self.save_job(job)
                    return job

            previous = job.status
            state = kernel_state(output, kernel_ref)
            if state is None and (pinned_version or job.run_origin == "external"):
                scope = f"version {pinned_version}" if pinned_version else "external run"
                mark_poll_failure(f"Kaggle returned an unrecognized status for {scope}.")
            elif state is not None:
                if pinned_version:
                    job.status_uncertain = False
                    job.status_observed_at = now
                    job.status_observed_source = "kaggle_cli_pinned"
                    job.status_observed_version = pinned_version
                    job.status_poll_error = None
                    job.status_poll_failures = 0
                    job.status_poll_next_at = None
                elif job.run_origin == "external":
                    job.status_uncertain = False
                    job.status_poll_error = None
                    job.status_poll_failures = 0
                    job.status_poll_next_at = None
                    job.external_run_superseded = False
                    job.error_message = None

            if state == JobStatus.COMPLETE:
                job.status = JobStatus.COMPLETE
                if not job.completed_at:
                    job.completed_at = now
                if job.status_observed_source == "kaggle_cli_pinned":
                    job.error_message = None
            elif state in (JobStatus.RUNNING, JobStatus.QUEUED):
                job.status = state
                if state == JobStatus.QUEUED and not job.queued_at:
                    job.queued_at = now
                if state == JobStatus.RUNNING and not job.started_at:
                    job.started_at = now
                if job.status_observed_source == "kaggle_cli_pinned":
                    job.error_message = None
            elif state == JobStatus.ERROR:
                job.status = JobStatus.ERROR
                job.error_message = output
                if not job.completed_at:
                    job.completed_at = now
            elif state == JobStatus.CANCELLED:
                job.status = JobStatus.CANCELLED
                if not job.completed_at:
                    job.completed_at = now
                if job.status_observed_source == "kaggle_cli_pinned":
                    job.error_message = None

            job.last_checked_at = now
            job.last_log_snippet = output
            if job.status in _FINISHED and job.runtime_seconds is None:
                try:
                    self._record_runtime(job)
                except ExternalRunSupersededError as exc:
                    return self._mark_external_run_superseded(
                        job,
                        "The external run changed while runtime logs were being read. "
                        "Its status is now uncertain; discover the newer run before "
                        f"requesting logs or outputs again. Details: {exc}",
                    )
            self.save_job(job)
            self.notify_status_transition(previous, job, output=output)

        except Exception as exc:
            job.last_log_snippet = f"Status check error: {type(exc).__name__}"
            if pinned_version:
                mark_poll_failure(
                    f"Could not refresh Kaggle version {pinned_version} status ({type(exc).__name__})."
                )
            self.save_job(job)

        return job

    def get_logs(self, job_id: str, follow: bool = False) -> str:
        """Fetch kernel logs via `kaggle kernels logs`."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")
        if job.run_origin == "external":
            try:
                self._assert_external_run_is_latest(job)
            except ExternalRunSupersededError as exc:
                self._mark_external_run_superseded(job, str(exc))
                return str(exc)
            except Exception as exc:
                return str(exc)

        kernel_ref = job.kernel_id
        if job.run_origin != "external" and job.remote_version_source in {
            "push_ack", "operator_attestation"
        }:
            version = self._validated_kernel_version(job.remote_version_after or "")
            kernel_ref = f"{job.kernel_id}/{version}"
        elif job.run_origin != "external" and self._superseded(job):
            return (
                "Logs are unavailable for this superseded legacy run: the exact "
                "Kaggle version was not recorded, and the CLI would return logs "
                "from a newer version instead."
            )

        cmd = ["kernels", "logs", kernel_ref]
        if follow:
            cmd.append("-f")

        try:
            proc = self.account_manager.run_kaggle(account, cmd, timeout=60)
            if job.run_origin == "external":
                try:
                    self._assert_external_run_is_latest(job)
                except ExternalRunSupersededError as exc:
                    self._mark_external_run_superseded(job, str(exc))
                    return str(exc)
                except Exception as exc:
                    return str(exc)

            stdout = proc.stdout if isinstance(proc.stdout, str) else ""
            stderr = proc.stderr if isinstance(proc.stderr, str) else ""
            return_code = getattr(proc, "returncode", 0)
            if return_code != 0:
                # A newline-only stdout is truthy and used to hide the useful
                # Kaggle CLI error in stderr. Treat whitespace as empty and
                # surface the actual command failure instead of a blank log.
                detail = stderr.strip() or stdout.strip()
                message = (
                    "Error fetching logs: `kaggle kernels logs` exited with "
                    f"status {return_code}."
                )
                return f"{message}\n{detail}" if detail else message

            # Kaggle CLI versions can emit a bare newline on stdout while the
            # actual payload is in stderr. Prefer non-whitespace stdout, then
            # non-whitespace stderr. Never return a visually empty one-char log.
            logs = stdout if stdout.strip() else stderr
            has_log_output = bool(logs.strip())
            if not has_log_output:
                logs = (
                    "Kaggle has not returned any log lines for this run yet. "
                    "The run may still be starting, or Kaggle may not have "
                    "published its notebook logs. Refresh again shortly."
                )

            # Update last snippet only with actual CLI output, not the
            # explanatory empty-log message or a command error.
            lines = logs.strip().splitlines() if has_log_output else []
            if lines:
                job.last_log_snippet = "\n".join(lines[-10:])
                if job.status in _FINISHED and job.runtime_seconds is None:
                    self._record_runtime(job, logs)
                self.save_job(job)
            return logs
        except Exception as e:
            return f"Error fetching logs: {e}"

    @contextmanager
    def stream_logs(self, job_id: str) -> Iterator[Any]:
        """Stream logs for an acknowledged internal version or a guarded external latest run."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        external = job.run_origin == "external"
        if external:
            # Kaggle's logs endpoint exposes the latest kernel run, not a
            # timestamp-pinned historical run. Verify the discovered identity
            # before opening it and again immediately after process startup.
            self.verify_external_run_identity(job.id)

        kernel_ref = job.kernel_id
        if not external and job.remote_version_source in {
            "push_ack", "operator_attestation"
        }:
            version = self._validated_kernel_version(
                job.remote_version_after or ""
            )
            kernel_ref = f"{job.kernel_id}/{version}"
        elif not external and self._superseded(job):
            raise ValueError(
                "Live logs are unavailable for this superseded legacy run: its exact "
                "Kaggle version was not recorded, so the CLI could return a newer run's logs."
            )

        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")

        command = ["kernels", "logs", kernel_ref, "--follow"]
        with self.account_manager.stream_kaggle(account, command) as proc:
            if external:
                self.verify_external_run_identity(job.id)
            yield proc

    @staticmethod
    def _validated_kernel_version(version: str | int) -> str:
        value = str(version).strip()
        if not re.fullmatch(r"[1-9][0-9]*", value):
            raise ValueError("Kaggle kernel version must be a positive integer.")
        return value

    def list_kernel_output_files(self, job_id: str, version: str | int) -> list[dict[str, Any]]:
        """List artifacts from an exact internal version or timestamp-bound external latest run."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")
        external = job.run_origin == "external"
        if external:
            expected_selector = f"external-latest:{job.external_run_key or ''}"
            if not job.external_run_key or str(version) != expected_selector:
                raise ValueError("External outputs are available only for the discovered latest run.")
            self._assert_external_run_is_latest(job)
            kernel_ref = job.kernel_id
        else:
            version_value = self._validated_kernel_version(version)
            if (
                job.remote_version_source in {"push_ack", "operator_attestation"}
                and job.remote_version_after != version_value
            ):
                raise ValueError(
                    f"Requested version {version_value} does not match recorded run version "
                    f"{job.remote_version_after}."
                )
            kernel_ref = f"{job.kernel_id}/{version_value}"

        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")

        page_token: str | None = None
        seen_tokens: set[str] = set()
        seen_names: set[str] = set()
        normalized: list[dict[str, Any]] = []
        max_pages = 1000

        for _page_number in range(max_pages):
            command = ["kernels", "files", kernel_ref, "--csv", "--page-size", "200"]
            if page_token:
                command.extend(["--page-token", page_token])
            proc = self.account_manager.run_kaggle(account, command, timeout=120)
            if proc.returncode != 0:
                detail = (
                    proc.stderr or proc.stdout
                    or "Kaggle CLI returned a non-zero exit code."
                ).strip()
                raise RuntimeError(f"Could not list output files for {kernel_ref}: {detail}")

            raw_output = proc.stdout or ""
            token_matches = list(re.finditer(
                r"(?im)^\s*Next\s+page\s+token:\s*(.*?)\s*$", raw_output,
            ))
            if len(token_matches) > 1:
                raise RuntimeError(
                    "Kaggle CLI returned more than one pagination token for a single page."
                )
            next_token = token_matches[0].group(1).strip() if token_matches else None
            if token_matches:
                raw_output = (
                    raw_output[:token_matches[0].start()]
                    + raw_output[token_matches[0].end():]
                )

            try:
                lines = raw_output.splitlines()
                header_line = None
                for index, line in enumerate(lines):
                    if not line.strip():
                        continue
                    candidate_fields = next(csv.reader([line]), [])
                    candidate_headers = {
                        re.sub(r"[^a-z0-9]", "", field.lower())
                        for field in candidate_fields
                    }
                    if candidate_headers.intersection({"name", "filename", "file"}):
                        header_line = index
                        break
                if header_line is None:
                    raise RuntimeError(
                        "Kaggle CLI CSV listing is missing a recognized filename column."
                    )

                reader = csv.DictReader(io.StringIO("\n".join(lines[header_line:])))
                fieldnames = reader.fieldnames or []
                normalized_headers = {
                    re.sub(r"[^a-z0-9]", "", name.lower()): name
                    for name in fieldnames
                }
                name_key = next(
                    (normalized_headers[key] for key in ("name", "filename", "file")
                     if key in normalized_headers), None,
                )
                if name_key is None:
                    raise RuntimeError(
                        "Kaggle CLI CSV listing is missing a recognized filename column."
                    )
                size_key = next(
                    (normalized_headers[key] for key in
                     ("size", "sizebytes", "filesize", "filesizebytes", "totalbytes")
                     if key in normalized_headers), None,
                )
                for item in reader:
                    name = (item.get(name_key) or "").strip()
                    if not name:
                        continue
                    if Path(name).name != name or "\\" in name or "/" in name:
                        raise RuntimeError("Kaggle CLI returned an unsafe output filename.")
                    if name in seen_names:
                        raise RuntimeError(
                            f"Kaggle CLI repeated output filename '{name}' across pages."
                        )
                    seen_names.add(name)
                    raw_size = item.get(size_key) if size_key else None
                    try:
                        size_value = int(raw_size) if raw_size not in (None, "") else None
                    except (TypeError, ValueError):
                        size_value = None
                    normalized.append({"name": name, "size_bytes": size_value})
            except (csv.Error, UnicodeError) as exc:
                raise RuntimeError("Kaggle CLI returned invalid CSV for kernel output files.") from exc

            if not next_token:
                if external:
                    self._assert_external_run_is_latest(job)
                return normalized
            if next_token in seen_tokens:
                raise RuntimeError(
                    "Kaggle CLI repeated a pagination token; output listing was stopped safely."
                )
            seen_tokens.add(next_token)
            page_token = next_token

        raise RuntimeError(
            f"Kaggle CLI output listing exceeded the safety limit of {max_pages} pages."
        )

    def download_kernel_output_file(
        self,
        job_id: str,
        remote_name: str,
        version: str | int,
        output_dir: str | Path,
        progress_callback: Any | None = None,
    ) -> str:
        """Download one file from an exact internal version or guarded external latest run.

        With a callback, stream Kaggle CLI output and translate any progress
        indicator it emits. The CLI does not expose a byte counter on every
        version, so callers must not invent a percentage when it omits one.
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")
        external = job.run_origin == "external"
        if external:
            expected_selector = f"external-latest:{job.external_run_key or ''}"
            if not job.external_run_key or str(version) != expected_selector:
                raise ValueError("External outputs are available only for the discovered latest run.")
            version_value = None
            self._assert_external_run_is_latest(job)
        else:
            version_value = self._validated_kernel_version(version)
            if (
                job.remote_version_source in {"push_ack", "operator_attestation"}
                and job.remote_version_after != version_value
            ):
                raise ValueError(
                    f"Requested version {version_value} does not match recorded run version "
                    f"{job.remote_version_after}."
                )

        name = str(remote_name)
        if Path(name).name != name or not name or "/" in name or "\\" in name:
            raise ValueError("remote_name must be a plain file name.")
        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")

        target_dir = Path(output_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        kernel_ref = job.kernel_id if external else f"{job.kernel_id}/{version_value}"
        pattern = f"^{re.escape(name)}$"
        command = [
            "kernels", "output", kernel_ref, "-p", str(target_dir),
            "--file-pattern", pattern,
        ]

        if progress_callback is None:
            proc = self.account_manager.run_kaggle(account, command, timeout=1800)
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "Kaggle CLI returned a non-zero exit code.").strip()
                raise RuntimeError(f"Could not download {name} from {kernel_ref}: {detail}")
        else:
            # Kaggle CLI progress formats differ by version. Parse only an
            # explicit percentage / transferred-size indicator when present.
            progress_buffer = ""
            output_tail = ""
            with self.account_manager.stream_kaggle(account, command) as proc:
                if proc.stdout is None:
                    raise RuntimeError("Kaggle CLI download stream is unavailable.")
                while True:
                    chunk = proc.stdout.read(4096)
                    if not chunk:
                        break
                    decoded = chunk.decode("utf-8", errors="replace")
                    output_tail = (output_tail + decoded)[-4000:]
                    progress_buffer = (progress_buffer + decoded)[-2000:]
                    match = re.search(
                        r"(?P<pct>\d{1,3}(?:\.\d+)?)%[^\r\n]*?"
                        r"(?P<done>\d+(?:\.\d+)?)(?P<du>[KMG]?i?B|[KMG])?/"
                        r"(?P<total>\d+(?:\.\d+)?)(?P<tu>[KMG]?i?B|[KMG])?",
                        progress_buffer,
                        re.IGNORECASE,
                    )
                    if match:
                        def to_bytes(value: str, unit: str | None) -> int:
                            scale = {"": 1, "B": 1, "K": 1000, "KB": 1000,
                                     "KIB": 1024, "M": 10**6, "MB": 10**6,
                                     "MIB": 1024**2, "G": 10**9, "GB": 10**9,
                                     "GIB": 1024**3}
                            return int(float(value) * scale.get((unit or "").upper(), 1))
                        try:
                            done = to_bytes(match.group("done"), match.group("du"))
                            total = to_bytes(match.group("total"), match.group("tu"))
                            progress_callback(done, total if total > 0 else None)
                        except (TypeError, ValueError, OverflowError):
                            pass
                return_code = proc.wait(timeout=1800)
            if return_code != 0:
                detail = output_tail.strip() or "Kaggle CLI returned a non-zero exit code."
                raise RuntimeError(f"Could not download {name} from {kernel_ref}: {detail[-1000:]}")

        result = target_dir / name
        if external:
            try:
                self._assert_external_run_is_latest(job)
            except Exception:
                try:
                    result.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        if result.is_symlink() or not result.is_file():
            raise RuntimeError(
                f"Kaggle CLI did not produce the requested file '{name}' for {kernel_ref}."
            )
        return str(result)

    def download_outputs(
        self,
        job_id: str,
        output_dir: str | Path | None = None,
    ) -> str:
        """Download output files from Kaggle to local disk."""
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")

        if job.run_origin == "external":
            raise ValueError(
                "Bulk output download is disabled for external runs. Select an exact ZIP "
                "in the Dashboard; the latest-run timestamp is checked before and after download."
            )
        pinned_version = None
        if job.remote_version_source in {"push_ack", "operator_attestation"}:
            pinned_version = self._validated_kernel_version(job.remote_version_after or "")
        if pinned_version is None and self._superseded(job):
            raise ValueError(
                "Bulk output download is latest-version only for this unpinned legacy run. "
                "Select files through a version-pinned output manager instead."
            )

        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' not found")
        if job.run_origin == "external":
            self._assert_external_run_is_latest(job)

        target_dir = Path(output_dir or self.outputs_dir / job.kernel_slug).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        proc = self.account_manager.run_kaggle(
            account, ["kernels", "output", f"{job.kernel_id}/{pinned_version}" if pinned_version else job.kernel_id,
                      "-p", str(target_dir), "-o"],
            timeout=1800,
        )

        if proc.returncode == 0:
            job.output_dir = str(target_dir)
            job.status = JobStatus.DOWNLOADED
            self.save_job(job)
            self._notify("DOWNLOADED", job, f"Outputs of {job.kernel_id} downloaded to {target_dir}.")
            return str(target_dir)
        else:
            err = proc.stderr or proc.stdout
            raise RuntimeError(f"Failed to download outputs: {err}")

    def stop_job(self, job_id: str, save_outputs: bool = True,
                 save_dir: str | Path | None = None) -> dict[str, Any]:
        """
        Stop a SUBMITTED/QUEUED/RUNNING run by deleting its kernel on Kaggle.

        Kaggle has no public "cancel run" call (`kaggle kernels` has no cancel
        command, and the SDK's cancel-session call needs a session id that no
        endpoint returns), so deleting the kernel is the only way to end the
        session from here. That also deletes the kernel's earlier versions and
        their outputs on Kaggle. With `save_outputs`, whatever output Kaggle still
        serves for the kernel is downloaded first, best effort (a running session's
        own files only exist once it ends, so this is usually an earlier version's).

        Returns {"stopped", "job", "kernel_deleted", "saved_outputs", "warnings"}.
        `stopped` is False, and nothing is deleted, when Kaggle reports that the run
        already ended. Raises ValueError for jobs that can't be stopped and
        RuntimeError when Kaggle refuses the delete (the job is then unchanged).
        """
        job = self.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found")
        if job.run_origin == "external":
            raise RuntimeError(
                "KaggleFleet cannot stop an external run. Stop it from Kaggle.com directly."
            )
        if job.remote_version_source == "operator_attestation":
            raise ValueError(
                f"Cannot stop manually reconciled version {job.remote_version_after}: "
                "kernel deletion is not scoped to an exact Kaggle version."
            )
        if job.status not in STOPPABLE:
            raise ValueError(
                f"Job {job.id} is {job.status}; only SUBMITTED, QUEUED or RUNNING "
                "runs can be stopped."
            )
        if self._superseded(job):
            raise ValueError(f"{job.kernel_id} was pushed again after job {job.id}, so the session "
                             "on Kaggle belongs to the newer job. Stop that one instead.")
        account = self.account_manager.get_account(job.account_id)
        if not account:
            raise ValueError(f"Account '{job.account_id}' for job not found")

        # The run may have ended since the last poll; deleting it then would only
        # destroy finished outputs.
        job = self.check_status(job.id)
        if job.status not in STOPPABLE:
            return {"stopped": False, "job": job.to_dict(), "kernel_deleted": None,
                    "saved_outputs": None,
                    "warnings": [f"The run already ended on Kaggle ({job.status}); "
                                 "nothing was deleted."]}

        warnings: list[str] = []
        saved = self._save_before_stop(job, account, save_dir) if save_outputs else None
        lost = [j.id for j in self.list_jobs(limit=100_000)
                if j.kernel_id == job.kernel_id and j.id != job.id and j.status == JobStatus.COMPLETE]
        if lost:
            warnings.append("Outputs of earlier runs of this kernel that were never downloaded are "
                            "gone from Kaggle: " + ", ".join(lost))

        try:
            proc = self.account_manager.run_kaggle(
                account, ["kernels", "delete", job.kernel_id, "-y"], timeout=120)
        except Exception as e:
            raise RuntimeError(f"Could not run `kaggle kernels delete`: {e}") from e
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        if proc.returncode != 0 or ("error" in out.lower() and "deleted" not in out.lower()):
            raise RuntimeError(f"Kaggle did not delete {job.kernel_id}, so the run is still going: "
                               f"{out[:500] or 'no output'}")

        now = utc_now_iso()
        with self._lock, self.storage.transaction():
            job = self.get_job(job.id) or job
            job.status = JobStatus.CANCELLED
            job.stopped_at = now
            job.completed_at = job.completed_at or now
            job.error_message = (f"Stopped with `kfleet run stop`: kernel {job.kernel_id} was "
                                 "deleted on Kaggle.")
            self.save_job(job)
        self._notify_once(
            "CANCELLED", job,
            f"Kernel {job.kernel_id} was stopped (kernel deleted).",
        )
        return {"stopped": True, "job": job.to_dict(), "kernel_deleted": job.kernel_id,
                "saved_outputs": saved, "warnings": warnings}

    def _save_before_stop(self, job: JobRecord, account: Account,
                          save_dir: str | Path | None) -> dict[str, Any]:
        """Best-effort `kernels output` into a fresh folder before the kernel is deleted."""
        target = Path(save_dir or self.outputs_dir / job.kernel_slug / f"before-stop-{job.id}")
        target = target.resolve()
        result: dict[str, Any] = {"output_dir": None, "files": [], "message": ""}
        try:
            target.mkdir(parents=True, exist_ok=True)
            proc = self.account_manager.run_kaggle(
                account, ["kernels", "output", job.kernel_id, "-p", str(target), "-o"], timeout=600)
            files = sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file())
        except Exception as e:
            proc, files = None, []
            result["message"] = f"Could not download outputs: {e}"
        if files:
            result.update(output_dir=str(target), files=files,
                          message=f"Saved {len(files)} file(s) Kaggle still had for this kernel.")
        else:
            try:
                target.rmdir()
            except OSError:
                pass
            if not result["message"]:
                detail = ((proc.stderr or proc.stdout or "").strip()[:200] if proc else "")
                result["message"] = ("Kaggle had no output files for this kernel yet."
                                     + (f" ({detail})" if detail and proc.returncode != 0 else ""))
        return result

    def run_job_sync(
        self,
        job_id: str,
        watch: bool = False,
        auto_download: bool = True,
        poll_interval: int = 10,
        timeout: int = 12 * 3600,
        push: bool = True,
    ) -> JobRecord:
        """
        Optionally push, then optionally monitor the job until completion.

        Pass push=False for a job that was already pushed: every push starts
        a NEW run on Kaggle and spends GPU quota again. `timeout` only bounds
        how long this process watches; the kernel keeps running regardless.
        """
        if push:
            job = self.push_job(job_id)
        else:
            job = self.get_job(job_id)
            if job is None:
                raise ValueError(f"Job '{job_id}' not found")
        if job.status in (JobStatus.ERROR, JobStatus.UNKNOWN) or not watch:
            return job

        start_time = time.time()
        while time.time() - start_time < timeout:
            time.sleep(poll_interval)
            job = self.check_status(job_id)
            if job.status in [
                JobStatus.COMPLETE, JobStatus.ERROR,
                JobStatus.CANCELLED, JobStatus.UNKNOWN,
            ]:
                break

        if auto_download and job.status == JobStatus.COMPLETE:
            try:
                self.download_outputs(job_id)
                job = self.get_job(job_id) or job
            except Exception:
                pass

        return job

    def run_job_async(
        self,
        job_id: str,
        auto_download: bool = True,
        poll_interval: int = 10,
        timeout: int = 12 * 3600,
        push: bool = False,
    ) -> threading.Thread:
        """
        Monitor (and, with push=True, first push) a job in a daemon thread.

        Defaults to push=False: callers push synchronously first so they can
        report push errors, and a second push would start a duplicate run.
        """
        thread = threading.Thread(
            target=self.run_job_sync,
            args=(job_id, True, auto_download, poll_interval, timeout, push),
            daemon=True,
        )
        thread.start()
        return thread
