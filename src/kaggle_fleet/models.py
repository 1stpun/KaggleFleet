"""
Data models and schemas for KaggleFleet.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, UTC
from typing import Any


def utc_now_iso() -> str:
    """Returns current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


class JobStatus:
    SUBMITTED = "SUBMITTED"
    STAGING = "STAGING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"
    ERROR = "ERROR"
    CANCELLED = "CANCELLED"
    DOWNLOADED = "DOWNLOADED"
    UNKNOWN = "UNKNOWN"


class OwnerType:
    PERSONAL = "PERSONAL"
    MEMBER = "MEMBER"


class SourceMode:
    LOCAL_WORKSPACE = "LOCAL_WORKSPACE"
    KAGGLE_REMOTE = "KAGGLE_REMOTE"


class ExecutionMode:
    SAVE_AND_RUN_ALL = "SAVE_AND_RUN_ALL"


@dataclass
class Account:
    id: str
    label: str
    username: str
    auth_type: str = "api_key"  # 'api_key' or 'oauth_token'
    credentials: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    last_used_at: str | None = None
    status: str = "valid"  # 'valid', 'invalid', 'untested'
    quota_notes: str = "30h weekly GPU"
    notes: str = ""
    owner_type: str = OwnerType.PERSONAL
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Account:
        return cls(
            id=data.get("id", ""),
            label=data.get("label", ""),
            username=data.get("username", ""),
            auth_type=data.get("auth_type", "api_key"),
            credentials=data.get("credentials", {}),
            created_at=data.get("created_at") or utc_now_iso(),
            last_used_at=data.get("last_used_at"),
            status=data.get("status", "valid"),
            quota_notes=data.get("quota_notes", "30h weekly GPU"),
            notes=data.get("notes", ""),
            owner_type=data.get("owner_type", OwnerType.PERSONAL),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class NotebookInfo:
    name: str
    path: str
    slug: str
    title: str
    total_cells: int = 0
    code_cells: int = 0
    markdown_cells: int = 0
    file_size_bytes: int = 0
    last_modified: str = ""
    relative_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NotebookInfo:
        return cls(
            name=data.get("name", ""),
            path=data.get("path", ""),
            slug=data.get("slug", ""),
            title=data.get("title", ""),
            total_cells=data.get("total_cells", 0),
            code_cells=data.get("code_cells", 0),
            markdown_cells=data.get("markdown_cells", 0),
            file_size_bytes=data.get("file_size_bytes", 0),
            last_modified=data.get("last_modified", ""),
            relative_path=data.get("relative_path", ""),
        )


@dataclass
class RunOptions:
    notebook: str
    account_id: str | None = None
    title: str | None = None
    slug: str | None = None
    accelerator: str = "NvidiaTeslaT4"
    enable_gpu: bool = True
    enable_tpu: bool = False
    enable_internet: bool = True
    dataset_sources: list[str] = field(default_factory=list)
    competition_sources: list[str] = field(default_factory=list)
    kernel_sources: list[str] = field(default_factory=list)
    model_sources: list[str] = field(default_factory=list)
    auto_download: bool = True
    watch: bool = False
    timeout: int = 3600
    strip_outputs: bool = False
    force: bool = False
    params: dict[str, Any] = field(default_factory=dict)   # injected into the staged notebook
    version_label: str | None = None  # KaggleFleet display label; not sent to Kaggle

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunOptions:
        return cls(
            notebook=data.get("notebook", ""),
            account_id=data.get("account_id"),
            title=data.get("title"),
            slug=data.get("slug"),
            version_label=data.get("version_label"),
            accelerator=data.get("accelerator", "NvidiaTeslaT4"),
            enable_gpu=data.get("enable_gpu", True),
            enable_tpu=data.get("enable_tpu", False),
            enable_internet=data.get("enable_internet", True),
            dataset_sources=data.get("dataset_sources", []),
            competition_sources=data.get("competition_sources", []),
            kernel_sources=data.get("kernel_sources", []),
            model_sources=data.get("model_sources", []),
            auto_download=data.get("auto_download", True),
            watch=data.get("watch", False),
            timeout=data.get("timeout", 3600),
            strip_outputs=data.get("strip_outputs", False),
            force=data.get("force", False),
            params=dict(data.get("params") or {}),
        )


@dataclass
class JobRecord:
    id: str
    account_id: str
    username: str
    kernel_slug: str
    kernel_id: str
    title: str
    notebook_path: str
    staging_path: str
    accelerator: str = "NvidiaTeslaT4"
    enable_gpu: bool = True
    enable_internet: bool = True
    dataset_sources: list[str] = field(default_factory=list)
    competition_sources: list[str] = field(default_factory=list)
    kernel_sources: list[str] = field(default_factory=list)
    model_sources: list[str] = field(default_factory=list)
    status: str = JobStatus.SUBMITTED
    created_at: str = field(default_factory=utc_now_iso)
    submitted_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    runtime_seconds: float | None = None   # execution time reported by Kaggle's logs
    output_dir: str | None = None
    exit_code: int | None = None
    error_message: str | None = None
    last_log_snippet: str | None = None
    auto_routed: bool = False              # account picked by `--account auto`
    preflight_warnings: list[str] = field(default_factory=list)
    auto_download: bool = False            # let `kfleet worker` / `kfleet serve` fetch outputs
    download_dir: str | None = None        # where outputs go when downloaded unattended
    queue_item_id: str | None = None       # set when the job was started from `kfleet queue`
    params: dict[str, Any] = field(default_factory=dict)   # `--param` values injected into the notebook
    strip_outputs: bool = False
    chain_index: int | None = None         # chunk number of a `--max-chains` run (1-based)
    stopped_at: str | None = None          # set by `kfleet run stop` (the kernel was deleted on Kaggle)
    notebook_id: str | None = None
    source_mode: str = SourceMode.LOCAL_WORKSPACE
    source_hash: str | None = None
    staged_notebook_hash: str | None = None
    staged_metadata_hash: str | None = None
    local_snapshot_path: str | None = None
    remote_version_before: str | None = None
    remote_version_after: str | None = None
    remote_version_source: str | None = None
    output_version_selected: str | None = None
    execution_mode: str = ExecutionMode.SAVE_AND_RUN_ALL
    confirmed_at: str | None = None
    last_checked_at: str | None = None
    queued_at: str | None = None          # first time Kaggle confirmed this exact run was QUEUED
    status_uncertain: bool = False
    # Last successful status observation is retained separately from poll attempts.
    # This lets a temporary MCP outage preserve a known state without pretending
    # that the failed poll confirmed the current remote state.
    status_observed_at: str | None = None
    status_observed_source: str | None = None  # operator, mcp, legacy, guarded CLI, or pinned CLI
    status_observed_version: str | None = None
    status_poll_error: str | None = None
    status_poll_failures: int = 0
    status_poll_next_at: str | None = None
    notification_events: list[str] = field(default_factory=list)
    submission_phase: str | None = None
    push_invoked_at: str | None = None
    reservation_id: str | None = None
    # `kagglefleet` runs originate in this app; `external` runs were launched on Kaggle.
    run_origin: str = "kagglefleet"
    # Normalized Kaggle lastRunTime used to bind external status/log/output reads.
    external_run_key: str | None = None
    # True when Kaggle has confirmed a newer latest-run key for this kernel.
    # Such a record remains in history but must not be polled or reserve a slot.
    external_run_superseded: bool = False
    version_label: str | None = None  # KaggleFleet display label; not sent to Kaggle
    # Exact-version queued restart lifecycle. Old records default to no restart state.
    restart_state: str | None = None
    restart_mode: str | None = None
    restart_requested_at: str | None = None
    restart_cancel_request_started_at: str | None = None
    restart_cancel_request_accepted_at: str | None = None
    restart_cancel_acknowledged_at: str | None = None
    # Number of exact-version cancellation requests issued for this restart
    # generation. Older persisted records infer the first attempt from the
    # existing request-start timestamp.
    restart_cancel_attempts: int = 0
    restart_queue_item_id: str | None = None
    restart_job_id: str | None = None
    restart_error: str | None = None
    restart_parent_job_id: str | None = None
    restart_root_job_id: str | None = None
    restart_generation: int = 0
    auto_restart_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobRecord:
        return cls(
            id=data.get("id", ""),
            account_id=data.get("account_id", ""),
            username=data.get("username", ""),
            kernel_slug=data.get("kernel_slug", ""),
            kernel_id=data.get("kernel_id", ""),
            title=data.get("title", ""),
            notebook_path=data.get("notebook_path", ""),
            staging_path=data.get("staging_path", ""),
            version_label=data.get("version_label"),
            accelerator=data.get("accelerator", "NvidiaTeslaT4"),
            enable_gpu=data.get("enable_gpu", True),
            enable_internet=data.get("enable_internet", True),
            dataset_sources=data.get("dataset_sources", []),
            competition_sources=data.get("competition_sources", []),
            kernel_sources=data.get("kernel_sources", []),
            model_sources=data.get("model_sources", []),
            status=data.get("status", JobStatus.SUBMITTED),
            created_at=data.get("created_at") or utc_now_iso(),
            submitted_at=data.get("submitted_at"),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            runtime_seconds=data.get("runtime_seconds"),
            output_dir=data.get("output_dir"),
            exit_code=data.get("exit_code"),
            error_message=data.get("error_message"),
            last_log_snippet=data.get("last_log_snippet"),
            auto_routed=bool(data.get("auto_routed", False)),
            preflight_warnings=list(data.get("preflight_warnings") or []),
            auto_download=bool(data.get("auto_download", False)),
            download_dir=data.get("download_dir"),
            queue_item_id=data.get("queue_item_id"),
            params=dict(data.get("params") or {}),
            strip_outputs=bool(data.get("strip_outputs", False)),
            chain_index=data.get("chain_index"),
            stopped_at=data.get("stopped_at"),
            notebook_id=data.get("notebook_id"),
            source_mode=data.get("source_mode", SourceMode.LOCAL_WORKSPACE),
            source_hash=data.get("source_hash"),
            staged_notebook_hash=data.get("staged_notebook_hash"),
            staged_metadata_hash=data.get("staged_metadata_hash"),
            local_snapshot_path=data.get("local_snapshot_path"),
            remote_version_before=data.get("remote_version_before"),
            remote_version_after=data.get("remote_version_after"),
            remote_version_source=data.get("remote_version_source"),
            output_version_selected=data.get("output_version_selected"),
            execution_mode=data.get("execution_mode", ExecutionMode.SAVE_AND_RUN_ALL),
            confirmed_at=data.get("confirmed_at"),
            last_checked_at=data.get("last_checked_at"),
            queued_at=data.get("queued_at"),
            status_uncertain=bool(data.get("status_uncertain", False)),
            status_observed_at=data.get("status_observed_at"),
            status_observed_source=data.get("status_observed_source"),
            status_observed_version=data.get("status_observed_version"),
            status_poll_error=data.get("status_poll_error"),
            status_poll_failures=max(0, int(data.get("status_poll_failures", 0) or 0)),
            status_poll_next_at=data.get("status_poll_next_at"),
            notification_events=list(data.get("notification_events") or []),
            submission_phase=data.get("submission_phase"),
            push_invoked_at=data.get("push_invoked_at"),
            reservation_id=data.get("reservation_id"),
            run_origin=data.get("run_origin", "kagglefleet"),
            external_run_key=data.get("external_run_key"),
            external_run_superseded=bool(data.get("external_run_superseded", False)),
            restart_state=data.get("restart_state"),
            restart_mode=data.get("restart_mode"),
            restart_requested_at=data.get("restart_requested_at"),
            restart_cancel_request_started_at=data.get("restart_cancel_request_started_at"),
            restart_cancel_request_accepted_at=data.get("restart_cancel_request_accepted_at"),
            restart_cancel_acknowledged_at=data.get("restart_cancel_acknowledged_at"),
            restart_cancel_attempts=max(
                0,
                int(data.get("restart_cancel_attempts", 0) or 0),
                1 if data.get("restart_cancel_request_started_at") else 0,
            ),
            restart_queue_item_id=data.get("restart_queue_item_id"),
            restart_job_id=data.get("restart_job_id"),
            restart_error=data.get("restart_error"),
            restart_parent_job_id=data.get("restart_parent_job_id"),
            restart_root_job_id=data.get("restart_root_job_id"),
            restart_generation=int(data.get("restart_generation", 0) or 0),
            auto_restart_count=int(data.get("auto_restart_count", 0) or 0),
        )


def has_acknowledged_kernel_version(job: JobRecord) -> bool:
    """Return whether Kaggle acknowledged an exact version for this job.

    Submission identity and subsequent status freshness are separate facts.
    A transient status-poll failure must not erase a durable push acknowledgement
    or make an otherwise identified version block every later version. An
    unacknowledged submission or operator-inferred version remains fenced.
    """
    version = str(job.remote_version_after or "").strip()
    return bool(
        job.submission_phase == "acknowledged"
        and job.remote_version_source == "push_ack"
        and version.isascii()
        and version.isdigit()
        and int(version) > 0
    )


@dataclass
class RegisteredNotebook:
    notebook_id: str
    owner_type: str
    source_mode: str
    kaggle_username: str = ""
    kernel_slug: str = ""
    notebook_url: str = ""
    account_id: str | None = None
    local_path: str | None = None
    dataset: str = ""
    experiment_code: str = ""
    seed: int | None = None
    monitoring_enabled: bool = True
    remote_version: str | None = None
    last_local_hash: str | None = None
    notes: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RegisteredNotebook:
        return cls(
            notebook_id=data.get("notebook_id", ""),
            owner_type=data.get("owner_type", OwnerType.PERSONAL),
            source_mode=data.get("source_mode", SourceMode.LOCAL_WORKSPACE),
            kaggle_username=data.get("kaggle_username", ""),
            kernel_slug=data.get("kernel_slug", ""),
            notebook_url=data.get("notebook_url", ""),
            account_id=data.get("account_id"),
            local_path=data.get("local_path"),
            dataset=data.get("dataset", ""),
            experiment_code=data.get("experiment_code", ""),
            seed=data.get("seed"),
            monitoring_enabled=bool(data.get("monitoring_enabled", True)),
            remote_version=data.get("remote_version"),
            last_local_hash=data.get("last_local_hash"),
            notes=data.get("notes", ""),
            created_at=data.get("created_at") or utc_now_iso(),
            updated_at=data.get("updated_at") or utc_now_iso(),
        )


@dataclass
class SourceSnapshot:
    mode: str
    source_hash: str
    captured_at: str = field(default_factory=utc_now_iso)
    snapshot_path: str | None = None
    local_path: str | None = None
    kaggle_username: str = ""
    kernel_slug: str = ""
    version: str | None = None
    content_verified: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceSnapshot:
        return cls(
            mode=data.get("mode", SourceMode.LOCAL_WORKSPACE),
            source_hash=data.get("source_hash", ""),
            captured_at=data.get("captured_at") or utc_now_iso(),
            snapshot_path=data.get("snapshot_path"),
            local_path=data.get("local_path"),
            kaggle_username=data.get("kaggle_username", ""),
            kernel_slug=data.get("kernel_slug", ""),
            version=data.get("version"),
            content_verified=bool(data.get("content_verified", True)),
            note=data.get("note", ""),
        )


@dataclass
class RunOutputRecord:
    run_id: str
    remote_file_name: str
    local_file_path: str
    destination_directory: str
    remote_version: str | None = None
    file_size: int = 0
    checksum: str = ""
    download_status: str = "DOWNLOADED"
    downloaded_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunOutputRecord:
        return cls(
            run_id=data.get("run_id", ""),
            remote_file_name=data.get("remote_file_name", ""),
            local_file_path=data.get("local_file_path", ""),
            destination_directory=data.get("destination_directory", ""),
            remote_version=data.get("remote_version"),
            file_size=int(data.get("file_size", 0) or 0),
            checksum=data.get("checksum", ""),
            download_status=data.get("download_status", "DOWNLOADED"),
            downloaded_at=data.get("downloaded_at") or utc_now_iso(),
        )


class QueueState:
    PENDING = "PENDING"            # waiting for dependencies, a free session or a retry
    DISPATCHING = "DISPATCHING"    # a worker claimed it and is pushing it right now
    DISPATCHED = "DISPATCHED"      # pushed; `job_id` tracks the Kaggle run
    FAILED = "FAILED"              # could not be pushed (see `last_error`)
    SKIPPED = "SKIPPED"            # a dependency failed and `on_failure` is "stop"
    CANCELLED = "CANCELLED"        # cancelled before it was pushed

    OPEN = (PENDING, DISPATCHING)


@dataclass
class QueueItem:
    """A notebook run waiting in `queue.json` for `kfleet worker` to push it."""

    id: str
    options: dict[str, Any]                 # RunOptions.to_dict(); account_id may be "auto"
    depends_on: list[str] = field(default_factory=list)   # queue item ids or job ids
    on_failure: str = "stop"                # "stop" | "continue" when a dependency fails
    priority: int = 0                       # higher runs first
    attach_outputs: bool = False            # attach dependencies' outputs as kernel sources
    max_runtime: int | None = None          # `kernels push -t`
    state: str = QueueState.PENDING
    job_id: str | None = None
    attempts: int = 0
    next_attempt_at: str | None = None
    last_error: str | None = None
    attempt_job_ids: list[str] = field(default_factory=list)
    claimed_by: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str | None = None
    # Phase 3: outputs from other accounts, chaining, sweeps and pipelines.
    bridge_outputs: bool = False            # attach outputs from other accounts via a private dataset
    group: str | None = None                # sweep or pipeline run id this item belongs to
    stage: str | None = None                # pipeline stage id
    chain_index: int = 1                    # this item's chunk number (1-based)
    max_chains: int = 1                     # total chunks for a >12 h run
    chain_parent: str | None = None         # item or job id of the previous chunk
    chain_stop_file: str | None = None      # skip later chunks once a chunk writes this file
    chain_stopped: bool = False             # SKIPPED because the chain finished early
    long_run: bool = False                  # manifest-gated, checkpoint-aware chain
    long_run_guard: bool = False            # internal final-manifest gate; never pushes to Kaggle
    long_run_experiment_id: str | None = None
    long_run_config_hash: str | None = None
    notebook_id: str | None = None          # preserve controller target identity on restart
    expected_source_hash: str | None = None # verify immutable source snapshot on restart
    restart_parent_job_id: str | None = None
    restart_root_job_id: str | None = None
    restart_generation: int = 0
    auto_restart_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QueueItem:
        return cls(
            id=data.get("id", ""),
            options=dict(data.get("options") or {}),
            depends_on=list(data.get("depends_on") or []),
            on_failure=data.get("on_failure", "stop"),
            priority=int(data.get("priority", 0) or 0),
            attach_outputs=bool(data.get("attach_outputs", False)),
            max_runtime=data.get("max_runtime"),
            state=data.get("state", QueueState.PENDING),
            job_id=data.get("job_id"),
            attempts=int(data.get("attempts", 0) or 0),
            next_attempt_at=data.get("next_attempt_at"),
            last_error=data.get("last_error"),
            attempt_job_ids=list(data.get("attempt_job_ids") or []),
            claimed_by=data.get("claimed_by"),
            created_at=data.get("created_at") or utc_now_iso(),
            updated_at=data.get("updated_at"),
            bridge_outputs=bool(data.get("bridge_outputs", False)),
            group=data.get("group"),
            stage=data.get("stage"),
            chain_index=int(data.get("chain_index", 1) or 1),
            max_chains=int(data.get("max_chains", 1) or 1),
            chain_parent=data.get("chain_parent"),
            chain_stop_file=data.get("chain_stop_file"),
            chain_stopped=bool(data.get("chain_stopped", False)),
            long_run=bool(data.get("long_run", False)),
            long_run_guard=bool(data.get("long_run_guard", False)),
            long_run_experiment_id=data.get("long_run_experiment_id"),
            long_run_config_hash=data.get("long_run_config_hash"),
            notebook_id=data.get("notebook_id"),
            expected_source_hash=data.get("expected_source_hash"),
            restart_parent_job_id=data.get("restart_parent_job_id"),
            restart_root_job_id=data.get("restart_root_job_id"),
            restart_generation=int(data.get("restart_generation", 0) or 0),
            auto_restart_count=int(data.get("auto_restart_count", 0) or 0),
        )
