"""
Persistent run queue for KaggleFleet (`kfleet queue ...`, `/api/queue`).

Queued runs live in `<state dir>/queue.json`, guarded by
`StorageEngine.transaction()`. Nothing is pushed when a run is queued: a
worker (`kfleet worker`, or the one inside `kfleet serve`) calls
`JobQueue.dispatch_ready()` on every tick and pushes the items whose turn has
come.

Kaggle safety rules enforced by the dispatcher:

* An account never gets more than `config.MAX_ACCELERATOR_SESSIONS` active
  accelerator runs. Items wait for a free session instead of being pushed.
* A push that Kaggle explicitly rejects for a temporary reason (session
  limit, rate limit, quota) goes back to PENDING with exponential backoff.
  Anything else, including a push whose outcome is unknown (timeout, crash),
  is FAILED and never retried automatically, so a live run is never pushed
  twice.
* An item is claimed (DISPATCHING) inside a storage transaction before it is
  pushed, so two processes can never push the same item.

Phase 3 additions:

* Chaining (`max_chains`): when chunk k of a long run is pushed, the queue
  gets a PENDING item for chunk k+1 on the same account and slug that waits
  for chunk k to finish and attaches chunk k's output as a kernel source. A
  dependency on any chunk resolves to the end of its chain.
* Output bridge (`bridge_outputs`): dependencies that ran on another account
  are downloaded and uploaded as a private dataset owned by the account that
  runs the item (see `datasets.py`), because kernel outputs are private.
* `group` / `stage` tie items to a sweep or pipeline run.
"""

from __future__ import annotations

import hashlib
import os
import re
import socket
import time
import uuid
from datetime import datetime, timedelta, UTC
from pathlib import Path, PurePosixPath
from typing import Any

from . import config
from .kaggle_runner import (
    AUTO_ACCOUNT_VALUES,
    KaggleRunner,
    PreflightError,
    empty_usage,
    quota_info,
    run_kind,
)
from .models import JobRecord, JobStatus, QueueItem, QueueState, RunOptions, utc_now_iso

ON_FAILURE_CHOICES = ("stop", "continue")

# Push rejections worth retrying later. Matched case-insensitively against the
# Kaggle CLI's message for a push it refused (it reports these on stdout).
TRANSIENT_PUSH_ERRORS = (
    "maximum batch gpu session",
    "maximum batch tpu session",
    "session count",
    "too many requests",
    "rate limit",
    "429",
    "quota",
)
RETRY_BASE_SECONDS = 120
RETRY_MAX_SECONDS = 3600
MAX_PUSH_ATTEMPTS = 8
MAX_CHAINS = 20                 # chunks per chained run
LONG_RUN_CPU_GPU_BUDGET_SECONDS = 11 * 60 * 60
LONG_RUN_TPU_BUDGET_SECONDS = 8 * 60 * 60  # provisional: leave ~1 h before Kaggle's published 9 h cap
CHAIN_PARAM_KEYS = (
    "FLEET_CHAIN_INDEX", "FLEET_MAX_CHAINS", "FLEET_RESUME_DIR",
    "FLEET_LONG_RUN_ENABLED", "FLEET_SEGMENT_BUDGET_SECONDS",
    "FLEET_SOURCE_SHA256", "FLEET_EXPERIMENT_ID", "FLEET_CONFIG_HASH",
    "FLEET_QUEUE_ITEM_ID", "FLEET_PARENT_QUEUE_ITEM_ID",
    "FLEET_PARENT_JOB_ID", "FLEET_PARENT_KERNEL_ID",
    "FLEET_PARENT_VERSION", "FLEET_PARENT_SEGMENT_INDEX",
)

_DONE = (JobStatus.COMPLETE, JobStatus.DOWNLOADED)
_FAILED = (JobStatus.ERROR, JobStatus.CANCELLED)
_ACTIVE = (JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING)


def _now() -> datetime:
    return datetime.now(UTC)


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def retry_delay(attempts: int) -> int:
    """Seconds to wait before push attempt number `attempts + 1`."""
    return min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * 2 ** max(0, attempts - 1))


def is_transient_rejection(message: str | None) -> bool:
    text = (message or "").lower()
    return any(marker in text for marker in TRANSIENT_PUSH_ERRORS)


def validate_stop_file(name: str | None) -> str | None:
    """A file name relative to /kaggle/working (no absolute paths, no '..')."""
    if name is None or not str(name).strip():
        return None
    name = str(name).strip()
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"--stop-file '{name}' must be a path relative to /kaggle/working.")
    return str(path)


def long_run_budget_seconds(options: RunOptions) -> int:
    """Cooperative notebook budget, separate from Kaggle's hard session cap."""
    kind = run_kind(options)
    return LONG_RUN_TPU_BUDGET_SECONDS if kind == "tpu" else LONG_RUN_CPU_GPU_BUDGET_SECONDS


def chain_params(
    params: dict[str, Any] | None,
    index: int,
    total: int,
    slug: str | None,
    *,
    long_run: bool = False,
    segment_budget_seconds: int | None = None,
    source_sha256: str | None = None,
    experiment_id: str | None = None,
    config_hash: str | None = None,
    queue_item_id: str | None = None,
    parent_queue_item_id: str | None = None,
    parent_job_id: str | None = None,
    parent_kernel_id: str | None = None,
    parent_version: str | None = None,
) -> dict[str, Any]:
    """Build Fleet-owned chain parameters; callers cannot override reserved keys."""
    out = {k: v for k, v in (params or {}).items() if k not in CHAIN_PARAM_KEYS}
    if total > 1:
        out["FLEET_CHAIN_INDEX"] = index
        out["FLEET_MAX_CHAINS"] = total
        out["FLEET_RESUME_DIR"] = f"/kaggle/input/{slug}" if index > 1 and slug else None
    if long_run:
        out.update({
            "FLEET_LONG_RUN_ENABLED": True,
            "FLEET_SEGMENT_BUDGET_SECONDS": int(segment_budget_seconds or LONG_RUN_CPU_GPU_BUDGET_SECONDS),
            "FLEET_SOURCE_SHA256": source_sha256,
            "FLEET_EXPERIMENT_ID": experiment_id,
            "FLEET_CONFIG_HASH": config_hash,
            "FLEET_QUEUE_ITEM_ID": queue_item_id,
            "FLEET_PARENT_QUEUE_ITEM_ID": parent_queue_item_id,
            "FLEET_PARENT_JOB_ID": parent_job_id,
            "FLEET_PARENT_KERNEL_ID": parent_kernel_id,
            "FLEET_PARENT_VERSION": parent_version,
            "FLEET_PARENT_SEGMENT_INDEX": index - 1 if index > 1 else None,
        })
    return out


def bridge_dataset_slug(job: JobRecord) -> str:
    """
    Dataset slug that carries `job`'s outputs to another account. Kaggle caps
    slugs at 50 characters; sweep runs differ only at the end of their slug,
    so a hash of the kernel id keeps truncated slugs distinct.
    """
    slug = re.sub(r"[^a-z0-9-]+", "-", f"kfleet-{job.username}-{job.kernel_slug}".lower())
    slug = re.sub(r"-+", "-", slug).strip("-")
    if len(slug) <= 50:
        return slug
    digest = hashlib.sha1(job.kernel_id.encode()).hexdigest()[:6]
    return f"{slug[:43].strip('-')}-{digest}"


class QueueOutputUnavailableError(RuntimeError):
    """A queue dependency needs local files unavailable through its backend."""


class JobQueue:
    """The persistent queue plus the dispatcher a worker runs every tick."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner
        self.storage = runner.storage
        self.owner = f"{socket.gethostname()}:{os.getpid()}"
        # Shared with the worker so a chain doesn't wait for outputs that won't come.
        self.downloads_enabled = True
        self.max_download_attempts = 3
        self._download_failures: dict[str, int] = {}
        # Set by an MCP-aware worker; absent accounts keep the legacy CLI path.
        self.skip_output_download_account_ids: frozenset[str] = frozenset()

    # -- persistence -----------------------------------------------------------

    def _load(self) -> list[QueueItem]:
        return [QueueItem.from_dict(d) for d in self.storage.load_queue().get("items", [])]

    def _save_all(self, items: list[QueueItem]) -> None:
        self.storage.save_queue({"items": [i.to_dict() for i in items]})

    def _update(self, item: QueueItem) -> None:
        item.updated_at = utc_now_iso()
        with self.storage.transaction():
            items = self._load()
            for idx, existing in enumerate(items):
                if existing.id == item.id:
                    items[idx] = item
                    break
            else:
                items.append(item)
            self._save_all(items)

    def _update_if_pending(self, item: QueueItem) -> bool:
        """
        Save `item` only if the stored copy is still PENDING, so a dispatcher
        working from a slightly old snapshot can't undo a concurrent
        `queue cancel` / `queue clear --pending`.
        """
        item.updated_at = utc_now_iso()
        with self.storage.transaction():
            items = self._load()
            for idx, existing in enumerate(items):
                if existing.id == item.id:
                    if existing.state != QueueState.PENDING:
                        return False
                    # The dispatcher works from a snapshot taken at the start of a
                    # (possibly long) tick; keep a priority changed meanwhile.
                    item.priority = existing.priority
                    items[idx] = item
                    self._save_all(items)
                    return True
        return False

    @staticmethod
    def _order(item: QueueItem) -> tuple[int, str]:
        return (-item.priority, item.created_at)

    def list(self, include_finished: bool = True) -> list[QueueItem]:
        """Items in dispatch order (priority, then age)."""
        items = self._load()
        if not include_finished:
            items = [i for i in items if i.state in QueueState.OPEN]
        return sorted(items, key=self._order)

    def get(self, item_id: str) -> QueueItem | None:
        for item in self._load():
            if item.id == item_id:
                return item
        return None

    def public(self, item: QueueItem) -> dict[str, Any]:
        """Item as JSON, with the status of its Kaggle job when it has one."""
        d = item.to_dict()
        job = self.runner.get_job(item.job_id) if item.job_id else None
        d["notebook"] = ("Long-Run limit guard" if item.long_run_guard
                          else item.options.get("notebook"))
        d["account"] = item.options.get("account_id") or None
        d["job_status"] = job.status if job else None
        d["job_username"] = job.username if job else None
        return d

    # -- adding and removing ---------------------------------------------------

    def prepare(
        self,
        options: RunOptions,
        depends_on: list[str] | None = None,
        on_failure: str = "stop",
        priority: int = 0,
        attach_outputs: bool = False,
        max_runtime: int | None = None,
        bridge_outputs: bool = False,
        group: str | None = None,
        stage: str | None = None,
        max_chains: int = 1,
        chain_stop_file: str | None = None,
        resolve_dependencies: bool = True,
        long_run: bool = False,
    ) -> QueueItem:
        """
        Validate a run and build its queue item without saving it. The
        notebook and every dependency must exist, an explicit account must be
        known, and the notebook-level preflight checks must pass (account
        checks happen at dispatch time). With `resolve_dependencies=False`,
        `depends_on` must already hold item or job ids (used for pipelines).
        Raises ValueError / PreflightError / FileNotFoundError.
        """
        if on_failure not in ON_FAILURE_CHOICES:
            raise ValueError(f"on_failure must be one of {', '.join(ON_FAILURE_CHOICES)}.")
        from .kaggle_runner import validate_slug
        validate_slug(options.slug)
        max_chains = 1 if max_chains is None else int(max_chains)
        if not 1 <= max_chains <= MAX_CHAINS:
            raise ValueError(f"--max-chains must be between 1 and {MAX_CHAINS}.")
        chain_stop_file = validate_stop_file(chain_stop_file)
        if chain_stop_file and max_chains < 2:
            raise ValueError("--stop-file only applies to chained runs (--max-chains 2 or more).")
        if chain_stop_file and not options.auto_download:
            raise ValueError("--stop-file needs outputs downloaded (drop --no-download): the worker "
                             "looks for the file in the downloaded outputs of each chunk.")
        long_run = bool(long_run)
        if long_run:
            if max_chains < 2:
                raise ValueError("--long-run requires --max-chains of at least 2.")
            if max_runtime is not None:
                raise ValueError("--long-run uses a cooperative notebook budget; omit --max-runtime "
                                 "because it is a hard Kaggle timeout.")
            if not options.auto_download:
                raise ValueError("--long-run requires automatic output downloads; do not use --no-download.")
            if chain_stop_file:
                raise ValueError("--long-run uses its manifest to gate segments; do not combine --stop-file.")
        if bridge_outputs:
            attach_outputs = True
        if any(k in CHAIN_PARAM_KEYS for k in (options.params or {})):
            raise ValueError(f"{', '.join(CHAIN_PARAM_KEYS)} are set by KaggleFleet for chained runs.")

        nb_info, nb_data = self.runner.notebook_manager.inspect_notebook(options.notebook)
        checks = self.runner.preflight_check(options, account=None, nb_data=nb_data)
        if any(c["level"] == "error" for c in checks):
            raise PreflightError(checks)

        opts = RunOptions.from_dict(options.to_dict())
        opts.notebook = nb_info.path          # absolute, so a worker in another directory finds it
        opts.watch = False
        account_ref = (opts.account_id or "").strip()
        if account_ref and account_ref.lower() in AUTO_ACCOUNT_VALUES:
            opts.account_id = "auto"
        elif account_ref:
            account = self.runner.account_manager.get_account(account_ref)
            if not account:
                raise ValueError(f"Account '{account_ref}' not found.")
            opts.account_id = account.id
        else:
            opts.account_id = None            # the active account at dispatch time

        deps: list[str] = []
        for ref in depends_on or []:
            ref = ref.strip()
            if not ref:
                continue
            if not resolve_dependencies:
                deps.append(ref)
                continue
            target = self.get(ref)
            if target is not None:
                deps.append(target.id)
                continue
            job = self.runner.get_job(ref)
            if job is None:
                raise ValueError(f"--after '{ref}' is neither a queued item nor a known job.")
            deps.append(job.id)
        if attach_outputs and not deps:
            raise ValueError("--attach-outputs needs at least one --after dependency.")

        slug = (opts.slug or nb_info.slug)[:12]
        item_id = f"q_{time.strftime('%Y%m%d_%H%M%S')}_{slug}_{uuid.uuid4().hex[:4]}"
        expected_source_hash = None
        if long_run:
            from .source_manager import SourceManager

            snapshots = SourceManager(snapshot_root=self.storage.base_dir / "sources")
            snapshot = snapshots.local_snapshot(nb_info.path, run_id=item_id, copy=True)
            if not snapshot.snapshot_path or not snapshot.content_verified:
                raise ValueError("Could not create a verified immutable notebook snapshot for Long-Run.")
            opts.notebook = snapshot.snapshot_path
            expected_source_hash = snapshot.source_hash
        return QueueItem(
            id=item_id,
            options=opts.to_dict(),
            depends_on=list(dict.fromkeys(deps)),
            on_failure=on_failure,
            priority=int(priority or 0),
            attach_outputs=attach_outputs,
            max_runtime=int(max_runtime) if max_runtime else None,
            bridge_outputs=bool(bridge_outputs),
            group=group,
            stage=stage,
            max_chains=max_chains,
            chain_stop_file=chain_stop_file,
            long_run=long_run,
            expected_source_hash=expected_source_hash,
        )

    def _notify_added(self, items: list[QueueItem]) -> None:
        """Send one queue summary after the new items have been persisted."""
        items = [item for item in items if not item.long_run_guard]
        notifier = getattr(self.runner, "notifier", None)
        if not notifier or not items:
            return

        try:
            from .notifications import NotificationEvent

            ordered = self.list(include_finished=False)
            positions = {
                item.id: index + 1 for index, item in enumerate(ordered)
            }
            new_ids = {item.id for item in items}
            newly_added = [item for item in ordered if item.id in new_ids]
            existing = [item for item in ordered if item.id not in new_ids]

            displayed = newly_added[:10]
            displayed.extend(existing[:max(0, 10 - len(displayed))])

            lines = [
                f"{len(items)} notebook run(s) added to KaggleFleet Queue."
            ]

            for item in displayed:
                notebook = Path(
                    item.options.get("notebook") or "notebook"
                ).name
                account_ref = item.options.get("account_id")

                if not account_ref:
                    account_label = "active account"
                elif str(account_ref).strip().lower() in AUTO_ACCOUNT_VALUES:
                    account_label = "auto-pick account"
                else:
                    account = self.runner.account_manager.get_account(
                        str(account_ref)
                    )
                    account_label = (
                        account.username if account else str(account_ref)
                    )

                position = positions.get(item.id)
                position_text = (
                    f" | Position: {position}" if position is not None else ""
                )
                marker = "NEW" if item.id in new_ids else item.state

                version_label = str(item.options.get("version_label") or "").strip()
                version_text = f" | Version label: {version_label}" if version_label else ""
                lines.append(
                    f"- {marker} | {notebook} | Account: {account_label} | "
                    f"Priority: {item.priority} | Queue ID: {item.id}{position_text}"
                    f"{version_text}"
                )

            hidden_new = max(0, len(newly_added) - 10)
            hidden_total = max(0, len(ordered) - len(displayed))
            hidden_existing = max(0, hidden_total - hidden_new)

            if hidden_new:
                lines.append(f"- ...and {hidden_new} newly added item(s)")
            if hidden_existing:
                lines.append(f"- ...and {hidden_existing} other pending item(s)")

            counts = self.counts()
            states = (
                QueueState.PENDING,
                QueueState.DISPATCHING,
                QueueState.DISPATCHED,
                QueueState.FAILED,
                QueueState.SKIPPED,
                QueueState.CANCELLED,
            )
            totals = ", ".join(
                f"{state}: {counts.get(state, 0)}" for state in states
            )
            lines.extend(["", f"Queue totals — {totals}"])

            notifier.send(
                NotificationEvent(
                    event_type="QUEUE_ADDED",
                    message="\n".join(lines),
                )
            )
        except Exception:
            pass  # Notifications must never interrupt a queue operation.

    def add(self, options: RunOptions, **kwargs: Any) -> QueueItem:
        """Validate and queue a run (see `prepare` for the arguments)."""
        item = self.prepare(options, **kwargs)
        self._update(item)
        self._notify_added([item])
        return item

    def add_many(self, items: list[QueueItem]) -> None:
        """Save several prepared items in one transaction (all or nothing)."""
        with self.storage.transaction():
            existing = self._load()
            now = utc_now_iso()
            for item in items:
                item.updated_at = now
            self._save_all(existing + items)
        self._notify_added(items)

    def group_items(self, group: str) -> list[QueueItem]:
        return [i for i in self.list() if i.group == group]

    def queue_next_chunk(
        self,
        parent_ref: str,
        options: RunOptions,
        job: JobRecord,
        chain_index: int,
        max_chains: int,
        chain_stop_file: str | None = None,
        max_runtime: int | None = None,
        priority: int = 0,
        group: str | None = None,
        stage: str | None = None,
        long_run: bool = False,
        expected_source_hash: str | None = None,
        long_run_experiment_id: str | None = None,
        long_run_config_hash: str | None = None,
    ) -> QueueItem | None:
        """
        Queue chunk `chain_index` of a chained run, after `parent_ref` (the
        previous chunk's item or job id). It runs on the same account and slug
        with the previous chunk's output attached. Idempotent.
        """
        last_allowed_index = max_chains + 1 if long_run else max_chains
        if chain_index > last_allowed_index:
            return None
        with self.storage.transaction():
            for existing in self._load():
                if existing.chain_parent == parent_ref:
                    return existing
            opts = RunOptions.from_dict(options.to_dict())
            opts.account_id = job.account_id
            opts.slug = job.kernel_slug
            opts.title = job.title
            opts.watch = False
            opts.kernel_sources = list(dict.fromkeys(list(opts.kernel_sources) + [job.kernel_id]))
            opts.params = {k: v for k, v in (opts.params or {}).items() if k not in CHAIN_PARAM_KEYS}
            item = QueueItem(
                id=f"q_{time.strftime('%Y%m%d_%H%M%S')}_{job.kernel_slug[:9]}-c{chain_index}"
                   f"_{uuid.uuid4().hex[:4]}",
                options=opts.to_dict(),
                depends_on=[parent_ref],
                on_failure="stop",
                priority=priority,
                max_runtime=max_runtime,
                group=group,
                stage=stage,
                chain_index=chain_index,
                max_chains=max_chains,
                chain_parent=parent_ref,
                chain_stop_file=chain_stop_file,
                long_run=long_run,
                long_run_guard=bool(long_run and chain_index > max_chains),
                last_error=("Internal Long-Run final-manifest guard; no Kaggle run will be submitted."
                            if long_run and chain_index > max_chains else None),
                expected_source_hash=expected_source_hash,
                long_run_experiment_id=long_run_experiment_id,
                long_run_config_hash=long_run_config_hash,
            )
            self._update(item)
        self._notify_added([item])
        return item

    def cancel_chain_successors(self, job: JobRecord) -> list[str]:
        """
        Cancel the PENDING later chunks of a chained run whose chunk `job` was
        stopped, so the chain ends instead of waiting to be skipped.
        """
        keys = {job.id} | ({job.queue_item_id} if job.queue_item_id else set())
        cancelled: list[str] = []
        with self.storage.transaction():
            items = self._load()
            for item in items:
                if item.chain_parent in keys and item.state == QueueState.PENDING:
                    item.state = QueueState.CANCELLED
                    item.last_error = f"chain stopped: {job.id} was stopped with `kfleet run stop`"
                    item.updated_at = utc_now_iso()
                    cancelled.append(item.id)
                    keys.add(item.id)
            if cancelled:
                self._save_all(items)
        return cancelled

    def cancel(self, item_id: str) -> QueueItem:
        """Cancel a PENDING item. Runs already on Kaggle are stopped with `kfleet run stop`."""
        with self.storage.transaction():
            items = self._load()
            for item in items:
                if item.id != item_id:
                    continue
                if item.long_run_guard:
                    raise ValueError("This is an internal Long-Run final-manifest guard and cannot be cancelled individually.")
                if item.state != QueueState.PENDING:
                    hint = (f" It is already on Kaggle; stop it with `kfleet run stop {item.job_id}`."
                            if item.state == QueueState.DISPATCHED and item.job_id else
                            " It is being pushed right now." if item.state == QueueState.DISPATCHING
                            else "")
                    raise ValueError(f"Queue item '{item_id}' is {item.state}, not PENDING.{hint}")
                item.state = QueueState.CANCELLED
                item.updated_at = utc_now_iso()
                self._save_all(items)
                return item
        raise LookupError(f"Queue item '{item_id}' not found.")

    def set_priority(self, item_id: str, priority: int) -> QueueItem:
        """Change the priority of a PENDING item (higher is pushed first)."""
        priority = int(priority)
        if abs(priority) > 1_000_000:
            raise ValueError("priority must be between -1000000 and 1000000")
        with self.storage.transaction():
            items = self._load()
            for item in items:
                if item.id != item_id:
                    continue
                if item.long_run_guard:
                    raise ValueError("This is an internal Long-Run final-manifest guard and cannot be reordered.")
                if item.state != QueueState.PENDING:
                    raise ValueError(f"Queue item '{item_id}' is {item.state}; only PENDING items "
                                     "can be reordered.")
                item.priority = priority
                item.updated_at = utc_now_iso()
                self._save_all(items)
                return item
        raise LookupError(f"Queue item '{item_id}' not found.")

    def clear(self, pending: bool = False) -> dict[str, int]:
        """
        Drop finished items (DISPATCHED, FAILED, SKIPPED, CANCELLED) from the
        queue. With `pending=True`, also cancel and drop every PENDING item.
        Job history in jobs.json is not touched.
        """
        with self.storage.transaction():
            items = self._load()
            # Finished items that open items still depend on stay, or those
            # dependencies could no longer be resolved.
            needed = {ref for i in items if i.state in QueueState.OPEN
                      for ref in i.depends_on + ([i.chain_parent] if i.chain_parent else [])}
            if pending:
                needed = set()
            keep, removed, cancelled = [], 0, 0
            for item in items:
                if item.state == QueueState.DISPATCHING or item.id in needed:
                    keep.append(item)
                elif item.state == QueueState.PENDING:
                    if pending:
                        cancelled += 1
                    else:
                        keep.append(item)
                else:
                    removed += 1
            self._save_all(keep)
        return {"removed": removed, "cancelled": cancelled, "remaining": len(keep)}

    # -- dependency resolution ---------------------------------------------------

    def _dep_state(self, ref: str, items: dict[str, QueueItem], follow_chain: bool = True,
                   _seen: frozenset[str] = frozenset()) -> tuple[str, JobRecord | None, str]:
        """
        ('done' | 'waiting' | 'failed', job, reason) for one dependency. A
        finished chunk of a chained run is only 'done' once its last chunk
        is, unless `follow_chain` is off (a chunk waiting for its parent).
        """
        state, job, reason = self._direct_dep_state(ref, items)
        if state != "done" or not follow_chain or ref in _seen:
            return state, job, reason
        # Chunks record their parent as a queue item id; depending on a chunk's
        # job id must follow the chain too.
        keys = {ref} | ({job.id} if job else set()) | (
            {job.queue_item_id} if job and job.queue_item_id else set())
        for nxt in items.values():
            if nxt.chain_parent in keys:
                if nxt.chain_stopped or nxt.state == QueueState.CANCELLED:
                    break                            # chain ended early: this chunk is the last
                return self._dep_state(nxt.id, items, True, _seen | {ref})
        return state, job, reason

    def _direct_dep_state(self, ref: str, items: dict[str, QueueItem]
                          ) -> tuple[str, JobRecord | None, str]:
        if ref in items:
            dep = items[ref]
            if dep.state in QueueState.OPEN:
                return "waiting", None, f"waiting for queued {ref}"

            if dep.state != QueueState.DISPATCHED or not dep.job_id:
                if not dep.job_id:
                    return "failed", None, f"{ref} is {dep.state}"

                job = self.runner.get_job(dep.job_id)
                if job is None:
                    return "failed", None, f"job {dep.job_id} is missing from history"

                if job.status == JobStatus.UNKNOWN or job.status_uncertain:
                    return (
                        "waiting",
                        job,
                        f"waiting for manual reconciliation of {job.id}: push outcome unknown",
                    )

                if job.status in _DONE:
                    return "done", job, ""

                if job.status in _FAILED:
                    return "failed", job, f"{job.id} ended {job.status}"

                # A linked job that is still active must not be bypassed,
                # even when the queue item itself is marked FAILED.
                return "waiting", job, f"waiting for {job.id} ({job.status})"

            ref = dep.job_id

        job = self.runner.get_job(ref)
        if job is None:
            return "failed", None, f"job {ref} is missing from history"
        if job.status in _DONE:
            return "done", job, ""
        if job.status in _FAILED:
            return "failed", job, f"{job.id} ended {job.status}"
        if job.status == JobStatus.UNKNOWN or job.status_uncertain:
            return (
                "waiting",
                job,
                f"waiting for manual reconciliation of {job.id}: push outcome unknown",
            )
        return "waiting", job, f"waiting for {job.id} ({job.status})"

    def dependencies(self, item: QueueItem, items: dict[str, QueueItem] | None = None
                     ) -> tuple[str, list[JobRecord], str]:
        """('ready' | 'waiting' | 'blocked', finished dependency jobs, reason)."""
        items = items if items is not None else {i.id: i for i in self._load()}
        jobs: list[JobRecord] = []
        waiting: list[str] = []
        failed: list[str] = []
        for ref in item.depends_on:
            state, job, reason = self._dep_state(ref, items, follow_chain=ref != item.chain_parent)
            if state == "waiting":
                waiting.append(reason)
            elif state == "failed":
                failed.append(reason)
            if job is not None and state != "waiting":
                jobs.append(job)
        if failed and item.on_failure == "stop":
            return "blocked", jobs, "dependency failed: " + "; ".join(failed)
        if waiting:
            return "waiting", jobs, "; ".join(waiting)
        return "ready", jobs, ""

    # -- dispatching -----------------------------------------------------------

    def recover(self) -> list[str]:
        """
        Settle items left DISPATCHING by a worker that died mid-push.
        Call only while holding the worker lock.
        """
        fixed: list[str] = []
        now = datetime.now(UTC)

        for item in self.list():
            if item.state != QueueState.DISPATCHING:
                continue

            jobs = [
                j for j in self.runner.list_jobs_strict(limit=100_000)
                if j.queue_item_id == item.id and j.id not in item.attempt_job_ids
            ]
            job = jobs[0] if jobs else None

            if job is None:
                # No JobRecord means staging/push never reached durable job creation.
                item.state = QueueState.PENDING
                item.job_id = None
                item.last_error = None
                item.next_attempt_at = None

            else:
                phase = job.submission_phase or ""

                confirmed = phase == "acknowledged" or bool(job.started_at)
                rejected = (
                    phase == "rejected"
                    or (
                        job.status == JobStatus.ERROR
                        and job.exit_code is not None
                        and phase not in {"push_invoked", "outcome_unknown"}
                    )
                )
                uncertain = (
                    job.status == JobStatus.UNKNOWN
                    or job.status_uncertain
                    or phase in {"push_invoked", "outcome_unknown"}
                    or (
                        bool(job.push_invoked_at)
                        and not confirmed
                        and not rejected
                    )
                )

                if uncertain:
                    # The write-ahead marker proves Kaggle may have received
                    # the request. Never retry this job automatically.
                    msg = job.error_message or (
                        "Push outcome is unknown after worker interruption. "
                        "Inspect Kaggle before retrying."
                    )
                    job.status = JobStatus.UNKNOWN
                    job.status_uncertain = True
                    job.submission_phase = "outcome_unknown"
                    job.error_message = msg
                    self.runner.save_job(job)

                    item.state = QueueState.FAILED
                    item.job_id = job.id
                    item.last_error = msg
                    item.next_attempt_at = None

                elif confirmed:
                    item.state = QueueState.DISPATCHED
                    item.job_id = job.id
                    item.last_error = None
                    item.next_attempt_at = None

                elif rejected:
                    # Preserve the normal queue retry policy for a definite
                    # Kaggle rejection, including transient quota rejections.
                    msg = job.error_message or "Kaggle rejected the push."
                    item.attempts += 1

                    if (
                        job.exit_code is not None
                        and is_transient_rejection(msg)
                        and item.attempts < MAX_PUSH_ATTEMPTS
                    ):
                        delay = retry_delay(item.attempts)
                        if job.id not in item.attempt_job_ids:
                            item.attempt_job_ids.append(job.id)

                        item.state = QueueState.PENDING
                        item.job_id = None
                        item.last_error = (
                            f"Kaggle rejected the push "
                            f"(attempt {item.attempts}): {msg}"
                        )
                        item.next_attempt_at = (
                            now + timedelta(seconds=delay)
                        ).isoformat()
                    else:
                        item.state = QueueState.FAILED
                        item.job_id = job.id
                        item.last_error = msg
                        item.next_attempt_at = None

                else:
                    # A JobRecord exists, but the write-ahead marker proves
                    # push_job was never invoked. Retrying is safe.
                    msg = (
                        "Worker stopped before Kaggle push was invoked; "
                        "the staged job is safe to retry."
                    )
                    job.status = JobStatus.ERROR
                    job.status_uncertain = False
                    job.submission_phase = "not_invoked"
                    job.error_message = job.error_message or msg
                    self.runner.save_job(job)

                    if job.id not in item.attempt_job_ids:
                        item.attempt_job_ids.append(job.id)

                    item.state = QueueState.PENDING
                    item.job_id = None
                    item.last_error = None
                    item.next_attempt_at = None

            item.claimed_by = None
            self._update(item)
            fixed.append(item.id)

        self._ensure_chain_successors()
        return fixed

    def _ensure_chain_successors(self) -> None:
        """Queue the next chunk of chained items whose worker stopped right after pushing them."""
        items = self._load()
        parents = {i.chain_parent for i in items if i.chain_parent}
        for item in items:
            needs_successor = item.chain_index < item.max_chains or (
                item.long_run and item.chain_index == item.max_chains
            )
            if (item.state != QueueState.DISPATCHED or not item.job_id
                    or not needs_successor or item.id in parents):
                continue
            job = self.runner.get_job(item.job_id)
            if job is None:
                continue
            options = RunOptions.from_dict(item.options)
            # The sources the chunk was actually pushed with (attached outputs included).
            options.kernel_sources = list(job.kernel_sources)
            options.dataset_sources = list(job.dataset_sources)
            options.params = dict(job.params)
            self.queue_next_chunk(
                item.id, options, job, item.chain_index + 1, item.max_chains,
                item.chain_stop_file, item.max_runtime, item.priority, item.group, item.stage,
                item.long_run, item.expected_source_hash,
                item.long_run_experiment_id, item.long_run_config_hash,
            )

    def _claim(self, item_id: str) -> QueueItem | None:
        with self.storage.transaction():
            items = self._load()
            for item in items:
                if item.id == item_id and item.state == QueueState.PENDING:
                    item.state = QueueState.DISPATCHING
                    item.claimed_by = self.owner
                    item.updated_at = utc_now_iso()
                    self._save_all(items)
                    return item
        return None

    def _wait(self, item: QueueItem, reason: str) -> None:
        """Leave the item PENDING, recording why (written only when the reason changes)."""
        if item.last_error != reason:
            item.last_error = reason
            self._update_if_pending(item)

    def _fail(self, item: QueueItem, reason: str, state: str = QueueState.FAILED,
              job: JobRecord | None = None) -> None:
        claimed = item.state == QueueState.DISPATCHING        # we own it; nobody else may change it
        item.state, item.last_error, item.claimed_by = state, reason, None
        if claimed:
            self._update(item)
        elif not self._update_if_pending(item):
            return                                              # cancelled meanwhile
        if item.restart_parent_job_id and state == QueueState.FAILED:
            parent = self.runner.get_job(item.restart_parent_job_id)
            if parent is not None and parent.restart_state == "queued_for_restart":
                parent.restart_state = (
                    "replacement_uncertain"
                    if job is not None and (job.status_uncertain or job.status == JobStatus.UNKNOWN)
                    else "failed"
                )
                parent.restart_error = str(reason)[:1000]
                self.runner.save_job(parent)
        self._notify_item(item, reason, job)

    def _notify_item(self, item: QueueItem, message: str, job: JobRecord | None) -> None:
        # An uncertain push already emitted its dedicated job-level event.
        # Do not send a duplicate generic ERROR for the same outcome.
        if (
            job is not None
            and job.status == JobStatus.UNKNOWN
            and job.status_uncertain
            and job.submission_phase == "outcome_unknown"
        ):
            return

        notifier = self.runner.notifier
        if not notifier:
            return
        try:
            from .notifications import NotificationEvent, job_version_context
            notifier.send(NotificationEvent(
                event_type="ERROR",
                message=f"Queued run {item.id} ({os.path.basename(item.options.get('notebook', ''))}) "
                        f"was not started: {message}",
                job_id=job.id if job else None,
                kernel_slug=job.kernel_slug if job else None,
                username=job.username if job else None,
                **(job_version_context(job) if job else {}),
            ))
        except Exception:
            pass

    def _session_free(self, account: Any, options: RunOptions) -> bool:
        usage = self.runner.gpu_usage_by_account().get(account.id, empty_usage())
        active_accelerator_jobs = usage.get(
            "active_accelerator_jobs", usage.get("active_jobs", 0)
        )
        return not (
            run_kind(options)
            and active_accelerator_jobs >= config.MAX_ACCELERATOR_SESSIONS
        )

    def _pick_account(self, item: QueueItem, options: RunOptions, dep_jobs: list[JobRecord]
                      ) -> tuple[Any, str | None, bool]:
        """(account or None, reason to wait or fail, is_permanent_failure)."""
        mgr = self.runner.account_manager
        requested = options.account_id
        owners = {j.account_id for j in dep_jobs}
        if item.attach_outputs and dep_jobs and not item.bridge_outputs:
            if len(owners) > 1:
                return None, ("--attach-outputs needs every dependency on one account; they ran on "
                              + ", ".join(sorted({j.username for j in dep_jobs}))
                              + ". Add --bridge to copy outputs across accounts."), True
            owner = mgr.get_account(owners.pop())
            if owner is None:
                return None, "The dependency's account no longer exists.", True
            if requested and requested != "auto" and requested != owner.id:
                return None, (f"--attach-outputs: the dependency ran on '{owner.username}', but this run "
                              "asks for another account. Kaggle kernels are private, so outputs can "
                              "only be attached on the same account (or use --bridge)."), True
            account = owner
        elif requested == "auto":
            if item.attach_outputs and len(owners) == 1:
                # Prefer the dependencies' account: no upload needed.
                owner = mgr.get_account(next(iter(owners)))
                if owner is not None and owner.status == "valid" and self._session_free(owner, options):
                    return owner, None, False
            try:
                return self.runner.select_best_account(options), None, False
            except ValueError as e:
                return None, str(e), False
        else:
            account = mgr.get_account(requested) if requested else mgr.get_active_account()
            if account is None:
                return None, (f"Account '{requested}' no longer exists." if requested
                              else "No active account."), True
        if not self._session_free(account, options):
            usage = self.runner.gpu_usage_by_account().get(account.id, empty_usage())
            active_accelerator_jobs = usage.get(
                "active_accelerator_jobs", usage.get("active_jobs", 0)
            )
            return None, (f"Waiting for a free session on '{account.username}' "
                          f"({active_accelerator_jobs} active accelerator sessions)."), False
        return account, None, False

    def dispatch_ready(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """
        Push every PENDING item whose dependencies are met and whose account
        has a free session. Returns one event dict per item that changed.
        """
        now = now or _now()
        events: list[dict[str, Any]] = []
        for item in self.list(include_finished=False):
            if item.state != QueueState.PENDING:
                continue
            retry_at = _parse(item.next_attempt_at)
            if retry_at is not None and retry_at > now:
                continue
            index = {i.id: i for i in self._load()}
            state, dep_jobs, reason = self.dependencies(item, index)
            if state == "blocked":
                self._fail(item, reason, state=QueueState.SKIPPED)
                events.append({"item_id": item.id, "event": "skipped", "reason": reason})
                continue
            if state == "waiting":
                self._wait(item, reason)
                continue
            if item.chain_parent and item.chain_stop_file:
                verdict = self._check_stop_file(item, dep_jobs)
                if verdict == "wait":
                    continue
                if verdict == "failed":
                    events.append({"item_id": item.id, "event": "failed", "reason": item.last_error})
                    continue
                if verdict == "stop":
                    events.append({"item_id": item.id, "event": "chain_finished",
                                   "reason": item.last_error})
                    continue
            if item.long_run and item.chain_parent:
                verdict = self._check_long_run_parent(item, dep_jobs)
                if verdict == "wait":
                    continue
                if verdict == "failed":
                    events.append({"item_id": item.id, "event": "failed", "reason": item.last_error})
                    continue
                if verdict == "stop":
                    events.append({"item_id": item.id, "event": "chain_finished",
                                   "reason": item.last_error})
                    continue

            options = RunOptions.from_dict(item.options)
            account, reason, permanent = self._pick_account(item, options, dep_jobs)
            if account is None:
                if permanent:
                    self._fail(item, reason or "No account.")
                    events.append({"item_id": item.id, "event": "failed", "reason": reason})
                else:
                    self._wait(item, reason or "Waiting for an account.")
                continue
            if item.long_run and account.id in self.skip_output_download_account_ids:
                reason = (
                    "Long-Run currently requires a CLI-backed Kaggle account because Fleet "
                    "must download and validate the complete parent output directory. "
                    "MCP ZIP-only output retrieval is not supported by this MVP."
                )
                self._fail(item, reason)
                events.append({"item_id": item.id, "event": "failed", "reason": reason})
                continue
            events.append(self._push(item, options, account, dep_jobs, now))
        return events

    def _check_long_run_parent(self, item: QueueItem, dep_jobs: list[JobRecord]) -> str:
        """Validate parent manifest/bundle; return go, wait, stop or failed."""
        from .long_run import LongRunValidationError, validate_long_run_output

        parent = next((job for job in dep_jobs
                       if job.id == item.chain_parent or job.queue_item_id == item.chain_parent), None)
        if parent is None:
            self._fail(item, "Long-Run parent job could not be resolved from the dependency.")
            return "failed"
        if parent.status_uncertain or parent.status == JobStatus.UNKNOWN:
            self._wait(item, f"Waiting for manual reconciliation of Long-Run parent {parent.id}.")
            return "wait"
        if parent.account_id in self.skip_output_download_account_ids:
            self._fail(item, "Long-Run cannot validate output from an MCP-backed account; use CLI-backed account.")
            return "failed"
        if not parent.output_dir:
            if parent.auto_download and self.downloads_enabled:
                failures = self.download_failures(parent.id)
                if failures < self.max_download_attempts:
                    self._wait(item, f"Waiting for complete output download of Long-Run parent {parent.id}.")
                    return "wait"
                self._fail(item, f"Long-Run parent {parent.id} output download failed {failures} times; "
                                 "refusing to continue without a verified manifest.")
                return "failed"
            self._fail(item, f"Long-Run parent {parent.id} has no downloaded output directory; "
                             "automatic output download is required.")
            return "failed"
        if not parent.queue_item_id:
            self._fail(item, "Long-Run parent has no queue_item_id; refusing to trust an uncorrelated manifest.")
            return "failed"
        parent_started_at = parent.started_at or parent.submitted_at or parent.created_at
        try:
            validated = validate_long_run_output(
                parent.output_dir,
                expected_segment=item.chain_index - 1,
                expected_queue_item_id=parent.queue_item_id,
                expected_source_sha256=item.expected_source_hash or "",
                expected_experiment_id=item.long_run_experiment_id,
                expected_config_hash=item.long_run_config_hash,
                parent_started_at=parent_started_at,
            )
        except LongRunValidationError as exc:
            self._fail(item, f"Long-Run parent validation failed: {exc}")
            return "failed"
        if validated.verdict == "completed":
            item.state = QueueState.SKIPPED
            item.chain_stopped = True
            item.last_error = (f"Experiment {validated.experiment_id} was already completed by "
                               f"segment {validated.segment}; no further segment is needed.")
            if not self._update_if_pending(item):
                return "failed"
            return "stop"
        if item.chain_index > item.max_chains:
            self._fail(
                item,
                f"Long-Run experiment {validated.experiment_id} yielded after segment "
                f"{validated.segment}, but the configured limit of {item.max_chains} segments "
                "has been reached. Increase --max-chains and queue a continuation explicitly.",
                state=QueueState.FAILED,
            )
            return "failed"
        item.long_run_experiment_id = validated.experiment_id
        item.long_run_config_hash = validated.config_hash
        self._update_if_pending(item)
        return "go"

    def _check_stop_file(self, item: QueueItem, dep_jobs: list[JobRecord]) -> str:
        """'go', 'wait' (outputs not downloaded yet) or 'stop' (the previous chunk wrote the stop file)."""
        prev = next((j for j in dep_jobs if j.queue_item_id == item.chain_parent
                     or j.id == item.chain_parent), dep_jobs[0] if dep_jobs else None)
        if prev is None:
            return "go"
        if not prev.output_dir:
            if (
                prev.auto_download
                and self.downloads_enabled
                and prev.account_id in self.skip_output_download_account_ids
            ):
                reason = (
                    "Cannot inspect the chain stop-file for this MCP-backed account: "
                    "the read-only MCP integration downloads selected ZIP files only "
                    "and does not extract or bulk-download output directories. "
                    "Use a CLI-backed account for stop-file chains."
                )
                self._fail(item, reason)
                return "failed"
            if prev.auto_download and self.downloads_enabled and \
                    self.download_failures(prev.id) < self.max_download_attempts:
                self._wait(item, f"Waiting for the outputs of {prev.id} to download "
                                 f"(to look for {item.chain_stop_file}).")
                return "wait"
            # Outputs will not arrive (downloads off or failed): don't hang the chain.
            return "go"
        stop = Path(prev.output_dir) / item.chain_stop_file
        if not self._fresh_output(stop, prev):
            return "go"
        item.state, item.chain_stopped = QueueState.SKIPPED, True
        item.last_error = (f"Chunk {item.chain_index - 1} ({prev.id}) wrote {item.chain_stop_file}; "
                           "the chain finished early.")
        self._update_if_pending(item)
        return "stop"

    @staticmethod
    def _fresh_output(path: Path, job: JobRecord) -> bool:
        """
        True when `path` exists and was downloaded for `job`. Every run of a
        slug downloads into the same folder and `kernels output` never deletes
        files, so a stop file left by an earlier run must not end this chain.
        """
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return False
        started = _parse(job.started_at)
        return started is None or mtime >= started.timestamp() - 5

    def download_failures(self, job_id: str) -> int:
        """Failed unattended downloads of a job (set by the worker)."""
        return self._download_failures.get(job_id, 0)

    def _bridge(self, jobs: list[JobRecord], account: Any) -> list[str]:
        """Upload each job's outputs as a private dataset of `account`. Returns dataset refs."""
        for job in jobs:
            output_dir = Path(job.output_dir) if job.output_dir else None
            if (
                (output_dir is None or not output_dir.is_dir())
                and job.account_id in self.skip_output_download_account_ids
            ):
                raise QueueOutputUnavailableError(
                    f"Cannot bridge outputs from MCP-backed account {job.account_id}: "
                    "MCP supports downloading one selected ZIP without extraction, "
                    "not the directory required for dataset bridging. Download and "
                    "prepare the source directory manually first, or use a CLI-backed account."
                )

        from .datasets import DatasetManager

        datasets = DatasetManager(self.runner)
        refs = []
        for job in jobs:
            out = job.output_dir
            if not out or not Path(out).is_dir():
                out = self.runner.download_outputs(job.id, output_dir=job.download_dir)
            ref = f"{account.username}/{bridge_dataset_slug(job)}"
            datasets.sync(out, ref, account, title=f"KaggleFleet outputs {job.kernel_slug}",
                          message=f"Outputs of {job.kernel_id} ({job.id})")
            refs.append(ref)
        return refs

    def _push(self, item: QueueItem, options: RunOptions, account: Any,
              dep_jobs: list[JobRecord], now: datetime) -> dict[str, Any]:
        claimed = self._claim(item.id)
        if claimed is None:
            return {"item_id": item.id, "event": "skipped_claimed"}
        item = claimed
        auto = options.account_id == "auto"
        options.account_id = account.id
        if item.attach_outputs:
            same = [j for j in dep_jobs if j.account_id == account.id]
            other = [j for j in dep_jobs if j.account_id != account.id]
            sources = list(options.kernel_sources) + [j.kernel_id for j in same]
            options.kernel_sources = list(dict.fromkeys(sources))
            if other:
                try:
                    refs = self._bridge(other, account)
                except QueueOutputUnavailableError as e:
                    self._fail(item, str(e))
                    return {"item_id": item.id, "event": "failed", "reason": str(e)}
                except Exception as e:
                    # Nothing was pushed, so trying again later is safe.
                    item.attempts += 1
                    reason = f"Could not copy outputs to '{account.username}' as a dataset: {e}"
                    if item.attempts >= MAX_PUSH_ATTEMPTS:
                        self._fail(item, reason)
                        return {"item_id": item.id, "event": "failed", "reason": reason}
                    delay = retry_delay(item.attempts)
                    item.state, item.claimed_by, item.last_error = QueueState.PENDING, None, reason
                    item.next_attempt_at = (now + timedelta(seconds=delay)).isoformat()
                    self._update(item)
                    return {"item_id": item.id, "event": "retry", "retry_in_seconds": delay,
                            "reason": reason}
                options.dataset_sources = list(dict.fromkeys(list(options.dataset_sources) + refs))
        if item.max_chains > 1 or item.long_run:
            slug = options.slug or self.runner.notebook_manager.derive_slug(options.notebook)
            parent_job = next((job for job in dep_jobs
                               if item.chain_parent and (job.id == item.chain_parent
                                                         or job.queue_item_id == item.chain_parent)), None)
            options.params = chain_params(
                options.params, item.chain_index, item.max_chains, slug,
                long_run=item.long_run,
                segment_budget_seconds=(long_run_budget_seconds(options) if item.long_run else None),
                source_sha256=item.expected_source_hash,
                experiment_id=item.long_run_experiment_id,
                config_hash=item.long_run_config_hash,
                queue_item_id=item.id,
                parent_queue_item_id=(parent_job.queue_item_id if parent_job else None),
                parent_job_id=(parent_job.id if parent_job else None),
                parent_kernel_id=(parent_job.kernel_id if parent_job else None),
                parent_version=(parent_job.remote_version_after if parent_job else None),
            )

        try:
            job = self.runner.submit_job(
                options,
                queue_item_id=item.id,
                chain_index=item.chain_index if item.max_chains > 1 else None,
                notebook_id=item.notebook_id,
                expected_source_hash=item.expected_source_hash,
            )
        except PreflightError as e:
            codes = {c["code"] for c in e.checks if c["level"] == "error"}
            if codes and codes <= {"quota_exhausted", "account_busy"}:
                # Not the notebook's fault: wait for a session, or for the weekly reset.
                item.state, item.claimed_by, item.last_error = QueueState.PENDING, None, str(e)
                if "quota_exhausted" in codes:
                    item.next_attempt_at = quota_info()["quota_reset_at"]
                self._update(item)
                return {"item_id": item.id, "event": "waiting", "reason": str(e)}
            self._fail(item, str(e))
            return {"item_id": item.id, "event": "failed", "reason": str(e)}
        except Exception as e:
            self._fail(item, f"Could not stage the run: {e}")
            return {"item_id": item.id, "event": "failed", "reason": str(e)}

        if auto:
            job.auto_routed = True
        if item.restart_parent_job_id:
            job.restart_parent_job_id = item.restart_parent_job_id
            job.restart_root_job_id = item.restart_root_job_id or item.restart_parent_job_id
            job.restart_generation = item.restart_generation
            job.auto_restart_count = item.auto_restart_count
        if auto or item.restart_parent_job_id:
            self.runner.save_job(job)
        item.job_id = job.id
        self._update(item)

        job = self.runner.push_job(job.id, accelerator=job.accelerator, timeout=item.max_runtime,
                                   notify_rejection=False)

        if job.submission_phase == "blocked_account_capacity":
            # The runner's atomic account-wide admission check found that a
            # direct Launch or another dispatcher had reserved the final slot
            # after this queue item's earlier capacity check. No Kaggle call
            # was made, so leave the item pending without consuming an attempt.
            item.state = QueueState.PENDING
            item.claimed_by = None
            item.job_id = None
            item.last_error = job.error_message or "Waiting for a free account session."
            item.next_attempt_at = None
            self._update(item)
            return {
                "item_id": item.id,
                "event": "waiting",
                "reason": item.last_error,
            }

        # An ambiguous submission must never be reported as dispatched or
        # automatically retried. Keep the JobRecord UNKNOWN for reconciliation.
        if job.status == JobStatus.UNKNOWN or job.status_uncertain:
            message = job.error_message or (
                "Push outcome is unknown. Inspect Kaggle before retrying."
            )
            self._fail(item, message, job=job)
            return {
                "item_id": item.id,
                "event": "failed",
                "job_id": job.id,
                "reason": message,
                "outcome_uncertain": True,
            }

        if job.status != JobStatus.ERROR:
            item.state, item.claimed_by, item.last_error = QueueState.DISPATCHED, None, None
            item.next_attempt_at = None
            self._update(item)
            if item.restart_parent_job_id:
                parent = self.runner.get_job(item.restart_parent_job_id)
                if parent is not None:
                    parent.restart_state = "replaced"
                    parent.restart_job_id = job.id
                    parent.restart_error = None
                    parent.error_message = (
                        f"Queued version {parent.remote_version_after} was cancelled; "
                        f"replacement submitted as Job {job.id}."
                    )
                    self.runner.save_job(parent)
            event = {"item_id": item.id, "event": "dispatched", "job_id": job.id,
                     "username": job.username}
            if item.chain_index < item.max_chains or (
                item.long_run and item.chain_index == item.max_chains
            ):
                try:
                    nxt = self.queue_next_chunk(
                        item.id, options, job, item.chain_index + 1,
                        item.max_chains, item.chain_stop_file,
                        item.max_runtime, item.priority, item.group, item.stage,
                        item.long_run, item.expected_source_hash,
                        item.long_run_experiment_id, item.long_run_config_hash,
                    )
                    event["next_chunk"] = nxt.id if nxt else None
                except Exception as e:           # recover() retries on the next worker start
                    event["next_chunk_error"] = str(e)
            return event

        item.attempts += 1
        message = job.error_message or "push failed"
        if job.exit_code is not None and is_transient_rejection(message) \
                and item.attempts < MAX_PUSH_ATTEMPTS:
            delay = retry_delay(item.attempts)
            item.attempt_job_ids.append(job.id)
            item.state, item.claimed_by, item.job_id = QueueState.PENDING, None, None
            item.last_error = f"Kaggle rejected the push (attempt {item.attempts}): {message}"
            item.next_attempt_at = (now + timedelta(seconds=delay)).isoformat()
            self._update(item)
            return {"item_id": item.id, "event": "retry", "job_id": job.id,
                    "retry_in_seconds": delay, "reason": message}
        if job.exit_code is None:
            message += (" The push outcome is unknown, so it is not retried automatically. "
                        "Check kaggle.com before queueing it again.")
        self._fail(item, message, job=job)
        return {"item_id": item.id, "event": "failed", "job_id": job.id, "reason": message}

    # -- summaries -------------------------------------------------------------

    def is_drained(self) -> bool:
        """True when nothing is waiting to be pushed and no queued run is still on Kaggle."""
        for item in self._load():
            if item.state in QueueState.OPEN:
                return False
            if item.state == QueueState.DISPATCHED and item.job_id:
                job = self.runner.get_job(item.job_id)
                if job is not None and job.status in _ACTIVE:
                    return False
        return True

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self._load():
            out[item.state] = out.get(item.state, 0) + 1
        return out


def stop_run(runner: KaggleRunner, job_id: str, save_outputs: bool = True,
             save_dir: str | Path | None = None) -> dict[str, Any]:
    """
    `kfleet run stop` / `POST /api/runs/:id/stop`: delete the run's kernel on
    Kaggle (see `KaggleRunner.stop_job`) and cancel the pending later chunks of a
    chained run. The result adds `cancelled_chunks` to `stop_job`'s.
    """
    result = runner.stop_job(job_id, save_outputs=save_outputs, save_dir=save_dir)
    result["cancelled_chunks"] = []
    if result["stopped"]:
        job = JobRecord.from_dict(result["job"])
        result["cancelled_chunks"] = JobQueue(runner).cancel_chain_successors(job)
    return result
