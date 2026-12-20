"""Tests for Experiment Controller models and storage primitives."""

from __future__ import annotations

import multiprocessing
import os
import subprocess
import stat
import threading
from pathlib import Path
from queue import Queue
from unittest.mock import MagicMock

import pytest

from kaggle_fleet.models import (
    ExecutionMode,
    JobRecord,
    JobStatus,
    OwnerType,
    RegisteredNotebook,
    RunOutputRecord,
    SourceMode,
    SourceSnapshot,
    has_acknowledged_kernel_version,
    utc_now_iso,
)
from kaggle_fleet.storage import StorageEngine
import hashlib
import json

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.models import RunOptions


def _hold_target_lock(base_dir: str, ready, release) -> None:
    """Hold a target lock in a child process."""
    storage = StorageEngine(Path(base_dir))
    with storage.target_lock("acc_test", "alice/demo", blocking=False) as acquired:
        ready.put(acquired)
        if acquired:
            release.wait(timeout=10)


def test_legacy_job_record_is_backward_compatible():
    legacy = JobRecord.from_dict({
        "id": "job_legacy",
        "account_id": "acc_test",
        "username": "alice",
        "kernel_slug": "legacy-notebook",
        "kernel_id": "alice/legacy-notebook",
        "title": "Legacy",
        "notebook_path": "legacy.ipynb",
        "staging_path": "/tmp/legacy",
    })

    assert legacy.status == JobStatus.SUBMITTED
    assert legacy.status_uncertain is False
    assert legacy.source_mode == SourceMode.LOCAL_WORKSPACE
    assert legacy.execution_mode == ExecutionMode.SAVE_AND_RUN_ALL
    assert legacy.remote_version_after is None
    assert JobRecord.from_dict(legacy.to_dict()).to_dict() == legacy.to_dict()


def test_controller_models_round_trip():
    notebook = RegisteredNotebook(
        notebook_id="nb_test",
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.LOCAL_WORKSPACE,
    )
    snapshot = SourceSnapshot(
        mode=SourceMode.LOCAL_WORKSPACE,
        source_hash="a" * 64,
        content_verified=True,
    )
    output = RunOutputRecord(
        run_id="job_test",
        remote_file_name="model.zip",
        local_file_path="/tmp/model.zip",
        destination_directory="/tmp/outputs",
    )

    assert RegisteredNotebook.from_dict(notebook.to_dict()).to_dict() == notebook.to_dict()
    assert SourceSnapshot.from_dict(snapshot.to_dict()).to_dict() == snapshot.to_dict()
    assert RunOutputRecord.from_dict(output.to_dict()).to_dict() == output.to_dict()


def test_controller_documents_default_and_round_trip(tmp_path):
    storage = StorageEngine(tmp_path)

    assert storage.load_registry() == {"notebooks": []}
    assert storage.load_pending_runs() == {"confirmations": []}
    assert storage.load_run_outputs() == {"outputs": []}

    storage.save_registry({"notebooks": [{"notebook_id": "nb_test"}]})
    storage.save_pending_runs({"confirmations": [{"confirmation_id": "cfm_test"}]})
    storage.save_run_outputs({"outputs": [{"run_id": "job_test"}]})

    assert storage.load_registry()["notebooks"][0]["notebook_id"] == "nb_test"
    assert storage.load_pending_runs()["confirmations"][0]["confirmation_id"] == "cfm_test"
    assert storage.load_run_outputs()["outputs"][0]["run_id"] == "job_test"


@pytest.mark.parametrize(
    "document, contents",
    [
        ("pending_runs_file", "{invalid json"),
        ("registry_file", '{"notebooks": "not-a-list"}'),
        ("run_outputs_file", '{"outputs": [null]}'),
    ],
)
def test_controller_documents_fail_closed(tmp_path, document, contents):
    storage = StorageEngine(tmp_path)
    path = getattr(storage, document)
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(RuntimeError):
        if document == "pending_runs_file":
            storage.load_pending_runs()
        elif document == "registry_file":
            storage.load_registry()
        else:
            storage.load_run_outputs()


def test_load_jobs_strict_defaults_for_a_missing_jobs_file(tmp_path):
    storage = StorageEngine(tmp_path)

    assert storage.load_jobs_strict() == {"jobs": []}


def test_load_jobs_strict_rejects_corrupt_json_but_legacy_read_stays_compatible(tmp_path):
    storage = StorageEngine(tmp_path)
    storage.jobs_file.write_text("{invalid json", encoding="utf-8")

    # History views retain the old fallback; safety decisions must fail closed.
    assert storage.load_jobs() == {"jobs": []}
    with pytest.raises(RuntimeError, match="invalid JSON: jobs.json"):
        storage.load_jobs_strict()


def test_load_jobs_strict_rejects_invalid_collection_shapes(tmp_path):
    storage = StorageEngine(tmp_path)

    for contents in (
        '{"jobs": "not-a-list"}',
        '{"jobs": [null]}',
    ):
        storage.jobs_file.write_text(contents, encoding="utf-8")
        with pytest.raises(RuntimeError, match="invalid 'jobs' collection"):
            storage.load_jobs_strict()


def test_load_jobs_strict_rejects_records_without_target_identity(tmp_path):
    storage = StorageEngine(tmp_path)
    storage.jobs_file.write_text(
        '{"jobs": [{"id": "job_partial", "status": "ERROR"}]}',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="'account_id' must be a non-empty string"):
        storage.load_jobs_strict()


def test_load_jobs_strict_rejects_unknown_status(tmp_path):
    storage = StorageEngine(tmp_path)
    storage.jobs_file.write_text(
        '{"jobs": [{"id": "job_1", "account_id": "acc_1", '
        '"kernel_id": "alice/demo", "status": "MAYBE"}]}',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="recognized job state"):
        storage.load_jobs_strict()


def test_load_jobs_strict_rejects_symlinked_state_file(tmp_path):
    if os.name != "posix":
        pytest.skip("POSIX symlink semantics are required.")
    storage = StorageEngine(tmp_path / "hub")
    outside = tmp_path / "outside-jobs.json"
    outside.write_text('{"jobs": []}', encoding="utf-8")
    storage.jobs_file.symlink_to(outside)

    with pytest.raises(RuntimeError, match="symbolic link"):
        storage.load_jobs_strict()


def test_submit_does_not_replace_corrupt_jobs_document(tmp_path):
    storage, runner, notebook = _build_runner(tmp_path)
    corrupted = "{not valid JSON"
    storage.jobs_file.write_text(corrupted, encoding="utf-8")

    with pytest.raises(RuntimeError, match="invalid JSON: jobs.json"):
        runner.submit_job(RunOptions(notebook=str(notebook)))

    assert storage.jobs_file.read_text(encoding="utf-8") == corrupted
    assert list((tmp_path / "staging").glob("job_*")) == []


def test_push_does_not_call_kaggle_when_jobs_document_is_corrupt(tmp_path, monkeypatch):
    storage, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))
    corrupted = "{not valid JSON"
    storage.jobs_file.write_text(corrupted, encoding="utf-8")
    run_kaggle = MagicMock()
    monkeypatch.setattr(runner.account_manager, "run_kaggle", run_kaggle)

    with pytest.raises(RuntimeError, match="invalid JSON: jobs.json"):
        runner.push_job(job.id)

    run_kaggle.assert_not_called()
    assert storage.jobs_file.read_text(encoding="utf-8") == corrupted


def test_reservation_lock_rejects_duplicate_nonblocking_claim(tmp_path):
    storage = StorageEngine(tmp_path)

    with storage.reservation_lock("cfm_test", blocking=False) as first:
        assert first
        with storage.reservation_lock("cfm_test", blocking=False) as second:
            assert not second


def test_target_lock_serializes_same_account_and_kernel(tmp_path):
    storage = StorageEngine(tmp_path)

    with storage.target_lock("acc_test", "alice/demo", blocking=False) as first:
        assert first
        with storage.target_lock("ACC_TEST", "ALICE/DEMO", blocking=False) as second:
            assert not second


def test_target_lock_keeps_different_accounts_independent(tmp_path):
    storage = StorageEngine(tmp_path)

    with storage.target_lock("acc_test", "alice/demo", blocking=False) as first:
        assert first
        with storage.target_lock("acc_other", "alice/demo", blocking=False) as second:
            assert second


def test_reservation_and_target_locks_are_independent(tmp_path):
    storage = StorageEngine(tmp_path)

    with storage.reservation_lock("cfm_test", blocking=False) as reservation:
        assert reservation
        with storage.target_lock("acc_test", "alice/demo", blocking=False) as target:
            assert target


@pytest.mark.skipif(
    os.name != "posix",
    reason="Cross-process advisory locking requires POSIX.",
)
def test_target_lock_is_shared_across_processes(tmp_path):
    context = multiprocessing.get_context("fork")
    ready = context.Queue()
    release = context.Event()

    process = context.Process(
        target=_hold_target_lock,
        args=(str(tmp_path), ready, release),
    )
    process.start()

    try:
        assert ready.get(timeout=10) is True
        storage = StorageEngine(tmp_path)
        with storage.target_lock("acc_test", "alice/demo", blocking=False) as acquired:
            assert acquired is False
    finally:
        release.set()
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

    assert process.exitcode == 0


@pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX symlink semantics are required.",
)
def test_target_lock_rejects_symlink_lock_directory(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    outside = tmp_path / "outside"
    outside.mkdir()

    (storage.base_dir / ".target-locks").symlink_to(
        outside,
        target_is_directory=True,
    )

    with pytest.raises(RuntimeError, match="symbolic link"):
        with storage.target_lock("acc_test", "alice/demo"):
            pytest.fail("Symlinked lock directory must not be accepted")


def _build_runner(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    manager = AccountManager(storage=storage)
    manager.add_account(
        "A", "alpha", "api_key", {"key": "test-key"}, make_active=True
    )

    notebooks = tmp_path / "notebooks"
    notebooks.mkdir()
    notebook = notebooks / "demo.ipynb"
    notebook.write_text(
        json.dumps({
            "cells": [{
                "cell_type": "code",
                "source": ["print(1)"],
                "metadata": {},
                "outputs": [],
                "execution_count": None,
            }],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }),
        encoding="utf-8",
    )

    notebook_manager = NotebookManager(
        notebooks_dir=notebooks,
        staging_dir=tmp_path / "staging",
    )
    runner = KaggleRunner(
        account_manager=manager,
        notebook_manager=notebook_manager,
        storage=storage,
    )
    return storage, runner, notebook


def test_usage_counts_uncertain_and_push_invoked_sessions(tmp_path):
    _, runner, notebook = _build_runner(tmp_path)

    # This one is only staged locally: it has not acquired a Kaggle session.
    pending = runner.submit_job(
        RunOptions(notebook=str(notebook), title="pending-run", slug="pending-run")
    )

    unknown = runner.submit_job(
        RunOptions(notebook=str(notebook), title="unknown-run", slug="unknown-run")
    )
    unknown.status = JobStatus.UNKNOWN
    unknown.status_uncertain = True
    runner.save_job(unknown)

    staging = runner.submit_job(
        RunOptions(notebook=str(notebook), title="staging-run", slug="staging-run")
    )
    staging.status = JobStatus.STAGING
    staging.submission_phase = "push_invoked"
    staging.push_invoked_at = utc_now_iso()
    runner.save_job(staging)

    usage = runner.gpu_usage_by_account()[unknown.account_id]
    assert usage["active_accelerator_jobs"] == 2
    assert usage["active_jobs"] == 3
    assert pending.submitted_at is None
    assert pending.push_invoked_at is None


def test_push_admits_only_two_account_wide_sessions_across_different_kernels(
    tmp_path, monkeypatch
):
    _, runner, notebook = _build_runner(tmp_path)
    jobs = [
        runner.submit_job(
            RunOptions(
                notebook=str(notebook),
                title=f"capacity-run-{index}",
                slug=f"capacity-run-{index}",
            )
        )
        for index in range(1, 4)
    ]

    push_entered = Queue()
    release_pushes = threading.Event()
    calls = []
    calls_lock = threading.Lock()

    def fake_run_kaggle(account, command, timeout):
        with calls_lock:
            calls.append((account.id, tuple(command)))
        push_entered.put(tuple(command))
        if not release_pushes.wait(timeout=10):
            raise TimeoutError("test did not release the fake Kaggle push")
        return MagicMock(
            returncode=0,
            stdout="Kernel version 17 successfully pushed.",
            stderr="",
        )

    monkeypatch.setattr(runner.account_manager, "run_kaggle", fake_run_kaggle)
    results = {}
    errors = []

    def push_in_thread(job):
        try:
            results[job.id] = runner.push_job(job.id)
        except Exception as exc:  # surfaced below as an assertion failure
            errors.append(exc)

    first = threading.Thread(target=push_in_thread, args=(jobs[0],))
    second = threading.Thread(target=push_in_thread, args=(jobs[1],))

    try:
        first.start()
        push_entered.get(timeout=5)
        second.start()
        push_entered.get(timeout=5)

        # Two different kernels are already in the push phase for the same
        # account. A third kernel must be rejected before calling Kaggle.
        blocked = runner.push_job(jobs[2].id)
        assert blocked.status == JobStatus.ERROR
        assert blocked.submission_phase == "blocked_account_capacity"
        assert blocked.push_invoked_at is None
        assert len(calls) == 2

    finally:
        release_pushes.set()
        first.join(timeout=10)
        second.join(timeout=10)

    assert not first.is_alive()
    assert not second.is_alive()
    assert errors == []
    assert results[jobs[0].id].status == JobStatus.SUBMITTED
    assert results[jobs[1].id].status == JobStatus.SUBMITTED
    assert runner.gpu_usage_by_account()[jobs[0].account_id][
        "active_accelerator_jobs"
    ] == 2

    # A confirmed terminal state releases the account slot; the previously
    # blocked job can then be pushed without creating a new notebook identity.
    completed = runner.get_job(jobs[0].id)
    completed.status = JobStatus.COMPLETE
    completed.completed_at = utc_now_iso()
    runner.save_job(completed)

    retried = runner.push_job(jobs[2].id)
    assert retried.status == JobStatus.SUBMITTED
    assert retried.submission_phase == "acknowledged"
    assert len(calls) == 3


def test_submit_rejects_duplicate_active_kernel(tmp_path):
    storage, runner, notebook = _build_runner(tmp_path)
    options = RunOptions(notebook=str(notebook))

    first = runner.submit_job(options, notebook_id="nb_demo")

    with pytest.raises(ValueError, match="is QUEUED"):
        runner.submit_job(options, notebook_id="nb_demo")

    jobs = storage.load_jobs()["jobs"]
    assert [item["id"] for item in jobs] == [first.id]
    assert first.status == JobStatus.QUEUED


def test_submit_rejects_kernel_with_pending_confirmation(tmp_path):
    storage, runner, notebook = _build_runner(tmp_path)
    storage.save_pending_runs({
        "confirmations": [{
            "confirmation_id": "cfm_busy",
            "status": "submitting",
            "kernel_id": "alpha/demo",
            "notebook_id": "nb_busy",
        }]
    })

    with pytest.raises(ValueError, match="Confirmation"):
        runner.submit_job(
            RunOptions(notebook=str(notebook)),
            notebook_id="nb_busy",
        )

    assert storage.load_jobs()["jobs"] == []


def test_submit_allows_own_confirmation_reservation(tmp_path):
    storage, runner, notebook = _build_runner(tmp_path)
    storage.save_pending_runs({
        "confirmations": [{
            "confirmation_id": "cfm_own",
            "status": "submitting",
            "kernel_id": "alpha/demo",
            "notebook_id": "nb_own",
        }]
    })

    job = runner.submit_job(
        RunOptions(notebook=str(notebook)),
        notebook_id="nb_own",
        reservation_id="cfm_own",
    )

    assert job.reservation_id == "cfm_own"
    assert job.notebook_id == "nb_own"


def test_submit_verifies_confirmed_source_hash(tmp_path):
    _, runner, notebook = _build_runner(tmp_path)
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()

    job = runner.submit_job(
        RunOptions(notebook=str(notebook)),
        expected_source_hash=digest,
        notebook_id="nb_hash",
    )

    assert job.source_hash == digest
    assert job.notebook_id == "nb_hash"
    assert Path(job.local_snapshot_path) == notebook.resolve()


def test_submit_rejects_source_hash_mismatch_and_removes_staging(tmp_path):
    _, runner, notebook = _build_runner(tmp_path)

    with pytest.raises(ValueError, match="hash"):
        runner.submit_job(
            RunOptions(notebook=str(notebook)),
            expected_source_hash="0" * 64,
        )

    staging_root = tmp_path / "staging"
    assert list(staging_root.iterdir()) == []


def test_submit_rejects_source_changed_before_inspection(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    original_inspect = runner.notebook_manager.inspect_notebook

    def mutate_before_inspection(path):
        target = Path(path)
        data = json.loads(target.read_text(encoding="utf-8"))
        data["cells"][0]["source"] = ["print('changed')"]
        target.write_text(json.dumps(data), encoding="utf-8")
        return original_inspect(path)

    monkeypatch.setattr(
        runner.notebook_manager,
        "inspect_notebook",
        mutate_before_inspection,
    )

    with pytest.raises(ValueError, match="hash changed during notebook inspection"):
        runner.submit_job(
            RunOptions(notebook=str(notebook), strip_outputs=True),
            expected_source_hash=digest,
        )

    assert list((tmp_path / "staging").iterdir()) == []


def test_submit_rejects_source_changed_during_staging(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    original_prepare = runner.notebook_manager.prepare_staging

    def prepare_then_mutate(*args, **kwargs):
        staging_path = original_prepare(*args, **kwargs)
        data = json.loads(notebook.read_text(encoding="utf-8"))
        data["cells"][0]["source"] = ["print('changed')"]
        notebook.write_text(json.dumps(data), encoding="utf-8")
        return staging_path

    monkeypatch.setattr(
        runner.notebook_manager,
        "prepare_staging",
        prepare_then_mutate,
    )

    with pytest.raises(ValueError, match="hash changed during staging"):
        runner.submit_job(
            RunOptions(notebook=str(notebook), strip_outputs=True),
            expected_source_hash=digest,
        )

    assert list((tmp_path / "staging").iterdir()) == []


def test_legacy_submit_preserves_same_kernel_rerun_behavior(tmp_path):
    _, runner, notebook = _build_runner(tmp_path)
    options = RunOptions(notebook=str(notebook))

    first = runner.submit_job(options)
    second = runner.submit_job(options)

    assert first.id != second.id
    assert first.kernel_id == second.kernel_id
    assert first.status == JobStatus.QUEUED
    assert second.status == JobStatus.QUEUED


def test_push_persists_invocation_marker_before_calling_kaggle(tmp_path, monkeypatch):
    storage, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))
    observed = {}

    def fake_run(account, args, timeout):
        persisted = runner.get_job(job.id)
        observed["phase"] = persisted.submission_phase
        observed["invoked_at"] = persisted.push_invoked_at
        observed["timeout"] = timeout
        return MagicMock(
            returncode=0,
            stdout="Kernel version 12 successfully pushed.",
            stderr="",
        )

    monkeypatch.setattr(runner.account_manager, "run_kaggle", fake_run)
    pushed = runner.push_job(job.id)

    assert observed["phase"] == "push_invoked"
    assert observed["invoked_at"]
    assert observed["timeout"] == 300
    assert pushed.status == JobStatus.SUBMITTED
    assert pushed.submitted_at
    assert pushed.started_at is None
    assert pushed.submission_phase == "acknowledged"
    assert pushed.remote_version_after == "12"
    assert pushed.remote_version_source == "push_ack"


def test_push_explicit_kaggle_rejection_is_definite_error(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))

    monkeypatch.setattr(
        runner.account_manager,
        "run_kaggle",
        lambda *args, **kwargs: MagicMock(
            returncode=0,
            stdout="Kernel push error: Maximum GPU session count reached.",
            stderr="",
        ),
    )

    pushed = runner.push_job(job.id)

    assert pushed.status == JobStatus.ERROR
    assert pushed.status_uncertain is False
    assert pushed.submission_phase == "rejected"


def test_push_save_kernel_http_400_title_slug_rejection_is_definite_error(
    tmp_path, monkeypatch
):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))

    rejection = (
        "Your kernel title does not resolve to the specified id. "
        "This may result in surprising behavior.\\n"
        "400 Client Error: Bad Request for url: "
        "https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel"
    )
    monkeypatch.setattr(
        runner.account_manager,
        "run_kaggle",
        lambda *args, **kwargs: MagicMock(
            returncode=1,
            stdout=rejection,
            stderr="",
        ),
    )

    pushed = runner.push_job(job.id)

    assert pushed.status == JobStatus.ERROR
    assert pushed.status_uncertain is False
    assert pushed.submission_phase == "rejected"
    assert pushed.exit_code == 1
    assert "SaveKernel" in pushed.last_log_snippet


def test_unrelated_kaggle_http_400_remains_unknown(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))

    monkeypatch.setattr(
        runner.account_manager,
        "run_kaggle",
        lambda *args, **kwargs: MagicMock(
            returncode=1,
            stdout=(
                "400 Client Error: Bad Request for url: "
                "https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernel"
            ),
            stderr="",
        ),
    )

    pushed = runner.push_job(job.id)

    assert pushed.status == JobStatus.UNKNOWN
    assert pushed.status_uncertain is True
    assert pushed.submission_phase == "outcome_unknown"


def test_push_nonzero_exit_without_rejection_becomes_unknown(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))

    monkeypatch.setattr(
        runner.account_manager,
        "run_kaggle",
        lambda *args, **kwargs: MagicMock(
            returncode=1,
            stdout="Connection closed",
            stderr="Transport error",
        ),
    )

    pushed = runner.push_job(job.id)

    assert pushed.status == JobStatus.UNKNOWN
    assert pushed.status_uncertain is True
    assert pushed.submission_phase == "outcome_unknown"


def test_push_timeout_becomes_unknown(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("kaggle kernels push", 300)

    monkeypatch.setattr(runner.account_manager, "run_kaggle", timeout)

    pushed = runner.push_job(job.id)

    assert pushed.status == JobStatus.UNKNOWN
    assert pushed.status_uncertain is True
    assert pushed.push_invoked_at is not None


def test_same_job_cannot_be_pushed_twice(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(1)
        return MagicMock(
            returncode=0,
            stdout="Kernel version 3 successfully pushed.",
            stderr="",
        )

    monkeypatch.setattr(runner.account_manager, "run_kaggle", fake_run)

    first = runner.push_job(job.id)
    second = runner.push_job(job.id)

    assert first.status == JobStatus.SUBMITTED
    assert second.status == JobStatus.SUBMITTED
    assert first.submitted_at
    assert second.submitted_at == first.submitted_at
    assert first.started_at is None
    assert second.started_at is None
    assert len(calls) == 1


def test_unknown_push_fences_another_job_for_same_target(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    options = RunOptions(notebook=str(notebook))

    first = runner.submit_job(options)
    second = runner.submit_job(options)
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise subprocess.TimeoutExpired("kaggle kernels push", 300)

    monkeypatch.setattr(runner.account_manager, "run_kaggle", timeout)

    uncertain = runner.push_job(first.id)
    blocked = runner.push_job(second.id)

    assert uncertain.status == JobStatus.UNKNOWN
    assert blocked.status == JobStatus.ERROR
    assert blocked.submission_phase == "blocked_by_uncertain_target"
    assert len(calls) == 1


def test_unknown_push_is_not_resolved_by_unpinned_cli_status(tmp_path, monkeypatch):
    _, runner, notebook = _build_runner(tmp_path)
    job = runner.submit_job(RunOptions(notebook=str(notebook)))
    job.status = JobStatus.UNKNOWN
    job.status_uncertain = True
    job.submission_phase = "outcome_unknown"
    runner.save_job(job)

    calls = []
    monkeypatch.setattr(
        runner.account_manager,
        "run_kaggle",
        lambda *args, **kwargs: calls.append(1),
    )

    result = runner.check_status(job.id)

    assert result.status == JobStatus.UNKNOWN
    assert result.status_uncertain is True
    assert calls == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink and permission semantics are required.")
def test_transaction_rejects_symlinked_lock_file(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    outside = tmp_path / "outside-lock"
    outside.write_text("do not lock this file", encoding="utf-8")
    (storage.base_dir / ".lock").symlink_to(outside)

    with pytest.raises(RuntimeError, match="symbolic link"):
        with storage.transaction():
            pytest.fail("Symlinked transaction lock must not be accepted")

    assert outside.read_text(encoding="utf-8") == "do not lock this file"


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission semantics are required.")
def test_transaction_lock_file_is_private_and_regular(tmp_path):
    storage = StorageEngine(tmp_path)

    with storage.transaction():
        pass

    lock_path = storage.base_dir / ".lock"
    assert stat.S_ISREG(lock_path.stat().st_mode)
    assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600


def test_atomic_write_syncs_file_and_parent_directory(tmp_path, monkeypatch):
    storage = StorageEngine(tmp_path)
    real_fsync = os.fsync
    synced_modes = []

    def recording_fsync(fd):
        synced_modes.append(os.fstat(fd).st_mode)
        return real_fsync(fd)

    monkeypatch.setattr("kaggle_fleet.storage.os.fsync", recording_fsync)
    storage.save_document("durable.json", {"ok": True})

    assert any(stat.S_ISREG(mode) for mode in synced_modes)
    if os.name == "posix":
        assert any(stat.S_ISDIR(mode) for mode in synced_modes)
    assert storage.load_document("durable.json", dict) == {"ok": True}


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink semantics are required.")
def test_atomic_write_refuses_to_replace_symlinked_state_file(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    outside = tmp_path / "outside-state.json"
    original = '{"keep": true}'
    outside.write_text(original, encoding="utf-8")
    storage.base_dir.joinpath("custom.json").symlink_to(outside)

    with pytest.raises(RuntimeError, match="symbolic link"):
        storage.save_document("custom.json", {"replace": True})

    assert outside.read_text(encoding="utf-8") == original


@pytest.mark.skipif(os.name != "posix", reason="POSIX file-link semantics are required.")
def test_load_jobs_strict_rejects_hardlinked_state_file(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    outside = tmp_path / "outside-jobs.json"
    outside.write_text('{"jobs": []}', encoding="utf-8")
    os.link(outside, storage.jobs_file)

    with pytest.raises(RuntimeError, match="additional hard links"):
        storage.load_jobs_strict()


def test_load_jobs_strict_rejects_non_regular_state_path(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    storage.jobs_file.mkdir()

    with pytest.raises(RuntimeError, match="not a regular file"):
        storage.load_jobs_strict()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory replacement semantics are required.")
def test_transaction_rejects_replaced_state_root_symlink(tmp_path):
    hub = tmp_path / "hub"
    storage = StorageEngine(hub)
    outside = tmp_path / "outside"
    outside.mkdir()
    real_hub = tmp_path / "hub-real"
    hub.rename(real_hub)
    hub.symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeError, match="State directory"):
        with storage.transaction():
            pytest.fail("Replaced state root must not be accepted")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO creation is unavailable.")
def test_load_jobs_strict_rejects_fifo_without_blocking(tmp_path):
    storage = StorageEngine(tmp_path / "hub")
    os.mkfifo(storage.jobs_file)

    with pytest.raises(RuntimeError, match="not a regular file"):
        storage.load_jobs_strict()



def test_acknowledged_version_survives_uncertain_status_observation():
    job = JobRecord(
        id="job_ack_uncertain",
        account_id="acc_test",
        username="alice",
        kernel_slug="demo",
        kernel_id="alice/demo",
        title="Demo",
        notebook_path="demo.ipynb",
        staging_path="/tmp/demo",
        status=JobStatus.UNKNOWN,
        status_uncertain=True,
        submission_phase="acknowledged",
        remote_version_after="7",
        remote_version_source="push_ack",
    )

    assert has_acknowledged_kernel_version(job) is True


def test_unacknowledged_or_operator_inferred_version_remains_fenced():
    base = JobRecord(
        id="job_unack",
        account_id="acc_test",
        username="alice",
        kernel_slug="demo",
        kernel_id="alice/demo",
        title="Demo",
        notebook_path="demo.ipynb",
        staging_path="/tmp/demo",
        status=JobStatus.UNKNOWN,
        status_uncertain=True,
        submission_phase="outcome_unknown",
        remote_version_after="7",
        remote_version_source="push_ack",
    )
    assert has_acknowledged_kernel_version(base) is False
    base.submission_phase = "acknowledged"
    base.remote_version_source = "operator_attestation"
    assert has_acknowledged_kernel_version(base) is False
