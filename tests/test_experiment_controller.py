"""Read-only preflight and the single-use Save & Run All confirmation."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import tempfile
import threading
import unittest
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import (
    JobRecord,
    JobStatus,
    RunOptions,
    OwnerType,
    SourceMode,
    utc_now_iso,
)
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.preflight import PreflightChecker
from kaggle_fleet.registry import NotebookRegistry
from kaggle_fleet.run_controller import (
    ControllerError,
    SaveAndRunAllController,
)
from kaggle_fleet.source_manager import SourceManager
from kaggle_fleet.storage import StorageEngine


def _notebook(path: Path, title: str = "Preflight") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('controller test')"],
            },
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }), encoding="utf-8")

def _claim_confirmation_in_process(base_dir, confirmation_id, token, barrier, results):
    """Worker used to exercise the POSIX storage lock with independent processes."""
    storage = StorageEngine(base_dir=Path(base_dir))

    class _Runner:
        def __init__(self, shared_storage):
            self.storage = shared_storage

    controller = SaveAndRunAllController(
        storage=storage,
        runner=_Runner(storage),
        preflight=object(),
    )
    barrier.wait(timeout=10)
    try:
        with storage.reservation_lock(confirmation_id, blocking=False) as acquired:
            if not acquired:
                results.put("busy")
                return
            controller._claim_confirmation(confirmation_id, token)
            results.put("claimed")
    except ControllerError:
        results.put("rejected")


def _crash_while_holding_reservation(base_dir, confirmation_id, ready):
    """Exit without context cleanup; the OS must release the advisory lock."""
    storage = StorageEngine(base_dir=Path(base_dir))
    with storage.reservation_lock(confirmation_id):
        ready.set()
        os._exit(17)  # noqa: SLF001 - intentional process-crash simulation


class FakeAdapter:
    name = "fake"

    def __init__(self, runner):
        self.runner = runner
        self.calls = []

    def submit(self, job_id, accelerator, max_runtime):
        self.calls.append({"job_id": job_id, "accelerator": accelerator,
                           "max_runtime": max_runtime})
        job = self.runner.get_job(job_id)
        job.status = JobStatus.RUNNING
        job.submitted_at = utc_now_iso()
        job.started_at = job.submitted_at
        job.submission_phase = "acknowledged"
        job.remote_version_after = str(len(self.calls))
        job.remote_version_source = "push_ack"
        self.runner.save_job(job)
        return job


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.nb_path = self.tmp / "current" / "run.ipynb"
        _notebook(self.nb_path)
        self.storage = StorageEngine(base_dir=self.tmp / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "Alice", "alice", credentials={"key": "secret"}, make_active=True)
        self.nb_mgr = NotebookManager(
            notebooks_dir=self.tmp / "current", staging_dir=self.tmp / "staging")
        self.runner = KaggleRunner(
            account_manager=self.accounts, notebook_manager=self.nb_mgr,
            storage=self.storage, outputs_dir=self.tmp / "outputs")
        self.registry = NotebookRegistry(storage=self.storage)
        self.sources = SourceManager(snapshot_root=self.tmp / "snapshots")
        self.preflight = PreflightChecker(
            registry=self.registry, source_manager=self.sources, runner=self.runner,
            account_manager=self.accounts, notebook_manager=self.nb_mgr)
        self.entry = self.registry.register(
            owner_type=OwnerType.PERSONAL,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=self.nb_path,
            experiment_code="E1",
            seed=43,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestPreflight(_Base):
    def test_preflight_is_read_only_and_reports_source_hash(self):
        with patch("subprocess.run") as run:
            result = self.preflight.run(self.entry.notebook_id, accelerator="NvidiaTeslaT4")
        run.assert_not_called()
        self.assertTrue(result.can_run, result.to_dict())
        self.assertEqual(result.account_id, self.account.id)
        self.assertEqual(result.source_mode, SourceMode.LOCAL_WORKSPACE)
        self.assertIsNotNone(result.source)
        self.assertEqual(len(result.source.source_hash), 64)
        names = {c.name for c in result.checks}
        self.assertIn("account", names)
        self.assertIn("active_run", names)
        self.assertIn("quota", names)
        self.assertTrue(all(c.status in ("pass", "warn", "fail") for c in result.checks))

    def test_unregistered_local_notebook_still_works(self):
        result = self.preflight.run("run.ipynb")
        self.assertTrue(result.can_run, result.to_dict())
        self.assertTrue(result.notebook_id.startswith("local:"))

    def test_invalid_account_blocks(self):
        self.accounts.update_account(self.account.id, status="invalid")
        result = self.preflight.run(self.entry.notebook_id)
        self.assertFalse(result.can_run)
        self.assertTrue(any(c.name == "account" and c.status == "fail"
                            for c in result.blocking))

    def test_active_run_blocks_double_submit(self):
        self.runner.save_job(JobRecord(
            id="job_live", account_id=self.account.id, username="alice",
            kernel_slug="run-run", kernel_id="alice/run-run", title="run",
            notebook_path=str(self.nb_path), staging_path="",
            notebook_id=self.entry.notebook_id, status=JobStatus.RUNNING))
        result = self.preflight.run(self.entry.notebook_id)
        self.assertFalse(result.can_run)
        self.assertEqual(result.existing_run_id, "job_live")

    def test_invalid_dataset_reference_blocks(self):
        result = self.preflight.run(self.entry.notebook_id,
                                    dataset_sources=["not-a-reference"])
        self.assertFalse(result.can_run)

    def test_remote_entry_is_preflightable_but_marked_unverified(self):
        member = self.registry.register(
            owner_type=OwnerType.MEMBER,
            source_mode=SourceMode.KAGGLE_REMOTE,
            notebook_url="https://www.kaggle.com/code/bob/demo/versions/2",
            account_id=self.account.id,
        )
        result = self.preflight.run(member.notebook_id)
        self.assertTrue(result.can_run, result.to_dict())
        self.assertEqual(result.source_mode, SourceMode.KAGGLE_REMOTE)
        self.assertFalse(result.source.content_verified)
        self.assertTrue(any(c.name == "remote_schema" and c.status == "warn"
                            for c in result.warnings))
        self.assertTrue(any(c.name == "member_access" for c in result.warnings))


class TestController(_Base):
    def test_auto_account_is_resolved_and_recorded_in_job(self):
        self.accounts.update_account(self.account.id, status="valid")

        payload = self.controller.prepare(
            self.entry.notebook_id,
            account_id="auto",
        )
        self.assertTrue(payload["ok"], payload)
        self.assertTrue(payload["preflight"]["auto_routed"])
        self.assertEqual(
            payload["preflight"]["account_id"],
            self.account.id,
        )

        job = self.controller.confirm(
            payload["confirmation_id"],
            token=payload["token"],
        )
        self.assertEqual(job.account_id, self.account.id)
        self.assertTrue(job.auto_routed)

    def test_prefilled_default_title_reuses_kernel_for_config_versions(self):
        # The browser pre-fills Kernel title with the notebook filename stem.
        # Different configurations must create versions on the same Kaggle kernel.
        default_title = self.nb_path.stem
        first = self.controller.prepare(
            self.entry.notebook_id,
            title=default_title,
            params={"seed": 42},
        )
        self.assertTrue(first["ok"], first)
        first_job = self.controller.confirm(
            first["confirmation_id"], token=first["token"]
        )

        second = self.controller.prepare(
            self.entry.notebook_id,
            title=default_title,
            params={"seed": 43},
        )
        self.assertTrue(second["ok"], second)
        self.assertEqual(
            first["preflight"]["kernel_id"],
            second["preflight"]["kernel_id"],
        )
        second_job = self.controller.confirm(
            second["confirmation_id"], token=second["token"]
        )
        self.assertEqual(first_job.kernel_slug, second_job.kernel_slug)
        self.assertEqual(first_job.kernel_id, second_job.kernel_id)
        self.assertNotEqual(first_job.id, second_job.id)
        self.assertNotEqual(first_job.remote_version_after, second_job.remote_version_after)
        self.assertNotEqual(first_job.download_dir, second_job.download_dir)

        duplicate = self.controller.prepare(
            self.entry.notebook_id,
            title=default_title,
            params={"seed": 43},
        )
        self.assertFalse(duplicate["ok"], duplicate)
        capacity = next(
            check for check in duplicate["preflight"]["checks"]
            if check["name"] == "runner_account_busy"
        )
        self.assertEqual(capacity["status"], "fail")

    def test_same_notebook_same_configuration_creates_a_new_version_on_same_slug(self):
        first = self.controller.prepare(self.entry.notebook_id, params={"seed": 2026})
        self.assertTrue(first["ok"], first)
        first_job = self.controller.confirm(first["confirmation_id"], token=first["token"])

        second = self.controller.prepare(self.entry.notebook_id, params={"seed": 2026})
        self.assertTrue(second["ok"], second)
        second_job = self.controller.confirm(second["confirmation_id"], token=second["token"])

        self.assertEqual(first_job.kernel_id, second_job.kernel_id)
        self.assertEqual(first_job.kernel_slug, second_job.kernel_slug)
        self.assertNotEqual(first_job.id, second_job.id)
        self.assertEqual(first_job.remote_version_after, "1")
        self.assertEqual(second_job.remote_version_after, "2")
        self.assertEqual(first_job.kernel_id, second_job.kernel_id)
        self.assertNotEqual(first_job.download_dir, second_job.download_dir)
        self.assertEqual(len(self.adapter.calls), 2)

    def test_long_default_title_variant_slug_stays_within_kaggle_limit(self):
        title = "E2.1_baseline_fedavg_cifar100_200rounds"
        notebook_path = self.tmp / "current" / f"{title}.ipynb"
        _notebook(notebook_path, title=title)
        entry = self.registry.register(
            owner_type=OwnerType.PERSONAL,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=notebook_path,
            experiment_code="E2.1",
            seed=44,
        )

        payload = self.controller.prepare(
            entry.notebook_id,
            title=title,
            params={"seed": 44},
        )
        self.assertTrue(payload["ok"], payload)
        slug = payload["preflight"]["kernel_id"].rsplit("/", 1)[-1]
        self.assertLessEqual(len(slug), 50)
        self.assertRegex(slug, r"^[a-z0-9][a-z0-9-]{1,49}$")

        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        self.assertEqual(job.kernel_slug, slug)

    def test_custom_kernel_title_suffix_is_preserved_in_job_and_kaggle_metadata(self):
        custom_title = f"{self.nb_path.stem}_s44"
        payload = self.controller.prepare(
            self.entry.notebook_id,
            title=custom_title,
            params={"seed": 44},
        )
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(
            payload["preflight"]["kernel_id"],
            "alice/run-s44",
        )

        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        self.assertEqual(job.title, custom_title)
        self.assertEqual(job.kernel_slug, "run-s44")
        metadata_path = Path(job.staging_path) / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["title"], custom_title)
        self.assertEqual(metadata["id"], "alice/run-s44")

    def test_same_notebook_allows_parallel_config_versions_on_same_kernel(self):
        first = self.controller.prepare(self.entry.notebook_id, params={"seed": 42})
        self.assertTrue(first["ok"], first)
        first_job = self.controller.confirm(first["confirmation_id"], token=first["token"])
        self.assertEqual(first_job.status, JobStatus.RUNNING)

        second = self.controller.prepare(self.entry.notebook_id, params={"seed": 43})
        self.assertTrue(second["ok"], second)
        first_kernel = first["preflight"]["kernel_id"]
        second_kernel = second["preflight"]["kernel_id"]
        self.assertEqual(first_kernel, second_kernel)

        second_job = self.controller.confirm(second["confirmation_id"], token=second["token"])
        self.assertEqual(second_job.status, JobStatus.RUNNING)
        self.assertEqual(first_job.kernel_id, second_job.kernel_id)
        self.assertEqual(first_job.kernel_slug, second_job.kernel_slug)
        self.assertNotEqual(first_job.download_dir, second_job.download_dir)
        self.assertEqual(len(self.adapter.calls), 2)

        duplicate = self.controller.prepare(self.entry.notebook_id, params={"seed": 43})
        self.assertFalse(duplicate["ok"], duplicate)
        capacity = next(
            check for check in duplicate["preflight"]["checks"]
            if check["name"] == "runner_account_busy"
        )
        self.assertEqual(capacity["status"], "fail")

    def test_same_notebook_source_edit_creates_new_version_on_same_kernel(self):
        first = self.controller.prepare(self.entry.notebook_id)
        self.assertTrue(first["ok"], first)
        first_job = self.controller.confirm(first["confirmation_id"], token=first["token"])
        self.assertEqual(first_job.status, JobStatus.RUNNING)

        notebook = json.loads(self.nb_path.read_text(encoding="utf-8"))
        notebook["cells"][1]["source"] = ["SEED = 44\n", "print(SEED)\n"]
        self.nb_path.write_text(json.dumps(notebook), encoding="utf-8")

        second = self.controller.prepare(self.entry.notebook_id)
        self.assertTrue(second["ok"], second)
        self.assertEqual(
            first["preflight"]["kernel_id"],
            second["preflight"]["kernel_id"],
        )
        second_job = self.controller.confirm(second["confirmation_id"], token=second["token"])
        self.assertEqual(second_job.status, JobStatus.RUNNING)
        self.assertNotEqual(first_job.download_dir, second_job.download_dir)
        self.assertEqual(len(self.adapter.calls), 2)

    def test_missing_confirmation_token_is_refused(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        confirmation_id = payload["confirmation_id"]
        self.assertTrue(payload["token"].startswith("kf_"))

        with self.assertRaisesRegex(ControllerError, "token"):
            self.controller.confirm(confirmation_id)

        record = self.controller.get(confirmation_id)
        self.assertEqual(record["status"], "pending")
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.runner.list_jobs(), [])

    def test_corrupt_jobs_document_blocks_preflight(self):
        self.storage.jobs_file.write_text("{not valid JSON", encoding="utf-8")

        result = self.preflight.run(self.entry.notebook_id)

        self.assertFalse(result.can_run)
        self.assertTrue(any(
            check.name == "active_run" and check.status == "fail"
            and "Could not verify active runs" in check.detail
            for check in result.checks
        ))

    def test_corrupt_jobs_document_blocks_confirmation_fail_closed(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        corrupted = "{not valid JSON"
        self.storage.jobs_file.write_text(corrupted, encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "invalid JSON: jobs.json"):
            self.controller.confirm(
                payload["confirmation_id"],
                token=payload["token"],
            )

        record = self.controller.get(payload["confirmation_id"])
        self.assertEqual(record["status"], "pending")
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(
            self.storage.jobs_file.read_text(encoding="utf-8"),
            corrupted,
        )

    def test_push_refuses_modified_snapshot(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        job = self.controller.confirm(payload["confirmation_id"], token=payload["token"])

        snapshot = Path(job.local_snapshot_path)
        snapshot.write_bytes(
            snapshot.read_bytes() + b"\n# modified snapshot\n"
        )

        with patch.object(self.accounts, "run_kaggle") as run_kaggle:
            pushed = self.runner.push_job(job.id)

        run_kaggle.assert_not_called()
        self.assertEqual(pushed.status, JobStatus.ERROR)
        self.assertIn("snapshot hash", pushed.error_message.lower())

    def test_push_refuses_modified_staging_notebook(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        job = self.controller.confirm(payload["confirmation_id"], token=payload["token"])

        staged_notebook = (
            Path(job.staging_path) / Path(job.local_snapshot_path).name
        )

        staged_notebook.write_text(
            '{"cells": [], "metadata": {}, '
            '"nbformat": 4, "nbformat_minor": 5}',
            encoding="utf-8",
        )

        with patch.object(self.accounts, "run_kaggle") as run_kaggle:
            pushed = self.runner.push_job(job.id)

        run_kaggle.assert_not_called()
        self.assertEqual(pushed.status, JobStatus.ERROR)
        self.assertIn(
            "integrity",
            pushed.error_message.lower(),
        )

    def test_push_refuses_modified_staging_metadata(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        metadata_path = Path(job.staging_path) / "kernel-metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["id"] = "mallory/changed-kernel"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        with patch.object(self.accounts, "run_kaggle") as run_kaggle:
            pushed = self.runner.push_job(job.id)

        run_kaggle.assert_not_called()
        self.assertEqual(pushed.status, JobStatus.ERROR)
        self.assertIn("metadata integrity", pushed.error_message.lower())

    def test_push_rechecks_metadata_after_acquiring_target_lock(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        metadata_path = Path(job.staging_path) / "kernel-metadata.json"
        original_target_lock = self.storage.target_lock

        @contextmanager
        def mutate_metadata_after_lock(*args, **kwargs):
            with original_target_lock(*args, **kwargs) as acquired:
                if acquired:
                    metadata = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                    metadata["is_private"] = "true"
                    metadata_path.write_text(
                        json.dumps(metadata, indent=2), encoding="utf-8"
                    )
                yield acquired

        with (
            patch.object(self.storage, "target_lock", side_effect=mutate_metadata_after_lock),
            patch.object(self.accounts, "run_kaggle") as run_kaggle,
        ):
            pushed = self.runner.push_job(job.id)

        run_kaggle.assert_not_called()
        self.assertEqual(pushed.status, JobStatus.ERROR)
        self.assertIn("metadata integrity", pushed.error_message.lower())

    def test_staging_hash_mismatch_is_rejected_before_job_creation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        confirmation_id = payload["confirmation_id"]

        original_prepare = self.nb_mgr.prepare_staging

        def corrupt_staging(job_id, notebook_path, options, account):
            staging = original_prepare(
                job_id,
                notebook_path,
                options,
                account,
            )

            staged_file = staging / Path(notebook_path).name
            staged_file.write_bytes(
                staged_file.read_bytes() + b"\n# tampered\n"
            )
            return staging
        token = payload["token"]
        confirmation_id = payload["confirmation_id"]
        with patch.object(
            self.nb_mgr,
            "prepare_staging",
            side_effect=corrupt_staging,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Staged notebook hash",
            ):
                self.controller.confirm(confirmation_id, token=token)

        self.assertEqual(self.runner.list_jobs(), [])
        self.assertEqual(self.adapter.calls, [])

    def setUp(self):
        super().setUp()
        self.adapter = FakeAdapter(self.runner)
        self.controller = SaveAndRunAllController(
            storage=self.storage, runner=self.runner, registry=self.registry,
            source_manager=self.sources, preflight=self.preflight, adapter=self.adapter)

    def test_account_capacity_block_is_a_definite_non_submission(self):
        class CapacityBlockedAdapter:
            name = "capacity-blocked-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.ERROR
                job.completed_at = utc_now_iso()
                job.submission_phase = "blocked_account_capacity"
                job.error_message = "The account has no free accelerator session."
                self.runner.save_job(job)
                return job

        self.controller.adapter = CapacityBlockedAdapter()
        payload = self.controller.prepare(self.entry.notebook_id)
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )

        self.assertEqual(job.status, JobStatus.ERROR)
        self.assertEqual(job.submission_phase, "blocked_account_capacity")
        record = self.controller.get(payload["confirmation_id"])
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record.get("outcome_uncertain", False))

    def test_prepare_then_confirm_runs_once_and_records_trace(self):
        payload = self.controller.prepare(self.entry.notebook_id, max_runtime=7200)
        self.assertTrue(payload["ok"], payload)
        self.assertTrue(payload["requires_confirmation"])
        confirmation_id = payload["confirmation_id"]
        token = payload["token"]
        job = self.controller.confirm(confirmation_id, token=token)
        self.assertEqual(job.status, JobStatus.RUNNING)
        self.assertEqual(job.source_hash, payload["preflight"]["source"]["source_hash"])
        self.assertEqual(job.source_mode, SourceMode.LOCAL_WORKSPACE)
        self.assertEqual(job.execution_mode, "SAVE_AND_RUN_ALL")
        self.assertIsNotNone(job.confirmed_at)
        self.assertTrue(Path(job.local_snapshot_path).is_file())
        self.assertEqual(
            Path(job.notebook_path).resolve(),
            Path(job.local_snapshot_path).resolve(),
        )

        staged_notebook = (
            Path(job.staging_path) / Path(job.local_snapshot_path).name
        )

        from kaggle_fleet.source_manager import sha256_file

        self.assertEqual(
            sha256_file(staged_notebook),
            job.source_hash,
        )
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(self.adapter.calls[0]["max_runtime"], 7200)
        token = payload["token"]
        confirmation_id = payload["confirmation_id"]
        with self.assertRaises(ControllerError):
            self.controller.confirm(confirmation_id, token=token)
        self.assertEqual(len(self.adapter.calls), 1)

    def test_version_label_is_persisted_on_job_but_not_sent_as_kernel_config(self):
        payload = self.controller.prepare(
            self.entry.notebook_id, version_label="CIFAR100_seed44_baseline"
        )
        self.assertTrue(payload["ok"], payload)
        stored = self.controller.get(payload["confirmation_id"])
        self.assertEqual(stored["options"]["version_label"], "CIFAR100_seed44_baseline")

        job = self.controller.confirm(payload["confirmation_id"], token=payload["token"])
        self.assertEqual(job.version_label, "CIFAR100_seed44_baseline")
        persisted = self.runner.get_job(job.id)
        self.assertEqual(persisted.version_label, "CIFAR100_seed44_baseline")
        metadata = json.loads((Path(job.staging_path) / "kernel-metadata.json").read_text())
        self.assertNotIn("version_name", metadata)
        self.assertNotIn("versionName", metadata)

    def test_version_label_validation(self):
        with self.assertRaisesRegex(ControllerError, "50 characters or fewer"):
            self.controller.prepare(self.entry.notebook_id, version_label="x" * 51)
        with self.assertRaisesRegex(ControllerError, "control characters"):
            self.controller.prepare(self.entry.notebook_id, version_label="bad\nlabel")

    def _mark_confirmation_recovery_required(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller.get(payload["confirmation_id"])
        self.controller._mark(
            record,
            "submitting",
            submission_phase="push_invoked",
            recovery_required=True,
            recovered_at=utc_now_iso(),
            error="Local job record missing after push invocation began.",
        )
        return payload

    def test_manual_reconciliation_requires_exact_acknowledgement_and_note(self):
        payload = self._mark_confirmation_recovery_required()
        cid = payload["confirmation_id"]

        with self.assertRaisesRegex(ControllerError, "acknowledgement"):
            self.controller.reconcile_not_submitted(
                cid,
                acknowledgement="yes",
                note="Checked Kaggle kernel history; no matching run.",
            )
        with self.assertRaisesRegex(ControllerError, "note"):
            self.controller.reconcile_not_submitted(
                cid,
                acknowledgement="I_VERIFIED_NO_RUN_ON_KAGGLE",
                note="short",
            )

        record = self.controller.get(cid)
        self.assertEqual(record["status"], "submitting")
        self.assertTrue(record["recovery_required"])

    def test_manual_reconciliation_refuses_if_local_active_job_exists(self):
        payload = self._mark_confirmation_recovery_required()
        expected_kernel_id = payload["preflight"]["kernel_id"]
        expected_slug = expected_kernel_id.rsplit("/", 1)[-1]
        self.runner.save_job(JobRecord(
            id="job_uncertain", account_id=self.account.id, username="alice",
            kernel_slug=expected_slug, kernel_id=expected_kernel_id,
            title=expected_slug, notebook_path=str(self.nb_path), staging_path="",
            notebook_id=self.entry.notebook_id, status=JobStatus.UNKNOWN,
            status_uncertain=True,
        ))
        with self.assertRaisesRegex(ControllerError, "Local job"):
            self.controller.reconcile_not_submitted(
                payload["confirmation_id"],
                acknowledgement="I_VERIFIED_NO_RUN_ON_KAGGLE",
                note="Checked Kaggle kernel history; no matching run.",
            )
        record = self.controller.get(payload["confirmation_id"])
        self.assertEqual(record["status"], "submitting")
        self.assertTrue(record["recovery_required"])

    def test_manual_reconciliation_releases_only_after_explicit_no_run_attestation(self):
        payload = self._mark_confirmation_recovery_required()
        cid = payload["confirmation_id"]
        resolved = self.controller.reconcile_not_submitted(
            cid,
            acknowledgement="I_VERIFIED_NO_RUN_ON_KAGGLE",
            note=(
                "Checked the exact kernel version history in Kaggle web UI; "
                "no matching run exists."
            ),
        )
        self.assertEqual(resolved["status"], "reconciled_not_submitted")
        self.assertFalse(resolved["recovery_required"])
        self.assertEqual(
            resolved["manual_reconciliation"]["resolution"], "not_submitted"
        )
        self.assertEqual(self.controller.recovery_required(), [])
        with self.assertRaisesRegex(ControllerError, "cannot be reused"):
            self.controller.confirm(cid, token=payload["token"])
        # The old fence is released, but only a new preflight can create a new token.
        report = self.preflight.run(self.entry.notebook_id)
        self.assertTrue(report.can_run, report.to_dict())

    def test_consumed_confirmation_reconciles_exact_save_kernel_400_rejection(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        cid = payload["confirmation_id"]
        rejection = (
            "Your kernel title does not resolve to the specified id.\\n"
            "400 Client Error: Bad Request for url: "
            "https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel"
        )
        expected_kernel_id = payload["preflight"]["kernel_id"]
        expected_slug = expected_kernel_id.rsplit("/", 1)[-1]
        job = JobRecord(
            id="job_save_kernel_400",
            account_id=self.account.id,
            username="alice",
            kernel_slug=expected_slug,
            kernel_id=expected_kernel_id,
            title=expected_slug,
            notebook_path=str(self.nb_path),
            staging_path="",
            notebook_id=self.entry.notebook_id,
            status=JobStatus.UNKNOWN,
            status_uncertain=True,
            submission_phase="outcome_unknown",
            push_invoked_at=utc_now_iso(),
            exit_code=1,
            last_log_snippet=rejection,
            reservation_id=cid,
        )
        self.runner.save_job(job)

        record = self.controller.get(cid)
        self.controller._mark(
            record,
            "consumed",
            job_id=job.id,
            submission_phase="push_invoked",
            outcome_uncertain=True,
            error="Push outcome was previously classified as uncertain.",
        )

        resolved = self.controller.reconcile_not_submitted(
            cid,
            acknowledgement="I_VERIFIED_NO_RUN_ON_KAGGLE",
            note=(
                "Verified the Kaggle target; SaveKernel returned HTTP 400 "
                "and no matching kernel version was created."
            ),
        )

        self.assertEqual(resolved["status"], "reconciled_not_submitted")
        self.assertFalse(resolved["outcome_uncertain"])
        self.assertFalse(resolved["recovery_required"])
        self.assertEqual(
            resolved["manual_reconciliation"]["method"],
            "kaggle_save_kernel_http_400_evidence",
        )

        saved_job = self.runner.get_job(job.id)
        self.assertEqual(saved_job.status, JobStatus.ERROR)
        self.assertFalse(saved_job.status_uncertain)
        self.assertEqual(saved_job.submission_phase, "rejected")
        self.assertIsNotNone(saved_job.completed_at)
        self.assertIn("SaveKernel", saved_job.error_message)
        self.assertIn("400 Client Error", saved_job.last_log_snippet)

        with self.assertRaisesRegex(ControllerError, "cannot be reused"):
            self.controller.confirm(cid, token=payload["token"])

    def test_consumed_unknown_transport_error_cannot_be_reconciled_as_rejection(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        cid = payload["confirmation_id"]
        expected_kernel_id = payload["preflight"]["kernel_id"]
        expected_slug = expected_kernel_id.rsplit("/", 1)[-1]
        job = JobRecord(
            id="job_transport_unknown",
            account_id=self.account.id,
            username="alice",
            kernel_slug=expected_slug,
            kernel_id=expected_kernel_id,
            title=expected_slug,
            notebook_path=str(self.nb_path),
            staging_path="",
            notebook_id=self.entry.notebook_id,
            status=JobStatus.UNKNOWN,
            status_uncertain=True,
            submission_phase="outcome_unknown",
            push_invoked_at=utc_now_iso(),
            exit_code=1,
            last_log_snippet="Connection closed\\nTransport error",
            reservation_id=cid,
        )
        self.runner.save_job(job)

        record = self.controller.get(cid)
        self.controller._mark(
            record,
            "consumed",
            job_id=job.id,
            submission_phase="push_invoked",
            outcome_uncertain=True,
            error="Transport outcome is unknown.",
        )

        with self.assertRaisesRegex(ControllerError, "does not contain"):
            self.controller.reconcile_not_submitted(
                cid,
                acknowledgement="I_VERIFIED_NO_RUN_ON_KAGGLE",
                note="Checked Kaggle and found no matching kernel version.",
            )

        unchanged = self.runner.get_job(job.id)
        self.assertEqual(unchanged.status, JobStatus.UNKNOWN)
        self.assertTrue(unchanged.status_uncertain)
        self.assertEqual(self.controller.get(cid)["status"], "consumed")
        self.assertTrue(self.controller.get(cid)["outcome_uncertain"])

    def test_concurrent_confirm_claims_only_once(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        confirmation_id = payload["confirmation_id"]

        adapter_started = threading.Event()
        allow_adapter = threading.Event()
        original_submit = self.adapter.submit

        def blocking_submit(job_id, accelerator, max_runtime):
            adapter_started.set()
            if not allow_adapter.wait(timeout=10):
                raise TimeoutError("test did not release adapter barrier")
            return original_submit(job_id, accelerator, max_runtime)

        self.adapter.submit = blocking_submit
        with patch.object(
            self.runner,
            "submit_job",
            wraps=self.runner.submit_job,
        ) as submit_job:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    self.controller.confirm,
                    confirmation_id,
                    payload["token"],
                )
                self.assertTrue(adapter_started.wait(timeout=5))
                try:
                    with self.assertRaisesRegex(
                        ControllerError, "already being processed"
                    ):
                        self.controller.confirm(
                            confirmation_id, token=payload["token"]
                        )
                finally:
                    allow_adapter.set()
                job = future.result(timeout=15)

        self.assertEqual(job.status, JobStatus.RUNNING)
        self.assertEqual(submit_job.call_count, 1)
        self.assertEqual(len(self.adapter.calls), 1)

    def test_different_confirmations_for_same_notebook_cannot_submit_concurrently(self):
        first = self.controller.prepare(self.entry.notebook_id)
        second = self.controller.prepare(self.entry.notebook_id)
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)

        snapshot_started = threading.Event()
        allow_snapshot = threading.Event()
        original_snapshot = self.sources.local_snapshot

        def blocking_snapshot(*args, **kwargs):
            snapshot_started.set()
            if not allow_snapshot.wait(timeout=10):
                raise TimeoutError("test did not release snapshot barrier")
            return original_snapshot(*args, **kwargs)

        with patch.object(self.sources, "local_snapshot", side_effect=blocking_snapshot):
            with ThreadPoolExecutor(max_workers=1) as executor:
                first_future = executor.submit(
                    self.controller.confirm,
                    first["confirmation_id"],
                    first["token"],
                )
                self.assertTrue(snapshot_started.wait(timeout=5))
                try:
                    with self.assertRaisesRegex(ControllerError, "already submitting"):
                        self.controller.confirm(
                            second["confirmation_id"],
                            token=second["token"],
                        )
                finally:
                    allow_snapshot.set()
                first_job = first_future.result(timeout=15)

        self.assertEqual(first_job.status, JobStatus.RUNNING)
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(
            self.controller.get(second["confirmation_id"])["status"],
            "pending",
        )

    def test_adapter_exception_after_invocation_consumes_confirmation_as_unknown(self):
        payload = self.controller.prepare(self.entry.notebook_id)

        class AdapterRaisesAfterPossiblePush:
            name = "ambiguous-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.RUNNING
                self.runner.save_job(job)
                raise TimeoutError("acknowledgement lost")

        self.controller.adapter = AdapterRaisesAfterPossiblePush()
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )

        self.assertEqual(job.status, JobStatus.UNKNOWN)
        self.assertTrue(job.status_uncertain)
        record = self.controller.get(payload["confirmation_id"])
        self.assertEqual(record["status"], "consumed")
        self.assertTrue(record["outcome_uncertain"])

    def _create_acknowledged_unknown_after_poll_failure(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        job.submission_phase = "acknowledged"
        job.status = JobStatus.UNKNOWN
        job.status_uncertain = True
        job.restart_state = "cancel_unconfirmed"
        job.restart_error = "Kaggle still reports QUEUED after cancellation request."
        job.error_message = "simulated version-safe status polling failure"
        self.runner.save_job(job)
        confirmation = self.controller.get(payload["confirmation_id"])
        self.assertEqual(confirmation["status"], "consumed")
        self.assertFalse(confirmation["outcome_uncertain"])
        return payload, job

    def test_reconcile_acknowledged_status_preserves_push_ack_and_reservation(self):
        payload, job = self._create_acknowledged_unknown_after_poll_failure()
        confirmation_id = payload["confirmation_id"]
        acknowledged_version = job.remote_version_after

        resolved = self.controller.reconcile_acknowledged_status(
            confirmation_id,
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id=acknowledged_version,
            observed_status=JobStatus.QUEUED,
            note="Checked this exact notebook version in Kaggle; session is queued.",
        )

        self.assertEqual(resolved.status, JobStatus.QUEUED)
        self.assertFalse(resolved.status_uncertain)
        self.assertEqual(resolved.remote_version_after, acknowledged_version)
        self.assertEqual(resolved.remote_version_source, "push_ack")
        self.assertEqual(resolved.submission_phase, "acknowledged")
        self.assertEqual(resolved.restart_state, "cancel_unconfirmed")
        self.assertEqual(resolved.status_observed_source, "operator")
        self.assertEqual(resolved.status_observed_version, acknowledged_version)
        self.assertIsNotNone(resolved.status_observed_at)
        self.assertEqual(resolved.status_poll_failures, 0)
        self.assertIsNone(resolved.status_poll_next_at)

        confirmation = self.controller.get(confirmation_id)
        self.assertEqual(confirmation["status"], "consumed")
        self.assertFalse(confirmation["outcome_uncertain"])
        self.assertEqual(confirmation["last_observed_status"], JobStatus.QUEUED)
        self.assertEqual(len(confirmation["status_reconciliation_history"]), 1)

    def test_reconcile_acknowledged_status_allows_a_different_active_pinned_version(self):
        payload, older_job = self._create_acknowledged_unknown_after_poll_failure()
        older_version = older_job.remote_version_after
        newer_version = str(int(older_version) + 1)
        self.runner.save_job(JobRecord(
            id="job_newer_version_active",
            account_id=older_job.account_id,
            username=older_job.username,
            kernel_slug=older_job.kernel_slug,
            kernel_id=older_job.kernel_id,
            title="same kernel, newer version",
            notebook_path=older_job.notebook_path,
            staging_path="",
            notebook_id=older_job.notebook_id,
            status=JobStatus.RUNNING,
            submission_phase="acknowledged",
            remote_version_after=newer_version,
            remote_version_source="push_ack",
            enable_gpu=True,
            accelerator="NvidiaTeslaT4",
            started_at=utc_now_iso(),
        ))

        resolved = self.controller.reconcile_acknowledged_status(
            payload["confirmation_id"],
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id=older_version,
            observed_status=JobStatus.COMPLETE,
            note="Checked the exact older version; Kaggle marks that version complete.",
        )

        self.assertEqual(resolved.status, JobStatus.COMPLETE)
        usage = self.runner.gpu_usage_by_account()[older_job.account_id]
        self.assertEqual(usage["active_accelerator_jobs"], 1)
        self.assertEqual(self.runner.get_job("job_newer_version_active").status, JobStatus.RUNNING)

    def test_reconcile_acknowledged_status_can_refresh_a_stale_same_version_observation(self):
        payload, job = self._create_acknowledged_unknown_after_poll_failure()
        version = job.remote_version_after
        first = self.controller.reconcile_acknowledged_status(
            payload["confirmation_id"],
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id=version,
            observed_status=JobStatus.QUEUED,
            note="Checked exact version one and observed the queued session.",
        )
        first.status_uncertain = True
        first.status_poll_error = "The last automatic status refresh failed."
        first.status_poll_failures = 1
        first.status_poll_next_at = "2099-01-01T00:00:00+00:00"
        self.runner.save_job(first)

        refreshed = self.controller.reconcile_acknowledged_status(
            payload["confirmation_id"],
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id=version,
            observed_status=JobStatus.QUEUED,
            note="Rechecked the same exact Kaggle version and it remains queued.",
        )

        self.assertEqual(refreshed.status, JobStatus.QUEUED)
        self.assertFalse(refreshed.status_uncertain)
        self.assertEqual(refreshed.status_observed_source, "operator")
        self.assertEqual(refreshed.status_observed_version, version)
        self.assertIsNone(refreshed.status_poll_error)
        self.assertEqual(refreshed.status_poll_failures, 0)
        self.assertIsNone(refreshed.status_poll_next_at)

    def test_reconcile_acknowledged_status_can_refresh_stale_guarded_cli_observation(self):
        payload, job = self._create_acknowledged_unknown_after_poll_failure()
        version = job.remote_version_after
        job.status = JobStatus.QUEUED
        job.status_uncertain = True
        job.status_observed_source = "kaggle_cli_guarded"
        job.status_observed_version = version
        job.status_observed_at = "2026-12-06T12:00:00+00:00"
        self.runner.save_job(job)

        refreshed = self.controller.reconcile_acknowledged_status(
            payload["confirmation_id"],
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id=version,
            observed_status=JobStatus.QUEUED,
            note="Rechecked the exact version and confirmed its queued state.",
        )

        self.assertEqual(refreshed.status, JobStatus.QUEUED)
        self.assertFalse(refreshed.status_uncertain)
        self.assertEqual(refreshed.status_observed_source, "operator")
        self.assertEqual(refreshed.status_observed_version, version)
        self.assertEqual(refreshed.restart_state, "cancel_unconfirmed")

    def test_reconcile_acknowledged_status_refuses_ambiguous_submission(self):
        payload, job = self._create_ambiguous_submission()
        with self.assertRaisesRegex(
            ControllerError, "push outcome was already acknowledged"
        ):
            self.controller.reconcile_acknowledged_status(
                payload["confirmation_id"],
                acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                remote_version_id="1",
                observed_status=JobStatus.QUEUED,
                note="Checked the Kaggle kernel page and saw a queued version.",
            )
        saved = self.runner.get_job(job.id)
        self.assertEqual(saved.status, JobStatus.UNKNOWN)
        self.assertTrue(saved.status_uncertain)

    def test_reconcile_acknowledged_status_rejects_version_change(self):
        payload, job = self._create_acknowledged_unknown_after_poll_failure()
        with self.assertRaisesRegex(ControllerError, "same push-acknowledged"):
            self.controller.reconcile_acknowledged_status(
                payload["confirmation_id"],
                acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                remote_version_id=str(int(job.remote_version_after) + 1),
                observed_status=JobStatus.QUEUED,
                note="Checked a different version in the Kaggle notebook UI.",
            )
        unchanged = self.runner.get_job(job.id)
        self.assertEqual(unchanged.status, JobStatus.UNKNOWN)
        self.assertTrue(unchanged.status_uncertain)

    def _create_ambiguous_submission(self):
        payload = self.controller.prepare(self.entry.notebook_id)

        class AdapterReturnsUnknown:
            name = "operator-reconcile-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                job.error_message = "simulated lost acknowledgement"
                self.runner.save_job(job)
                return job

        self.controller.adapter = AdapterReturnsUnknown()
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        self.assertEqual(job.status, JobStatus.UNKNOWN)
        self.assertTrue(job.status_uncertain)
        return payload, job

    def test_reconcile_submitted_attaches_exact_version_and_allows_status_logs_outputs(self):
        payload, job = self._create_ambiguous_submission()
        confirmation_id = payload["confirmation_id"]

        self.assertIn(
            confirmation_id,
            {item["confirmation_id"] for item in self.controller.recovery_required()},
        )
        resolved = self.controller.reconcile_submitted(
            confirmation_id,
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id="987654321",
            observed_status=JobStatus.RUNNING,
            note="Checked this exact kernel version page in Kaggle; it is running.",
        )
        self.assertEqual(resolved.id, job.id)
        self.assertEqual(resolved.status, JobStatus.RUNNING)
        self.assertFalse(resolved.status_uncertain)
        self.assertEqual(resolved.remote_version_after, "987654321")
        self.assertEqual(resolved.remote_version_source, "operator_attestation")
        self.assertEqual(resolved.submission_phase, "operator_reconciled_submitted")

        record = self.controller.get(confirmation_id)
        self.assertEqual(record["status"], "reconciled_submitted")
        self.assertFalse(record["outcome_uncertain"])
        self.assertEqual(record["manual_reconciliation"]["kernel_id"], job.kernel_id)
        self.assertEqual(len(record["manual_reconciliation_history"]), 1)
        self.assertEqual(self.controller.recovery_required(), [])

        # The CLI supports exact-version selectors for status, logs and output.
        # The operator attestation must remain attached to this same version.
        calls = []

        def run_kaggle(_account, args, timeout=60):
            calls.append(list(args))
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            if args[:2] == ["kernels", "logs"]:
                return SimpleNamespace(returncode=0, stdout='[{"time":120.0}]', stderr="")
            if args[:2] == ["kernels", "output"]:
                return SimpleNamespace(returncode=0, stdout="Downloaded", stderr="")
            raise AssertionError(f"unexpected Kaggle CLI call: {args!r}")

        with patch.object(self.accounts, "run_kaggle", side_effect=run_kaggle):
            refreshed = self.runner.check_status(job.id)
        self.assertEqual(refreshed.status, JobStatus.RUNNING)
        self.assertEqual(
            calls,
            [["kernels", "status", f"{job.kernel_id}/987654321"]],
        )
        with self.assertRaisesRegex(ValueError, "exact Kaggle version"):
            self.runner.stop_job(job.id)

        with patch.object(self.accounts, "run_kaggle", side_effect=run_kaggle):
            logs = self.runner.get_logs(job.id)
        self.assertIn('"time":120.0', logs)
        self.assertEqual(
            calls[-1], ["kernels", "logs", f"{job.kernel_id}/987654321"]
        )

        completed = self.controller.reconcile_submitted(
            confirmation_id,
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id="987654321",
            observed_status=JobStatus.COMPLETE,
            note="Checked the same exact Kaggle version; it now shows complete.",
        )
        self.assertEqual(completed.status, JobStatus.COMPLETE)
        self.assertTrue(completed.completed_at)
        history = self.controller.get(confirmation_id)["manual_reconciliation_history"]
        self.assertEqual(len(history), 2)
        self.assertEqual(history[-1]["observed_status"], JobStatus.COMPLETE)

        with patch.object(self.accounts, "run_kaggle", side_effect=run_kaggle):
            output_dir = self.runner.download_outputs(job.id)
        self.assertTrue(Path(output_dir).is_dir())
        self.assertEqual(
            calls[-1],
            ["kernels", "output", f"{job.kernel_id}/987654321", "-p", output_dir, "-o"],
        )

    def test_reconcile_submitted_rejects_bad_attestation_and_version_replacement(self):
        payload, _ = self._create_ambiguous_submission()
        confirmation_id = payload["confirmation_id"]
        common = {
            "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            "remote_version_id": "987654321",
            "observed_status": JobStatus.RUNNING,
            "note": "Checked exact version history in Kaggle UI.",
        }
        with self.assertRaisesRegex(ControllerError, "acknowledgement"):
            self.controller.reconcile_submitted(
                confirmation_id, **{**common, "acknowledgement": "yes"}
            )
        with self.assertRaisesRegex(ControllerError, "numeric Kaggle version ID"):
            self.controller.reconcile_submitted(
                confirmation_id, **{**common, "remote_version_id": "latest"}
            )
        self.controller.reconcile_submitted(confirmation_id, **common)
        with self.assertRaisesRegex(ControllerError, "cannot be replaced"):
            self.controller.reconcile_submitted(
                confirmation_id, **{**common, "remote_version_id": "987654322"}
            )
        self.controller.reconcile_submitted(
            confirmation_id, **{**common, "observed_status": JobStatus.COMPLETE}
        )
        with self.assertRaisesRegex(ControllerError, "terminal job state"):
            self.controller.reconcile_submitted(
                confirmation_id, **common
            )

    def test_reconcile_submitted_recovers_confirmation_saved_before_job(self):
        payload, job = self._create_ambiguous_submission()
        confirmation_id = payload["confirmation_id"]
        record = self.controller.get(confirmation_id)
        record.update({
            "status": "reconciled_submitted",
            "outcome_uncertain": False,
            "recovery_required": False,
            "remote_version_id": "555123",
            "manual_reconciliation": {"resolution": "submitted"},
        })
        self.controller._save(record)

        # Simulate a crash after writing the confirmation but before writing
        # the matching JobRecord update. A same-version retry must complete it.
        recovered = self.controller.reconcile_submitted(
            confirmation_id,
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id="555123",
            observed_status=JobStatus.RUNNING,
            note="Rechecked the same exact Kaggle version after recovery.",
        )
        self.assertEqual(recovered.id, job.id)
        self.assertEqual(recovered.status, JobStatus.RUNNING)
        self.assertEqual(recovered.remote_version_after, "555123")
        self.assertEqual(recovered.remote_version_source, "operator_attestation")

    def test_reconcile_submitted_refuses_when_another_local_job_is_active_for_target(self):
        payload, job = self._create_ambiguous_submission()
        self.runner.save_job(JobRecord(
            id="job_other_active",
            account_id=job.account_id,
            username=job.username,
            kernel_slug=job.kernel_slug,
            kernel_id=job.kernel_id,
            title="other active run",
            notebook_path=job.notebook_path,
            staging_path="",
            notebook_id=job.notebook_id,
            status=JobStatus.RUNNING,
        ))

        with self.assertRaisesRegex(ControllerError, "Another local job"):
            self.controller.reconcile_submitted(
                payload["confirmation_id"],
                acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                remote_version_id="987654321",
                observed_status=JobStatus.RUNNING,
                note="Checked this exact kernel version page in Kaggle UI.",
            )

        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"],
            "consumed",
        )
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.UNKNOWN)

    def test_reconcile_submitted_allows_a_different_active_pinned_version(self):
        payload, uncertain_job = self._create_ambiguous_submission()
        newer_version = "555777"
        self.runner.save_job(JobRecord(
            id="job_newer_version_active",
            account_id=uncertain_job.account_id,
            username=uncertain_job.username,
            kernel_slug=uncertain_job.kernel_slug,
            kernel_id=uncertain_job.kernel_id,
            title="same kernel, acknowledged newer version",
            notebook_path=uncertain_job.notebook_path,
            staging_path="",
            notebook_id=uncertain_job.notebook_id,
            status=JobStatus.RUNNING,
            submission_phase="acknowledged",
            remote_version_after=newer_version,
            remote_version_source="push_ack",
            enable_gpu=True,
            accelerator="NvidiaTeslaT4",
            started_at=utc_now_iso(),
        ))

        resolved = self.controller.reconcile_submitted(
            payload["confirmation_id"],
            acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            remote_version_id="555776",
            observed_status=JobStatus.COMPLETE,
            note="Checked the exact earlier version in Kaggle; it is complete.",
        )

        self.assertEqual(resolved.status, JobStatus.COMPLETE)
        self.assertEqual(resolved.remote_version_after, "555776")
        usage = self.runner.gpu_usage_by_account()[uncertain_job.account_id]
        self.assertEqual(usage["active_accelerator_jobs"], 1)

    def test_reconcile_submitted_refuses_orphan_without_local_job(self):
        payload = self._mark_confirmation_recovery_required()
        confirmation_id = payload["confirmation_id"]
        record = self.controller.get(confirmation_id)
        self.controller._mark(
            record,
            "submitting",
            job_id="job_missing_after_crash",
            submission_phase="push_invoked",
            recovery_required=True,
        )

        with self.assertRaisesRegex(ControllerError, "local job record is missing"):
            self.controller.reconcile_submitted(
                confirmation_id,
                acknowledgement="I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                remote_version_id="987654321",
                observed_status=JobStatus.RUNNING,
                note="Checked this exact kernel version page in Kaggle.",
            )
        unresolved = self.controller.get(confirmation_id)
        self.assertEqual(unresolved["status"], "submitting")
        self.assertTrue(unresolved["recovery_required"])

    def test_adapter_exception_after_definitive_error_preserves_terminal_error(self):
        payload = self.controller.prepare(self.entry.notebook_id)

        class AdapterReturnsKnownRejectionThenRaises:
            name = "known-rejection-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.ERROR
                job.status_uncertain = False
                job.error_message = "Kaggle rejected the push"
                self.runner.save_job(job)
                raise RuntimeError("adapter cleanup failed")

        self.controller.adapter = AdapterReturnsKnownRejectionThenRaises()
        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )

        self.assertEqual(job.status, JobStatus.ERROR)
        self.assertFalse(job.status_uncertain)
        record = self.controller.get(payload["confirmation_id"])
        self.assertEqual(record["status"], "consumed")
        self.assertFalse(record["outcome_uncertain"])

    def test_local_snapshot_failure_is_not_misclassified_as_remote_unknown(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        with patch.object(self.sources, "local_snapshot", side_effect=OSError("disk unavailable")):
            with self.assertRaisesRegex(OSError, "disk unavailable"):
                self.controller.confirm(
                    payload["confirmation_id"], token=payload["token"]
                )

        self.assertEqual(self.runner.list_jobs(), [])
        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"],
            "failed",
        )

    def test_direct_runner_submit_cannot_bypass_controller_reservation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        self.assertTrue(payload["ok"], payload)
        record = self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )
        options = RunOptions.from_dict(record["options"])

        with self.assertRaisesRegex(ValueError, "already submitting"):
            self.runner.submit_job(options)

        self.assertEqual(self.runner.list_jobs(), [])
        self.assertEqual(self.controller.get(payload["confirmation_id"])["status"], "submitting")

    def test_different_notebooks_with_same_kernel_slug_cannot_submit_concurrently(self):
        other_path = self.tmp / "current" / "other.ipynb"
        _notebook(other_path, "Other notebook")
        other_entry = self.registry.register(
            owner_type=OwnerType.PERSONAL,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=other_path,
            experiment_code="E2",
            seed=44,
        )
        first = self.controller.prepare(self.entry.notebook_id, slug="shared-kernel")
        second = self.controller.prepare(other_entry.notebook_id, slug="shared-kernel")
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)
        self.assertEqual(
            first["preflight"]["kernel_id"],
            second["preflight"]["kernel_id"],
        )

        snapshot_started = threading.Event()
        allow_snapshot = threading.Event()
        original_snapshot = self.sources.local_snapshot

        def blocking_snapshot(*args, **kwargs):
            snapshot_started.set()
            if not allow_snapshot.wait(timeout=10):
                raise TimeoutError("test did not release snapshot barrier")
            return original_snapshot(*args, **kwargs)

        with patch.object(self.sources, "local_snapshot", side_effect=blocking_snapshot):
            with ThreadPoolExecutor(max_workers=1) as executor:
                first_future = executor.submit(
                    self.controller.confirm,
                    first["confirmation_id"],
                    first["token"],
                )
                self.assertTrue(snapshot_started.wait(timeout=5))
                try:
                    with self.assertRaisesRegex(ControllerError, "already submitting"):
                        self.controller.confirm(
                            second["confirmation_id"],
                            token=second["token"],
                        )
                finally:
                    allow_snapshot.set()
                first_job = first_future.result(timeout=15)

        self.assertEqual(first_job.status, JobStatus.RUNNING)
        self.assertEqual(len(self.adapter.calls), 1)
        saved_jobs = self.runner.list_jobs()
        self.assertEqual(len(saved_jobs), 1)
        self.assertEqual(saved_jobs[0].id, first_job.id)
        self.assertEqual(saved_jobs[0].kernel_id, first_job.kernel_id)

    def test_unknown_job_blocks_preflight_and_confirmation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        self.assertTrue(payload["ok"], payload)

        self.runner.save_job(JobRecord(
            id="job_uncertain", account_id=self.account.id, username="alice",
            kernel_slug="run", kernel_id=payload["preflight"]["kernel_id"],
            title="run", notebook_path=str(self.nb_path), staging_path="",
            notebook_id=self.entry.notebook_id, status=JobStatus.UNKNOWN,
            status_uncertain=True,
        ))

        report = self.preflight.run(self.entry.notebook_id)
        self.assertFalse(report.can_run)
        active_check = next(check for check in report.checks if check.name == "active_run")
        self.assertEqual(active_check.status, "fail")
        self.assertIn("uncertain", active_check.detail)

        with self.assertRaisesRegex(ControllerError, "uncertain"):
            self.controller.confirm(payload["confirmation_id"], token=payload["token"])
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"],
            "pending",
        )

    def test_preflight_blocks_in_flight_confirmation_reservation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller.get(payload["confirmation_id"])
        record["status"] = "submitting"
        self.controller._save(record)

        report = self.preflight.run(self.entry.notebook_id)
        self.assertFalse(report.can_run)
        active_check = next(check for check in report.checks if check.name == "active_run")
        self.assertEqual(active_check.status, "fail")
        self.assertIn("already submitting", active_check.detail)

    def test_registered_and_requested_datasets_are_identical_in_preflight_and_job(self):
        self.registry.update(self.entry.notebook_id, dataset="alice/registered-data")
        payload = self.controller.prepare(
            self.entry.notebook_id,
            dataset_sources=["alice/extra-data", "alice/extra-data"],
        )
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(
            payload["preflight"]["dataset_sources"],
            ["alice/extra-data", "alice/registered-data"],
        )
        dataset_check = next(
            check for check in payload["preflight"]["checks"]
            if check["name"] == "dataset_references"
        )
        self.assertIn("2 dataset reference(s)", dataset_check["detail"])

        job = self.controller.confirm(
            payload["confirmation_id"], token=payload["token"]
        )
        self.assertEqual(
            job.dataset_sources,
            ["alice/extra-data", "alice/registered-data"],
        )

    def test_controller_startup_recovers_a_stale_preparing_reservation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )

        restarted = SaveAndRunAllController(
            storage=self.storage,
            runner=self.runner,
            registry=self.registry,
            source_manager=self.sources,
            preflight=self.preflight,
            adapter=self.adapter,
        )

        self.assertEqual(restarted.recovery_report["recovered_preparing"], 1)
        self.assertEqual(
            restarted.get(payload["confirmation_id"])["status"], "failed"
        )
        self.assertEqual(self.adapter.calls, [])

    def test_crashed_preparing_confirmation_is_recovered_without_remote_push(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )
        self.assertEqual(record["submission_phase"], "preparing")

        recovered = self.controller.recover_stale_confirmations()

        self.assertEqual(recovered["recovered_preparing"], 1)
        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"], "failed"
        )
        self.assertEqual(self.runner.list_jobs(), [])
        self.assertEqual(self.adapter.calls, [])
        self.assertTrue(self.preflight.run(self.entry.notebook_id).can_run)

    def test_crash_after_staging_before_push_marks_job_error_and_releases_reservation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )
        options = RunOptions.from_dict(record["options"])
        job = self.runner.submit_job(
            options,
            notebook_id=self.entry.notebook_id,
            reservation_id=payload["confirmation_id"],
        )

        recovered = self.controller.recover_stale_confirmations()
        saved = self.runner.get_job(job.id)

        self.assertEqual(recovered["recovered_preparing"], 1)
        self.assertEqual(saved.status, JobStatus.ERROR)
        self.assertFalse(saved.status_uncertain)
        self.assertIn("adapter was not invoked", saved.error_message)
        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"], "failed"
        )
        self.assertTrue(self.preflight.run(self.entry.notebook_id).can_run)
        self.assertEqual(self.adapter.calls, [])

    def test_crash_after_push_invocation_recovers_job_as_unknown(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )
        options = RunOptions.from_dict(record["options"])
        job = self.runner.submit_job(
            options,
            notebook_id=self.entry.notebook_id,
            reservation_id=payload["confirmation_id"],
        )
        self.controller._mark(
            record,
            "submitting",
            job_id=job.id,
            submission_phase="push_invoked",
        )

        recovered = self.controller.recover_stale_confirmations()
        saved = self.runner.get_job(job.id)
        confirmation = self.controller.get(payload["confirmation_id"])

        self.assertEqual(recovered["recovered_push"], 1)
        self.assertEqual(saved.status, JobStatus.UNKNOWN)
        self.assertTrue(saved.status_uncertain)
        self.assertEqual(confirmation["status"], "consumed")
        self.assertTrue(confirmation["outcome_uncertain"])
        self.assertFalse(self.preflight.run(self.entry.notebook_id).can_run)
        self.assertEqual(self.adapter.calls, [])

    def test_push_phase_without_job_record_remains_blocked_for_manual_reconciliation(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )
        self.controller._mark(
            record,
            "submitting",
            job_id="job_missing_after_crash",
            submission_phase="push_invoked",
        )

        recovered = self.controller.recover_stale_confirmations()
        confirmation = self.controller.get(payload["confirmation_id"])

        self.assertEqual(recovered["orphaned"], 1)
        self.assertEqual(confirmation["status"], "submitting")
        self.assertTrue(confirmation["recovery_required"])
        self.assertFalse(self.preflight.run(self.entry.notebook_id).can_run)

    def test_recovery_skips_a_live_confirmation_worker_lock(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )

        with self.storage.reservation_lock(payload["confirmation_id"]):
            recovered = self.controller.recover_stale_confirmations()
            self.assertEqual(recovered["skipped_active"], 1)
            self.assertEqual(
                self.controller.get(payload["confirmation_id"])["status"],
                "submitting",
            )

    @unittest.skipUnless(os.name == "posix", "POSIX advisory locks required")
    def test_process_crash_releases_reservation_lease(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        self.controller._claim_confirmation(
            payload["confirmation_id"], payload["token"]
        )
        context = multiprocessing.get_context("spawn")
        ready = context.Event()
        process = context.Process(
            target=_crash_while_holding_reservation,
            args=(str(self.storage.base_dir), payload["confirmation_id"], ready),
        )
        process.start()
        self.assertTrue(ready.wait(timeout=5))
        process.join(timeout=5)
        self.assertFalse(process.is_alive())
        self.assertEqual(process.exitcode, 17)

        recovered = self.controller.recover_stale_confirmations()
        self.assertEqual(recovered["recovered_preparing"], 1)
        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"], "failed"
        )

    @unittest.skipUnless(os.name == "posix", "POSIX advisory locks required")
    def test_multiprocess_confirmation_claim_is_single_use(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(3)
        results = context.Queue()
        processes = [
            context.Process(
                target=_claim_confirmation_in_process,
                args=(
                    str(self.storage.base_dir),
                    payload["confirmation_id"],
                    payload["token"],
                    barrier,
                    results,
                ),
            )
            for _ in range(2)
        ]
        for process in processes:
            process.start()
        barrier.wait(timeout=10)
        for process in processes:
            process.join(timeout=10)
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode, 0)

        outcomes = sorted(results.get(timeout=5) for _ in processes)
        self.assertEqual(outcomes.count("claimed"), 1)
        self.assertEqual(
            outcomes.count("busy") + outcomes.count("rejected"), 1
        )
        self.assertEqual(
            self.controller.get(payload["confirmation_id"])["status"], "submitting"
        )

    def test_wrong_token_is_refused(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        with self.assertRaises(ControllerError):
            self.controller.confirm(payload["confirmation_id"], token="incorrect-token")
        self.assertEqual(self.adapter.calls, [])

    def test_expired_confirmation_is_refused(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        record = self.controller.get(payload["confirmation_id"])
        record["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
        self.controller._save(record)
        with self.assertRaises(ControllerError):
            self.controller.confirm(payload["confirmation_id"], token=payload["token"])
        self.assertEqual(self.adapter.calls, [])

    def test_remote_submission_is_disabled(self):
        member = self.registry.register(
            owner_type=OwnerType.MEMBER,
            source_mode=SourceMode.KAGGLE_REMOTE,
            notebook_url="https://www.kaggle.com/code/bob/demo/versions/2",
            account_id=self.account.id,
        )
        payload = self.controller.prepare(member.notebook_id)
        self.assertFalse(payload["ok"])
        self.assertIn("MCP", payload["error"])

    def test_changed_local_file_after_preflight_is_refused(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        _notebook(self.nb_path, "Changed")
        with self.assertRaises(ControllerError):
            self.controller.confirm(payload["confirmation_id"], token=payload["token"])
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(self.runner.list_jobs(), [])

    def test_cancel_prevents_submission(self):
        payload = self.controller.prepare(self.entry.notebook_id)
        self.assertTrue(self.controller.cancel(payload["confirmation_id"]))
        with self.assertRaises(ControllerError):
            self.controller.confirm(payload["confirmation_id"], token=payload["token"])
        self.assertEqual(self.adapter.calls, [])


if __name__ == "__main__":
    unittest.main()
