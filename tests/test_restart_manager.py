from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import JobRecord, JobStatus, QueueItem, QueueState, RunOptions
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.restart_manager import (
    AUTO_RESTART_AFTER,
    CANCEL_UNCONFIRMED_RETRY_AFTER,
    MAX_CANCEL_REQUEST_ATTEMPTS,
    MAX_AUTO_RESTARTS,
    QueuedJobRestarter,
)
from kaggle_fleet.scheduler import JobQueue
from kaggle_fleet.storage import StorageEngine


class FakeSessionController:
    supports_exact_session_cancellation = True

    def __init__(self, raw_status="QUEUED", *, uncertain=False, cancel_error=None):
        self.raw_status = raw_status
        self.uncertain = uncertain
        self.cancel_error = cancel_error
        self.status_calls = []
        self.cancel_calls = []

    def get_notebook_info(self, owner, slug):
        return SimpleNamespace(owner=owner, slug=slug, current_version=17)

    def get_status_for_version(self, owner, slug, version):
        self.status_calls.append((owner, slug, version))
        normalized = JobStatus.CANCELLED if self.raw_status == "CANCEL_ACKNOWLEDGED" else JobStatus.QUEUED
        return SimpleNamespace(
            owner=owner,
            slug=slug,
            version=int(version),
            raw_status=self.raw_status,
            status=normalized,
            uncertain=self.uncertain,
            failure_message=None,
        )

    def cancel_session_for_version(self, owner, slug, version):
        self.cancel_calls.append((owner, slug, version))
        if self.cancel_error:
            raise self.cancel_error
        return {}


class TestQueuedJobRestarter(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.notebooks_dir = self.tmp / "notebooks"
        self.notebooks_dir.mkdir()
        self.notebook = self.notebooks_dir / "restart-me.ipynb"
        self.notebook.write_text(json.dumps({
            "cells": [{
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('restart')"],
            }],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }), encoding="utf-8")
        self.storage = StorageEngine(base_dir=self.tmp / "state")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "Restart test", "restart-user", credentials={"key": "test-key"}, make_active=True
        )
        self.accounts.update_account(self.account.id, status="valid")
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=NotebookManager(
                notebooks_dir=self.notebooks_dir,
                staging_dir=self.tmp / "staging",
            ),
            storage=self.storage,
            outputs_dir=self.tmp / "outputs",
        )
        self.queue = JobQueue(self.runner)
        self.controller = FakeSessionController()
        self.restarter = QueuedJobRestarter(
            self.runner,
            queue=self.queue,
            session_controllers={self.account.id: self.controller},
        )
        self.job = JobRecord(
            id="job_queued_1",
            account_id=self.account.id,
            username=self.account.username,
            kernel_slug="stable-notebook",
            kernel_id=f"{self.account.username}/stable-notebook",
            title="Stable Notebook",
            notebook_path=str(self.notebook),
            staging_path=str(self.tmp / "staging"),
            status=JobStatus.QUEUED,
            submitted_at="2026-12-05T10:00:00+00:00",
            remote_version_after="17",
            remote_version_source="push_ack",
            submission_phase="acknowledged",
            queued_at=(datetime.now(UTC) - timedelta(minutes=2)).isoformat(),
            auto_download=False,
        )
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"
        self.cli_status_returncode = 0
        self.cli_status_output = None
        self.cli_calls = []

        def fake_run_kaggle(account, args, timeout=60):
            self.cli_calls.append((account.username, list(args), timeout))
            output = self.cli_status_output or (
                f"{account.username}/{self.job.kernel_slug} has status "
                f"\"KernelWorkerStatus.{self.cli_status}\""
            )
            return SimpleNamespace(
                returncode=self.cli_status_returncode, stdout=output, stderr=""
            )

        self.accounts.run_kaggle = fake_run_kaggle

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _set_auto_restart_activation(self, when):
        with self.storage.transaction():
            settings = self.storage.load_document("restart_settings.json", lambda: {})
            settings["auto_restart_enabled_at"] = when.isoformat()
            self.storage.save_document("restart_settings.json", settings)
        self.restarter.auto_restart_enabled_at = when

    def test_manual_restart_requests_cancellation_of_exact_acknowledged_version(self):
        result = self.restarter.request(self.job.id, mode="manual")
        saved = self.runner.get_job(self.job.id)

        self.assertTrue(result["success"])
        self.assertEqual(result["remote_status"], "QUEUED")
        self.assertEqual(
            self.controller.cancel_calls,
            [(self.account.username, self.job.kernel_slug, "17")],
        )
        self.assertEqual(saved.restart_state, "cancel_requested")
        self.assertEqual(saved.restart_mode, "manual")
        self.assertEqual(saved.restart_cancel_attempts, 1)
        self.assertIsNotNone(saved.restart_cancel_request_accepted_at)
        self.assertEqual(self.storage.load_queue()["items"], [])
        self.assertEqual(self.controller.status_calls, [])
        self.assertEqual(len(self.cli_calls), 1)
        self.assertEqual(self.cli_calls[0][0], self.account.username)
        self.assertEqual(
            self.cli_calls[0][1],
            ["kernels", "status", self.job.kernel_id],
        )

    def test_manual_restart_can_recover_unknown_status_after_cli_confirms_queued(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.runner.save_job(self.job)

        self.assertFalse(self.restarter.availability(self.job)[0])
        self.assertTrue(self.restarter.describe(self.job)["restart_available"])

        result = self.restarter.request(self.job.id, mode="manual")
        saved = self.runner.get_job(self.job.id)

        self.assertTrue(result["success"])
        self.assertEqual(result["remote_status"], "QUEUED")
        self.assertEqual(
            self.controller.cancel_calls,
            [(self.account.username, self.job.kernel_slug, "17")],
        )
        self.assertEqual(saved.status, JobStatus.QUEUED)
        self.assertFalse(saved.status_uncertain)
        self.assertEqual(saved.restart_state, "cancel_requested")
        self.assertEqual(saved.restart_mode, "manual")

    def test_manual_restart_refuses_unknown_status_when_cli_reports_running(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.runner.save_job(self.job)
        self.cli_status = "RUNNING"

        with self.assertRaisesRegex(RuntimeError, "Kaggle reports RUNNING"):
            self.restarter.request(self.job.id, mode="manual")

        saved = self.runner.get_job(self.job.id)
        self.assertEqual(saved.status, JobStatus.UNKNOWN)
        self.assertTrue(saved.status_uncertain)
        self.assertIsNone(saved.restart_state)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_automatic_restart_does_not_accept_unknown_local_status(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.runner.save_job(self.job)

        with self.assertRaisesRegex(RuntimeError, "Only jobs currently confirmed QUEUED"):
            self.restarter.request(self.job.id, mode="auto")

        summary = self.restarter.tick(
            now=datetime.now(UTC) + timedelta(hours=2)
        )
        self.assertEqual(summary["auto_restart_requests"], [])
        self.assertEqual(self.controller.cancel_calls, [])

    def test_unknown_manual_candidate_still_refuses_a_newer_notebook_version(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.runner.save_job(self.job)
        self.controller.get_notebook_info = lambda owner, slug: SimpleNamespace(
            owner=owner, slug=slug, current_version=18
        )

        with self.assertRaisesRegex(RuntimeError, "different latest version"):
            self.restarter.request(self.job.id, mode="manual")

        self.assertEqual(self.controller.cancel_calls, [])
        self.assertIsNone(self.runner.get_job(self.job.id).restart_state)

    def test_refuses_restart_when_exact_remote_version_is_running(self):
        self.cli_status = "RUNNING"
        with self.assertRaisesRegex(RuntimeError, "RUNNING"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertIsNone(self.runner.get_job(self.job.id).restart_state)

    def test_refuses_restart_when_exact_remote_status_is_uncertain(self):
        self.cli_status = "FUTURE_STATUS"
        with self.assertRaisesRegex(RuntimeError, "could not confirm"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_refuses_restart_if_a_newer_notebook_version_exists(self):
        self.controller.get_notebook_info = lambda owner, slug: SimpleNamespace(
            owner=owner, slug=slug, current_version=18
        )
        with self.assertRaisesRegex(RuntimeError, "different latest version"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_refuses_job_without_push_acknowledgement(self):
        self.job.remote_version_source = "latest_fallback"
        self.runner.save_job(self.job)
        with self.assertRaisesRegex(RuntimeError, "not safely acknowledged"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_refuses_job_that_was_observed_running_before(self):
        self.job.started_at = "2026-12-05T10:01:00+00:00"
        self.runner.save_job(self.job)
        with self.assertRaisesRegex(RuntimeError, "already been observed running"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_refuses_external_job_and_account_without_session_controller(self):
        self.job.run_origin = "external"
        self.runner.save_job(self.job)
        with self.assertRaisesRegex(RuntimeError, "External Kaggle runs"):
            self.restarter.request(self.job.id)

        self.job.run_origin = "kagglefleet"
        self.runner.save_job(self.job)
        no_controller = QueuedJobRestarter(self.runner, queue=self.queue)
        with self.assertRaisesRegex(RuntimeError, "Exact-version cancellation is unavailable"):
            no_controller.request(self.job.id)

    def test_tick_reconciles_existing_failed_restart_to_complete(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.job.restart_state = "failed"
        self.job.restart_mode = "manual"
        self.job.restart_error = (
            "Kaggle reports COMPLETE; the version was not confirmed cancelled, "
            "so no replacement was submitted."
        )
        self.job.error_message = (
            "Kaggle MCP status lookup failed (RuntimeError)."
        )
        self.runner.save_job(self.job)
        self.cli_status = "COMPLETE"

        summary = self.restarter.tick()
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(saved.status, JobStatus.COMPLETE)
        self.assertFalse(saved.status_uncertain)
        self.assertIsNotNone(saved.completed_at)
        self.assertEqual(saved.restart_state, "failed")
        self.assertIn("Kaggle reports COMPLETE", saved.restart_error)
        self.assertIsNone(saved.error_message)
        self.assertEqual(summary["terminal_status_reconciled"], [{
            "job_id": self.job.id,
            "status": JobStatus.COMPLETE,
        }])
        self.assertEqual(self.storage.load_queue()["items"], [])
        self.assertEqual(self.controller.cancel_calls, [])

    def test_cancel_unconfirmed_queued_status_is_synced_without_clearing_restart_fence(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_mode = "manual"
        self.job.restart_error = (
            "Kaggle still reports QUEUED after the cancellation request; "
            "no replacement was submitted. Inspect Kaggle before retrying."
        )
        self.job.restart_cancel_request_started_at = datetime.now(UTC).isoformat()
        self.job.status_poll_error = "Latest MCP status refresh failed (RuntimeError)."
        self.job.status_poll_failures = 2
        self.job.status_poll_next_at = (
            datetime.now(UTC) + timedelta(minutes=5)
        ).isoformat()
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"

        summary = self.restarter.tick()
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(saved.status, JobStatus.QUEUED)
        self.assertFalse(saved.status_uncertain)
        self.assertEqual(saved.status_observed_source, "kaggle_cli_guarded")
        self.assertEqual(saved.status_observed_version, "17")
        self.assertIsNotNone(saved.status_observed_at)
        self.assertIsNotNone(saved.queued_at)
        self.assertEqual(
            saved.status_poll_error,
            "Latest MCP status refresh failed (RuntimeError).",
        )
        self.assertEqual(saved.status_poll_failures, 2)
        self.assertIsNotNone(saved.status_poll_next_at)
        self.assertEqual(saved.restart_state, "cancel_unconfirmed")
        self.assertEqual(saved.restart_error, self.job.restart_error)
        self.assertEqual(summary["queued_status_reconciled"], [{
            "job_id": self.job.id,
            "status": JobStatus.QUEUED,
            "restart_state": "cancel_unconfirmed",
        }])
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertEqual(self.storage.load_queue()["items"], [])

    def test_cancel_unconfirmed_queued_status_sync_refuses_version_race(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_error = "Kaggle still reports QUEUED after cancellation request."
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"
        self.controller.get_notebook_info = lambda owner, slug: SimpleNamespace(
            owner=owner, slug=slug, current_version=18
        )

        summary = self.restarter.tick()
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(saved.status, JobStatus.UNKNOWN)
        self.assertTrue(saved.status_uncertain)
        self.assertEqual(saved.restart_state, "cancel_unconfirmed")
        self.assertEqual(summary.get("queued_status_reconciled", []), [])
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertEqual(self.storage.load_queue()["items"], [])

    def test_failed_restart_status_sync_refuses_newer_notebook_version(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.job.restart_state = "failed"
        self.job.restart_error = (
            "Kaggle reports COMPLETE; the version was not confirmed cancelled."
        )
        self.runner.save_job(self.job)
        self.cli_status = "COMPLETE"
        self.controller.get_notebook_info = lambda owner, slug: SimpleNamespace(
            owner=owner, slug=slug, current_version=18
        )

        summary = self.restarter.tick()
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(saved.status, JobStatus.UNKNOWN)
        self.assertTrue(saved.status_uncertain)
        self.assertEqual(saved.restart_state, "failed")
        self.assertIsNone(saved.completed_at)
        self.assertEqual(summary["terminal_status_reconciled"], [])
        self.assertEqual(self.storage.load_queue()["items"], [])
        self.assertEqual(self.controller.cancel_calls, [])

    def test_auto_cancel_unconfirmed_retries_after_exact_version_queued_cooldown(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(now - timedelta(days=1))
        self.job.submitted_at = (now - timedelta(hours=2)).isoformat()
        self.job.status = JobStatus.QUEUED
        self.job.status_uncertain = False
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_mode = "auto"
        self.job.restart_cancel_request_started_at = (
            now - CANCEL_UNCONFIRMED_RETRY_AFTER - timedelta(seconds=1)
        ).isoformat()
        self.job.restart_cancel_attempts = 1
        self.job.restart_error = "Kaggle still reports QUEUED after cancellation request."
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"

        summary = self.restarter.tick(now=now)
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(len(summary["auto_cancel_retries"]), 1)
        self.assertEqual(summary["auto_cancel_retries"][0]["restart_state"], "cancel_requested")
        self.assertEqual(saved.restart_state, "cancel_requested")
        self.assertEqual(saved.restart_mode, "auto")
        self.assertEqual(saved.restart_cancel_attempts, 2)
        self.assertEqual(len(self.controller.cancel_calls), 1)
        self.assertEqual(self.storage.load_queue()["items"], [])

    def test_auto_cancel_unconfirmed_does_not_retry_before_cooldown(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(now - timedelta(days=1))
        self.job.submitted_at = (now - timedelta(hours=2)).isoformat()
        self.job.status = JobStatus.QUEUED
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_mode = "auto"
        self.job.restart_cancel_request_started_at = (
            now - CANCEL_UNCONFIRMED_RETRY_AFTER + timedelta(seconds=30)
        ).isoformat()
        self.job.restart_cancel_attempts = 1
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"

        summary = self.restarter.tick(now=now)
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(summary["auto_cancel_retries"], [])
        self.assertEqual(saved.status, JobStatus.QUEUED)
        self.assertEqual(saved.restart_state, "cancel_unconfirmed")
        self.assertEqual(saved.restart_cancel_attempts, 1)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_auto_cancel_unconfirmed_stops_at_bounded_attempt_limit(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(now - timedelta(days=1))
        self.job.submitted_at = (now - timedelta(hours=2)).isoformat()
        self.job.status = JobStatus.QUEUED
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_mode = "auto"
        self.job.restart_cancel_request_started_at = (
            now - CANCEL_UNCONFIRMED_RETRY_AFTER - timedelta(seconds=1)
        ).isoformat()
        self.job.restart_cancel_attempts = MAX_CANCEL_REQUEST_ATTEMPTS
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"

        summary = self.restarter.tick(now=now)
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(summary["auto_cancel_retries"], [])
        self.assertEqual(summary["cancel_retry_exhausted"], [{
            "job_id": self.job.id,
            "attempts": MAX_CANCEL_REQUEST_ATTEMPTS,
            "limit": MAX_CANCEL_REQUEST_ATTEMPTS,
        }])
        self.assertEqual(saved.status, JobStatus.QUEUED)
        self.assertEqual(saved.restart_state, "cancel_unconfirmed")
        self.assertIn("retry limit reached", saved.restart_error.lower())
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertEqual(self.storage.load_queue()["items"], [])

    def test_manual_cancel_unconfirmed_is_not_retried_automatically(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(now - timedelta(days=1))
        self.job.submitted_at = (now - timedelta(hours=2)).isoformat()
        self.job.status = JobStatus.QUEUED
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_mode = "manual"
        self.job.restart_cancel_request_started_at = (
            now - CANCEL_UNCONFIRMED_RETRY_AFTER - timedelta(seconds=1)
        ).isoformat()
        self.job.restart_cancel_attempts = 1
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"

        summary = self.restarter.tick(now=now)
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(summary["auto_cancel_retries"], [])
        self.assertEqual(saved.restart_state, "cancel_unconfirmed")
        self.assertEqual(saved.restart_cancel_attempts, 1)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_legacy_cancel_request_infers_one_attempt(self):
        raw = self.job.to_dict()
        raw["restart_cancel_request_started_at"] = datetime.now(UTC).isoformat()
        raw.pop("restart_cancel_attempts", None)

        restored = JobRecord.from_dict(raw)

        self.assertEqual(restored.restart_cancel_attempts, 1)

    def test_manual_restart_cannot_be_requested_twice(self):
        self.restarter.request(self.job.id)
        with self.assertRaisesRegex(RuntimeError, "already in progress"):
            self.restarter.request(self.job.id)
        self.assertEqual(len(self.controller.cancel_calls), 1)

    def test_refuses_restart_when_cli_status_cannot_be_confirmed(self):
        self.cli_status_returncode = 1
        with self.assertRaisesRegex(RuntimeError, "could not confirm the session status"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertIsNone(self.runner.get_job(self.job.id).restart_state)

    def test_refuses_restart_when_cli_response_names_another_notebook(self):
        self.cli_status_output = (
            "someone-else/different-kernel has status \"KernelWorkerStatus.QUEUED\""
        )
        with self.assertRaisesRegex(RuntimeError, "did not identify the requested notebook"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_refuses_restart_if_latest_version_changes_during_cli_status_read(self):
        original = self.controller.get_notebook_info
        calls = {"count": 0}

        def change_after_read(owner, slug):
            calls["count"] += 1
            if calls["count"] == 1:
                return original(owner, slug)
            return SimpleNamespace(owner=owner, slug=slug, current_version=18)

        self.controller.get_notebook_info = change_after_read
        with self.assertRaisesRegex(RuntimeError, "different latest version"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.controller.cancel_calls, [])

    def test_pre_activation_jobs_are_never_auto_restarted_even_after_reboot(self):
        cutoff = self.restarter.auto_restart_enabled_at
        self.job.submitted_at = (cutoff - timedelta(seconds=1)).isoformat()
        self.job.push_invoked_at = self.job.submitted_at
        self.job.queued_at = (cutoff - timedelta(hours=2)).isoformat()
        self.runner.save_job(self.job)

        now = cutoff + timedelta(hours=1)
        first = self.restarter.tick(now=now)
        self.assertEqual(first["auto_restart_requests"], [])
        self.assertEqual(self.controller.cancel_calls, [])

        # A fresh restarter represents a service/Worker restart. The cutoff
        # must be loaded from persistent state, not reset to the new startup.
        restarted = QueuedJobRestarter(
            self.runner,
            queue=self.queue,
            session_controllers={self.account.id: self.controller},
        )
        self.assertEqual(restarted.auto_restart_enabled_at, cutoff)
        second = restarted.tick(now=now + timedelta(hours=1))
        self.assertEqual(second["auto_restart_requests"], [])
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertFalse(restarted.describe(self.job)["auto_restart_eligible"])

    def test_manual_restart_remains_available_for_pre_activation_jobs(self):
        cutoff = self.restarter.auto_restart_enabled_at
        self.job.submitted_at = (cutoff - timedelta(seconds=1)).isoformat()
        self.runner.save_job(self.job)

        available, reason = self.restarter.availability(self.job)
        self.assertTrue(available, reason)
        result = self.restarter.request(self.job.id, mode="manual")
        self.assertTrue(result["success"])
        self.assertEqual(len(self.controller.cancel_calls), 1)

    def test_auto_restart_starts_only_after_ten_minutes(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(
            now - AUTO_RESTART_AFTER - timedelta(minutes=1)
        )
        # The timer starts when Kaggle accepts the submission, not when a
        # later Worker poll first notices remote QUEUED status.
        self.job.submitted_at = (now - AUTO_RESTART_AFTER + timedelta(seconds=1)).isoformat()
        self.job.queued_at = (now - AUTO_RESTART_AFTER - timedelta(minutes=5)).isoformat()
        self.runner.save_job(self.job)
        before = self.restarter.tick(now=now)
        self.assertEqual(before["auto_restart_requests"], [])
        self.assertEqual(self.controller.cancel_calls, [])

        self.job.submitted_at = (now - AUTO_RESTART_AFTER - timedelta(seconds=1)).isoformat()
        self.job.queued_at = (now - timedelta(minutes=1)).isoformat()
        self.runner.save_job(self.job)
        after = self.restarter.tick(now=now)
        self.assertEqual(len(after["auto_restart_requests"]), 1)
        self.assertEqual(self.runner.get_job(self.job.id).restart_mode, "auto")
        self.assertEqual(self.runner.get_job(self.job.id).restart_state, "cancel_requested")
        self.assertEqual(len(self.controller.cancel_calls), 1)

    def test_auto_restart_uses_push_invocation_fallback_when_submitted_at_missing(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(
            now - AUTO_RESTART_AFTER - timedelta(minutes=1)
        )
        self.job.submitted_at = None
        self.job.push_invoked_at = (
            now - AUTO_RESTART_AFTER - timedelta(seconds=1)
        ).isoformat()
        self.job.queued_at = None
        self.runner.save_job(self.job)

        result = self.restarter.tick(now=now)

        self.assertEqual(len(result["auto_restart_requests"]), 1)
        self.assertEqual(len(self.controller.cancel_calls), 1)

    def test_auto_restart_does_not_count_internal_pre_submission_wait(self):
        now = datetime.now(UTC)
        self.job.submitted_at = None
        self.job.push_invoked_at = None
        self.job.queued_at = (now - AUTO_RESTART_AFTER - timedelta(hours=1)).isoformat()
        self.job.created_at = (now - AUTO_RESTART_AFTER - timedelta(hours=1)).isoformat()
        self.runner.save_job(self.job)

        result = self.restarter.tick(now=now)

        self.assertEqual(result["auto_restart_requests"], [])
        self.assertEqual(self.controller.cancel_calls, [])

    def test_existing_cancel_request_is_not_sent_again(self):
        self.cli_status = "CANCEL_REQUESTED"
        result = self.restarter.request(self.job.id)
        self.assertEqual(result["remote_status"], "CANCEL_REQUESTED")
        self.assertEqual(self.controller.cancel_calls, [])
        saved = self.runner.get_job(self.job.id)
        self.assertEqual(saved.restart_state, "cancel_requested")
        self.assertIsNotNone(saved.restart_cancel_request_accepted_at)

    def test_auto_restart_respects_lineage_limit(self):
        self.job.queued_at = (
            datetime.now(UTC) - AUTO_RESTART_AFTER - timedelta(seconds=1)
        ).isoformat()
        self.job.auto_restart_count = MAX_AUTO_RESTARTS
        self.runner.save_job(self.job)
        result = self.restarter.tick()
        self.assertEqual(result["auto_restart_requests"], [])
        self.assertEqual(self.controller.cancel_calls, [])

    def test_cancel_acknowledgement_queues_replacement_on_same_account_and_slug(self):
        self.job.restart_state = "cancel_requested"
        self.job.restart_mode = "manual"
        self.job.restart_cancel_request_started_at = datetime.now(UTC).isoformat()
        self.runner.save_job(self.job)
        self.cli_status = "CANCEL_ACKNOWLEDGED"

        replacement = QueueItem(
            id="q_replacement_1",
            options={"notebook": str(self.notebook), "account_id": self.account.id},
        )
        captured = {}

        def prepare(options, **kwargs):
            captured["options"] = options
            captured["kwargs"] = kwargs
            return replacement

        with patch.object(self.queue, "prepare", side_effect=prepare):
            result = self.restarter.tick()

        saved = self.runner.get_job(self.job.id)
        queue_items = self.storage.load_queue()["items"]
        self.assertEqual(result["replacements_queued"], [{
            "event": "queued", "job_id": self.job.id, "queue_item_id": replacement.id
        }])
        self.assertEqual(saved.status, JobStatus.CANCELLED)
        self.assertEqual(saved.restart_state, "queued_for_restart")
        self.assertEqual(saved.restart_queue_item_id, replacement.id)
        self.assertEqual(len(queue_items), 1)
        self.assertEqual(queue_items[0]["restart_parent_job_id"], self.job.id)
        self.assertEqual(captured["options"].account_id, self.account.id)
        self.assertEqual(captured["options"].slug, self.job.kernel_slug)
        self.assertEqual(captured["options"].title, self.job.title)
        self.assertEqual(captured["options"].notebook, str(self.notebook.resolve()))

    def test_dispatched_replacement_uses_same_account_slug_and_marks_parent_replaced(self):
        parent = self.runner.get_job(self.job.id)
        parent.status = JobStatus.CANCELLED
        parent.restart_state = "queued_for_restart"
        parent.restart_queue_item_id = "q_replacement_2"
        self.runner.save_job(parent)

        item = QueueItem(
            id="q_replacement_2",
            options={
                "notebook": str(self.notebook),
                "account_id": self.account.id,
                "title": parent.title,
                "slug": parent.kernel_slug,
            },
            state=QueueState.PENDING,
            notebook_id="nb_restart_test",
            expected_source_hash="a" * 64,
            restart_parent_job_id=parent.id,
            restart_root_job_id=parent.id,
            restart_generation=1,
            auto_restart_count=1,
        )
        self.storage.save_queue({"items": [item.to_dict()]})
        new_job = JobRecord(
            id="job_queued_2",
            account_id=self.account.id,
            username=self.account.username,
            kernel_slug=parent.kernel_slug,
            kernel_id=parent.kernel_id,
            title=parent.title,
            notebook_path=str(self.notebook),
            staging_path=str(self.tmp / "staging" / "new"),
            status=JobStatus.SUBMITTED,
        )
        submit = Mock(return_value=new_job)
        pushed = JobRecord.from_dict(new_job.to_dict())
        pushed.status = JobStatus.QUEUED
        pushed.submission_phase = "acknowledged"
        pushed.remote_version_after = "18"
        pushed.remote_version_source = "push_ack"
        push = Mock(return_value=pushed)
        self.runner.submit_job = submit
        self.runner.push_job = push

        event = self.queue._push(
            item,
            RunOptions.from_dict(item.options),
            self.account,
            [],
            datetime.now(UTC),
        )

        self.assertEqual(event["event"], "dispatched")
        self.assertEqual(event["job_id"], new_job.id)
        submit.assert_called_once()
        self.assertEqual(submit.call_args.kwargs["notebook_id"], "nb_restart_test")
        self.assertEqual(submit.call_args.kwargs["expected_source_hash"], "a" * 64)
        saved_new = self.runner.get_job(new_job.id)
        self.assertEqual(saved_new.restart_parent_job_id, parent.id)
        self.assertEqual(saved_new.restart_root_job_id, parent.id)
        self.assertEqual(saved_new.restart_generation, 1)
        self.assertEqual(saved_new.auto_restart_count, 1)
        saved_parent = self.runner.get_job(parent.id)
        self.assertEqual(saved_parent.restart_state, "replaced")
        self.assertEqual(saved_parent.restart_job_id, new_job.id)

    def test_restart_unavailable_when_controller_cannot_resolve_session_id(self):
        self.controller.supports_exact_session_cancellation = False

        available, reason = self.restarter.availability(self.job)
        self.assertFalse(available)
        self.assertIn("kernelSessionId", reason)

        with self.assertRaisesRegex(RuntimeError, "kernelSessionId"):
            self.restarter.request(self.job.id, mode="manual")

        # Guard runs before status lookup, restart claim, or remote write.
        self.assertEqual(self.controller.status_calls, [])
        self.assertEqual(self.controller.cancel_calls, [])
        saved = self.runner.get_job(self.job.id)
        self.assertIsNone(saved.restart_state)
        self.assertEqual(saved.restart_cancel_attempts, 0)
        self.assertEqual(self.storage.load_queue()["items"], [])

    def test_auto_cancel_retry_skips_controller_without_exact_session_id(self):
        now = datetime.now(UTC)
        self._set_auto_restart_activation(now - timedelta(days=1))
        self.job.submitted_at = (now - timedelta(hours=2)).isoformat()
        self.job.status = JobStatus.QUEUED
        self.job.status_uncertain = False
        self.job.restart_state = "cancel_unconfirmed"
        self.job.restart_mode = "auto"
        self.job.restart_cancel_request_started_at = (
            now - CANCEL_UNCONFIRMED_RETRY_AFTER - timedelta(seconds=1)
        ).isoformat()
        self.job.restart_cancel_attempts = 1
        self.controller.supports_exact_session_cancellation = False
        self.runner.save_job(self.job)
        self.cli_status = "QUEUED"

        summary = self.restarter.tick(now=now)
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(summary["auto_cancel_retries"], [])
        self.assertEqual(saved.restart_state, "cancel_unconfirmed")
        self.assertEqual(saved.restart_cancel_attempts, 1)
        self.assertEqual(self.controller.cancel_calls, [])
        self.assertEqual(self.storage.load_queue()["items"], [])

    def test_cancel_error_does_not_enqueue_replacement(self):
        self.controller.cancel_error = RuntimeError("backend rejected")
        with self.assertRaisesRegex(RuntimeError, "No replacement was submitted"):
            self.restarter.request(self.job.id)
        self.assertEqual(self.storage.load_queue()["items"], [])
        self.assertEqual(self.runner.get_job(self.job.id).restart_state, "cancel_requested")


if __name__ == "__main__":
    unittest.main()
