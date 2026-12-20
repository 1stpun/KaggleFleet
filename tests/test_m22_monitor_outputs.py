"""M22 MCP monitor/output tests that apply to the v0.5.0 baseline."""

from __future__ import annotations

import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.kaggle_mcp import MCPVersionError
from kaggle_fleet.models import JobRecord, JobStatus
from kaggle_fleet.monitor import AccountRoutedStatusProvider, LiveMonitor, MCPStatusProvider, RunnerStatusProvider
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.output_manager import (
    OutputDownloadTaskManager, OutputError, RemoteOutput, ZipOutputManager,
)
from kaggle_fleet.storage import StorageEngine

class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve()
        self.storage = StorageEngine(base_dir=self.tmp / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "Alice", "alice", credentials={"key": "x"}, make_active=True)
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=NotebookManager(
                notebooks_dir=self.tmp / "nbs", staging_dir=self.tmp / "staging"),
            storage=self.storage, outputs_dir=self.tmp / "outputs")
        self.job = JobRecord(
            id="job_1", account_id=self.account.id, username="alice",
            kernel_slug="run", kernel_id="alice/run", title="run",
            notebook_path="", staging_path="", status=JobStatus.RUNNING,
            started_at="2026-11-18T00:00:00+00:00")
        self.runner.save_job(self.job)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

class FakeMCPStatusClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def get_status_for_version(self, owner, slug, version):
        self.calls.append((owner, slug, version))
        if self.error is not None:
            raise self.error
        return self.result

class TestMCPMonitorProvider(_Base):
    def test_mcp_provider_requires_push_ack_version_provenance(self):
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "operator_selected"
        self.runner.save_job(self.job)

        client = FakeMCPStatusClient()
        provider = MCPStatusProvider(
            self.runner, client, account_id=self.account.id
        )

        snapshot = LiveMonitor(
            self.runner, status_provider=provider
        ).poll(self.job.id)

        saved = self.runner.get_job(self.job.id)

        self.assertEqual(snapshot.status, JobStatus.UNKNOWN)
        self.assertTrue(snapshot.uncertain)
        self.assertEqual(client.calls, [])

        # Legacy operator-selected version is migrated to output-only metadata.
        self.assertIsNone(saved.remote_version_after)
        self.assertEqual(saved.output_version_selected, "7")

    def test_mcp_provider_polls_exact_version_and_never_calls_cli(self):
        from types import SimpleNamespace

        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient(result=SimpleNamespace(
            status=JobStatus.COMPLETE, uncertain=False, failure_message=None
        ))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)

        with patch.object(self.runner, "check_status") as cli_status:
            snapshot = LiveMonitor(self.runner, status_provider=provider).poll(self.job.id)

        self.assertEqual(client.calls, [("alice", "run", "7")])
        cli_status.assert_not_called()
        self.assertEqual(snapshot.status, JobStatus.COMPLETE)
        self.assertFalse(snapshot.uncertain)
        self.assertEqual(snapshot.remote_version, "7")
        self.assertIsNotNone(self.runner.get_job(self.job.id).completed_at)

    def test_mcp_latest_session_guard_falls_back_to_exact_cli_version(self):
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient(error=MCPVersionError("version guard"))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        calls = []

        def run_kaggle(_account, args, timeout=30):
            calls.append(list(args))
            return type("Proc", (), {
                "returncode": 0,
                "stdout": f'{args[2]} has status "KernelWorkerStatus.RUNNING"',
                "stderr": "",
            })()

        with patch.object(self.accounts, "run_kaggle", side_effect=run_kaggle):
            updated = provider.check_status(self.job.id)

        self.assertEqual(client.calls, [("alice", "run", "7")])
        self.assertEqual(calls, [["kernels", "status", "alice/run/7"]])
        self.assertEqual(updated.status, JobStatus.RUNNING)
        self.assertEqual(updated.status_observed_source, "kaggle_cli_pinned")
        self.assertEqual(updated.status_observed_version, "7")

    def test_operator_attested_version_uses_exact_cli_status(self):
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "operator_attestation"
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient()
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        calls = []

        def run_kaggle(_account, args, timeout=30):
            calls.append(list(args))
            return type("Proc", (), {
                "returncode": 0,
                "stdout": f'{args[2]} has status "KernelWorkerStatus.QUEUED"',
                "stderr": "",
            })()

        with patch.object(self.accounts, "run_kaggle", side_effect=run_kaggle):
            updated = provider.check_status(self.job.id)

        self.assertEqual(client.calls, [])
        self.assertEqual(calls, [["kernels", "status", "alice/run/7"]])
        self.assertEqual(updated.status, JobStatus.QUEUED)
        self.assertEqual(updated.remote_version_source, "operator_attestation")

    def test_manual_status_observation_survives_temporary_mcp_poll_failure(self):
        self.job.status = JobStatus.QUEUED
        self.job.status_uncertain = False
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.job.status_observed_at = "2026-12-06T12:00:00+00:00"
        self.job.status_observed_source = "operator"
        self.job.status_observed_version = "7"
        self.runner.save_job(self.job)

        client = FakeMCPStatusClient(error=RuntimeError("private transport details"))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        updated = provider.check_status(self.job.id)

        self.assertEqual(updated.status, JobStatus.QUEUED)
        self.assertTrue(updated.status_uncertain)
        self.assertEqual(updated.status_observed_source, "operator")
        self.assertEqual(updated.status_observed_version, "7")
        self.assertIn("RuntimeError", updated.status_poll_error)
        self.assertNotIn("private transport details", updated.status_poll_error)
        self.assertEqual(updated.status_poll_failures, 1)
        self.assertIsNotNone(updated.status_poll_next_at)

    def test_guarded_cli_status_observation_survives_temporary_mcp_poll_failure(self):
        self.job.status = JobStatus.QUEUED
        self.job.status_uncertain = False
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.job.status_observed_at = "2026-12-06T12:00:00+00:00"
        self.job.status_observed_source = "kaggle_cli_guarded"
        self.job.status_observed_version = "7"
        self.runner.save_job(self.job)

        client = FakeMCPStatusClient(error=TimeoutError("private timeout details"))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        updated = provider.check_status(self.job.id)

        self.assertEqual(updated.status, JobStatus.QUEUED)
        self.assertTrue(updated.status_uncertain)
        self.assertEqual(updated.status_observed_source, "kaggle_cli_guarded")
        self.assertEqual(updated.status_observed_version, "7")
        self.assertIn("TimeoutError", updated.status_poll_error)
        self.assertNotIn("private timeout details", updated.status_poll_error)

    def test_provider_restores_legacy_manual_attestation_from_confirmation(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.job.reservation_id = "cfm-status-restore"
        self.runner.save_job(self.job)
        attestation = {
            "resolution": "acknowledged_status",
            "method": "operator_status_observation",
            "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
            "kernel_id": self.job.kernel_id,
            "remote_version_id": "7",
            "observed_status": JobStatus.QUEUED,
            "note": "Verified exact version 7 as queued on Kaggle.",
            "resolved_at": "2026-12-06T12:05:00+00:00",
        }
        self.storage.save_pending_runs({"confirmations": [{
            "confirmation_id": "cfm-status-restore",
            "job_id": self.job.id,
            "account_id": self.job.account_id,
            "kernel_id": self.job.kernel_id,
            "status": "consumed",
            "outcome_uncertain": False,
            "status_reconciliation": attestation,
            "status_reconciliation_history": [attestation],
        }]})

        client = FakeMCPStatusClient(error=TimeoutError("private timeout details"))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        updated = provider.check_status(self.job.id)
        persisted = self.runner.get_job(self.job.id)

        self.assertEqual(updated.status, JobStatus.QUEUED)
        self.assertTrue(updated.status_uncertain)
        self.assertEqual(updated.status_observed_at, attestation["resolved_at"])
        self.assertEqual(updated.status_observed_source, "operator")
        self.assertEqual(updated.status_observed_version, "7")
        self.assertEqual(persisted.status, JobStatus.QUEUED)
        self.assertEqual(persisted.status_observed_source, "operator")

    def test_unknown_push_ack_status_failure_schedules_retry_without_guessing(self):
        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)

        client = FakeMCPStatusClient(error=TimeoutError("private timeout details"))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        updated = provider.check_status(self.job.id)

        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)
        self.assertEqual(updated.status_poll_failures, 1)
        self.assertIsNotNone(updated.status_poll_next_at)
        self.assertTrue(provider.supports_uncertain_retry(updated))

    def test_successful_mcp_poll_clears_retry_state_and_replaces_observation(self):
        from types import SimpleNamespace

        self.job.status = JobStatus.QUEUED
        self.job.status_uncertain = True
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.job.status_observed_at = "2026-12-06T12:00:00+00:00"
        self.job.status_observed_source = "operator"
        self.job.status_observed_version = "7"
        self.job.status_poll_error = "A previous status refresh failed."
        self.job.status_poll_failures = 3
        self.job.status_poll_next_at = "2026-12-06T12:00:00+00:00"
        self.runner.save_job(self.job)

        client = FakeMCPStatusClient(result=SimpleNamespace(
            raw_status="RUNNING",
            status=JobStatus.RUNNING,
            uncertain=False,
            failure_message=None,
        ))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        updated = provider.check_status(self.job.id)

        self.assertEqual(updated.status, JobStatus.RUNNING)
        self.assertFalse(updated.status_uncertain)
        self.assertEqual(updated.status_observed_source, "mcp")
        self.assertEqual(updated.status_observed_version, "7")
        self.assertIsNone(updated.status_poll_error)
        self.assertEqual(updated.status_poll_failures, 0)
        self.assertIsNone(updated.status_poll_next_at)

    def test_mcp_provider_records_first_queued_timestamp(self):
        from types import SimpleNamespace

        self.job.status = JobStatus.SUBMITTED
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.job.queued_at = None
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient(result=SimpleNamespace(
            raw_status="QUEUED",
            status=JobStatus.QUEUED,
            uncertain=False,
            failure_message=None,
        ))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        updated = provider.check_status(self.job.id)
        self.assertEqual(updated.status, JobStatus.QUEUED)
        self.assertIsNotNone(updated.queued_at)

    def test_mcp_provider_records_first_running_timestamp(self):
        from types import SimpleNamespace

        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.job.started_at = None
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient(result=SimpleNamespace(
            status=JobStatus.RUNNING, uncertain=False, failure_message=None
        ))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        snapshot = LiveMonitor(self.runner, status_provider=provider).poll(self.job.id)
        self.assertEqual(snapshot.status, JobStatus.RUNNING)
        self.assertIsNotNone(self.runner.get_job(self.job.id).started_at)

    def test_mcp_provider_missing_version_is_unknown_without_latest_or_cli_fallback(self):
        client = FakeMCPStatusClient()
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        with patch.object(self.runner, "check_status") as cli_status:
            snapshot = LiveMonitor(self.runner, status_provider=provider).poll(self.job.id)

        self.assertEqual(snapshot.status, JobStatus.UNKNOWN)
        self.assertTrue(snapshot.uncertain)
        self.assertIn("exact Kaggle version", snapshot.error_message)
        self.assertEqual(client.calls, [])
        cli_status.assert_not_called()

    def test_mcp_provider_version_or_transport_error_is_unknown_without_fallback(self):
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient(error=RuntimeError("signed-url-or-token-secret"))
        provider = MCPStatusProvider(self.runner, client, account_id=self.account.id)
        with patch.object(self.runner, "check_status") as cli_status:
            snapshot = LiveMonitor(self.runner, status_provider=provider).poll(self.job.id)

        self.assertEqual(snapshot.status, JobStatus.UNKNOWN)
        self.assertTrue(snapshot.uncertain)
        self.assertNotIn("signed-url-or-token-secret", snapshot.error_message)
        self.assertIn("(RuntimeError)", snapshot.error_message)
        cli_status.assert_not_called()

    def test_mcp_provider_refuses_to_use_another_accounts_connection(self):
        self.job.remote_version_after = "7"
        self.runner.save_job(self.job)
        client = FakeMCPStatusClient()
        provider = MCPStatusProvider(self.runner, client, account_id="different-account")
        snapshot = LiveMonitor(self.runner, status_provider=provider).poll(self.job.id)

        self.assertEqual(snapshot.status, JobStatus.UNKNOWN)
        self.assertTrue(snapshot.uncertain)
        self.assertIn("does not belong", snapshot.error_message)
        self.assertEqual(client.calls, [])

    def test_mcp_lifecycle_notifications_are_ordered_and_deduplicated(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        self.job.status = JobStatus.SUBMITTED
        self.job.submitted_at = "2026-12-02T08:00:00+00:00"
        self.job.started_at = None
        self.job.submission_phase = "acknowledged"
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)

        notifier = MagicMock()
        self.runner.notifier = notifier

        client = FakeMCPStatusClient(result=SimpleNamespace(
            status=JobStatus.QUEUED,
            uncertain=False,
            failure_message=None,
        ))
        provider = MCPStatusProvider(
            self.runner, client, account_id=self.account.id
        )

        with patch.object(self.runner, "check_status") as cli_status:
            first = LiveMonitor(
                self.runner, status_provider=provider
            ).poll(self.job.id)

            client.result = SimpleNamespace(
                status=JobStatus.RUNNING,
                uncertain=False,
                failure_message=None,
            )
            second = LiveMonitor(
                self.runner, status_provider=provider
            ).poll(self.job.id)

            # Same remote state must not generate another notification.
            LiveMonitor(
                self.runner, status_provider=provider
            ).poll(self.job.id)

        cli_status.assert_not_called()
        self.assertEqual(first.status, JobStatus.QUEUED)
        self.assertEqual(second.status, JobStatus.RUNNING)
        self.assertIsNotNone(self.runner.get_job(self.job.id).started_at)

        event_types = [
            call.args[0].event_type
            for call in notifier.send.call_args_list
        ]
        self.assertEqual(
            event_types,
            ["PUSHED", "KAGGLE_QUEUED", "RUNNING"],
        )

        saved = self.runner.get_job(self.job.id)
        self.assertEqual(
            saved.notification_events,
            ["PUSHED", "KAGGLE_QUEUED", "RUNNING"],
        )


class TestAccountRoutedMonitorProvider(_Base):
    def test_unmapped_account_becomes_unknown_without_implicit_cli_fallback(self):
        with patch.object(self.runner, "check_status") as cli_status:
            # The fixture's account is deliberately omitted from this map.
            routed = AccountRoutedStatusProvider(self.runner, {"another-account": RunnerStatusProvider(self.runner)})
            snapshot = LiveMonitor(self.runner, status_provider=routed).poll(self.job.id)

        self.assertEqual(snapshot.status, JobStatus.UNKNOWN)
        self.assertTrue(snapshot.uncertain)
        self.assertIn("No monitor backend", snapshot.error_message)
        cli_status.assert_not_called()

class FakeOutputAdapter:
    def __init__(self, files):
        self.files = files
        self.downloads = []
        self.listed = []

    def list_outputs(self, job, version):
        self.listed.append((job.kernel_id, version))
        return [RemoteOutput(name=n, size_bytes=s) for n, s in self.files]

    def download_output_zip(self, job, version, remote_name, destination):
        self.downloads.append((remote_name, version))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("metrics.json", "{}")
        return destination

class TestZipOutputManager(_Base):
    def setUp(self):
        super().setUp()
        self.job.status = JobStatus.COMPLETE
        self.job.remote_version_after = "3"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)
    def test_multiple_zips_require_explicit_choice(self):
        outputs = [RemoteOutput("a.zip"), RemoteOutput("b.zip"), RemoteOutput("model.pt")]
        with self.assertRaises(OutputError):
            ZipOutputManager.select_zip(outputs)
        self.assertEqual(ZipOutputManager.select_zip(outputs, "b.zip").name, "b.zip")
        with self.assertRaises(OutputError):
            ZipOutputManager.select_zip(outputs, "model.pt")

    def test_single_zip_is_selected(self):
        outputs = [RemoteOutput("stats.zip"), RemoteOutput("model.pt")]
        self.assertEqual(ZipOutputManager.select_zip(outputs).name, "stats.zip")

    def test_operator_attested_version_is_pinned_for_output_listing(self):
        self.job.remote_version_after = "4"
        self.job.remote_version_source = "operator_attestation"
        self.runner.save_job(self.job)
        adapter = FakeOutputAdapter([("summary.csv", 12)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)

        listing = manager.list_outputs(self.job.id)

        self.assertEqual(listing["remote_version"], "4")
        self.assertEqual(listing["version_source"], "operator_attestation")
        self.assertEqual(adapter.listed, [(self.job.kernel_id, "4")])

        with self.assertRaisesRegex(OutputError, "differs from the run's recorded version"):
            manager.list_outputs(self.job.id, version="5")
        self.assertEqual(len(adapter.listed), 1)

    def test_download_only_zip_and_record_history(self):
        dest = self.tmp / "experiments" / "E1"
        dest.mkdir(parents=True)
        adapter = FakeOutputAdapter([("stats.zip", 11), ("model.pt", 99)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)
        listing = manager.list_outputs(self.job.id)
        self.assertTrue(listing["supported"])
        self.assertEqual(listing["remote_version"], "3")
        self.assertEqual(adapter.listed, [(self.job.kernel_id, "3")])
        self.assertEqual(listing["zip_files"], ["stats.zip"])
        self.assertEqual(listing["checkpoint_files"], ["model.pt"])

        result = manager.download_zip(self.job.id, "stats.zip", dest, version="3")
        self.assertTrue(result["success"])
        self.assertEqual(adapter.downloads, [("stats.zip", "3")])
        saved = dest / "stats.zip"
        self.assertTrue(saved.is_file())
        self.assertFalse((dest / "model.pt").exists())
        self.assertTrue(zipfile.is_zipfile(saved))
        self.assertEqual(result["record"]["remote_version"], "3")
        self.assertEqual(len(result["record"]["checksum"]), 64)
        self.assertEqual(len(manager.history(self.job.id)), 1)

    def test_download_multiple_selected_zips_from_one_exact_version(self):
        dest = self.tmp / "multi-dest"
        dest.mkdir()
        adapter = FakeOutputAdapter([
            ("metrics.zip", 11),
            ("plots.zip", 22),
            ("model.pt", 99),
            ("summary.csv", 33),
        ])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)

        result = manager.download_zips(
            self.job.id, ["metrics.zip", "plots.zip"], dest, version="3"
        )

        self.assertTrue(result["success"], result)
        self.assertEqual(result["remote_version"], "3")
        self.assertEqual(result["downloaded_files"], ["metrics.zip", "plots.zip"])
        self.assertEqual(adapter.listed, [(self.job.kernel_id, "3")])
        self.assertEqual(adapter.downloads, [("metrics.zip", "3"), ("plots.zip", "3")])
        self.assertTrue(zipfile.is_zipfile(dest / "metrics.zip"))
        self.assertTrue(zipfile.is_zipfile(dest / "plots.zip"))
        self.assertFalse((dest / "model.pt").exists())
        self.assertFalse((dest / "summary.csv").exists())
        self.assertFalse(result["extracted"])
        self.assertEqual(len(manager.history(self.job.id)), 2)

    def test_download_multiple_rejects_unlisted_nonzip_and_checkpoint_files(self):
        dest = self.tmp / "multi-reject-dest"
        dest.mkdir()
        adapter = FakeOutputAdapter([
            ("metrics.zip", 11),
            ("model.pt", 99),
            ("summary.csv", 33),
        ])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)

        for selected, message in (
            (["missing.zip"], "not in the selected Kaggle version"),
            (["summary.csv"], "zips.*only ZIP"),
            (["model.pt"], "zips.*only ZIP"),
            (["metrics.zip", "metrics.zip"], "duplicate"),
            ([], "Select at least one"),
        ):
            with self.subTest(selected=selected), self.assertRaisesRegex(OutputError, message):
                manager.download_zips(self.job.id, selected, dest, version="3")

        self.assertEqual(adapter.downloads, [])
        self.assertFalse(list(dest.iterdir()))

    def test_download_multiple_reports_partial_conflict_without_overwriting(self):
        dest = self.tmp / "multi-partial-dest"
        dest.mkdir()
        (dest / "metrics.zip").write_bytes(b"keep-existing")
        adapter = FakeOutputAdapter([("metrics.zip", 11), ("plots.zip", 22)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)

        result = manager.download_zips(
            self.job.id, ["metrics.zip", "plots.zip"], dest, version="3"
        )

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["downloaded_files"], ["plots.zip"])
        self.assertEqual(result["failed_files"][0]["name"], "metrics.zip")
        self.assertEqual(result["failed_files"][0]["status"], "exists")
        self.assertEqual((dest / "metrics.zip").read_bytes(), b"keep-existing")
        self.assertTrue(zipfile.is_zipfile(dest / "plots.zip"))
        self.assertEqual(adapter.downloads, [("plots.zip", "3")])

    def test_existing_file_is_not_overwritten(self):
        dest = self.tmp / "dest"
        dest.mkdir()
        (dest / "stats.zip").write_bytes(b"old")
        adapter = FakeOutputAdapter([("stats.zip", 11)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)
        result = manager.download_zip(self.job.id, "stats.zip", dest)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "exists")
        self.assertEqual((dest / "stats.zip").read_bytes(), b"old")
        self.assertEqual(adapter.downloads, [])
        self.assertIn("3", result["suggested_name"])

    def test_zip_extension_with_invalid_archive_is_rejected(self):
        class InvalidZipAdapter(FakeOutputAdapter):
            def download_output_zip(self, job, version, remote_name, destination):
                destination.write_bytes(b"not-a-zip")
                return destination

        dest = self.tmp / "dest"
        dest.mkdir()
        manager = ZipOutputManager(
            self.runner,
            storage=self.storage,
            adapter=InvalidZipAdapter([("stats.zip", 11)]),
        )
        with self.assertRaisesRegex(OutputError, "not a valid ZIP"):
            manager.download_zip(self.job.id, "stats.zip", dest, version="3")
        self.assertFalse((dest / "stats.zip").exists())

    def test_checkpoint_is_never_downloaded(self):
        manager = ZipOutputManager(self.runner, storage=self.storage,
                                   adapter=FakeOutputAdapter([]))
        with self.assertRaises(OutputError):
            manager.download_zip(self.job.id, "model.pt", self.tmp)

    def test_legacy_full_output_fallback_is_removed(self):
        dest = self.tmp / "dest"
        dest.mkdir()
        manager = ZipOutputManager(self.runner, storage=self.storage,
                                   adapter=FakeOutputAdapter([("stats.zip", 11)]))
        # No code path downloads all artifacts; every download is one exact ZIP.
        result = manager.download_zip(self.job.id, "stats.zip", dest, version="3")
        self.assertTrue(result["success"])
        self.assertFalse((dest / "model.pt").exists())

    def test_running_or_uncertain_job_cannot_access_outputs(self):
        manager = ZipOutputManager(self.runner, storage=self.storage,
                                   adapter=FakeOutputAdapter([("stats.zip", 11)]))
        self.job.status = JobStatus.RUNNING
        self.runner.save_job(self.job)
        with self.assertRaisesRegex(OutputError, "only after"):
            manager.list_outputs(self.job.id)

        self.job.status = JobStatus.UNKNOWN
        self.job.status_uncertain = True
        self.runner.save_job(self.job)
        with self.assertRaisesRegex(OutputError, "uncertain"):
            manager.download_zip(self.job.id, "stats.zip", self.tmp, version="3")

    def test_active_run_rejection_does_not_persist_operator_version(self):
        self.job.status = JobStatus.RUNNING
        self.job.remote_version_after = None
        self.job.remote_version_source = None
        self.runner.save_job(self.job)
        manager = ZipOutputManager(
            self.runner,
            storage=self.storage,
            adapter=FakeOutputAdapter([("stats.zip", 11)]),
        )
        with self.assertRaisesRegex(OutputError, "only after"):
            manager.list_outputs(self.job.id, version="9")
        saved = self.runner.get_job(self.job.id)
        self.assertIsNone(saved.remote_version_after)
        self.assertIsNone(saved.remote_version_source)

    def test_operator_selected_version_is_persisted_separately(self):
        self.job.remote_version_after = None
        self.job.remote_version_source = None
        self.job.output_version_selected = None
        self.runner.save_job(self.job)

        adapter = FakeOutputAdapter([("stats.zip", 11)])
        manager = ZipOutputManager(
            self.runner, storage=self.storage, adapter=adapter
        )

        listing = manager.list_outputs(self.job.id, version="5")
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(listing["remote_version"], "5")
        self.assertEqual(listing["version_source"], "operator_selected")
        self.assertIsNone(saved.remote_version_after)
        self.assertIsNone(saved.remote_version_source)
        self.assertEqual(saved.output_version_selected, "5")

        # A subsequent listing can reuse the explicitly selected output version.
        manager.list_outputs(self.job.id)
        self.assertEqual(adapter.listed[-1][1], "5")

    def test_unverified_run_version_requires_explicit_output_selection(self):
        self.job.status = JobStatus.COMPLETE
        self.job.status_uncertain = False
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "unverified"
        self.job.output_version_selected = None
        self.runner.save_job(self.job)

        adapter = FakeOutputAdapter([("stats.zip", 11)])
        manager = ZipOutputManager(
            self.runner, storage=self.storage, adapter=adapter
        )

        with self.assertRaisesRegex(OutputError, "Supply --version"):
            manager.list_outputs(self.job.id)

        listing = manager.list_outputs(self.job.id, version="8")
        saved = self.runner.get_job(self.job.id)

        self.assertEqual(listing["remote_version"], "8")
        self.assertEqual(listing["version_source"], "operator_selected")
        self.assertEqual(saved.remote_version_after, "7")
        self.assertEqual(saved.remote_version_source, "unverified")
        self.assertEqual(saved.output_version_selected, "8")

    def test_mismatched_version_is_rejected(self):
        manager = ZipOutputManager(self.runner, storage=self.storage,
                                   adapter=FakeOutputAdapter([("stats.zip", 11)]))
        with self.assertRaisesRegex(OutputError, "differs from"):
            manager.list_outputs(self.job.id, version="4")

    def test_missing_version_is_not_silently_treated_as_latest(self):
        self.job.remote_version_after = None
        self.runner.save_job(self.job)
        manager = ZipOutputManager(self.runner, storage=self.storage,
                                   adapter=FakeOutputAdapter([("stats.zip", 11)]))
        with self.assertRaisesRegex(OutputError, "will not use the latest"):
            manager.list_outputs(self.job.id)

    def test_destination_symlink_directory_is_rejected(self):
        target = self.tmp / "real-destination"
        target.mkdir()
        link = self.tmp / "destination-link"
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")

        adapter = FakeOutputAdapter([("stats.zip", 11)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)
        with self.assertRaisesRegex(OutputError, "symbolic link"):
            manager.download_zip(self.job.id, "stats.zip", link, version="3")
        self.assertEqual(adapter.downloads, [])

    def test_destination_symlink_is_rejected_without_following_it(self):
        dest = self.tmp / "dest"
        dest.mkdir()
        target = self.tmp / "outside.zip"
        target.write_bytes(b"do-not-touch")
        link = dest / "stats.zip"
        try:
            link.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"symlinks unavailable: {exc}")

        adapter = FakeOutputAdapter([("stats.zip", 11)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)
        with self.assertRaisesRegex(OutputError, "symbolic link"):
            manager.download_zip(self.job.id, "stats.zip", dest, overwrite=True)

        self.assertEqual(target.read_bytes(), b"do-not-touch")
        self.assertTrue(link.is_symlink())
        self.assertEqual(adapter.downloads, [])

    def test_no_overwrite_install_is_atomic_against_racing_file_creation(self):
        import os

        dest = self.tmp / "dest"
        dest.mkdir()
        adapter = FakeOutputAdapter([("stats.zip", 11)])
        manager = ZipOutputManager(self.runner, storage=self.storage, adapter=adapter)
        real_link = os.link

        def create_racing_file(source, destination):
            Path(destination).write_bytes(b"created-by-another-process")
            return real_link(source, destination)

        with patch("kaggle_fleet.output_manager.os.link", side_effect=create_racing_file):
            result = manager.download_zip(self.job.id, "stats.zip", dest)

        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "exists")
        self.assertEqual((dest / "stats.zip").read_bytes(), b"created-by-another-process")

    def test_cli_adapter_lists_outputs_for_selected_version(self):
        manager = ZipOutputManager(self.runner, storage=self.storage)
        with patch.object(
            self.runner,
            "list_kernel_output_files",
            return_value=[{"name": "stats.zip", "size_bytes": 12}],
        ) as listing:
            result = manager.list_outputs(self.job.id)
        listing.assert_called_once_with(self.job.id, "3")
        self.assertEqual(result["zip_files"], ["stats.zip"])

    def test_cli_adapter_download_is_selected_file_and_version(self):
        manager = ZipOutputManager(self.runner, storage=self.storage)
        dest = self.tmp / "dest"
        dest.mkdir()
        def download(job_id, name, version, output_dir):
            self.assertEqual((job_id, name, version), (self.job.id, "stats.zip", "3"))
            path = Path(output_dir) / name
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("metrics.json", "{}")
            return str(path)
        with patch.object(self.runner, "download_kernel_output_file", side_effect=download) as mocked:
            result = manager.download_zip(self.job.id, "stats.zip", dest)
        mocked.assert_called_once()
        self.assertTrue(result["success"])

    def test_cli_listing_errors_are_reported_without_guessing(self):
        manager = ZipOutputManager(self.runner, storage=self.storage)
        with patch.object(
            self.runner,
            "list_kernel_output_files",
            side_effect=RuntimeError("unsupported CSV response"),
        ):
            with self.assertRaisesRegex(OutputError, "unsupported CSV response"):
                manager.list_outputs(self.job.id)


class TestCliVersionedOutputMethods(_Base):
    def setUp(self):
        super().setUp()
        self.job.remote_version_after = "7"
        self.job.remote_version_source = "push_ack"
        self.runner.save_job(self.job)

    def test_list_outputs_uses_exact_version_and_parses_csv(self):
        from types import SimpleNamespace

        with patch.object(
            self.accounts,
            "run_kaggle",
            return_value=SimpleNamespace(
                returncode=0, stdout="name,size\nmetrics.zip,128\nmodel.pt,512\n", stderr=""
            ),
        ) as run_kaggle:
            files = self.runner.list_kernel_output_files(self.job.id, "7")

        self.assertEqual(files, [
            {"name": "metrics.zip", "size_bytes": 128},
            {"name": "model.pt", "size_bytes": 512},
        ])
        self.assertEqual(
            run_kaggle.call_args.args[1],
            ["kernels", "files", "alice/run/7", "--csv", "--page-size", "200"],
        )

    def test_list_outputs_follows_pages_without_duplicate_names(self):
        from types import SimpleNamespace

        responses = [
            SimpleNamespace(
                returncode=0,
                stdout="Next page token: page-2\nname,size\nmetrics.zip,128\n",
                stderr="",
            ),
            SimpleNamespace(
                returncode=0, stdout="name,size\ntrace.zip,256\n", stderr=""
            ),
        ]
        with patch.object(self.accounts, "run_kaggle", side_effect=responses) as run_kaggle:
            files = self.runner.list_kernel_output_files(self.job.id, 7)

        self.assertEqual([item["name"] for item in files], ["metrics.zip", "trace.zip"])
        self.assertEqual(run_kaggle.call_count, 2)
        self.assertIn("--page-token", run_kaggle.call_args_list[1].args[1])

    def test_list_outputs_rejects_version_mismatch_before_cli_call(self):
        with patch.object(self.accounts, "run_kaggle") as run_kaggle:
            with self.assertRaisesRegex(ValueError, "does not match recorded run version"):
                self.runner.list_kernel_output_files(self.job.id, "8")
        run_kaggle.assert_not_called()

    def test_download_output_uses_exact_version_and_single_zip_pattern(self):
        from types import SimpleNamespace

        destination = self.tmp / "download"
        destination.mkdir()

        def fake_run(account, command, timeout):
            target_dir = Path(command[command.index("-p") + 1])
            (target_dir / "metrics.zip").write_bytes(b"zip-bytes")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(self.accounts, "run_kaggle", side_effect=fake_run) as run_kaggle:
            result = self.runner.download_kernel_output_file(
                self.job.id, "metrics.zip", "7", destination
            )

        self.assertEqual(Path(result).read_bytes(), b"zip-bytes")
        command = run_kaggle.call_args.args[1]
        self.assertEqual(command[2], "alice/run/7")
        self.assertEqual(command[-2:], ["--file-pattern", "^metrics\\.zip$"])

    def test_download_output_rejects_path_traversal(self):
        with patch.object(self.accounts, "run_kaggle") as run_kaggle:
            with self.assertRaisesRegex(ValueError, "plain file name"):
                self.runner.download_kernel_output_file(
                    self.job.id, "../metrics.zip", "7", self.tmp
                )
        run_kaggle.assert_not_called()

    def test_download_output_accepts_individual_non_zip_file(self):
        from types import SimpleNamespace

        destination = self.tmp / "csv-output"
        destination.mkdir()

        def fake_run(_account, command, **_kwargs):
            target_dir = Path(command[command.index("-p") + 1])
            (target_dir / "summary.csv").write_text("epoch,loss\n1,0.2\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(self.accounts, "run_kaggle", side_effect=fake_run) as run_kaggle:
            result = self.runner.download_kernel_output_file(
                self.job.id, "summary.csv", "7", destination
            )
        self.assertEqual(Path(result).read_text(), "epoch,loss\n1,0.2\n")
        self.assertEqual(run_kaggle.call_args.args[1][2], "alice/run/7")


class TestOutputDownloadTaskStartup(_Base):
    def setUp(self):
        super().setUp()
        self.tasks = OutputDownloadTaskManager(ZipOutputManager(self.runner))
        self.destination = self.tmp / "downloads"
        self.destination.mkdir()

    def test_thread_constructor_failure_marks_task_failed(self):
        with patch(
            "kaggle_fleet.output_manager.threading.Thread",
            side_effect=RuntimeError("private thread constructor detail"),
        ):
            task = self.tasks.start(
                self.job.id, ["metrics.zip"], self.destination
            )

        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["stage"], "failed")
        self.assertIn("RuntimeError", task["error"])
        self.assertNotIn("private thread constructor detail", task["error"])

    def test_thread_start_failure_marks_task_failed(self):
        fake_thread = type("FakeThread", (), {})()
        fake_thread.start = lambda: (_ for _ in ()).throw(
            OSError("private scheduler detail")
        )
        with patch(
            "kaggle_fleet.output_manager.threading.Thread", return_value=fake_thread
        ):
            task = self.tasks.start(
                self.job.id, ["metrics.zip"], self.destination
            )

        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["stage"], "failed")
        self.assertIn("OSError", task["error"])
        self.assertNotIn("private scheduler detail", task["error"])
