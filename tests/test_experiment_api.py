"""API contract tests for the two-step Experiment Controller flow."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import JobRecord, JobStatus, OwnerType, SourceMode, utc_now_iso
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.source_manager import SourceManager
from kaggle_fleet.storage import StorageEngine


class FakeAdapter:
    name = "api-test-fake"

    def __init__(self, runner):
        self.runner = runner
        self.calls = []

    def submit(self, job_id, accelerator, max_runtime):
        self.calls.append({
            "job_id": job_id,
            "accelerator": accelerator,
            "max_runtime": max_runtime,
        })
        job = self.runner.get_job(job_id)
        job.status = JobStatus.RUNNING
        job.started_at = utc_now_iso()
        self.runner.save_job(job)
        return job


class FakeSessionController:
    supports_exact_session_cancellation = True

    def __init__(self):
        self.cancel_calls = []

    def get_notebook_info(self, owner, slug):
        from types import SimpleNamespace
        return SimpleNamespace(owner=owner, slug=slug, current_version=23)

    def get_status_for_version(self, owner, slug, version):
        from types import SimpleNamespace
        return SimpleNamespace(
            owner=owner, slug=slug, version=int(version), raw_status="QUEUED",
            status=JobStatus.QUEUED, uncertain=False, failure_message=None,
        )

    def cancel_session_for_version(self, owner, slug, version):
        self.cancel_calls.append((owner, slug, version))
        return {}


class TestExperimentApi(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.notebooks_dir = self.tmp / "notebooks" / "current"
        self.notebooks_dir.mkdir(parents=True)

        self.notebook_path = self.notebooks_dir / "api-test.ipynb"
        self.notebook_path.write_text(json.dumps({
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": 1,
                    "metadata": {},
                    "outputs": [{
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["old output"],
                    }],
                    "source": ["epochs = 1\\n", "print(epochs)"],
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }), encoding="utf-8")

        self.storage = StorageEngine(base_dir=self.tmp / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "API Test",
            "api-test-user",
            credentials={"key": "test-key"},
            make_active=True,
        )
        self.accounts.update_account(self.account.id, status="valid")

        self.notebook_manager = NotebookManager(
            notebooks_dir=self.notebooks_dir,
            staging_dir=self.tmp / "staging",
        )
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            storage=self.storage,
            outputs_dir=self.tmp / "outputs",
        )
        self.api = ApiDispatcher(
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )

        # Keep all snapshots and test artifacts inside this fixture.
        self.sources = SourceManager(snapshot_root=self.tmp / "snapshots")
        self.api.source_manager = self.sources
        self.api.preflight.source_manager = self.sources
        self.api.controller.source_manager = self.sources

        self.entry = self.api.registry.register(
            owner_type=OwnerType.PERSONAL,
            source_mode=SourceMode.LOCAL_WORKSPACE,
            local_path=self.notebook_path,
            experiment_code="API-TEST",
            seed=7,
        )
        self.adapter = FakeAdapter(self.runner)
        self.api.controller.adapter = self.adapter

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def preflight(self, **overrides):
        body = {
            "notebook": self.entry.notebook_id,
            "account_id": self.account.id,
            "accelerator": "NvidiaTeslaT4",
            "enable_internet": True,
            "auto_download": False,
            "max_chains": 1,
        }
        body.update(overrides)
        return self.api.dispatch("POST", "/api/preflight", body_data=body)

    def test_jobs_api_exposes_restart_and_accepts_confirmed_restart(self):
        from kaggle_fleet.restart_manager import QueuedJobRestarter

        job = JobRecord(
            id="job_api_queued",
            account_id=self.account.id,
            username=self.account.username,
            kernel_slug="api-test-stable",
            kernel_id=f"{self.account.username}/api-test-stable",
            title="API restart target",
            notebook_path=str(self.notebook_path),
            staging_path=str(self.tmp / "staging"),
            status=JobStatus.QUEUED,
            remote_version_after="23",
            remote_version_source="push_ack",
            submission_phase="acknowledged",
            auto_download=False,
        )
        self.runner.save_job(job)
        session_controller = FakeSessionController()
        from types import SimpleNamespace
        self.accounts.run_kaggle = lambda account, args, timeout=60: SimpleNamespace(
            returncode=0,
            stdout=(
                f"{account.username}/{job.kernel_slug} has status "
                "\"KernelWorkerStatus.QUEUED\""
            ),
            stderr="",
        )
        self.api.restarter = QueuedJobRestarter(
            self.runner,
            session_controllers={self.account.id: session_controller},
        )

        status, payload = self.api.dispatch("GET", "/api/runs", query_string="status=QUEUED")
        self.assertEqual(status, 200)
        self.assertTrue(payload["jobs"][0]["restart_available"])

        status, payload = self.api.dispatch(
            "POST", f"/api/runs/{job.id}/restart", body_data={"confirm": True}
        )
        self.assertEqual(status, 202, payload)
        self.assertEqual(payload["restart_state"], "cancel_requested")
        self.assertEqual(
            session_controller.cancel_calls,
            [(self.account.username, job.kernel_slug, "23")],
        )

    def test_restart_api_requires_explicit_confirmation(self):
        status, payload = self.api.dispatch(
            "POST", "/api/runs/job_missing/restart", body_data={"confirm": False}
        )
        self.assertEqual(status, 400)
        self.assertIn("confirm", payload["error"])

    def test_preflight_confirm_preserves_options_and_transformed_hash(self):
        status, payload = self.preflight(
            version_label="CIFAR100_seed44_baseline",
            competition_sources=["owner/competition"],
            kernel_sources=["owner/source-kernel"],
            model_sources=["owner/model"],
            params=["epochs=3", "learning_rate=0.001"],
            strip_outputs=True,
            max_runtime_hours="2.5",
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["requires_confirmation"])

        record = self.api.controller.get(payload["confirmation_id"])
        options = record["options"]
        self.assertEqual(options["version_label"], "CIFAR100_seed44_baseline")
        self.assertEqual(options["competition_sources"], ["owner/competition"])
        self.assertEqual(options["kernel_sources"], ["owner/source-kernel"])
        self.assertEqual(options["model_sources"], ["owner/model"])
        self.assertEqual(options["params"], {
            "epochs": 3,
            "learning_rate": 0.001,
        })
        self.assertTrue(options["strip_outputs"])
        self.assertFalse(options["auto_download"])
        self.assertEqual(record["max_runtime"], 9000)

        status, result = self.api.dispatch(
            "POST",
            f"/api/confirmations/{payload['confirmation_id']}/confirm",
            body_data={"token": payload["token"]},
        )
        self.assertEqual(status, 201, result)
        self.assertTrue(result["success"])
        self.assertEqual(len(self.adapter.calls), 1)
        self.assertEqual(self.adapter.calls[0]["max_runtime"], 9000)

        job = self.runner.get_job(result["job"]["id"])
        self.assertEqual(job.params, options["params"])
        self.assertEqual(job.version_label, "CIFAR100_seed44_baseline")
        self.assertTrue(job.strip_outputs)
        self.assertEqual(job.source_mode, SourceMode.LOCAL_WORKSPACE)
        self.assertIsNotNone(job.source_hash)
        self.assertIsNotNone(job.staged_notebook_hash)
        self.assertNotEqual(job.source_hash, job.staged_notebook_hash)

        staged = Path(job.staging_path) / self.notebook_path.name
        self.assertEqual(
            hashlib.sha256(staged.read_bytes()).hexdigest(),
            job.staged_notebook_hash,
        )

    def test_auto_download_is_rejected_until_zip_selection_is_available(self):
        status, payload = self.preflight(auto_download=True)
        self.assertEqual(status, 422, payload)
        self.assertIn("auto_download", payload["error"])
        self.assertEqual(self.api.controller.list(), [])
        self.assertEqual(self.runner.list_jobs(), [])

    def test_local_data_and_chaining_are_rejected_without_side_effects(self):
        for overrides in (
            {"local_data": ["private-data"]},
            {"max_chains": 2},
            {"stop_file": "STOP"},
            {"force": True},
        ):
            with self.subTest(overrides=overrides):
                status, payload = self.preflight(**overrides)
                self.assertEqual(status, 422, payload)
                self.assertEqual(self.api.controller.list(), [])
                self.assertEqual(self.runner.list_jobs(), [])

    def test_invalid_runtime_is_rejected(self):
        for overrides in (
            {"max_runtime_hours": "nan"},
            {"max_runtime_hours": "13"},
            {"max_runtime": 10, "max_runtime_hours": 1},
        ):
            with self.subTest(overrides=overrides):
                status, _ = self.preflight(**overrides)
                self.assertEqual(status, 400)

    def test_invalid_parameter_is_rejected_before_confirmation(self):
        status, payload = self.preflight(params=["not valid=3"])
        self.assertEqual(status, 400, payload)
        self.assertEqual(self.api.controller.list(), [])

    def test_acknowledged_status_reconciliation_preserves_push_ack_version(self):
        status, prepared = self.preflight()
        self.assertEqual(status, 200, prepared)
        status, submitted = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 201, submitted)
        job_id = submitted["job"]["id"]
        job = self.runner.get_job(job_id)
        job.submission_phase = "acknowledged"
        job.remote_version_after = "1"
        job.remote_version_source = "push_ack"
        job.status = JobStatus.UNKNOWN
        job.status_uncertain = True
        job.error_message = "simulated status polling failure"
        self.runner.save_job(job)

        status, resolved = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "acknowledged_status",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": job.remote_version_after,
                "observed_status": JobStatus.QUEUED,
                "note": "Verified the exact push-acknowledged version; Kaggle shows queued.",
            },
        )
        self.assertEqual(status, 200, resolved)
        self.assertEqual(resolved["job"]["status"], JobStatus.QUEUED)
        self.assertEqual(resolved["job"]["remote_version_source"], "push_ack")
        self.assertEqual(resolved["job"]["remote_version_after"], job.remote_version_after)
        self.assertEqual(resolved["confirmation"]["status"], "consumed")
        self.assertFalse(resolved["confirmation"]["outcome_uncertain"])
        self.assertEqual(
            resolved["confirmation"]["last_observed_status"], JobStatus.QUEUED
        )

    def test_submitted_reconciliation_attaches_operator_verified_version(self):
        class UnknownAdapter:
            name = "api-unknown-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                self.runner.save_job(job)
                return job

        self.api.controller.adapter = UnknownAdapter()
        status, prepared = self.preflight()
        self.assertEqual(status, 200, prepared)

        status, uncertain = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 202, uncertain)
        self.assertTrue(uncertain["uncertain"])

        status, unresolved = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200, unresolved)
        self.assertEqual(
            unresolved["confirmations"][0]["confirmation_id"],
            prepared["confirmation_id"],
        )
        self.assertNotIn("token", unresolved["confirmations"][0])

        status, bad = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "yes",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle.",
            },
        )
        self.assertEqual(status, 409, bad)

        status, bad_status = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": "123456",
                "observed_status": ["RUNNING"],
                "note": "Checked the exact kernel version in Kaggle UI.",
            },
        )
        self.assertEqual(status, 409, bad_status)

        status, resolved = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle UI; it is running.",
            },
        )
        self.assertEqual(status, 200, resolved)
        self.assertTrue(resolved["success"])
        self.assertEqual(resolved["job"]["status"], JobStatus.RUNNING)
        self.assertEqual(resolved["job"]["remote_version_after"], "123456")
        self.assertEqual(resolved["job"]["remote_version_source"], "operator_attestation")
        self.assertNotIn("token", resolved["confirmation"])

        status, remaining = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200)
        self.assertEqual(remaining["confirmations"], [])

    def test_submitted_reconciliation_happy_path_api(self):
        class UnknownAdapter:
            name = "api-unknown-test"

            def submit(inner_self, job_id, accelerator, max_runtime):
                job = self.runner.get_job(job_id)
                job.status = JobStatus.UNKNOWN
                job.status_uncertain = True
                job.submission_phase = "outcome_unknown"
                self.runner.save_job(job)
                return job

        self.api.controller.adapter = UnknownAdapter()
        status, prepared = self.preflight()
        self.assertEqual(status, 200, prepared)

        status, uncertain = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 202, uncertain)
        self.assertTrue(uncertain["uncertain"])

        status, unresolved = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200, unresolved)
        self.assertEqual(
            unresolved["confirmations"][0]["confirmation_id"],
            prepared["confirmation_id"],
        )
        self.assertNotIn("token", unresolved["confirmations"][0])

        status, bad = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "yes",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle.",
            },
        )
        self.assertEqual(status, 409, bad)

        status, resolved = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/reconcile",
            body_data={
                "resolution": "submitted",
                "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
                "remote_version_id": "123456",
                "observed_status": JobStatus.RUNNING,
                "note": "Checked the exact kernel version in Kaggle UI; it is running.",
            },
        )
        self.assertEqual(status, 200, resolved)
        self.assertTrue(resolved["success"])
        self.assertEqual(resolved["job"]["status"], JobStatus.RUNNING)
        self.assertEqual(resolved["job"]["remote_version_after"], "123456")
        self.assertEqual(resolved["job"]["remote_version_source"], "operator_attestation")
        self.assertNotIn("token", resolved["confirmation"])

        status, remaining = self.api.dispatch(
            "GET", "/api/confirmations/recovery-required"
        )
        self.assertEqual(status, 200)
        self.assertEqual(remaining["confirmations"], [])

    def test_api_dispatcher_injects_mcp_output_and_status_providers(self):
        output_adapter = object()
        status_provider = object()
        api = ApiDispatcher(
            account_manager=self.accounts,
            notebook_manager=self.notebook_manager,
            runner=self.runner,
            storage=self.storage,
            output_adapter=output_adapter,
            status_provider=status_provider,
        )
        self.assertIs(api.output_manager.adapter, output_adapter)
        self.assertIs(api.monitor.status_provider, status_provider)

    def test_bulk_download_route_requires_explicit_file_selection(self):
        status, payload = self.api.dispatch("POST", "/api/runs/job_1/download")
        self.assertEqual(status, 400, payload)
        self.assertIn("files", payload["error"])

    def test_outputs_route_requires_exact_version_and_uses_injected_adapter(self):
        job = JobRecord(
            id="job_m22", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test", kernel_id="api-test-user/api-test",
            title="M22 test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def __init__(inner_self):
                inner_self.calls = []

            def list_outputs(inner_self, selected_job, version):
                inner_self.calls.append((selected_job.id, version))
                from kaggle_fleet.output_manager import RemoteOutput
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                import zipfile
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        adapter = FakeOutputAdapter()
        self.api.output_manager.adapter = adapter
        status, listing = self.api.dispatch("GET", f"/api/runs/{job.id}/outputs")
        self.assertEqual(status, 200, listing)
        self.assertEqual(listing["remote_version"], "7")
        self.assertEqual(listing["zip_files"], ["metrics.zip"])
        self.assertEqual(adapter.calls, [(job.id, "7")])

    def test_monitor_route_uses_injected_status_provider(self):
        job = JobRecord(
            id="job_monitor", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test", kernel_id="api-test-user/api-test",
            title="Monitor test", notebook_path="", staging_path="",
            status=JobStatus.RUNNING, remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeStatusProvider:
            def check_status(inner_self, job_id):
                selected = self.runner.get_job(job_id)
                selected.status = JobStatus.COMPLETE
                selected.status_uncertain = False
                return selected

        self.api.monitor.status_provider = FakeStatusProvider()
        status, payload = self.api.dispatch("GET", f"/api/runs/{job.id}/monitor")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["snapshot"]["status"], JobStatus.COMPLETE)
        self.assertTrue(payload["snapshot"]["version_pinned"])

    def test_download_zip_route_uses_selected_adapter(self):
        import zipfile
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_zip", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test", kernel_id="api-test-user/api-test",
            title="ZIP test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def list_outputs(inner_self, selected_job, version):
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        self.api.output_manager.adapter = FakeOutputAdapter()
        destination = self.runner.outputs_dir / "zip-destination"
        destination.mkdir(parents=True)
        status, payload = self.api.dispatch(
            "POST",
            f"/api/runs/{job.id}/download-zip",
            body_data={"zip": "metrics.zip", "destination": str(destination), "version": "7"},
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue((destination / "metrics.zip").is_file())
        self.assertEqual(payload["record"]["remote_version"], "7")

    def test_download_zip_route_uses_safe_per_job_directory_when_destination_omitted(self):
        import zipfile
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_zip_default", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test-default-dir", kernel_id="api-test-user/api-test-default-dir",
            title="ZIP default destination test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="11",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def list_outputs(inner_self, selected_job, version):
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        self.api.output_manager.adapter = FakeOutputAdapter()
        status, listing = self.api.dispatch("GET", f"/api/runs/{job.id}/outputs")
        self.assertEqual(status, 200, listing)
        expected_dir = self.runner.outputs_dir / job.kernel_slug
        self.assertEqual(Path(listing["destination_directory"]), expected_dir)

        status, payload = self.api.dispatch(
            "POST",
            f"/api/runs/{job.id}/download-zip",
            body_data={"zip": "metrics.zip", "version": "11"},
        )
        self.assertEqual(status, 200, payload)
        self.assertTrue((expected_dir / "metrics.zip").is_file())
        self.assertEqual(payload["record"]["remote_version"], "11")
        self.assertEqual(
            Path(payload["record"]["local_file_path"]),
            expected_dir / "metrics.zip",
        )

    def test_download_multiple_zips_route_uses_selected_version_and_destination(self):
        import zipfile
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_zip_multi", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test-multi", kernel_id="api-test-user/api-test-multi",
            title="Multi ZIP test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="17",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def __init__(inner_self):
                inner_self.list_calls = []
                inner_self.download_calls = []

            def list_outputs(inner_self, selected_job, version):
                inner_self.list_calls.append((selected_job.id, version))
                return [RemoteOutput("metrics.zip", 128), RemoteOutput("plots.zip", 256),
                        RemoteOutput("weights.pt", 512)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                inner_self.download_calls.append((selected_job.id, version, remote_name))
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr(f"{remote_name}.json", "{}")
                return destination

        adapter = FakeOutputAdapter()
        self.api.output_manager.adapter = adapter
        destination = self.runner.outputs_dir / "multi-zip-destination"
        destination.mkdir(parents=True)
        status, payload = self.api.dispatch(
            "POST",
            f"/api/runs/{job.id}/download-zip",
            body_data={
                "zips": ["metrics.zip", "plots.zip"],
                "destination": str(destination),
                "version": "17",
            },
        )

        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["downloaded_files"], ["metrics.zip", "plots.zip"])
        self.assertEqual(adapter.list_calls, [(job.id, "17")])
        self.assertEqual(adapter.download_calls, [
            (job.id, "17", "metrics.zip"),
            (job.id, "17", "plots.zip"),
        ])
        self.assertTrue(zipfile.is_zipfile(destination / "metrics.zip"))
        self.assertTrue(zipfile.is_zipfile(destination / "plots.zip"))
        self.assertFalse((destination / "weights.pt").exists())

    def test_download_multiple_zips_route_rejects_unlisted_file(self):
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_zip_multi_invalid", account_id=self.account.id, username="api-test-user",
            kernel_slug="api-test-multi-invalid", kernel_id="api-test-user/api-test-multi-invalid",
            title="Multi ZIP invalid test", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, remote_version_after="18",
            remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def __init__(inner_self):
                inner_self.download_calls = []

            def list_outputs(inner_self, selected_job, version):
                return [RemoteOutput("metrics.zip", 128)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                inner_self.download_calls.append(remote_name)
                return destination

        adapter = FakeOutputAdapter()
        self.api.output_manager.adapter = adapter
        destination = self.runner.outputs_dir / "multi-zip-invalid-destination"
        destination.mkdir(parents=True)
        status, payload = self.api.dispatch(
            "POST",
            f"/api/runs/{job.id}/download-zip",
            body_data={
                "zips": ["metrics.zip", "not-listed.zip"],
                "destination": str(destination),
                "version": "18",
            },
        )

        self.assertEqual(status, 400, payload)
        self.assertIn("not in the selected Kaggle version", payload["error"])
        self.assertEqual(adapter.download_calls, [])
        self.assertFalse(list(destination.iterdir()))

    def test_api_download_rejects_destination_outside_outputs_root(self):
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_download_outside_root", account_id=self.account.id,
            username="api-test-user", kernel_slug="api-test-outside",
            kernel_id="api-test-user/api-test-outside", title="Outside root",
            notebook_path="", staging_path="", status=JobStatus.COMPLETE,
            remote_version_after="19", remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class NoTransferAdapter:
            called = False

            def list_outputs(inner_self, selected_job, version):
                inner_self.called = True
                return [RemoteOutput("metrics.zip", 10)]

        adapter = NoTransferAdapter()
        self.api.output_manager.adapter = adapter
        outside = self.tmp / "outside-output-root"
        outside.mkdir()

        code, data = self.api.dispatch(
            "POST", f"/api/runs/{job.id}/download-zip",
            body_data={"zip": "metrics.zip", "destination": str(outside), "version": "19"},
        )
        self.assertEqual(code, 400)
        self.assertIn("inside KaggleFleet outputs_dir", data["error"])
        self.assertFalse(adapter.called, "reject the path before contacting Kaggle")
        self.assertEqual(list(outside.iterdir()), [])

        code, data = self.api.dispatch(
            "POST", f"/api/runs/{job.id}/download",
            body_data={"files": ["metrics.zip"], "destination": str(outside), "version": "19"},
        )
        self.assertEqual(code, 400)
        self.assertIn("inside KaggleFleet outputs_dir", data["error"])

    def test_api_download_accepts_relative_destination_under_outputs_root(self):
        import zipfile
        from kaggle_fleet.output_manager import RemoteOutput

        job = JobRecord(
            id="job_download_relative", account_id=self.account.id,
            username="api-test-user", kernel_slug="api-test-relative",
            kernel_id="api-test-user/api-test-relative", title="Relative destination",
            notebook_path="", staging_path="", status=JobStatus.COMPLETE,
            remote_version_after="20", remote_version_source="push_ack",
        )
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def list_outputs(inner_self, selected_job, version):
                return [RemoteOutput("metrics.zip", 32)]

            def download_output_zip(inner_self, selected_job, version, remote_name, destination):
                with zipfile.ZipFile(destination, "w") as archive:
                    archive.writestr("metrics.json", "{}")
                return destination

        self.api.output_manager.adapter = FakeOutputAdapter()
        relative = "relative-downloads/seed-20"
        expected = self.runner.outputs_dir / relative
        code, payload = self.api.dispatch(
            "POST", f"/api/runs/{job.id}/download-zip",
            body_data={"zip": "metrics.zip", "destination": relative, "version": "20"},
        )
        self.assertEqual(code, 200, payload)
        self.assertTrue((expected / "metrics.zip").is_file())
        self.assertEqual(Path(payload["record"]["destination_directory"]), expected)

    def test_api_download_rejects_symlinked_destination(self):
        job = JobRecord(
            id="job_download_symlink", account_id=self.account.id,
            username="api-test-user", kernel_slug="api-test-symlink",
            kernel_id="api-test-user/api-test-symlink", title="Symlink destination",
            notebook_path="", staging_path="", status=JobStatus.COMPLETE,
            remote_version_after="21", remote_version_source="push_ack",
        )
        self.runner.save_job(job)
        outside = self.tmp / "symlink-outside"
        outside.mkdir()
        link = self.runner.outputs_dir / "symlink-download"
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("directory symlinks are unavailable in this environment")

        code, data = self.api.dispatch(
            "POST", f"/api/runs/{job.id}/download",
            body_data={"files": ["metrics.json"], "destination": str(link), "version": "21"},
        )
        self.assertEqual(code, 400)
        self.assertIn("symbolic link", data["error"].lower())

    def test_jobs_api_filters_by_account_and_status(self):
        running = JobRecord(
            id="job_filter_running", account_id=self.account.id, username=self.account.username,
            kernel_slug="filter-running", kernel_id=f"{self.account.username}/filter-running",
            title="running-filter", notebook_path="", staging_path="",
            status=JobStatus.RUNNING, accelerator="NvidiaTeslaT4", enable_gpu=True,
        )
        complete = JobRecord(
            id="job_filter_complete", account_id=self.account.id, username=self.account.username,
            kernel_slug="filter-complete", kernel_id=f"{self.account.username}/filter-complete",
            title="complete-filter", notebook_path="", staging_path="",
            status=JobStatus.COMPLETE, accelerator="NvidiaTeslaT4", enable_gpu=True,
        )
        error = JobRecord(
            id="job_filter_error", account_id=self.account.id, username=self.account.username,
            kernel_slug="filter-error", kernel_id=f"{self.account.username}/filter-error",
            title="error-filter", notebook_path="", staging_path="",
            status=JobStatus.ERROR, accelerator="NvidiaTeslaT4", enable_gpu=True,
        )
        for job in (running, complete, error):
            self.runner.save_job(job)

        status, payload = self.api.dispatch(
            "GET",
            "/api/runs",
            query_string=f"account={self.account.id}&status=RUNNING",
        )

        self.assertEqual(status, 200, payload)
        self.assertEqual([job["id"] for job in payload["jobs"]], [running.id])
        self.assertEqual(payload["total"], 1)
        self.assertEqual(payload["counts"]["RUNNING"], 1)

    def test_legacy_direct_run_endpoint_remains_disabled(self):
        status, payload = self.api.dispatch(
            "POST",
            "/api/runs",
            body_data={"notebook": self.entry.notebook_id},
        )
        self.assertEqual(status, 410, payload)
        self.assertTrue(payload["requires_confirmation"])
        self.assertEqual(self.runner.list_jobs(), [])


if __name__ == "__main__":
    unittest.main()
