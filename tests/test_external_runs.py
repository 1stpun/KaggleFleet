"""Discovery and safe monitoring for runs started directly on Kaggle.com."""

from __future__ import annotations

from datetime import datetime, timedelta, UTC
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from kaggle_fleet.external_runs import (
    ExternalRunDiscovery,
    list_owned_kernels,
    normalize_last_run_time,
    parse_kernel_list_csv,
)
from kaggle_fleet.models import JobRecord, JobStatus
from kaggle_fleet.kaggle_runner import ExternalRunSupersededError
from kaggle_fleet.monitor import AccountRoutedStatusProvider
from kaggle_fleet.output_manager import AccountRoutedOutputAdapter

from tests.test_phase1 import Phase1Base


def _csv(ref: str, run_time: str, title: str = "External run") -> str:
    return (
        "ref,title,author,lastRunTime,language,kernelType\n"
        f'"{ref}","{title}","alice","{run_time}","python","notebook"\n'
    )


def _run_time(minutes_ago: int = 0) -> str:
    return (datetime.now(UTC) - timedelta(minutes=minutes_ago)).isoformat(
        timespec="seconds"
    )


def _timestamp_for_test(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class TestExternalRunParsing:
    def test_parse_csv_with_cli_banner_and_normalize_timezone(self):
        raw = (
            "Kaggle kernels list\n"
            "ref,title,author,lastRunTime,language,kernelType\n"
            '"alice/demo","My, Notebook","alice","2026-12-03T10:00:00Z",'
            '"python","notebook"\n'
        )
        rows = parse_kernel_list_csv(raw)
        assert len(rows) == 1
        assert rows[0]["ref"] == "alice/demo"
        assert rows[0]["title"] == "My, Notebook"
        assert rows[0]["last_run_time"] == "2026-12-03T10:00:00+00:00"

    def test_parse_rejects_missing_identity_columns_and_unsafe_refs(self):
        try:
            parse_kernel_list_csv("ref,title\nalice/demo,Demo\n")
        except ValueError as exc:
            assert "lastRunTime" in str(exc)
        else:  # pragma: no cover - assertion guard
            raise AssertionError("missing lastRunTime must be rejected")

        rows = parse_kernel_list_csv(
            "ref,title,lastRunTime\n"
            "../alice/demo,Unsafe,2026-12-03T10:00:00Z\n"
        )
        assert rows == []

    def test_normalize_last_run_time_rejects_unusable_values(self):
        assert normalize_last_run_time(None) is None
        assert normalize_last_run_time("not a timestamp") is None

    def test_empty_kernel_listing_is_a_valid_empty_result(self):
        assert parse_kernel_list_csv("") == []
        assert parse_kernel_list_csv("\n  \n") == []

    def test_list_owned_kernels_rejects_page_size_above_kaggle_api_limit(self):
        account = SimpleNamespace(username="alice")

        class Manager:
            @staticmethod
            def run_kaggle(*_args, **_kwargs):
                raise AssertionError("CLI must not be called for invalid page size")

        try:
            list_owned_kernels(Manager(), account, page_size=101)
        except ValueError as exc:
            assert "1 and 100" in str(exc)
        else:
            raise AssertionError("page_size above Kaggle's 100-row cap must be rejected")

    def test_list_owned_kernels_paginates_past_first_page(self):
        account = SimpleNamespace(username="alice")
        calls = []
        first = (
            "ref,title,author,lastRunTime\n"
            f'"alice/one","One","alice","{_run_time()}"\n'
            f'"alice/two","Two","alice","{_run_time(minutes_ago=1)}"\n'
        )
        second = _csv("alice/three", _run_time(minutes_ago=2))

        class Manager:
            @staticmethod
            def run_kaggle(_account, args, timeout=90):
                calls.append((list(args), timeout))
                page = args[args.index("--page") + 1]
                raw = {"1": first, "2": second}.get(page, "ref,title,lastRunTime\n")
                return SimpleNamespace(returncode=0, stdout=raw, stderr="")

        rows = list_owned_kernels(Manager(), account, page_size=2)

        assert {row["ref"] for row in rows} == {
            "alice/one", "alice/two", "alice/three"
        }
        assert [args[0][args[0].index("--page") + 1] for args in calls] == ["1", "2"]

    def test_list_owned_kernels_uses_full_100_row_pages_before_advancing(self):
        account = SimpleNamespace(username="alice")
        calls = []
        header = "ref,title,author,lastRunTime\n"
        first_rows = "".join(
            f'"alice/kernel-{index}","Kernel {index}","alice","{_run_time(minutes_ago=index)}"\n'
            for index in range(100)
        )
        first = header + first_rows
        second = _csv("alice/kernel-100", _run_time(minutes_ago=100))

        class Manager:
            @staticmethod
            def run_kaggle(_account, args, timeout=90):
                calls.append(list(args))
                page = args[args.index("--page") + 1]
                raw = {"1": first, "2": second}.get(page, header)
                return SimpleNamespace(returncode=0, stdout=raw, stderr="")

        rows = list_owned_kernels(Manager(), account, page_size=100)

        assert len(rows) == 101
        assert rows[-1]["ref"] == "alice/kernel-100"
        assert [args[args.index("--page") + 1] for args in calls] == ["1", "2"]
        assert all(args[args.index("--page-size") + 1] == "100" for args in calls)


class TestExternalRunDiscovery(Phase1Base):
    def _mock_cli(self, csv_by_username, statuses=None):
        statuses = statuses or {}
        calls = []

        def run_kaggle(account, args, timeout=60):
            calls.append((account.username, list(args)))
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=csv_by_username.get(account.username, "ref,title,lastRunTime\n"),
                    stderr="",
                )
            if args[:2] == ["kernels", "status"]:
                state = statuses.get(args[2], "RUNNING")
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.{state}"',
                    stderr="",
                )
            raise AssertionError(f"unexpected Kaggle CLI call: {args!r}")

        return patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle), calls

    def test_internal_fleet_run_is_not_duplicated_but_later_external_run_is_detected(self):
        internal_run_time = _run_time(minutes_ago=15)
        internal = JobRecord(
            id="internal_demo_run",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.COMPLETE,
            submitted_at=internal_run_time,
            started_at=internal_run_time,
            completed_at=_run_time(minutes_ago=14),
            submission_phase="acknowledged",
            remote_version_after="7",
            remote_version_source="push_ack",
        )
        self.runner.save_job(internal)

        direct_run_time = _run_time()
        listing = {"alice": _csv("alice/demo", internal_run_time)}
        patcher, _ = self._mock_cli(listing, statuses={"alice/demo": "COMPLETE"})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            first = discovery.scan(force=True)
            listing["alice"] = _csv("alice/demo", direct_run_time)
            second = discovery.scan(force=True)

        self.assertEqual(first["imported"], 0)
        self.assertEqual(second["imported"], 1)
        jobs = self.runner.list_jobs(account_id=self.alice.id, limit=100)
        self.assertEqual(
            len([job for job in jobs if job.kernel_id == "alice/demo" and job.run_origin == "kagglefleet"]),
            1,
        )
        external = [job for job in jobs if job.kernel_id == "alice/demo" and job.run_origin == "external"]
        self.assertEqual(len(external), 1)
        self.assertEqual(external[0].external_run_key, normalize_last_run_time(direct_run_time))

    def test_delayed_start_inside_completed_fleet_lifecycle_is_not_external(self):
        submitted = _run_time(minutes_ago=12 * 60)
        started = _run_time(minutes_ago=8 * 60)
        completed = _run_time(minutes_ago=2 * 60)
        internal = JobRecord(
            id="internal_delayed_start",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.COMPLETE,
            push_invoked_at=submitted,
            submitted_at=submitted,
            completed_at=completed,
            submission_phase="acknowledged",
            remote_version_after="1",
            remote_version_source="push_ack",
        )

        # The run starts hours after push, but before Fleet observes completion.
        self.assertGreater(
            abs(_timestamp_for_test(started) - _timestamp_for_test(submitted)),
            timedelta(minutes=5),
        )
        self.assertIs(
            ExternalRunDiscovery._internal_run_match_state(
                self.alice.id, "alice/demo", started, [internal]
            ),
            True,
        )

    def test_run_after_internal_completion_remains_a_new_external_execution(self):
        submitted = _run_time(minutes_ago=12 * 60)
        completed = _run_time(minutes_ago=8 * 60)
        external_start = _run_time(minutes_ago=2 * 60)
        internal = JobRecord(
            id="internal_completed_before_external",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.COMPLETE,
            push_invoked_at=submitted,
            submitted_at=submitted,
            completed_at=completed,
            submission_phase="acknowledged",
            remote_version_after="1",
            remote_version_source="push_ack",
        )

        self.assertIs(
            ExternalRunDiscovery._internal_run_match_state(
                self.alice.id, "alice/demo", external_start, [internal]
            ),
            False,
        )

    def test_active_internal_job_defers_latest_run_until_terminal_boundary_is_known(self):
        submitted = _run_time(minutes_ago=12 * 60)
        run_time = _run_time(minutes_ago=8 * 60)
        internal = JobRecord(
            id="internal_active_delayed_start",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.RUNNING,
            push_invoked_at=submitted,
            submitted_at=submitted,
            submission_phase="acknowledged",
            remote_version_after="1",
            remote_version_source="push_ack",
        )
        self.runner.save_job(internal)
        patcher, _ = self._mock_cli({"alice": _csv("alice/demo", run_time)})
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            first = discovery.scan(force=True)

        self.assertEqual(first["imported"], 0)
        self.assertEqual(first["deferred_internal_candidates"], 1)
        self.assertFalse(
            [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]
        )
        state = self.storage.load_document("external_discovery.json", dict)
        self.assertEqual(
            state["pending_internal_runs"][self.alice.id][0]["last_run_time"],
            normalize_last_run_time(run_time),
        )

        # Once Fleet observes completion, the timestamp falls inside the
        # push-to-completion interval and is checkpointed as the internal run.
        internal.status = JobStatus.COMPLETE
        internal.completed_at = _run_time(minutes_ago=1)
        self.runner.save_job(internal)
        with patcher:
            second = discovery.scan(force=True)

        self.assertEqual(second["imported"], 0)
        self.assertFalse(
            [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]
        )
        state = self.storage.load_document("external_discovery.json", dict)
        self.assertEqual(
            state["accounts"][self.alice.id]["alice/demo"],
            normalize_last_run_time(run_time),
        )
        self.assertNotIn(self.alice.id, state.get("pending_internal_runs", {}))

    def test_deferred_candidate_is_imported_if_it_started_after_internal_completion(self):
        submitted = _run_time(minutes_ago=12 * 60)
        run_time = _run_time(minutes_ago=8 * 60)
        internal = JobRecord(
            id="internal_job_terminal_before_candidate",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.RUNNING,
            push_invoked_at=submitted,
            submitted_at=submitted,
            submission_phase="acknowledged",
            remote_version_after="1",
            remote_version_source="push_ack",
        )
        self.runner.save_job(internal)
        patcher, _ = self._mock_cli({"alice": _csv("alice/demo", run_time)})
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            first = discovery.scan(force=True)
        self.assertEqual(first["deferred_internal_candidates"], 1)

        # Fleet's terminal boundary is earlier than this run timestamp, so it
        # resolves to an independent same-kernel execution and must be imported.
        internal.status = JobStatus.COMPLETE
        internal.completed_at = _run_time(minutes_ago=9 * 60)
        self.runner.save_job(internal)
        with patcher:
            second = discovery.scan(force=True)

        self.assertEqual(second["imported"], 1)
        external = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external"
        ]
        self.assertEqual(len(external), 1)
        self.assertEqual(external[0].external_run_key, normalize_last_run_time(run_time))

    def test_worker_passes_account_scoped_metadata_clients_to_external_discovery(self):
        from kaggle_fleet.worker import FleetWorker

        client = object()
        worker = FleetWorker(
            self.runner,
            discover_external_runs=True,
            session_controllers={self.alice.id: client},
            reload_notifier=False,
            watchdog=False,
        )
        self.assertIs(worker.external_discovery.metadata_clients[self.alice.id], client)

    def test_external_import_reads_gpu_metadata_from_matching_account_client(self):
        run_time = _run_time()
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "current_version_number": 1,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "machine_shape": "NvidiaTeslaT4",
                    "last_run_time": normalize_last_run_time(run_time),
                },
            )
        )
        discovery = ExternalRunDiscovery(
            self.runner, metadata_clients={self.alice.id: metadata_client}
        )
        row = {
            "ref": "alice/demo",
            "title": "Demo",
            "last_run_time": normalize_last_run_time(run_time),
        }

        self.assertTrue(
            discovery._import_run(
                self.alice, "alice", "demo", row, JobStatus.RUNNING
            )
        )
        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external"
        ]
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0].accelerator, "NvidiaTeslaT4")
        self.assertTrue(imported[0].enable_gpu)

    def test_external_import_does_not_apply_hardware_from_a_different_latest_run(self):
        imported_run_time = _run_time(minutes_ago=10)
        metadata_run_time = _run_time(minutes_ago=1)
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "current_version_number": 2,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "machine_shape": "NvidiaTeslaT4",
                    "last_run_time": normalize_last_run_time(metadata_run_time),
                },
            )
        )
        discovery = ExternalRunDiscovery(
            self.runner, metadata_clients={self.alice.id: metadata_client}
        )
        row = {
            "ref": "alice/demo",
            "title": "Demo old run",
            "last_run_time": normalize_last_run_time(imported_run_time),
        }

        self.assertTrue(
            discovery._import_run(
                self.alice, "alice", "demo", row, JobStatus.RUNNING
            )
        )
        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external"
        ][0]
        self.assertEqual(imported.accelerator, "Unknown")
        self.assertFalse(imported.enable_gpu)
        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(
            usage["active_accelerator_jobs"],
            0,
            "unknown hardware must not be presented as a confirmed accelerator session",
        )
        self.assertEqual(usage["active_unknown_hardware_jobs"], 1)

    def test_hardware_metadata_does_not_infer_cpu_from_nvidia_shape_without_gpu_flag(self):
        run_time = _run_time()
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "machine_shape": "NvidiaTeslaT4",
                    "last_run_time": normalize_last_run_time(run_time),
                },
            )
        )
        accelerator, enable_gpu = ExternalRunDiscovery._external_hardware_metadata(
            self.alice.id, "alice", "demo", {self.alice.id: metadata_client},
            "alice/demo", normalize_last_run_time(run_time),
        )
        self.assertEqual(accelerator, "Unknown")
        self.assertFalse(enable_gpu)

    def test_hardware_metadata_does_not_infer_cpu_from_gpu_false_alone(self):
        run_time = _run_time()
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "enable_gpu": False,
                    "machine_shape": "NvidiaTeslaT4",
                    "last_run_time": normalize_last_run_time(run_time),
                },
            )
        )
        accelerator, enable_gpu = ExternalRunDiscovery._external_hardware_metadata(
            self.alice.id, "alice", "demo", {self.alice.id: metadata_client},
            "alice/demo", normalize_last_run_time(run_time),
        )
        self.assertEqual(accelerator, "Unknown")
        self.assertFalse(enable_gpu)

    def test_hardware_metadata_flags_conflict_resolves_to_unknown(self):
        run_time = _run_time()
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "enable_gpu": True,
                    "enable_tpu": True,
                    "machine_shape": "NvidiaTeslaT4",
                    "last_run_time": normalize_last_run_time(run_time),
                },
            )
        )
        accelerator, enable_gpu = ExternalRunDiscovery._external_hardware_metadata(
            self.alice.id, "alice", "demo", {self.alice.id: metadata_client},
            "alice/demo", normalize_last_run_time(run_time),
        )
        self.assertEqual(accelerator, "Unknown")
        self.assertFalse(enable_gpu)

    def test_hardware_metadata_confirms_cpu_only_with_explicit_flags(self):
        run_time = _run_time()
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "enable_gpu": False,
                    "enable_tpu": False,
                    "machine_shape": "CPU",
                    "last_run_time": normalize_last_run_time(run_time),
                },
            )
        )
        accelerator, enable_gpu = ExternalRunDiscovery._external_hardware_metadata(
            self.alice.id, "alice", "demo", {self.alice.id: metadata_client},
            "alice/demo", normalize_last_run_time(run_time),
        )
        self.assertEqual(accelerator, "CPU")
        self.assertFalse(enable_gpu)

    def test_external_import_requires_metadata_run_timestamp(self):
        run_time = _run_time()
        metadata_client = SimpleNamespace(
            get_notebook_info=lambda owner, slug: SimpleNamespace(
                owner=owner,
                slug=slug,
                ref=f"{owner}/{slug}",
                metadata={
                    "current_version_number": 1,
                    "enable_gpu": False,
                    "enable_tpu": False,
                    "machine_shape": "CPU",
                    # No last_run_time: this cannot be tied to the CLI row.
                },
            )
        )
        discovery = ExternalRunDiscovery(
            self.runner, metadata_clients={self.alice.id: metadata_client}
        )
        row = {
            "ref": "alice/demo",
            "title": "Demo",
            "last_run_time": normalize_last_run_time(run_time),
        }

        self.assertTrue(
            discovery._import_run(
                self.alice, "alice", "demo", row, JobStatus.RUNNING
            )
        )
        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external"
        ][0]
        self.assertEqual(imported.accelerator, "Unknown")
        self.assertFalse(imported.enable_gpu)

    def test_acknowledged_old_version_status_uses_exact_cli_version_selector(self):
        old = JobRecord(
            id="internal_old_version",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Old version",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo-old",
            status=JobStatus.RUNNING,
            submission_phase="acknowledged",
            remote_version_after="7",
            remote_version_source="push_ack",
            submitted_at=_run_time(minutes_ago=20),
            started_at=_run_time(minutes_ago=19),
            runtime_seconds=120.0,
        )
        newer = JobRecord(
            id="internal_new_version",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="New version",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo-new",
            status=JobStatus.RUNNING,
            submission_phase="acknowledged",
            remote_version_after="8",
            remote_version_source="push_ack",
            submitted_at=_run_time(minutes_ago=5),
            started_at=_run_time(minutes_ago=4),
        )
        self.runner.save_job(old)
        self.runner.save_job(newer)
        calls = []

        def run_kaggle(_account, args, timeout=30):
            calls.append(list(args))
            return SimpleNamespace(
                returncode=0,
                stdout=f'{args[2]} has status "KernelWorkerStatus.COMPLETE"',
                stderr="",
            )

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            updated = self.runner.check_status(old.id)

        self.assertEqual(calls, [["kernels", "status", "alice/demo/7"]])
        self.assertEqual(updated.status, JobStatus.COMPLETE)
        self.assertEqual(updated.status_observed_source, "kaggle_cli_pinned")
        self.assertEqual(updated.status_observed_version, "7")
        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(usage["active_accelerator_jobs"], 1)
        self.assertEqual(self.runner.get_job(newer.id).status, JobStatus.RUNNING)

    def test_operator_attested_version_status_uses_exact_cli_version_selector(self):
        job = JobRecord(
            id="internal_attested_version",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Manually reconciled version",
            notebook_path="demo.ipynb",
            staging_path="/tmp/demo",
            status=JobStatus.QUEUED,
            submission_phase="acknowledged",
            remote_version_after="7",
            remote_version_source="operator_attestation",
            submitted_at=_run_time(minutes_ago=10),
            runtime_seconds=0.0,
        )
        self.runner.save_job(job)
        calls = []

        def run_kaggle(_account, args, timeout=30):
            calls.append(list(args))
            return SimpleNamespace(
                returncode=0,
                stdout=f'{args[2]} has status "KernelWorkerStatus.RUNNING"',
                stderr="",
            )

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            updated = self.runner.check_status(job.id)

        self.assertEqual(calls, [["kernels", "status", "alice/demo/7"]])
        self.assertEqual(updated.status, JobStatus.RUNNING)
        self.assertEqual(updated.status_observed_source, "kaggle_cli_pinned")
        self.assertEqual(updated.status_observed_version, "7")

    def test_first_scan_imports_recent_active_run_and_sends_detection_and_status(self):
        run_time = _run_time()
        patcher, calls = self._mock_cli({"alice": _csv("alice/demo", run_time)})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)
            repeated = discovery.scan(force=True)

        self.assertEqual(summary["imported"], 1)
        self.assertEqual(summary["bootstrap_imported"], 1)
        self.assertEqual(repeated["imported"], 0)
        jobs = [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].kernel_id, "alice/demo")
        self.assertEqual(jobs[0].status, JobStatus.RUNNING)
        self.assertEqual(jobs[0].external_run_key, normalize_last_run_time(run_time))
        self.assertFalse(jobs[0].auto_download)
        event_types = [
            call.args[0].event_type for call in self.runner.notifier.send.call_args_list
        ]
        self.assertEqual(event_types.count("EXTERNAL_RUN_DETECTED"), 1)
        self.assertEqual(event_types.count("RUNNING"), 1)
        self.assertTrue(any(args[0:2] == ["kernels", "list"] for _, args in calls))

    def test_later_timestamp_creates_one_new_external_run(self):
        old_time = _run_time(minutes_ago=13 * 60)
        new_time = _run_time()
        replies = iter([
            _csv("alice/demo", old_time),
            _csv("alice/demo", new_time),
            _csv("alice/demo", new_time),
        ])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(replies), stderr="")
            raise AssertionError("an established kernel must not be status-queried on bootstrap")

        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            first = discovery.scan(force=True)
            second = discovery.scan(force=True)
            third = discovery.scan(force=True)

        self.assertEqual(first["imported"], 0)  # old history is only checkpointed
        self.assertEqual(second["imported"], 1)
        self.assertEqual(third["imported"], 0)
        external_jobs = [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]
        self.assertEqual(len(external_jobs), 1)
        self.assertEqual(external_jobs[0].status, JobStatus.SUBMITTED)
        self.assertEqual(external_jobs[0].external_run_key, normalize_last_run_time(new_time))

    def test_new_kernel_run_older_than_bootstrap_window_is_recovered_since_checkpoint(self):
        prior_scan = _run_time(minutes_ago=36 * 60)
        previous_run = _run_time(minutes_ago=48 * 60)
        offline_run = _run_time(minutes_ago=24 * 60)
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "_last_successful_scan_at": prior_scan,
                    "alice/previous": previous_run,
                },
            },
        })
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'"alice/previous","Previous","alice","{previous_run}","python","notebook"\n'
            f'"alice/new-offline-run","New","alice","{offline_run}","python","notebook"\n'
        )
        patcher, _ = self._mock_cli({"alice": listing})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)

        recovered = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external" and job.kernel_id == "alice/new-offline-run"
        ]
        self.assertEqual(summary["recovered_since_last_scan"], 1)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].status, JobStatus.SUBMITTED)
        self.assertEqual(recovered[0].external_run_key, normalize_last_run_time(offline_run))

    def test_legacy_checkpoint_recovers_kernel_older_than_bootstrap_window(self):
        previous_run = _run_time(minutes_ago=40 * 60)
        offline_run = _run_time(minutes_ago=13 * 60)
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "alice/previous": previous_run,
                },
            },
        })
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'"alice/previous","Previous","alice","{previous_run}","python","notebook"\n'
            f'"alice/new-offline-run","New","alice","{offline_run}","python","notebook"\n'
        )
        patcher, _ = self._mock_cli({"alice": listing})
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)

        recovered = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external" and job.kernel_id == "alice/new-offline-run"
        ]
        self.assertEqual(summary["recovered_since_last_scan"], 1)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].external_run_key, normalize_last_run_time(offline_run))

    def test_pending_bootstrap_candidate_does_not_expire_during_offline_gap(self):
        old_candidate = _run_time(minutes_ago=13 * 60)
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "_last_successful_scan_at": _run_time(minutes_ago=14 * 60),
                    "alice/demo": old_candidate,
                },
            },
            "pending_bootstrap": {
                self.alice.id: [{
                    "ref": "alice/demo",
                    "last_run_time": old_candidate,
                    "title": "Demo",
                }],
            },
        })
        patcher, calls = self._mock_cli(
            {"alice": _csv("alice/demo", old_candidate)},
            statuses={"alice/demo": "COMPLETE"},
        )
        self.runner.notifier = MagicMock()
        discovery = ExternalRunDiscovery(self.runner)

        with patcher:
            summary = discovery.scan(force=True)

        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external" and job.kernel_id == "alice/demo"
        ]
        self.assertEqual(summary["bootstrap_imported"], 1)
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0].status, JobStatus.COMPLETE)
        self.assertTrue(any(args[:2] == ["kernels", "status"] for _, args in calls))

    def test_unresolved_bootstrap_candidate_does_not_starve_later_candidates(self):
        first_time = _run_time(minutes_ago=14 * 60)
        second_time = _run_time(minutes_ago=13 * 60)
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'"alice/first","First","alice","{first_time}","python","notebook"\n'
            f'"alice/second","Second","alice","{second_time}","python","notebook"\n'
        )
        self.storage.save_document("external_discovery.json", {
            "schema_version": 1,
            "accounts": {
                self.alice.id: {
                    "_last_successful_scan_at": _run_time(minutes_ago=15 * 60),
                    "alice/first": first_time,
                    "alice/second": second_time,
                },
            },
            "pending_bootstrap": {
                self.alice.id: [
                    {"ref": "alice/first", "last_run_time": first_time, "title": "First"},
                    {"ref": "alice/second", "last_run_time": second_time, "title": "Second"},
                ],
            },
        })
        status_calls = []

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=listing, stderr="")
            if args[:2] == ["kernels", "status"]:
                status_calls.append(args[2])
                state = "INITIALIZING" if args[2] == "alice/first" else "RUNNING"
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.{state}"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        discovery = ExternalRunDiscovery(self.runner, bootstrap_status_limit=1)
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            discovery.scan(force=True)
            second = discovery.scan(force=True)

        imported = [
            job for job in self.runner.list_jobs(limit=100)
            if job.run_origin == "external"
        ]
        self.assertEqual(status_calls, ["alice/first", "alice/second"])
        self.assertEqual(second["bootstrap_imported"], 1)
        self.assertEqual([job.kernel_id for job in imported], ["alice/second"])

    def test_bootstrap_candidates_beyond_per_scan_limit_are_retried(self):
        first_time = _run_time(minutes_ago=2)
        second_time = _run_time(minutes_ago=1)
        listing = (
            "ref,title,author,lastRunTime,language,kernelType\n"
            f'alice/first,"First","alice","{first_time}","python","notebook"\n'
            f'alice/second,"Second","alice","{second_time}","python","notebook"\n'
        )
        status_calls = []

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=listing if account.username == "alice" else "ref,title,lastRunTime\n",
                    stderr="",
                )
            if args[:2] == ["kernels", "status"]:
                status_calls.append(args[2])
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{args[2]} has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        discovery = ExternalRunDiscovery(self.runner, bootstrap_status_limit=1)
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            first = discovery.scan(force=True)
            second = discovery.scan(force=True)

        self.assertEqual(first["bootstrap_imported"], 1)
        self.assertEqual(second["bootstrap_imported"], 1)
        self.assertEqual(set(status_calls), {"alice/first", "alice/second"})
        self.assertEqual(
            len([job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"]),
            2,
        )

    def test_external_import_fails_closed_when_existing_inventory_is_unreadable(self):
        discovery = ExternalRunDiscovery(self.runner)
        row = {
            "ref": "alice/unknown",
            "last_run_time": normalize_last_run_time(_run_time()),
            "title": "Unknown",
        }
        with patch.object(
            self.runner, "list_jobs_strict", side_effect=RuntimeError("storage unavailable")
        ):
            imported = discovery._import_run(
                self.alice, "alice", "unknown", row, JobStatus.RUNNING
            )

        self.assertFalse(imported)
        self.assertEqual(
            [job for job in self.runner.list_jobs(limit=100) if job.run_origin == "external"],
            [],
        )

    def test_discovery_reuses_verified_inventory_snapshot_for_import_guard(self):
        run_time = _run_time()
        patcher, _ = self._mock_cli({"alice": _csv("alice/new-kernel", run_time)})
        discovery = ExternalRunDiscovery(self.runner)
        original = self.runner.list_jobs_strict
        calls = 0

        def list_once(*args, **kwargs):
            nonlocal calls
            if kwargs.get("account_id") == self.alice.id:
                calls += 1
                if calls > 1:
                    raise RuntimeError("transient inventory read failure")
            return original(*args, **kwargs)

        with patch.object(self.runner, "list_jobs_strict", side_effect=list_once), patcher:
            summary = discovery.scan(force=True)

        self.assertEqual(calls, 1)
        self.assertEqual(summary["imported"], 1)
        stored = self.storage.load_jobs_strict()["jobs"]
        external = [job for job in stored if job.get("run_origin") == "external"]
        self.assertEqual(len(external), 1)
        self.assertEqual(external[0]["kernel_id"], "alice/new-kernel")

    def test_discovery_skips_disabled_and_invalid_accounts(self):
        self.mgr.update_account(self.bob.id, status="invalid")
        patcher, calls = self._mock_cli({"alice": "ref,title,lastRunTime\n"})
        discovery = ExternalRunDiscovery(self.runner)
        with patcher:
            summary = discovery.scan(force=True)
        self.assertEqual(summary["accounts_scanned"], 1)
        self.assertEqual([username for username, args in calls if args[:2] == ["kernels", "list"]], ["alice"])


class TestExternalRunSafety(Phase1Base):
    def _external_job(self, run_time=None, status=JobStatus.SUBMITTED):
        key = normalize_last_run_time(run_time or _run_time())
        job = JobRecord(
            id="ext_test_job",
            account_id=self.alice.id,
            username=self.alice.username,
            kernel_slug="demo",
            kernel_id="alice/demo",
            title="Demo",
            notebook_path="alice/demo",
            staging_path="",
            status=status,
            created_at=key,
            submitted_at=key,
            run_origin="external",
            external_run_key=key,
            auto_download=False,
        )
        self.runner.save_job(job)
        return job

    def test_status_result_is_discarded_if_new_run_starts_during_status_query(self):
        old_time = _run_time(minutes_ago=1)
        new_time = _run_time()
        job = self._external_job(old_time)
        list_replies = iter([_csv("alice/demo", old_time), _csv("alice/demo", new_time)])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(list_replies), stderr="")
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            updated = self.runner.check_status(job.id)

        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)
        self.assertIn("newer Kaggle run replaced", updated.error_message)

    def test_complete_status_becomes_uncertain_if_runtime_log_guard_detects_newer_run(self):
        old_time = _run_time(minutes_ago=1)
        job = self._external_job(old_time)
        list_replies = iter([
            _csv("alice/demo", old_time),
            _csv("alice/demo", old_time),
        ])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(list_replies), stderr="")
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.COMPLETE"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            with patch.object(
                self.runner,
                "_record_runtime",
                side_effect=ExternalRunSupersededError("new run detected during logs"),
            ):
                updated = self.runner.check_status(job.id)

        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)
        self.assertIn("runtime logs were being read", updated.error_message)

    def _get_external_logs_with_cli_result(self, job, result):
        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=_csv(job.kernel_id, job.external_run_key),
                    stderr="",
                )
            if args[:2] == ["kernels", "logs"]:
                return result
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            return self.runner.get_logs(job.id)

    def test_logs_do_not_hide_cli_stderr_when_stdout_is_only_whitespace(self):
        job = self._external_job(status=JobStatus.RUNNING)
        result = SimpleNamespace(
            returncode=1, stdout="\n", stderr="Kaggle API request failed: 503"
        )

        logs = self._get_external_logs_with_cli_result(job, result)

        self.assertIn("exited with status 1", logs)
        self.assertIn("Kaggle API request failed: 503", logs)
        self.assertNotEqual(logs, "\n")

    def test_logs_show_clear_message_when_kaggle_returns_no_output(self):
        job = self._external_job(status=JobStatus.RUNNING)
        result = SimpleNamespace(returncode=0, stdout="\n", stderr="")

        logs = self._get_external_logs_with_cli_result(job, result)

        self.assertIn("Kaggle has not returned any log lines", logs)
        self.assertEqual(job.last_log_snippet, None)

    def test_logs_use_stderr_when_successful_stdout_contains_only_whitespace(self):
        job = self._external_job(status=JobStatus.RUNNING)
        result = SimpleNamespace(
            returncode=0, stdout="\n", stderr="epoch 1/2 - loss=1.25"
        )

        logs = self._get_external_logs_with_cli_result(job, result)

        self.assertEqual(logs, "epoch 1/2 - loss=1.25")
        self.assertIn("epoch 1/2", self.runner.get_job(job.id).last_log_snippet or "")

    def test_logs_are_discarded_and_job_marked_uncertain_if_new_run_starts_mid_request(self):
        old_time = _run_time(minutes_ago=1)
        new_time = _run_time()
        job = self._external_job(old_time, status=JobStatus.RUNNING)
        list_replies = iter([
            _csv("alice/demo", old_time),
            _csv("alice/demo", new_time),
        ])

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(returncode=0, stdout=next(list_replies), stderr="")
            if args[:2] == ["kernels", "logs"]:
                return SimpleNamespace(returncode=0, stdout='{"time": 12.0}', stderr="")
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            logs = self.runner.get_logs(job.id)

        self.assertIn("newer Kaggle run may have replaced", logs)
        updated = self.runner.get_job(job.id)
        self.assertEqual(updated.status, JobStatus.UNKNOWN)
        self.assertTrue(updated.status_uncertain)

    def test_external_run_stop_is_refused_without_deleting_kernel(self):
        job = self._external_job()
        with patch.object(self.mgr, "run_kaggle") as run_kaggle:
            try:
                self.runner.stop_job(job.id)
            except RuntimeError as exc:
                self.assertIn("external run", str(exc).lower())
            else:  # pragma: no cover - assertion guard
                self.fail("external run stop must be refused")
        run_kaggle.assert_not_called()

    def test_external_run_stop_api_returns_conflict_without_deleting_kernel(self):
        from kaggle_fleet.server.api_handlers import ApiDispatcher

        job = self._external_job()
        api = ApiDispatcher(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )
        with patch.object(self.mgr, "run_kaggle") as run_kaggle:
            status, payload = api.dispatch(
                "POST", f"/api/runs/{job.id}/stop", body_data={"confirm": True}
            )
        self.assertEqual(status, 409)
        self.assertIn("Kaggle.com", payload["error"])
        run_kaggle.assert_not_called()

    def test_external_output_selector_is_timestamp_bound(self):
        from kaggle_fleet.output_manager import ZipOutputManager

        job = self._external_job(status=JobStatus.COMPLETE)
        manager = ZipOutputManager(self.runner)
        selector = manager._select_version(job, None)
        self.assertEqual(selector, f"external-latest:{job.external_run_key}")
        with self.assertRaises(ValueError):
            self.runner.download_outputs(job.id)

    def test_external_job_is_included_in_runs_api(self):
        from kaggle_fleet.server.api_handlers import ApiDispatcher

        job = self._external_job(status=JobStatus.RUNNING)
        api = ApiDispatcher(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )

        status, payload = api.dispatch("GET", "/api/runs")

        self.assertEqual(status, 200)
        imported = [entry for entry in payload["jobs"] if entry["id"] == job.id]
        self.assertEqual(len(imported), 1)
        self.assertEqual(imported[0]["run_origin"], "external")
        self.assertEqual(imported[0]["external_run_key"], job.external_run_key)

    def test_unknown_external_run_reconciles_when_latest_run_key_still_matches(self):
        run_time = _run_time()
        job = self._external_job(run_time, status=JobStatus.UNKNOWN)
        job.status_uncertain = True
        self.runner.save_job(job)
        calls = []

        def run_kaggle(account, args, timeout=60):
            calls.append(list(args))
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0, stdout=_csv("alice/demo", run_time), stderr=""
                )
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            updated = self.runner.check_status(job.id)

        self.assertEqual(updated.status, JobStatus.RUNNING)
        self.assertFalse(updated.status_uncertain)
        self.assertFalse(updated.external_run_superseded)
        self.assertEqual(calls.count(["kernels", "status", "alice/demo"]), 1)
        self.assertEqual(calls.count(["kernels", "list", "--mine", "--page", "1",
                                      "--page-size", "100", "--sort-by", "dateRun", "--csv"]), 2)

    def test_unknown_external_run_is_marked_superseded_and_not_polled(self):
        old_time = _run_time(minutes_ago=5)
        new_time = _run_time()
        job = self._external_job(old_time, status=JobStatus.UNKNOWN)
        job.status_uncertain = True
        self.runner.save_job(job)

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0, stdout=_csv("alice/demo", new_time), stderr=""
                )
            raise AssertionError("status must not be queried for a superseded run")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            updated = self.runner.check_status(job.id)
            self.assertEqual(updated.status, JobStatus.UNKNOWN)
            self.assertTrue(updated.status_uncertain)
            self.assertTrue(updated.external_run_superseded)
            # A repeated call is a local no-op: no endless Kaggle polling.
            repeated = self.runner.check_status(job.id)

        self.assertTrue(repeated.external_run_superseded)

    def test_worker_retries_unknown_external_run_with_verified_run_key(self):
        from kaggle_fleet.worker import FleetWorker

        run_time = _run_time()
        job = self._external_job(run_time, status=JobStatus.UNKNOWN)
        job.status_uncertain = True
        self.runner.save_job(job)

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0, stdout=_csv("alice/demo", run_time), stderr=""
                )
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.COMPLETE"',
                    stderr="",
                )
            if args[:2] == ["kernels", "logs"]:
                return SimpleNamespace(returncode=0, stdout='{"time": 60.0}', stderr="")
            raise AssertionError(f"unexpected command: {args!r}")

        worker = FleetWorker(
            self.runner, reload_notifier=False, dispatch=False, watchdog=False
        )
        summary = {"polled": 0, "finished": [], "errors": []}
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            worker._reconcile(summary)
        updated = self.runner.get_job(job.id)
        self.assertEqual(summary["polled"], 1)
        self.assertEqual(updated.status, JobStatus.COMPLETE)
        self.assertFalse(updated.status_uncertain)
        worker.release()

    def test_dashboard_explicit_refresh_can_reconcile_unknown_external_run(self):
        from kaggle_fleet.server.api_handlers import ApiDispatcher

        run_time = _run_time()
        job = self._external_job(run_time, status=JobStatus.UNKNOWN)
        job.status_uncertain = True
        self.runner.save_job(job)
        api = ApiDispatcher(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0, stdout=_csv("alice/demo", run_time), stderr=""
                )
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.COMPLETE"',
                    stderr="",
                )
            if args[:2] == ["kernels", "logs"]:
                return SimpleNamespace(returncode=0, stdout='{"time": 60.0}', stderr="")
            raise AssertionError(f"unexpected command: {args!r}")

        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            status, body = api.dispatch(
                "GET", f"/api/runs/{job.id}", query_string="refresh=true"
            )
        self.assertEqual(status, 200)
        self.assertEqual(body["job"]["status"], JobStatus.COMPLETE)
        self.assertFalse(body["job"]["status_uncertain"])

    def test_external_import_deduplicates_legacy_record_id(self):
        run_time = _run_time()
        self._external_job(run_time, status=JobStatus.RUNNING)
        discovery = ExternalRunDiscovery(self.runner)

        imported = discovery._import_run(
            self.alice,
            "alice",
            "demo",
            {"ref": "alice/demo", "last_run_time": normalize_last_run_time(run_time),
             "title": "Demo"},
            JobStatus.RUNNING,
        )

        self.assertFalse(imported)
        self.assertEqual(len(self.runner.list_jobs(account_id=self.alice.id, limit=20)), 1)

    def test_known_cpu_external_run_does_not_reserve_accelerator_slot(self):
        job = self._external_job(status=JobStatus.RUNNING)
        job.accelerator = "None"
        job.enable_gpu = False
        self.runner.save_job(job)

        usage = self.runner.gpu_usage_by_account()[self.alice.id]

        self.assertEqual(usage["active_jobs"], 1)
        self.assertEqual(usage["active_accelerator_jobs"], 0)

    def test_unknown_external_hardware_is_not_misreported_as_confirmed_slot(self):
        job = self._external_job(status=JobStatus.UNKNOWN)
        job.status_uncertain = True
        job.accelerator = "unknown"
        job.enable_gpu = True
        self.runner.save_job(job)

        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(usage["active_accelerator_jobs"], 0)
        self.assertEqual(usage["active_unknown_hardware_jobs"], 1)

        job.external_run_superseded = True
        self.runner.save_job(job)
        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(usage["active_accelerator_jobs"], 0)
        self.assertEqual(usage["active_unknown_hardware_jobs"], 0)
        self.assertEqual(usage["active_jobs"], 0)

    def test_duplicate_external_records_count_once_for_sessions_and_quota(self):
        import copy

        original = self._external_job(status=JobStatus.RUNNING)
        original.started_at = _run_time(minutes_ago=30)
        original.completed_at = None
        self.runner.save_job(original)
        duplicate = copy.deepcopy(original)
        duplicate.id = "ext_legacy_duplicate"
        self.runner.save_job(duplicate)

        usage = self.runner.gpu_usage_by_account()[self.alice.id]

        self.assertEqual(usage["active_jobs"], 1)
        self.assertEqual(usage["active_accelerator_jobs"], 1)
        self.assertLessEqual(usage["gpu_hours"], 0.51)

    def test_worker_reconciles_external_run_before_started_at_is_known(self):
        from kaggle_fleet.worker import FleetWorker

        run_time = _run_time()
        job = self._external_job(run_time, status=JobStatus.SUBMITTED)

        def run_kaggle(account, args, timeout=60):
            if args[:2] == ["kernels", "list"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout=_csv("alice/demo", run_time),
                    stderr="",
                )
            if args[:2] == ["kernels", "status"]:
                return SimpleNamespace(
                    returncode=0,
                    stdout='alice/demo has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )
            raise AssertionError(f"unexpected command: {args!r}")

        worker = FleetWorker(
            self.runner, reload_notifier=False, dispatch=False, watchdog=False
        )
        summary = {"polled": 0, "finished": [], "errors": []}
        with patch.object(self.mgr, "run_kaggle", side_effect=run_kaggle):
            worker._reconcile(summary)

        updated = self.runner.get_job(job.id)
        self.assertEqual(summary["polled"], 1)
        self.assertEqual(updated.status, JobStatus.RUNNING)
        worker.release()

    def test_external_status_routing_uses_cli_not_mcp_push_ack_provider(self):
        job = SimpleNamespace(
            id="external-job", account_id="account-alice", run_origin="external"
        )
        runner = MagicMock()
        runner.get_job.return_value = job
        expected = SimpleNamespace(status=JobStatus.RUNNING)
        runner.check_status.return_value = expected
        mcp_provider = MagicMock()
        router = AccountRoutedStatusProvider(
            runner, {"account-alice": mcp_provider}
        )

        result = router.check_status(job.id)

        self.assertIs(result, expected)
        runner.check_status.assert_called_once_with(job.id)
        mcp_provider.check_status.assert_not_called()

    def test_external_outputs_use_separate_account_routed_cli_adapter(self):
        class Adapter:
            def __init__(self, value):
                self.value = value

            def list_outputs(self, job, version):
                return self.value

            def download_output_zip(self, job, version, remote_name, destination):
                return self.value

        internal_adapter = Adapter("mcp-internal")
        external_adapter = Adapter("cli-external")
        router = AccountRoutedOutputAdapter(
            {self.alice.id: internal_adapter},
            external_adapters_by_account={self.alice.id: external_adapter},
        )
        internal_job = SimpleNamespace(account_id=self.alice.id, run_origin="kagglefleet")
        external_job = SimpleNamespace(account_id=self.alice.id, run_origin="external")

        self.assertEqual(router.list_outputs(internal_job, "1"), "mcp-internal")
        self.assertEqual(
            router.list_outputs(external_job, "external-latest:2026-12-03T10:00:00+00:00"),
            "cli-external",
        )


class TestExternalAcceleratorAccounting(Phase1Base):
    def test_external_cpu_run_does_not_reserve_gpu_slot(self):
        from kaggle_fleet.kaggle_runner import occupies_accelerator_session

        job = JobRecord(
            id="external-cpu", account_id=self.alice.id, username="alice",
            kernel_slug="cpu-demo", kernel_id="alice/cpu-demo", title="CPU demo",
            notebook_path="alice/cpu-demo", staging_path="", accelerator="None",
            enable_gpu=False, status=JobStatus.RUNNING, run_origin="external",
            external_run_key=_run_time(),
        )
        self.assertFalse(occupies_accelerator_session(job))

    def test_external_unknown_hardware_is_separate_until_superseded(self):
        from kaggle_fleet.kaggle_runner import occupies_accelerator_session

        job = JobRecord(
            id="external-unknown", account_id=self.alice.id, username="alice",
            kernel_slug="unknown-demo", kernel_id="alice/unknown-demo", title="Unknown",
            notebook_path="alice/unknown-demo", staging_path="", accelerator="Unknown",
            enable_gpu=False, status=JobStatus.UNKNOWN, status_uncertain=True,
            run_origin="external", external_run_key=_run_time(),
        )
        self.assertFalse(occupies_accelerator_session(job))
        self.runner.save_job(job)
        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(usage["active_unknown_hardware_jobs"], 1)
        job.external_run_superseded = True
        self.assertFalse(occupies_accelerator_session(job))
        self.runner.save_job(job)
        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(usage["active_unknown_hardware_jobs"], 0)

    def test_newer_acknowledged_version_supersedes_target_but_not_active_slot_usage(self):
        now = datetime.now(UTC)
        old_start = (now - timedelta(minutes=30)).isoformat()
        old_push = (now - timedelta(minutes=31)).isoformat()
        new_submit = (now - timedelta(minutes=20)).isoformat()
        new_start = (now - timedelta(minutes=18)).isoformat()

        old = JobRecord(
            id="old-unknown", account_id=self.alice.id, username="alice",
            kernel_slug="demo", kernel_id="alice/demo", title="Old run",
            notebook_path="alice/demo", staging_path="", accelerator="NvidiaTeslaT4",
            enable_gpu=True, status=JobStatus.RUNNING, created_at=old_push,
            started_at=old_start, push_invoked_at=old_push,
            submission_phase="outcome_unknown", status_uncertain=True,
        )
        latest = JobRecord(
            id="latest-acknowledged", account_id=self.alice.id, username="alice",
            kernel_slug="demo", kernel_id="alice/demo", title="Latest run",
            notebook_path="alice/demo", staging_path="", accelerator="NvidiaTeslaT4",
            enable_gpu=True, status=JobStatus.RUNNING, created_at=new_submit,
            submitted_at=new_submit, started_at=new_start, push_invoked_at=new_submit,
            submission_phase="acknowledged", remote_version_after="2",
            remote_version_source="push_ack",
        )
        self.runner.save_job(old)
        self.runner.save_job(latest)

        jobs = self.runner.list_jobs_strict(limit=100)
        old_record = next(job for job in jobs if job.id == old.id)
        self.assertTrue(self.runner._superseded(old_record, jobs=jobs))

        usage = self.runner.gpu_usage_by_account(now=now)
        # The previous and latest internal versions may both still occupy
        # sessions; latest-version status visibility does not prove shutdown.
        self.assertEqual(usage[self.alice.id]["active_accelerator_jobs"], 2)
        self.assertEqual(usage[self.alice.id]["active_jobs"], 2)
        self.assertGreaterEqual(usage[self.alice.id]["gpu_hours"], 0.75)

    def test_duplicate_external_execution_counts_once_for_active_slots_and_hours(self):
        run_time = _run_time(minutes_ago=30)
        first = JobRecord(
            id="external-old-id", account_id=self.alice.id, username="alice",
            kernel_slug="demo", kernel_id="alice/demo", title="Demo",
            notebook_path="alice/demo", staging_path="", accelerator="NvidiaTeslaT4",
            enable_gpu=True, status=JobStatus.RUNNING, started_at=run_time,
            run_origin="external", external_run_key=normalize_last_run_time(run_time),
        )
        duplicate = JobRecord.from_dict(first.to_dict())
        duplicate.id = "external-new-id"
        self.runner.save_job(first)
        self.runner.save_job(duplicate)

        usage = self.runner.gpu_usage_by_account()

        self.assertEqual(usage[self.alice.id]["active_accelerator_jobs"], 1)
        self.assertEqual(usage[self.alice.id]["active_jobs"], 1)
        self.assertLessEqual(usage[self.alice.id]["gpu_hours"], 0.51)
