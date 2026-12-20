"""Personal-use MCP Dashboard wiring tests; no live Kaggle requests."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from datetime import datetime, UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kaggle_fleet import cli
from kaggle_fleet.models import JobStatus
from kaggle_fleet.worker import FleetWorker
from kaggle_fleet.scheduler import JobQueue, QueueOutputUnavailableError


class TestMCPServeCLI(unittest.TestCase):
    def test_mcp_account_is_opt_in(self):
        default_args = cli.build_parser().parse_args(["serve"])
        self.assertIsNone(default_args.mcp_account)
        self.assertFalse(default_args.allow_unauthenticated_expose)
        self.assertFalse(default_args.require_tailscale_identity)
        self.assertIsNone(default_args.tailscale_user)
        tailscale_args = cli.build_parser().parse_args([
            "serve", "--require-tailscale-identity",
            "--tailscale-user", "alice@example.com",
        ])
        self.assertTrue(tailscale_args.require_tailscale_identity)
        self.assertEqual(tailscale_args.tailscale_user, ["alice@example.com"])
        exposed_args = cli.build_parser().parse_args([
            "serve", "--host", "0.0.0.0", "--allow-unauthenticated-expose"
        ])
        self.assertTrue(exposed_args.allow_unauthenticated_expose)
        enabled_args = cli.build_parser().parse_args(["serve", "--mcp-account", "alice"])
        self.assertEqual(enabled_args.mcp_account, "alice")
        all_args = cli.build_parser().parse_args(["serve", "--mcp-account", "all"])
        self.assertEqual(all_args.mcp_account, "all")

    def test_mcp_token_is_read_from_keyring(self):
        secret = "test-only-keyring-token"
        result = type("Result", (), {"returncode": 0, "stdout": secret + "\n"})()

        with patch("kaggle_fleet.cli.subprocess.run", return_value=result) as run:
            token = cli._read_mcp_bearer_token("alice")

        self.assertEqual(token, secret)
        self.assertEqual(
            run.call_args.args[0],
            [
                "secret-tool", "lookup",
                "service", "kagglefleet",
                "account", "alice",
            ],
        )
        self.assertEqual(run.call_args.kwargs["timeout"], 8)

    def test_missing_keyring_token_returns_empty_string(self):
        result = type("Result", (), {"returncode": 1, "stdout": ""})()

        with patch("kaggle_fleet.cli.subprocess.run", return_value=result):
            self.assertEqual(cli._read_mcp_bearer_token("alice"), "")

    def test_hidden_token_is_injected_without_being_printed_or_persisted(self):
        account = SimpleNamespace(id="account-alice", username="alice")
        other = SimpleNamespace(id="account-bob", username="bob")
        account_manager = Mock()
        account_manager.get_account.return_value = account
        account_manager.list_accounts.return_value = [account, other]
        runner = SimpleNamespace(notebook_manager=object(), storage=object())
        session_controller = object()
        integration = SimpleNamespace(client=session_controller)
        backends = SimpleNamespace(output_adapter=object(), status_provider=object())
        args = SimpleNamespace(
            mcp_account="alice", host="127.0.0.1", port=8080, open=False,
            notebooks_dir=None, outputs_dir=None, allow_host=None, no_worker=True,
        )
        secret = "test-only-mcp-bearer-secret"
        output = io.StringIO()
        with (
            patch("kaggle_fleet.cli._read_mcp_bearer_token", return_value=secret) as token_lookup,
            patch("kaggle_fleet.mcp_integration.build_mcp_readonly_integration", return_value=integration) as build,
            patch("kaggle_fleet.mcp_integration.build_account_routed_backends", return_value=backends) as route,
            patch("kaggle_fleet.server.http_server.run_server", return_value=0) as run_server,
            contextlib.redirect_stdout(output),
        ):
            result = cli.cmd_serve(args, account_manager=account_manager, runner=runner)

        self.assertEqual(result, 0)
        token_lookup.assert_called_once_with("alice")
        build.assert_called_once_with(runner, account_id="account-alice", bearer_token=secret)
        route.assert_called_once_with(
            runner,
            mcp_integrations={"account-alice": integration},
            cli_account_ids=["account-bob"],
        )
        kwargs = run_server.call_args.kwargs
        self.assertIs(kwargs["output_adapter"], backends.output_adapter)
        self.assertIs(kwargs["status_provider"], backends.status_provider)
        self.assertEqual(kwargs["skip_auto_download_account_ids"], ("account-alice",))
        self.assertEqual(kwargs["background_worker"], False)
        self.assertFalse(kwargs["require_tailscale_identity"])
        self.assertIsNone(kwargs["allowed_tailscale_users"])
        self.assertIs(kwargs["discover_external_runs"], True)
        self.assertEqual(kwargs["session_controllers"], {"account-alice": session_controller})
        self.assertNotIn(secret, output.getvalue())
        self.assertIn("@bob", output.getvalue())
        self.assertIn("Unknown hardware", output.getvalue())

    def test_all_mcp_accounts_discovers_only_existing_per_account_keyring_tokens(self):
        accounts = [
            SimpleNamespace(id="account-alice", username="alice"),
            SimpleNamespace(id="account-bob", username="bob"),
            SimpleNamespace(id="account-carol", username="carol"),
        ]
        account_manager = Mock()
        account_manager.list_accounts.return_value = accounts
        runner = SimpleNamespace(notebook_manager=object(), storage=object())
        clients = {
            "account-alice": object(),
            "account-bob": object(),
        }
        integrations = {
            account_id: SimpleNamespace(client=client)
            for account_id, client in clients.items()
        }
        backends = SimpleNamespace(output_adapter=object(), status_provider=object())
        args = SimpleNamespace(
            mcp_account="all", host="127.0.0.1", port=8080, open=False,
            notebooks_dir=None, outputs_dir=None, allow_host=None, no_worker=True,
        )
        tokens = {
            "alice": "alice-secret",
            "bob": "bob-secret",
            "carol": "",
        }
        output = io.StringIO()

        with (
            patch("kaggle_fleet.cli._read_mcp_bearer_token", side_effect=tokens.get) as lookup,
            patch(
                "kaggle_fleet.mcp_integration.build_mcp_readonly_integration",
                side_effect=lambda _runner, *, account_id, bearer_token: integrations[account_id],
            ) as build,
            patch(
                "kaggle_fleet.mcp_integration.build_account_routed_backends",
                return_value=backends,
            ) as route,
            patch("kaggle_fleet.server.http_server.run_server", return_value=0) as run_server,
            contextlib.redirect_stdout(output),
        ):
            result = cli.cmd_serve(args, account_manager=account_manager, runner=runner)

        self.assertEqual(result, 0)
        self.assertEqual(
            [call.args[0] for call in lookup.call_args_list],
            ["alice", "bob", "carol"],
        )
        self.assertEqual(build.call_count, 2)
        route.assert_called_once_with(
            runner,
            mcp_integrations=integrations,
            cli_account_ids=["account-carol"],
        )
        kwargs = run_server.call_args.kwargs
        self.assertEqual(kwargs["session_controllers"], clients)
        self.assertEqual(
            kwargs["skip_auto_download_account_ids"],
            ("account-alice", "account-bob"),
        )
        self.assertIn("@alice, @bob", output.getvalue())
        self.assertIn("carol", output.getvalue())
        self.assertIn("Unknown hardware", output.getvalue())
        self.assertIn("not counted as confirmed GPU/TPU slots", output.getvalue())
        self.assertIn("Preflight warns", output.getvalue())
        self.assertNotIn("alice-secret", output.getvalue())
        self.assertNotIn("bob-secret", output.getvalue())


class TestMCPWorkerRouting(unittest.TestCase):
    def _worker(self, runner, *, status_provider=None, skip_ids=()):
        queue = Mock()
        queue._download_failures = {}
        with patch("kaggle_fleet.worker.JobQueue", return_value=queue):
            return FleetWorker(
                runner,
                watchdog=False,
                status_provider=status_provider,
                skip_auto_download_account_ids=skip_ids,
            )

    def test_reconcile_uses_injected_status_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            active_job = SimpleNamespace(
                id="job-mcp", status=JobStatus.RUNNING, started_at="2026-12-01T00:00:00+00:00",
                kernel_id="alice/demo",
            )
            completed_job = SimpleNamespace(status=JobStatus.COMPLETE, kernel_id="alice/demo")
            runner.list_jobs.return_value = [active_job]
            provider = Mock()
            provider.check_status.return_value = completed_job
            worker = self._worker(runner, status_provider=provider)

            summary = {"polled": 0, "finished": [], "errors": []}
            worker._reconcile(summary)

            provider.check_status.assert_called_once_with("job-mcp")
            runner.check_status.assert_not_called()
            self.assertEqual(summary["polled"], 1)

    def test_worker_retries_unknown_only_through_version_safe_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            job = SimpleNamespace(
                id="job-unknown-acked",
                status=JobStatus.UNKNOWN,
                status_uncertain=True,
                run_origin="kagglefleet",
                submission_phase="acknowledged",
                remote_version_source="push_ack",
                remote_version_after="1",
                status_poll_next_at=None,
                started_at=None,
                kernel_id="alice/demo",
            )
            runner.list_jobs.return_value = [job]

            class VersionSafeProvider:
                def __init__(self):
                    self.checked = []

                def supports_uncertain_retry(self, candidate):
                    return (
                        candidate.run_origin == "kagglefleet"
                        and candidate.submission_phase == "acknowledged"
                        and candidate.remote_version_source == "push_ack"
                        and candidate.remote_version_after == "1"
                    )

                def check_status(self, job_id):
                    self.checked.append(job_id)
                    return SimpleNamespace(status=JobStatus.UNKNOWN)

            provider = VersionSafeProvider()
            worker = self._worker(runner, status_provider=provider)
            summary = {"polled": 0, "finished": [], "errors": []}
            worker._reconcile(summary)

            self.assertEqual(provider.checked, ["job-unknown-acked"])
            self.assertEqual(summary["polled"], 1)

    def test_worker_does_not_retry_ambiguous_or_external_unknown_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            ambiguous = SimpleNamespace(
                id="job-ambiguous", status=JobStatus.UNKNOWN, status_uncertain=True,
                run_origin="kagglefleet", submission_phase="submitting",
                remote_version_source=None, remote_version_after=None,
                status_poll_next_at=None, started_at=None, kernel_id="alice/demo",
            )
            external = SimpleNamespace(
                id="job-external", status=JobStatus.UNKNOWN, status_uncertain=True,
                run_origin="external", submission_phase=None,
                remote_version_source="push_ack", remote_version_after="3",
                status_poll_next_at=None, started_at=None, kernel_id="alice/other",
            )
            runner.list_jobs.return_value = [ambiguous, external]

            class Provider:
                def __init__(self):
                    self.checked = []

                def supports_uncertain_retry(self, job):
                    return job.run_origin == "kagglefleet" and job.remote_version_source == "push_ack"

                def check_status(self, job_id):
                    self.checked.append(job_id)
                    raise AssertionError("Unsafe UNKNOWN job must not be polled")

            provider = Provider()
            worker = self._worker(runner, status_provider=provider)
            summary = {"polled": 0, "finished": [], "errors": []}
            worker._reconcile(summary)

            self.assertEqual(provider.checked, [])
            self.assertEqual(summary["polled"], 0)

    def test_worker_respects_persisted_status_poll_backoff(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            active_job = SimpleNamespace(
                id="job-queued-backoff", status=JobStatus.QUEUED,
                status_uncertain=True,
                status_poll_next_at="2099-01-01T00:00:00+00:00",
                started_at="2026-12-01T00:00:00+00:00",
                submission_phase="acknowledged", run_origin="kagglefleet",
                kernel_id="alice/demo",
            )
            runner.list_jobs.return_value = [active_job]
            provider = Mock()
            worker = self._worker(runner, status_provider=provider)
            summary = {"polled": 0, "finished": [], "errors": []}
            worker._reconcile(summary)

            provider.check_status.assert_not_called()
            self.assertEqual(summary["polled"], 0)

    def test_worker_propagates_mcp_account_exclusions_to_queue(self):
        runner = Mock()
        runner.storage = SimpleNamespace(base_dir=Path("/tmp/kfleet-mcp-worker-test"))
        worker = self._worker(runner, skip_ids=("account-mcp",))
        self.assertEqual(
            worker.queue.skip_output_download_account_ids,
            frozenset({"account-mcp"}),
        )

    def test_mcp_account_skips_worker_bulk_download_but_cli_account_does_not(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Mock()
            runner.storage = SimpleNamespace(base_dir=Path(directory))
            runner.notifier = None
            now = datetime.now(UTC).isoformat()
            mcp_job = SimpleNamespace(
                id="job-mcp", account_id="account-mcp", kernel_id="alice/demo",
                status=JobStatus.COMPLETE, auto_download=True, output_dir=None,
                completed_at=now, download_dir=None,
            )
            cli_job = SimpleNamespace(
                id="job-cli", account_id="account-cli", kernel_id="bob/demo",
                status=JobStatus.COMPLETE, auto_download=True, output_dir=None,
                completed_at=now, download_dir=None,
            )
            runner.list_jobs.return_value = [mcp_job, cli_job]
            runner.download_outputs.return_value = Path(directory) / "out"
            worker = self._worker(runner, skip_ids=("account-mcp",))

            summary = {"downloaded": []}
            worker._download_finished(summary)

            runner.download_outputs.assert_called_once_with("job-cli", output_dir=None)
            self.assertEqual(len(summary["downloaded"]), 1)
            self.assertEqual(summary["downloaded"][0]["job_id"], "job-cli")


class TestMCPQueueOutputGuards(unittest.TestCase):
    def _queue(self):
        runner = Mock()
        runner.storage = SimpleNamespace()
        queue = JobQueue(runner)
        queue.skip_output_download_account_ids = frozenset({"account-mcp"})
        return runner, queue

    def test_mcp_chain_stop_file_fails_clearly_instead_of_waiting_forever(self):
        _, queue = self._queue()
        queue._fail = Mock()
        previous = SimpleNamespace(
            id="job-mcp", queue_item_id=None,
            account_id="account-mcp", output_dir=None,
            auto_download=True,
        )
        item = SimpleNamespace(
            id="queue-next", chain_parent="job-mcp", chain_stop_file="DONE",
            chain_index=2,
        )

        result = queue._check_stop_file(item, [previous])

        self.assertEqual(result, "failed")
        queue._fail.assert_called_once()
        self.assertIn("MCP", queue._fail.call_args.args[1])

    def test_mcp_bridge_never_falls_back_to_cli_directory_download(self):
        runner, queue = self._queue()
        source = SimpleNamespace(
            id="job-mcp", account_id="account-mcp", output_dir=None,
            kernel_slug="demo", kernel_id="alice/demo",
        )

        with self.assertRaises(QueueOutputUnavailableError):
            queue._bridge([source], SimpleNamespace(username="bob"))

        runner.download_outputs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
