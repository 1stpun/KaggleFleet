"""
Roadmap phase 1: `--account auto`, preflight checks and `--strip-outputs`,
notifications, and `kfleet report usage`. Nothing here touches the network:
`subprocess.run` and `urllib.request.urlopen` are mocked.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, UTC
from pathlib import Path
from unittest.mock import MagicMock, patch

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner, PreflightError
from kaggle_fleet.models import JobRecord, JobStatus, RunOptions
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.notifications import (
    CommandHook,
    NotificationEvent,
    Notifier,
    get_notifier,
    redact,
)
from kaggle_fleet.reports import build_usage_report, parse_since, render_report
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.storage import StorageEngine

PUSH_OK = MagicMock(returncode=0, stdout="Kernel version 1 successfully pushed.", stderr="")


def notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def code_cell(src: str, outputs: list | None = None) -> dict:
    return {"cell_type": "code", "source": [src], "metadata": {},
            "outputs": outputs or [], "execution_count": 3 if outputs else None}


class Phase1Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kf_phase1_")).resolve()
        self.nb_dir = self.tmp / "nbs"
        self.nb_dir.mkdir()
        self.write_nb("train.ipynb", notebook([code_cell("print('hi')")]))
        self.write_nb("empty.ipynb", notebook([{"cell_type": "markdown", "source": ["# Only text"],
                                                "metadata": {}}]))
        big = {"output_type": "stream", "name": "stdout", "text": ["x" * 1_200_000]}
        self.write_nb("heavy.ipynb", notebook([code_cell("print('x' * 10**6)", [big])]))

        self.storage = StorageEngine(base_dir=self.tmp / "hub")
        self.mgr = AccountManager(storage=self.storage)
        self.runner = KaggleRunner(
            account_manager=self.mgr,
            notebook_manager=NotebookManager(notebooks_dir=self.nb_dir, staging_dir=self.tmp / "st"),
            storage=self.storage, outputs_dir=self.tmp / "out")
        self.alice = self.mgr.add_account("Alice", "alice", "api_key", {"key": "k1"}, make_active=True)
        self.bob = self.mgr.add_account("Bob", "bob", "api_key", {"key": "k2"})

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_nb(self, name: str, data: dict) -> Path:
        path = self.nb_dir / name
        path.write_text(json.dumps(data))
        return path

    def add_job(self, account, status=JobStatus.RUNNING, hours=0.0, accelerator="NvidiaTeslaT4",
                runtime=None, output_dir=None, slug="job"):
        now = datetime.now(UTC)
        job = JobRecord(
            id=f"job_{account.username}_{slug}_{len(self.runner.list_jobs(limit=1000))}",
            account_id=account.id, username=account.username, kernel_slug=slug,
            kernel_id=f"{account.username}/{slug}", title=slug, notebook_path="", staging_path="",
            accelerator=accelerator, status=status,
            created_at=(now - timedelta(hours=hours, minutes=1)).isoformat(),
            started_at=(now - timedelta(hours=hours)).isoformat(),
            completed_at=None if status in (JobStatus.RUNNING, JobStatus.QUEUED) else now.isoformat(),
            runtime_seconds=runtime, output_dir=output_dir,
        )
        self.runner.save_job(job)
        return job


class TestAutoRouting(Phase1Base):
    def setUp(self):
        super().setUp()
        self._quota_patch = patch.object(
            self.mgr,
            "get_actual_quota",
            return_value={"status": "unavailable", "resources": {}},
        )
        self._quota_patch.start()
        self.addCleanup(self._quota_patch.stop)

    @staticmethod
    def _fresh_gpu_quota(remaining: float) -> dict:
        return {
            "status": "fresh",
            "resources": {
                "GPU": {
                    "remaining_hours": remaining,
                    "used_hours": 30.0 - remaining,
                    "total_hours": 30.0,
                }
            },
        }

    def test_picks_valid_account_with_most_quota_left(self):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=5)
        self.assertEqual(self.runner.select_best_account().id, self.bob.id)

    def test_auto_routing_prefers_fresh_kaggle_quota_over_fleet_estimate(self):
        # Fleet estimates favor Bob (25 h vs Alice's 10 h), but fresh Kaggle
        # snapshots establish that Alice actually has more quota remaining.
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=20)
        self.add_job(self.bob, status=JobStatus.COMPLETE, hours=5)
        snapshots = {
            self.alice.id: self._fresh_gpu_quota(20.0),
            self.bob.id: self._fresh_gpu_quota(1.0),
        }
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: snapshots[account_id]
        ) as get_quota:
            selected = self.runner.select_best_account(RunOptions(notebook="train.ipynb"))
        self.assertEqual(selected.id, self.alice.id)
        self.assertEqual(get_quota.call_count, 2)

    def test_auto_routing_skips_account_with_fresh_zero_remaining_quota(self):
        snapshots = {
            self.alice.id: self._fresh_gpu_quota(0.0),
            self.bob.id: self._fresh_gpu_quota(8.0),
        }
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: snapshots[account_id]
        ):
            selected = self.runner.select_best_account(RunOptions(notebook="train.ipynb"))
        self.assertEqual(selected.id, self.bob.id)

    def test_auto_routing_raises_quota_error_when_all_capacity_eligible_accounts_exhausted(self):
        exhausted = {self.alice.id: self._fresh_gpu_quota(0.0),
                     self.bob.id: self._fresh_gpu_quota(0.0)}
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: exhausted[account_id]
        ):
            with self.assertRaisesRegex(ValueError, "no remaining GPU quota"):
                self.runner.select_best_account(RunOptions(notebook="train.ipynb"))

    def test_stale_quota_does_not_exclude_account_from_auto_routing(self):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=20)
        snapshots = {
            self.alice.id: {
                "status": "stale",
                "resources": {"GPU": {"remaining_hours": 0.0}},
            },
            self.bob.id: {"status": "unavailable", "resources": {}},
        }
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: snapshots[account_id]
        ):
            selected = self.runner.select_best_account(RunOptions(notebook="train.ipynb"))
        # Stale quota must not hard-exclude Alice; with estimates used only as
        # a fallback, Bob has the better estimated remaining allowance.
        self.assertEqual(selected.id, self.bob.id)

    def test_skips_invalid_and_busy_accounts(self):
        self.mgr.update_account(self.bob.id, status="invalid")
        self.add_job(self.alice)
        self.add_job(self.alice)
        with self.assertRaises(ValueError) as ctx:
            self.runner.select_best_account()
        self.assertIn("active", str(ctx.exception))

        self.mgr.update_account(self.bob.id, status="valid")
        self.assertEqual(self.runner.select_best_account().id, self.bob.id)

    def test_tpu_runs_compare_tpu_hours(self):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=5)               # GPU
        self.add_job(self.bob, status=JobStatus.COMPLETE, hours=3, accelerator="TpuV5E8")
        tpu = RunOptions(notebook="x", accelerator="TpuV5E8", enable_gpu=False)
        self.assertEqual(self.runner.select_best_account(tpu).id, self.alice.id)
        self.assertEqual(self.runner.select_best_account().id, self.bob.id)

    def test_quota_notes_override_quota(self):
        self.mgr.update_account(self.alice.id, quota_notes="60h weekly GPU")
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=10)              # 50 h left vs 30
        self.assertEqual(self.runner.select_best_account().id, self.alice.id)

    def test_auto_routing_prefers_account_without_unknown_external_hardware(self):
        uncertain = JobRecord(
            id="external-unknown-bob",
            account_id=self.bob.id,
            username=self.bob.username,
            kernel_slug="unknown-demo",
            kernel_id=f"{self.bob.username}/unknown-demo",
            title="Unknown external run",
            notebook_path=f"{self.bob.username}/unknown-demo",
            staging_path="",
            accelerator="Unknown",
            enable_gpu=False,
            status=JobStatus.RUNNING,
            run_origin="external",
            external_run_key="2026-12-19T10:00:00+00:00",
        )
        self.runner.save_job(uncertain)

        self.assertEqual(
            self.runner.select_best_account(RunOptions(notebook="train.ipynb")).id,
            self.alice.id,
        )

    def test_unknown_account_is_an_error_not_a_fallback(self):
        with self.assertRaises(ValueError):
            self.runner.submit_job(RunOptions(notebook="train.ipynb", account_id="mallory"))

    def test_auto_submit_with_empty_notebook_does_not_query_kaggle_quota(self):
        with patch.object(self.mgr, "get_actual_quota") as get_quota:
            with self.assertRaises(PreflightError) as ctx:
                self.runner.submit_job(
                    RunOptions(notebook="empty.ipynb", account_id="auto")
                )
        self.assertIn("no_code", {item["code"] for item in ctx.exception.checks})
        get_quota.assert_not_called()

    @patch("subprocess.run", return_value=PUSH_OK)
    def test_submit_with_auto_records_choice(self, _run):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=2)
        job = self.runner.submit_job(RunOptions(notebook="train.ipynb", account_id="auto"))
        self.assertTrue(job.auto_routed)
        self.assertEqual(job.username, "bob")
        self.assertEqual(job.kernel_id, "bob/train")
        self.assertTrue(self.runner.get_job(job.id).auto_routed)


class TestPreflight(Phase1Base):
    def codes(self, checks):
        return {c["code"]: c["level"] for c in checks}

    def test_notebook_without_code_is_blocked(self):
        with self.assertRaises(PreflightError) as ctx:
            self.runner.submit_job(RunOptions(notebook="empty.ipynb"))
        self.assertEqual(self.codes(ctx.exception.checks), {"no_code": "error"})
        self.assertEqual(self.runner.list_jobs(), [], "a blocked push must not create a job")

    def test_force_downgrades_errors(self):
        job = self.runner.submit_job(RunOptions(notebook="empty.ipynb", force=True))
        self.assertEqual(len(job.preflight_warnings), 1)
        self.assertIn("--force", job.preflight_warnings[0])

    def test_busy_account_blocks_gpu_but_not_cpu_runs(self):
        self.add_job(self.alice)
        self.add_job(self.alice)
        checks = self.runner.preflight_check(RunOptions(notebook="train.ipynb"), self.alice)
        self.assertEqual(self.codes(checks), {"account_busy": "error"})
        cpu = RunOptions(notebook="train.ipynb", accelerator="None", enable_gpu=False)
        self.assertEqual(self.runner.preflight_check(cpu, self.alice), [])

    def test_unknown_external_hardware_warns_but_does_not_false_block_gpu(self):
        for index in range(2):
            self.runner.save_job(JobRecord(
                id=f"external-unknown-{index}",
                account_id=self.alice.id,
                username=self.alice.username,
                kernel_slug=f"unknown-demo-{index}",
                kernel_id=f"{self.alice.username}/unknown-demo-{index}",
                title="Unknown external run",
                notebook_path=f"{self.alice.username}/unknown-demo-{index}",
                staging_path="",
                accelerator="Unknown",
                enable_gpu=False,
                status=JobStatus.RUNNING,
                run_origin="external",
                external_run_key=f"2026-12-19T10:0{index}:00+00:00",
            ))

        checks = self.runner.preflight_check(RunOptions(notebook="train.ipynb"), self.alice)
        codes = self.codes(checks)
        self.assertNotIn("account_busy", codes)
        self.assertEqual(codes.get("accelerator_hardware_unknown"), "warning")
        usage = self.runner.gpu_usage_by_account()[self.alice.id]
        self.assertEqual(usage["active_accelerator_jobs"], 0)
        self.assertEqual(usage["active_unknown_hardware_jobs"], 2)

    def test_quota_low_and_estimate_over_quota_are_warnings(self):
        opts = RunOptions(notebook="train.ipynb")
        unavailable_snapshot = {
            "source": "kaggle",
            "status": "unavailable",
            "resources": {},
        }
        usage_28_5h = {
            self.alice.id: {
                "gpu_hours": 28.5,
                "tpu_hours": 0.0,
                "active_jobs": 0,
                "active_accelerator_jobs": 0,
            }
        }
        usage_30_5h = {
            self.alice.id: {
                "gpu_hours": 30.5,
                "tpu_hours": 0.0,
                "active_jobs": 0,
                "active_accelerator_jobs": 0,
            }
        }

        # Freeze quota inputs: this test verifies preflight policy, not the
        # wall-clock weekly reset boundary or runtime-window accounting.
        with patch.object(
            self.mgr, "get_actual_quota", return_value=unavailable_snapshot
        ), patch.object(
            self.runner,
            "gpu_usage_by_account",
            side_effect=[usage_28_5h, usage_30_5h],
        ):
            low = self.runner.preflight_check(opts, self.alice)
            self.assertEqual(self.codes(low), {"quota_low": "warning"})

            over_estimate = self.runner.preflight_check(opts, self.alice)
            self.assertEqual(
                self.codes(over_estimate), {"quota_unverified": "warning"}
            )
            self.assertNotIn(
                "quota_exhausted", {item["code"] for item in over_estimate}
            )

    def test_invalid_account_is_blocked(self):
        acc = self.mgr.update_account(self.alice.id, status="invalid")
        checks = self.runner.preflight_check(RunOptions(notebook="train.ipynb"), acc)
        self.assertEqual(self.codes(checks), {"account_invalid": "error"})

    def test_large_outputs_warn_unless_stripped(self):
        checks = self.runner.preflight_check(RunOptions(notebook="heavy.ipynb"), self.alice)
        self.assertEqual(self.codes(checks), {"large_outputs": "warning"})
        stripped = RunOptions(notebook="heavy.ipynb", strip_outputs=True)
        self.assertEqual(self.runner.preflight_check(stripped, self.alice), [])

    def test_strip_outputs_changes_only_the_staged_copy(self):
        source = self.nb_dir / "heavy.ipynb"
        before = source.read_bytes()
        job = self.runner.submit_job(RunOptions(notebook="heavy.ipynb", strip_outputs=True))
        staged = json.loads((Path(job.staging_path) / "heavy.ipynb").read_text())
        self.assertEqual(staged["cells"][0]["outputs"], [])
        self.assertIsNone(staged["cells"][0]["execution_count"])
        self.assertEqual(staged["cells"][0]["source"], ["print('x' * 10**6)"])
        self.assertEqual(source.read_bytes(), before, "the user's notebook must not change")

        job = self.runner.submit_job(RunOptions(notebook="heavy.ipynb"))
        staged = json.loads((Path(job.staging_path) / "heavy.ipynb").read_text())
        self.assertTrue(staged["cells"][0]["outputs"])


class TestCliPhase1(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kf_cli_p1_"))
        self.patches = [
            patch("kaggle_fleet.config.KAGGLE_FLEET_DIR", self.tmp / "state"),
            patch("kaggle_fleet.config.STAGING_DIR", self.tmp / "state" / "staging"),
            patch.dict(os.environ, {"KAGGLE_FLEET_TELEGRAM_BOT_TOKEN": "",
                                    "KAGGLE_FLEET_TELEGRAM_CHAT_ID": ""}),
        ]
        for p in self.patches:
            p.start()
        self.nb_dir = self.tmp / "nbs"
        self.nb_dir.mkdir()
        (self.nb_dir / "train.ipynb").write_text(json.dumps(notebook([code_cell("print(1)")])))
        (self.nb_dir / "empty.ipynb").write_text(json.dumps(notebook([])))

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_cli(self, *argv: str):
        from kaggle_fleet import cli

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(list(argv))
        out = buf.getvalue()
        try:
            return code, json.loads(out)
        except json.JSONDecodeError:
            return code, out

    @patch("subprocess.run", return_value=PUSH_OK)
    def test_push_auto_and_preflight(self, run):
        self.run_cli("--json", "account", "add", "-u", "alice", "-k", "s1")
        self.run_cli("--json", "account", "add", "-u", "bob", "-k", "s2")
        code, data = self.run_cli("run", "push", "train.ipynb", "--account", "auto", "--json",
                                  "--notebooks-dir", str(self.nb_dir))
        self.assertEqual(code, 0, data)
        self.assertTrue(data["job"]["auto_routed"])
        first = data["job"]["username"]

        # The next auto push goes to the other account: the first now has an active run.
        code, data = self.run_cli("run", "push", "train.ipynb", "-a", "auto", "--json",
                                  "--notebooks-dir", str(self.nb_dir), "--slug", "train-2")
        self.assertEqual(code, 0, data)
        self.assertNotEqual(data["job"]["username"], first)

        pushes = run.call_count
        code, data = self.run_cli("run", "push", "empty.ipynb", "--json",
                                  "--notebooks-dir", str(self.nb_dir))
        self.assertEqual(code, 1)
        self.assertFalse(data["success"])
        self.assertEqual(data["preflight"][0]["code"], "no_code")
        self.assertEqual(run.call_count, pushes, "preflight failure must not call kaggle")

        code, data = self.run_cli("run", "push", "empty.ipynb", "--json", "--force",
                                  "--notebooks-dir", str(self.nb_dir))
        self.assertEqual(code, 0, data)
        self.assertTrue(data["job"]["preflight_warnings"])

    def test_notify_config_never_prints_secrets(self):
        token = "123456789:TEST_ONLY_INVALID_TELEGRAM_TOKEN_000000"
        code, data = self.run_cli("notify", "telegram", "--bot-token", token, "--chat-id", "42", "--json")
        self.assertEqual(code, 0, data)
        code, data = self.run_cli("notify", "webhook", "https://hooks.slack.com/services/T0/B0/XYZSECRET",
                                  "--json")
        self.assertEqual(code, 0, data)
        code, data = self.run_cli("notify", "events", "COMPLETE,ERROR", "DOWNLOADED", "--json")
        self.assertEqual(data["events"], ["COMPLETE", "ERROR", "DOWNLOADED"])
        code, status = self.run_cli("notify", "status", "--json")
        dumped = json.dumps(status)
        self.assertNotIn("secret-token", dumped)
        self.assertNotIn("XYZSECRET", dumped)
        self.assertEqual({c["type"] for c in status["channels"]}, {"telegram", "webhook"})

        cfg = self.tmp / "state" / "notifications.json"
        self.assertEqual(stat.S_IMODE(cfg.stat().st_mode), 0o600)

        code, data = self.run_cli("notify", "events", "BOGUS", "--json")
        self.assertEqual(code, 1)
        code, data = self.run_cli("notify", "remove", "webhook", "--json")
        self.assertEqual([c["type"] for c in data["channels"]], ["telegram"])

    def test_report_usage_cli(self):
        self.run_cli("--json", "account", "add", "-u", "alice", "-k", "s1")
        code, data = self.run_cli("report", "usage", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(data["report"]["accounts"][0]["username"], "alice")
        self.assertNotIn("credentials", json.dumps(data))

        out = self.tmp / "r" / "usage.csv"
        code, data = self.run_cli("report", "usage", "--format", "csv", "-o", str(out), "--json")
        self.assertEqual(code, 0)
        self.assertTrue(out.read_text().startswith("username,label,gpu_hours"))

        code, text = self.run_cli("report", "usage", "--since", "all")
        self.assertEqual(code, 0)
        self.assertIn("| alice |", text)

        code, data = self.run_cli("report", "usage", "--since", "yesterday", "--json")
        self.assertEqual(code, 1)
        self.assertIn("error", data)


class TestApiPhase1(Phase1Base):
    def setUp(self):
        super().setUp()
        self.api = ApiDispatcher(account_manager=self.mgr, notebook_manager=self.runner.notebook_manager,
                                 runner=self.runner, storage=self.storage)
        self.runner.run_job_async = MagicMock()

    @patch("subprocess.run", return_value=PUSH_OK)
    def test_auto_account_and_preflight_conflict(self, run):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=3)

        status, prepared = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "train.ipynb",
            "account_id": "auto",
            "strip_outputs": True,
            "auto_download": False,
        })
        self.assertEqual(status, 200, prepared)
        self.assertTrue(prepared["ok"], prepared)
        self.assertTrue(prepared["preflight"]["auto_routed"])

        status, body = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(status, 201, body)
        self.assertEqual(body["job"]["username"], "bob")
        self.assertTrue(body["job"]["auto_routed"])

        pushes = run.call_count

        status, blocked = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "empty.ipynb",
            "account_id": "auto",
            "auto_download": False,
        })
        self.assertEqual(status, 422, blocked)
        self.assertFalse(blocked["ok"])
        no_code = next(
            check for check in blocked["preflight"]["checks"]
            if check["name"] == "runner_no_code"
        )
        self.assertEqual(no_code["status"], "fail")
        self.assertEqual(run.call_count, pushes)

        status, forced = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "empty.ipynb",
            "account_id": "auto",
            "force": True,
            "auto_download": False,
        })
        self.assertEqual(status, 422, forced)
        self.assertIn("force", forced["error"].lower())
        self.assertEqual(run.call_count, pushes)


class TestNotifications(Phase1Base):
    def test_redact(self):
        text = ('push failed key=0123456789abcdef0123456789abcdef '
                '{"token": "eyJhbGciOiJIUzI1NiJ9.abc"} bot 123456789:TEST_ONLY_INVALID_TELEGRAM_TOKEN_000000')
        out = redact(text, ("mysecretvalue",))
        self.assertNotIn("0123456789abcdef", out)
        self.assertNotIn("eyJhbGci", out)
        self.assertNotIn("AAHabcdef", out)
        self.assertIn("push failed", out)
        self.assertEqual(redact("x mysecretvalue y", ("mysecretvalue",)), "x **** y")

    def test_env_configuration(self):
        path = self.tmp / "hub" / "notifications.json"
        with patch.dict(os.environ, {"KAGGLE_FLEET_TELEGRAM_BOT_TOKEN": "",
                                     "KAGGLE_FLEET_TELEGRAM_CHAT_ID": ""}):
            self.assertIsNone(get_notifier(path))
        with patch.dict(os.environ, {"KAGGLE_FLEET_TELEGRAM_BOT_TOKEN": "111:tok",
                                     "KAGGLE_FLEET_TELEGRAM_CHAT_ID": "7"}):
            n = get_notifier(path)
            self.assertIsNotNone(n)
            self.assertEqual(n.public_config()["channels"][0]["source"], "env")
            n.set_events(["ERROR"])
            self.assertNotIn("tok", path.read_text(), "env secrets must not be written to disk")

    @patch("urllib.request.urlopen")
    def test_telegram_payload_is_plain_text_and_redacted(self, urlopen):
        resp = MagicMock(status=200)
        resp.read.return_value = b'{"ok": true}'
        urlopen.return_value.__enter__.return_value = resp
        n = Notifier(self.tmp / "hub" / "n.json")
        n.configure_telegram("999:BOTTOKENSECRET", "42")
        results = n.send(NotificationEvent("ERROR", "boom 999:BOTTOKENSECRET api_key=hunter22",
                                           kernel_slug="k", username="alice"))
        self.assertEqual(results, [{"channel": "telegram", "ok": True}])
        req = urlopen.call_args[0][0]
        self.assertTrue(req.full_url.endswith("/bot999:BOTTOKENSECRET/sendMessage"))
        payload = json.loads(req.data)
        self.assertNotIn("parse_mode", payload)
        self.assertNotIn("BOTTOKENSECRET", payload["text"])
        self.assertNotIn("hunter22", payload["text"])
        self.assertIn("alice", payload["text"])

        # Disabled events are not sent.
        urlopen.reset_mock()
        self.assertEqual(n.send(NotificationEvent("DOWNLOADED", "x")), [])
        urlopen.assert_not_called()

    def test_kaggle_version_context_is_rendered_for_telegram_and_discord_webhook(self):
        notifier = Notifier(self.tmp / "hub" / "version-notifications.json")
        notifier.configure_telegram("999:BOTTOKENSECRET", "42")
        notifier.configure_webhook("https://discord.com/api/webhooks/1/WEBHOOKSECRET")
        event = NotificationEvent(
            event_type="RUNNING",
            message="Kernel is running.",
            job_id="job_44",
            kernel_slug="cifar100-seed44",
            username="alice",
            kaggle_version="7",
            version_label="CIFAR100_seed44_baseline",
            version_source="push_ack",
        )

        with patch.object(
            Notifier, "_post_telegram_json", return_value=(200, b'{"ok": true}')
        ) as telegram_send, patch.object(
            Notifier, "_post_json", return_value=(204, b"")
        ) as webhook_send:
            results = notifier.send(event)

        self.assertEqual(
            results,
            [
                {"channel": "telegram", "ok": True},
                {"channel": "webhook", "ok": True},
            ],
        )
        telegram_payload = telegram_send.call_args.args[1]
        webhook_payload = webhook_send.call_args.args[1]
        expected_version = "Kaggle version: 7"
        expected_label = "KaggleFleet version label: CIFAR100_seed44_baseline"
        for payload_text in (telegram_payload["text"], webhook_payload["content"], webhook_payload["text"]):
            self.assertIn(expected_version, payload_text)
            self.assertIn(expected_label, payload_text)
        self.assertEqual(webhook_payload["kaggle_version"], "7")
        self.assertEqual(webhook_payload["version_label"], "CIFAR100_seed44_baseline")

    @patch("urllib.request.urlopen")
    def test_webhook_failure_does_not_leak_url(self, urlopen):
        import urllib.error
        url = "https://discord.com/api/webhooks/1/SECRETPART"
        urlopen.side_effect = urllib.error.URLError(f"cannot reach {url}")
        n = Notifier(self.tmp / "hub" / "n.json")
        n.configure_webhook(url)
        result = n.send(NotificationEvent("COMPLETE", "done"))[0]
        self.assertFalse(result["ok"])
        self.assertNotIn("SECRETPART", json.dumps(result))
        self.assertNotIn("SECRETPART", json.dumps(n.public_config()))

    def test_send_retries_only_the_failed_notification_channel(self):
        notifier = Notifier(self.tmp / "hub" / "n.json")
        notifier.configure_telegram("111:test-token", "42")
        notifier.configure_webhook("https://example.com/hook")
        with patch.object(
            notifier, "_send_telegram", return_value={"channel": "telegram", "ok": True}
        ) as telegram, patch.object(
            notifier, "_send_webhook", return_value={"channel": "webhook", "ok": True}
        ) as webhook:
            results = notifier.send(
                NotificationEvent("COMPLETE", "done"),
                only_channels={"telegram"},
            )

        self.assertEqual(results, [{"channel": "telegram", "ok": True}])
        telegram.assert_called_once()
        webhook.assert_not_called()

    def test_command_hook_gets_event_on_stdin_and_env(self):
        out = self.tmp / "hook.json"
        script = ("import json,os,sys; d=json.load(sys.stdin); "
                  f"d['env']=os.environ['KFLEET_EVENT']; open({str(out)!r},'w').write(json.dumps(d))")
        hook = CommandHook(f'"{sys.executable}" -c "{script}"', ["COMPLETE"])
        event = NotificationEvent(
            "COMPLETE", "done; rm -rf /", job_id="j1",
            kaggle_version="7", version_label="CIFAR100_seed44_baseline",
            version_source="push_ack",
        )
        self.assertTrue(hook.send(event)["ok"])
        data = json.loads(out.read_text())
        self.assertEqual((data["env"], data["job_id"], data["message"]), ("COMPLETE", "j1", "done; rm -rf /"))
        self.assertEqual(data["kaggle_version"], "7")
        self.assertEqual(data["version_label"], "CIFAR100_seed44_baseline")
        self.assertTrue(hook.send(NotificationEvent("ERROR", "x")).get("skipped"))

    def test_lifecycle_notifications_include_kaggle_version_and_label(self):
        notifier = MagicMock()
        self.runner.notifier = notifier
        job = self.add_job(self.alice, status=JobStatus.SUBMITTED, slug="cifar100-seed44")
        job.submission_phase = "acknowledged"
        job.remote_version_after = "7"
        job.remote_version_source = "push_ack"
        job.version_label = "CIFAR100_seed44_baseline"
        self.runner.save_job(job)

        self.runner.notify_status_transition(None, job)
        pushed = notifier.send.call_args_list[-1].args[0]
        self.assertEqual(pushed.event_type, "PUSHED")
        self.assertEqual(pushed.kaggle_version, "7")
        self.assertEqual(pushed.version_label, "CIFAR100_seed44_baseline")
        self.assertIn("Kaggle version: 7", pushed.text())
        self.assertIn("KaggleFleet version label: CIFAR100_seed44_baseline", pushed.text())

        job = self.runner.get_job(job.id)
        job.status = JobStatus.RUNNING
        self.runner.save_job(job)
        self.runner.notify_status_transition(JobStatus.SUBMITTED, job)
        running = notifier.send.call_args_list[-1].args[0]
        self.assertEqual(running.event_type, "RUNNING")
        self.assertEqual(running.kaggle_version, "7")
        self.assertEqual(running.version_label, "CIFAR100_seed44_baseline")

        job = self.runner.get_job(job.id)
        job.status = JobStatus.COMPLETE
        self.runner.save_job(job)
        self.runner.notify_status_transition(JobStatus.RUNNING, job)
        complete = notifier.send.call_args_list[-1].args[0]
        self.assertEqual(complete.event_type, "COMPLETE")
        self.assertEqual(complete.kaggle_version, "7")
        self.assertEqual(complete.version_label, "CIFAR100_seed44_baseline")

    def test_run_report_notifications_keep_version_context(self):
        from kaggle_fleet.worker import FleetWorker
        from kaggle_fleet.cli import _send_report

        notifier = MagicMock()
        notifier.enabled_events = ["RUN_REPORT"]
        self.runner.notifier = notifier
        job = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="report-seed44")
        job.remote_version_after = "7"
        job.remote_version_source = "push_ack"
        job.version_label = "CIFAR100_seed44_baseline"
        self.runner.save_job(job)

        worker = FleetWorker(
            self.runner, auto_download=False, dispatch=False,
            reload_notifier=False, watchdog=False,
        )
        with patch("kaggle_fleet.run_reports.build_run_report", return_value={}), patch(
            "kaggle_fleet.run_reports.summary_text", return_value="Run report summary"
        ):
            worker._send_run_report(job.id)
        worker_event = notifier.send.call_args.args[0]
        self.assertEqual(worker_event.event_type, "RUN_REPORT")
        self.assertEqual(worker_event.kaggle_version, "7")
        self.assertEqual(worker_event.version_label, "CIFAR100_seed44_baseline")

        notifier.reset_mock()
        _send_report(None, self.runner, "Manual run report", job=job)
        cli_event = notifier.send.call_args.args[0]
        self.assertEqual(cli_event.event_type, "RUN_REPORT")
        self.assertEqual(cli_event.kaggle_version, "7")
        self.assertEqual(cli_event.version_label, "CIFAR100_seed44_baseline")
        self.assertTrue(notifier.send.call_args.kwargs["force"])

    def test_status_notifications_fire_once_per_transition(self):
        notifier = MagicMock()
        self.runner.notifier = notifier
        job = self.add_job(self.alice)
        done = MagicMock(returncode=0, stdout='alice/job has status "KernelWorkerStatus.COMPLETE"', stderr="")
        with patch("subprocess.run", return_value=done):
            self.runner.check_status(job.id)
            self.runner.check_status(job.id)
        events = [c.args[0].event_type for c in notifier.send.call_args_list]
        self.assertEqual(events, ["COMPLETE"])

    def test_failed_status_notification_is_persisted_and_retried_per_channel(self):
        notifier = MagicMock()
        notifier.send.side_effect = [
            [
                {"channel": "telegram", "ok": False},
                {"channel": "webhook", "ok": True},
            ],
            [{"channel": "telegram", "ok": True}],
        ]
        self.runner.notifier = notifier
        job = self.add_job(self.alice)

        self.runner._notify_once("COMPLETE", job, "The run completed while the host was offline.")

        pending = self.storage.load_document(
            "notification_outbox.json", lambda: {"schema_version": 1, "events": []}
        )["events"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["failed_channels"], ["telegram"])
        self.assertNotIn("COMPLETE", self.runner.get_job(job.id).notification_events)

        self.assertEqual(self.runner.retry_pending_notifications(), 1)
        self.assertIn("COMPLETE", self.runner.get_job(job.id).notification_events)
        self.assertEqual(
            notifier.send.call_args_list[1].kwargs["only_channels"], {"telegram"}
        )
        self.assertEqual(
            self.storage.load_document(
                "notification_outbox.json", lambda: {"schema_version": 1, "events": []}
            )["events"],
            [],
        )

    def test_worker_retries_pending_notifications_on_next_tick(self):
        from kaggle_fleet.worker import FleetWorker

        notifier = MagicMock()
        notifier.send.side_effect = [
            [{"channel": "telegram", "ok": False}],
            [{"channel": "telegram", "ok": True}],
        ]
        self.runner.notifier = notifier
        job = self.add_job(self.alice, status=JobStatus.COMPLETE)
        self.runner._notify_once("COMPLETE", job, "Completed during host downtime.")

        # Simulate a new KaggleFleet process loading the same persisted state.
        from kaggle_fleet.kaggle_runner import KaggleRunner

        restarted_runner = KaggleRunner(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            storage=self.storage,
            outputs_dir=self.runner.outputs_dir,
            notifier=notifier,
        )
        worker = FleetWorker(
            restarted_runner,
            reload_notifier=False,
            dispatch=False,
            auto_download=False,
            watchdog=False,
        )
        summary = worker.tick()

        self.assertEqual(summary["notifications_retried"], 1)
        self.assertIn("COMPLETE", restarted_runner.get_job(job.id).notification_events)

    def test_legacy_default_events_are_upgraded_but_custom_events_are_preserved(self):
        from kaggle_fleet.notifications import DEFAULT_EVENTS

        legacy = [
            "COMPLETE",
            "ERROR",
            "CANCELLED",
            "PIPELINE_DONE",
            "TOKEN_INVALID",
            "QUOTA_DIGEST",
        ]

        legacy_path = self.tmp / "legacy" / "notifications.json"
        legacy_path.parent.mkdir(parents=True)
        legacy_path.write_text(
            json.dumps({"events": legacy}),
            encoding="utf-8",
        )

        notifier = Notifier(legacy_path)
        self.assertEqual(notifier.enabled_events, DEFAULT_EVENTS)

        saved = json.loads(legacy_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["events"], DEFAULT_EVENTS)

        # Upgrade the intermediate defaults that predate SUBMISSION_UNKNOWN.
        intermediate_path = self.tmp / "intermediate" / "notifications.json"
        intermediate_path.parent.mkdir(parents=True)
        intermediate_path.write_text(
            json.dumps({
                "events": [
                    "QUEUE_ADDED", "PUSHED", "KAGGLE_QUEUED", "RUNNING",
                    "COMPLETE", "ERROR", "CANCELLED", "PIPELINE_DONE",
                    "TOKEN_INVALID", "QUOTA_DIGEST",
                ]
            }),
            encoding="utf-8",
        )

        intermediate = Notifier(intermediate_path)
        self.assertEqual(intermediate.enabled_events, DEFAULT_EVENTS)
        intermediate_saved = json.loads(
            intermediate_path.read_text(encoding="utf-8")
        )
        self.assertEqual(intermediate_saved["events"], DEFAULT_EVENTS)

        # Migrate the previous defaults while preserving explicitly custom selections.
        pre_external_path = self.tmp / "pre_external" / "notifications.json"
        pre_external_path.parent.mkdir(parents=True)
        pre_external_path.write_text(
            json.dumps({
                "events": [
                    "QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "KAGGLE_QUEUED",
                    "RUNNING", "COMPLETE", "ERROR", "CANCELLED", "PIPELINE_DONE",
                    "TOKEN_INVALID", "QUOTA_DIGEST",
                ]
            }),
            encoding="utf-8",
        )
        pre_external = Notifier(pre_external_path)
        self.assertEqual(pre_external.enabled_events, DEFAULT_EVENTS)

        custom_path = self.tmp / "custom" / "notifications.json"
        custom_path.parent.mkdir(parents=True)
        custom_path.write_text(
            json.dumps({"events": ["ERROR", "RUN_REPORT"]}),
            encoding="utf-8",
        )

        custom = Notifier(custom_path)
        self.assertEqual(custom.enabled_events, ["ERROR", "RUN_REPORT"])

        custom_saved = json.loads(custom_path.read_text(encoding="utf-8"))
        self.assertEqual(custom_saved["events"], ["ERROR", "RUN_REPORT"])

    def test_notifier_errors_never_break_the_runner(self):
        self.runner.notifier = MagicMock()
        self.runner.notifier.send.side_effect = RuntimeError("telegram down")
        job = self.add_job(self.alice)
        failed = MagicMock(returncode=0, stdout='alice/job has status "KernelWorkerStatus.ERROR"', stderr="")
        with patch("subprocess.run", return_value=failed):
            self.assertEqual(self.runner.check_status(job.id).status, JobStatus.ERROR)


class TestUsageReport(Phase1Base):
    def test_report_numbers_and_formats(self):
        out_dir = self.tmp / "out" / "a"
        out_dir.mkdir(parents=True)
        (out_dir / "model.bin").write_bytes(b"x" * 2048)
        self.add_job(self.alice, status=JobStatus.DOWNLOADED, hours=2, runtime=3600, output_dir=str(out_dir))
        self.add_job(self.alice, status=JobStatus.ERROR, hours=1, slug="b")
        self.add_job(self.bob)

        data = build_usage_report(self.runner, since="all")
        rows = {r["username"]: r for r in data["accounts"]}
        a = rows["alice"]
        self.assertEqual((a["jobs"], a["downloaded"], a["error"]), (2, 1, 1))
        self.assertEqual(a["avg_runtime_seconds"], 3600.0)
        self.assertEqual(a["output_bytes"], 2048)
        self.assertGreater(a["avg_overhead_seconds"], 3500)        # 2 h wall - 1 h runtime
        self.assertEqual(rows["bob"]["active_jobs"], 1)
        self.assertEqual(data["totals"]["jobs"], 3)

        for fmt in ("md", "csv", "json", "html"):
            self.assertTrue(render_report(data, fmt))
        with self.assertRaises(ValueError):
            render_report(data, "pdf")

    def test_html_escapes_user_content(self):
        self.mgr.add_account("x", "<script>alert(1)</script>", "api_key", {"key": "k"})
        html = render_report(build_usage_report(self.runner), "html")
        self.assertNotIn("<script>alert", html)
        self.assertIn("&lt;script&gt;", html)

    def test_since_parsing(self):
        now = datetime(2026, 11, 25, 12, tzinfo=UTC)
        self.assertIsNone(parse_since("all", now))
        self.assertEqual(parse_since("7d", now), now - timedelta(days=7))
        self.assertEqual(parse_since("2026-11-01", now), datetime(2026, 11, 1, tzinfo=UTC))
        self.assertEqual(parse_since(None, now), datetime(2026, 11, 21, tzinfo=UTC))
        with self.assertRaises(ValueError):
            parse_since("last tuesday", now)


if __name__ == "__main__":
    unittest.main()
