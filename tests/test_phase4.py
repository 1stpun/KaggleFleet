"""
Roadmap phase 4: run / comparison reports, the sign-in watchdog and quota
digest, and the web panel's queue view, live logs, progress parsing and
artifact browser. No network: `subprocess.run` is the in-memory fake Kaggle CLI.
"""

from __future__ import annotations

import io
import json
import os
import stat
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from kaggle_fleet import cli, config
from kaggle_fleet.models import JobStatus, QueueState, RunOptions
from kaggle_fleet.run_reports import (
    UnsafePathError,
    build_compare_report,
    build_run_report,
    list_output_files,
    log_text,
    parse_progress,
    preview_file,
    render_run_report,
    resolve_inside,
    summary_text,
)
from kaggle_fleet.server.api_handlers import ApiDispatcher, RawResponse
from kaggle_fleet.server.http_server import KaggleFleetServer
from kaggle_fleet.output_manager import OutputError, RemoteOutput, ZipOutputManager
from kaggle_fleet.watchdog import OpsWatchdog, classify_probe
from kaggle_fleet.worker import FleetWorker

from tests.test_phase2 import Phase2Base

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
EVIL_SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


class Phase4Base(Phase2Base):
    def make_outputs(self, slug="exp", metrics=None, history=True, images=True) -> Path:
        out = self.tmp / "out" / slug
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(
            metrics if metrics is not None else {"val_loss": 0.25, "acc": 0.91,
                                                 "best": {"epoch": 7}, "loss_hist": [1.0, 0.5, 0.3]}))
        if history:
            (out / "history.csv").write_text("epoch,loss,val_acc\n1,0.9,0.5\n2,0.5,0.7\n3,0.4,0.8\n")
        if images:
            (out / "plots").mkdir(exist_ok=True)
            (out / "plots" / "loss.png").write_bytes(PNG)
            (out / "plots" / "evil.svg").write_bytes(EVIL_SVG)
        (out / "notes.txt").write_text("<b>not html</b>")
        return out

    def finished_job(self, slug="exp", params=None, **kw):
        out = self.make_outputs(slug, **kw)
        job = self.add_job(self.alice, status=JobStatus.DOWNLOADED, slug=slug,
                           runtime=754.0, output_dir=str(out))
        job.params = params or {"lr": 0.001, "FLEET_CHAIN_INDEX": 1}
        job.last_log_snippet = '[{"time": 754.0, "data": "Epoch 10/10 loss=0.21 val_acc=0.83\\n"}]'
        self.runner.save_job(job)
        return job

    def cli_json(self, *argv):
        buf = io.StringIO()
        with patch.object(cli, "StorageEngine", return_value=self.storage), \
                patch.object(cli, "AccountManager", return_value=self.mgr), \
                patch.object(cli, "NotebookManager", return_value=self.runner.notebook_manager), \
                patch.object(cli, "KaggleRunner", return_value=self.runner), \
                redirect_stdout(buf):
            code = cli.main([*argv, "--json"])
        return code, json.loads(buf.getvalue())


class TestKaggleQuotaCache(Phase4Base):
    @staticmethod
    def quota_proc(gpu_used="24.17h", gpu_remaining="5.83h"):
        payload = json.dumps([
            {
                "resource": "GPU",
                "used": gpu_used,
                "remaining": gpu_remaining,
                "total": "30.00h",
                "refreshAt": "2026-12-05T00:00:00+00:00",
            },
            {
                "resource": "TPU",
                "used": "0.00h",
                "remaining": "20.00h",
                "total": "20.00h",
                "refreshAt": "2026-12-05T00:00:00+00:00",
            },
        ])
        return MagicMock(returncode=0, stdout=payload, stderr="")

    def test_actual_quota_is_cached_per_account(self):
        alice_proc = self.quota_proc("24.17h", "5.83h")
        bob_proc = self.quota_proc("7.50h", "22.50h")

        with patch.object(
            self.mgr, "run_kaggle", side_effect=[alice_proc, bob_proc]
        ) as run:
            alice_first = self.mgr.get_actual_quota(self.alice.id)
            alice_cached = self.mgr.get_actual_quota(self.alice.id)
            bob_first = self.mgr.get_actual_quota(self.bob.id)

        self.assertEqual(alice_first["status"], "fresh")
        self.assertEqual(alice_cached["status"], "fresh")
        self.assertEqual(bob_first["status"], "fresh")
        self.assertEqual(
            alice_first["resources"]["GPU"]["used_hours"], 24.17
        )
        self.assertEqual(
            bob_first["resources"]["GPU"]["used_hours"], 7.5
        )
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            run.call_args_list[0].args[1],
            ["quota", "--format", "json"],
        )
        self.assertEqual(
            run.call_args_list[1].args[1],
            ["quota", "--format", "json"],
        )

    def test_failed_refresh_preserves_last_successful_snapshot_as_stale(self):
        good = self.quota_proc()
        failed = MagicMock(returncode=1, stdout="", stderr="temporary error")

        with patch.object(
            self.mgr, "run_kaggle", side_effect=[good, failed]
        ):
            fresh = self.mgr.get_actual_quota(self.alice.id)
            stale = self.mgr.get_actual_quota(
                self.alice.id, force_refresh=True
            )

        self.assertEqual(fresh["status"], "fresh")
        self.assertEqual(stale["status"], "stale")
        self.assertEqual(stale["fetched_at"], fresh["fetched_at"])
        self.assertEqual(
            stale["resources"]["GPU"]["used_hours"], 24.17
        )
        self.assertIsNotNone(stale["error"])

    def test_invalid_quota_response_is_not_replaced_with_fleet_estimate(self):
        invalid = MagicMock(
            returncode=0, stdout='{"not": "a quota list"}', stderr=""
        )
        with patch.object(self.mgr, "run_kaggle", return_value=invalid):
            result = self.mgr.get_actual_quota(self.alice.id)

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["resources"], {})
        self.assertIsNotNone(result["error"])


# -- progress parsing ------------------------------------------------------------

class TestProgress(Phase4Base):
    def test_keras_epoch_and_metrics(self):
        p = parse_progress("Epoch 1/10\n...\nEpoch 3/10\n120/120 - 4s - loss: 0.4100 - accuracy: 0.8800\n")
        self.assertEqual((p["kind"], p["current"], p["total"]), ("epoch", 3, 10))
        self.assertEqual(p["metrics"], {"loss": 0.41, "accuracy": 0.88})
        self.assertAlmostEqual(p["percent"], 30.0)

    def test_epoch_with_steps_and_key_values(self):
        p = parse_progress("epoch 2/4 step 50/100 loss=0.5 lr=3e-4 time=12.5")
        self.assertEqual(p["step"], 50)
        self.assertAlmostEqual(p["percent"], 37.5)          # (2 - 1 + 0.5) / 4
        self.assertEqual(p["metrics"], {"loss": 0.5, "lr": 3e-4})   # time is ignored

    def test_tqdm_and_percent(self):
        p = parse_progress("train:  45%|████▌     | 450/1000 [00:10<00:12, 44.1it/s]")
        self.assertEqual((p["kind"], p["step"], p["steps"], p["percent"]), ("step", 450, 1000, 45.0))
        self.assertEqual(parse_progress("Downloading 73% done")["percent"], 73.0)

    def test_kaggle_json_log_and_nothing(self):
        raw = json.dumps([{"stream_name": "stdout", "time": 3.0, "data": "Epoch 5/8\n"},
                          {"stream_name": "stdout", "time": 4.0, "data": "loss=0.3\n"}])
        self.assertEqual(log_text(raw), "Epoch 5/8\nloss=0.3\n")
        p = parse_progress(raw)
        self.assertEqual((p["current"], p["metrics"]), (5, {"loss": 0.3}))
        self.assertIsNone(parse_progress("hello world\nall good"))
        self.assertIsNone(parse_progress(""))
        self.assertEqual(log_text("not json"), "not json")


# -- safe output access ------------------------------------------------------------

class TestOutputAccess(Phase4Base):
    def test_resolve_inside_refuses_escapes(self):
        root = self.make_outputs()
        (self.tmp / "secret.txt").write_text("s")
        os.symlink(self.tmp / "secret.txt", root / "link.txt")
        os.symlink(self.tmp, root / "linkdir")
        self.assertEqual(resolve_inside(root, "plots/loss.png"), (root / "plots" / "loss.png").resolve())
        for bad in ("../secret.txt", "/etc/passwd", "plots/../../secret.txt", "link.txt",
                    "linkdir/secret.txt", "", "a\x00b"):
            with self.assertRaises(UnsafePathError, msg=bad):
                resolve_inside(root, bad)
        paths = [f["path"] for f in list_output_files(root)[0]]
        self.assertNotIn("link.txt", paths)
        self.assertFalse(any(p.startswith("linkdir") for p in paths))
        self.assertIn("plots/loss.png", paths)

    def test_preview_kinds(self):
        root = self.make_outputs()
        img = preview_file(root / "plots" / "loss.png")
        self.assertTrue(img["data_uri"].startswith("data:image/png;base64,"))
        table = preview_file(root / "history.csv")
        self.assertEqual(table["columns"], ["epoch", "loss", "val_acc"])
        self.assertEqual(len(table["rows"]), 3)
        self.assertEqual(preview_file(root / "notes.txt")["text"], "<b>not html</b>")
        (root / "blob.bin").write_bytes(b"\x00\x01\x02")
        self.assertEqual(preview_file(root / "blob.bin")["kind"], "binary")

    def test_failed_individual_download_does_not_report_100_percent(self):
        job = self.finished_job("failed-individual-download")
        job.remote_version_after = "7"
        job.remote_version_source = "push_ack"
        self.runner.save_job(job)

        class FailingOutputAdapter:
            def list_outputs(self, _job, _version):
                return [RemoteOutput("metrics.json", 12)]

            def download_output_file(self, *_args, **_kwargs):
                raise OSError("simulated transfer failure")

        manager = ZipOutputManager(self.runner, self.storage, FailingOutputAdapter())
        destination = self.tmp / "failed-selected-files"
        destination.mkdir()
        events = []
        result = manager.download_files(
            job.id, ["metrics.json"], destination,
            version="7", progress_callback=events.append,
        )

        self.assertFalse(result["success"])
        failed_event = next(event for event in events if event.get("stage") == "file_failed")
        self.assertIsNone(failed_event["percent"])
        self.assertIsNone(failed_event["downloaded_bytes"])

    def test_individual_non_zip_outputs_download_with_real_progress_callback(self):
        job = self.finished_job("individual-download")
        job.remote_version_after = "7"
        job.remote_version_source = "push_ack"
        self.runner.save_job(job)

        class FakeOutputAdapter:
            def list_outputs(self, _job, _version):
                return [
                    RemoteOutput("metrics.json", 12),
                    RemoteOutput("history.csv", 18),
                    RemoteOutput("model.pt", 99),
                ]

            def download_output_file(self, _job, _version, name, destination,
                                     *, progress_callback=None):
                payload = b"metrics-data" if name == "metrics.json" else b"history-data-12345"
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                if progress_callback:
                    progress_callback(len(payload), len(payload))
                return destination

        manager = ZipOutputManager(self.runner, self.storage, FakeOutputAdapter())
        destination = self.tmp / "selected-files"
        destination.mkdir()
        events = []
        result = manager.download_files(
            job.id, ["metrics.json", "history.csv"], destination,
            version="7", progress_callback=events.append,
        )
        self.assertTrue(result["success"], result)
        self.assertEqual(set(result["downloaded_files"]), {"metrics.json", "history.csv"})
        self.assertEqual((destination / "metrics.json").read_bytes(), b"metrics-data")
        self.assertTrue(any(event.get("downloaded_bytes", 0) > 0 for event in events))
        self.assertTrue(any(event.get("stage") == "file_complete" for event in events))
        with self.assertRaisesRegex(OutputError, "Checkpoint"):
            manager.download_files(job.id, ["model.pt"], destination, version="7")


# -- run reports ---------------------------------------------------------------------

class TestRunReport(Phase4Base):
    def test_collects_metrics_tables_images_and_params(self):
        job = self.finished_job()
        data = build_run_report(self.runner, job)
        self.assertEqual(data["params"], {"lr": 0.001})              # FLEET_* hidden
        self.assertEqual(data["metrics"]["val_loss"], 0.25)
        self.assertEqual(data["metrics"]["best.epoch"], 7)
        self.assertEqual(data["metrics"]["loss_hist[-1]"], 0.3)
        table = data["tables"][0]
        self.assertEqual((table["file"], table["rows"]), ("history.csv", 3))
        self.assertEqual(table["numeric"]["loss"], {"min": 0.4, "max": 0.9, "last": 0.4})
        self.assertEqual({i["file"] for i in data["images"]}, {"plots/loss.png", "plots/evil.svg"})
        self.assertEqual(data["progress"]["current"], 10)
        self.assertIn("Epoch 10/10", data["log_tail"])
        self.assertIn("val_loss: 0.25", summary_text(data))

    def test_html_is_self_contained_and_escaped(self):
        job = self.finished_job()
        page = render_run_report(build_run_report(self.runner, job), "html")
        self.assertIn('src="data:image/png;base64,', page)
        self.assertIn("data:image/svg+xml;base64,", page)          # SVG only ever inside <img>
        self.assertNotIn("<script", page)
        self.assertIn("Content-Security-Policy", page)
        self.assertNotIn('src="plots/', page)

    def test_markdown_links_relative_to_output_file(self):
        job = self.finished_job()
        md = render_run_report(build_run_report(self.runner, job), "md", link_base=self.tmp)
        self.assertIn("](out/exp/plots/loss.png)", md)
        self.assertIn("| val_loss | 0.25 |", md)
        self.assertIn("## history.csv", md)

    def test_job_without_outputs(self):
        job = self.add_job(self.alice, status=JobStatus.ERROR, slug="broken")
        job.error_message = "CUDA out of memory"
        self.runner.save_job(job)
        data = build_run_report(self.runner, job)
        self.assertIsNone(data["output_dir"])
        md = render_run_report(data, "md")
        self.assertIn("No outputs downloaded yet", md)
        self.assertIn("CUDA out of memory", md)

    def test_compare(self):
        a = self.finished_job("exp-a", params={"lr": 0.001, "seed": 1})
        b = self.finished_job("exp-b", params={"lr": 0.003, "seed": 1},
                              metrics={"val_loss": 0.31, "acc": 0.88})
        data = build_compare_report(self.runner, [a, b])
        params = {r["key"]: r for r in data["params"]}
        self.assertTrue(params["lr"]["differs"])
        self.assertFalse(params["seed"]["differs"])
        metrics = {r["key"]: r for r in data["metrics"]}
        self.assertEqual(metrics["val_loss"]["values"], [0.25, 0.31])
        self.assertEqual((metrics["val_loss"]["min"], metrics["val_loss"]["max"]), (0.25, 0.31))
        self.assertIn("history.csv:loss", [r["key"] for r in data["table_metrics"]])
        self.assertIn("| **lr** | 0.001 | 0.003 |", render_run_report(data, "md"))
        self.assertIn("<h1>Run comparison</h1>", render_run_report(data, "html"))


class TestReportCli(Phase4Base):
    def test_report_run_json_and_file(self):
        job = self.finished_job()
        code, data = self.cli_json("report", "run", job.id)
        self.assertEqual(code, 0)
        self.assertEqual(data["report"]["metrics"]["acc"], 0.91)
        target = self.tmp / "reports" / "r.html"
        code, data = self.cli_json("report", "run", "exp", "-f", "html", "-o", str(target))
        self.assertEqual(code, 0)
        self.assertEqual(data["output_file"], str(target.resolve()))
        self.assertIn("data:image/png;base64,", target.read_text())

    def test_report_run_errors_and_send(self):
        code, data = self.cli_json("report", "run", "nope")
        self.assertEqual(code, 1)
        self.assertIn("not found", data["error"])
        job = self.finished_job()
        self.runner.notifier = None
        code, data = self.cli_json("report", "run", job.id, "--send")
        self.assertEqual(code, 1)
        self.assertIn("notification", data["error"])
        notifier = self.runner.notifier = MagicMock()
        notifier.send.return_value = [{"channel": "telegram", "ok": True}]
        code, data = self.cli_json("report", "run", job.id, "--send")
        self.assertEqual(code, 0)
        event = notifier.send.call_args.args[0]
        self.assertEqual(event.event_type, "RUN_REPORT")
        self.assertTrue(notifier.send.call_args.kwargs["force"])
        self.assertIn("val_loss", event.message)

    def test_report_compare(self):
        self.finished_job("exp-a")
        self.finished_job("exp-b")
        code, data = self.cli_json("report", "compare", "exp-a", "exp-b")
        self.assertEqual(code, 0)
        self.assertEqual(len(data["report"]["runs"]), 2)
        code, data = self.cli_json("report", "compare", "exp-a", "exp-a")
        self.assertEqual(code, 1)


# -- watchdog ------------------------------------------------------------------------

def _proc(code, out="", err=""):
    return MagicMock(returncode=code, stdout=out, stderr=err)


class TestWatchdog(Phase4Base):
    def setUp(self):
        super().setUp()
        self.wd = OpsWatchdog(self.runner)

    def test_classify(self):
        self.assertEqual(classify_probe(0, ""), "valid")
        self.assertEqual(classify_probe(1, "401 Client Error: Unauthorized for url"), "invalid")
        self.assertEqual(classify_probe(1, "403 Client Error: Forbidden for url"), "unknown")
        self.assertEqual(classify_probe(1, "invalid_grant: refresh token expired"), "invalid")
        self.assertEqual(classify_probe(1, "Max retries exceeded (Connection refused)"), "unknown")
        self.assertEqual(classify_probe(1, "429 Too Many Requests"), "unknown")
        self.assertEqual(
            classify_probe(1, "Authentication required to call the Kaggle API; run kaggle auth login"),
            "unknown",
        )
        self.assertEqual(
            classify_probe(1, "Save the token to ~/.kaggle/access_token"), "unknown",
        )
        self.assertEqual(
            classify_probe(1, "No credentials were found; please authenticate"), "unknown",
        )
        self.assertEqual(classify_probe(1, "something odd"), "unknown")

    def test_invalid_sign_in_marks_account_and_alerts_once(self):
        self.enqueue(account="bob")
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(1, err="401 Unauthorized")):
            results = {r["username"]: r for r in self.wd.check_accounts(force=True)}
            self.assertEqual(results["bob"]["status"], "invalid")
            self.assertTrue(results["bob"]["alerted"])
            self.assertEqual(self.mgr.get_account("bob").status, "invalid")
            alerts = self.events("TOKEN_INVALID")
            self.assertEqual({e.username for e in alerts}, {"alice", "bob"})
            bob_alert = [e for e in alerts if e.username == "bob"][0]
            self.assertIn("1 queued run", bob_alert.message)
            self.assertNotIn("k2", bob_alert.message)
            self.wd.check_accounts(force=True)                   # still invalid: no second alert
            self.assertEqual(len(self.events("TOKEN_INVALID")), 2)
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(0, out="ok")):
            self.wd.check_accounts(force=True)
        self.assertEqual(self.mgr.get_account("bob").status, "valid")

    def test_network_errors_never_change_status(self):
        with patch.object(self.mgr, "run_kaggle",
                          return_value=_proc(1, err="ConnectionError: Max retries exceeded")):
            results = self.wd.check_accounts(force=True)
        self.assertEqual({r["result"] for r in results}, {"unknown"})
        self.assertEqual(self.mgr.get_account("alice").status, "valid")
        self.assertEqual(self.events("TOKEN_INVALID"), [])
        with patch.object(self.mgr, "run_kaggle", side_effect=OSError("boom")):
            self.assertEqual(self.wd.probe(self.alice)[0], "unknown")


    def test_generic_auth_setup_message_never_marks_invalid_or_alerts(self):
        output = (
            "Authentication required to call the Kaggle API. "
            "Save the token to ~/.kaggle/access_token."
        )
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(1, err=output)):
            results = self.wd.check_accounts(force=True)
        self.assertEqual({r["result"] for r in results}, {"unknown"})
        self.assertEqual(self.mgr.get_account("alice").status, "valid")
        self.assertEqual(self.mgr.get_account("bob").status, "valid")
        self.assertEqual(self.events("TOKEN_INVALID"), [])

    def test_interval_and_settings(self):
        with patch.object(self.mgr, "run_kaggle", return_value=_proc(0)) as rk:
            self.assertEqual(len(self.wd.check_accounts()), 2)
            self.assertEqual(self.wd.check_accounts(), [])       # not due again for 6 h
            self.assertEqual(rk.call_count, 2)
            later = self.wd._load()["accounts"][self.alice.id]["last_checked_at"]
            from datetime import datetime
            future = datetime.fromisoformat(later) + timedelta(hours=7)
            self.assertEqual(len(self.wd.check_accounts(now=future)), 2)
            self.wd.configure(auth_check_hours=0)
            self.assertEqual(self.wd.check_accounts(now=future + timedelta(days=1)), [])
        with self.assertRaises(ValueError):
            self.wd.configure(auth_check_hours=0.01)
        with self.assertRaises(ValueError):
            self.wd.configure(digest_hours_before_reset=500)
        mode = stat.S_IMODE(os.stat(self.wd.path).st_mode)
        self.assertEqual(mode, 0o600)
        self.assertNotIn("k1", self.wd.path.read_text())

    def test_digest_once_per_quota_week_uses_actual_kaggle_quota(self):
        from datetime import datetime, UTC

        _, reset = config.quota_window(datetime.now(UTC))
        # Fleet job estimates deliberately differ from the actual Kaggle quota.
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=3, runtime=3 * 3600)
        snapshots = {
            self.alice.id: {
                "source": "kaggle", "status": "fresh", "fetched_at": "2026-12-04T00:00:00+00:00",
                "resources": {"GPU": {
                    "used_hours": 24.17, "remaining_hours": 5.83, "total_hours": 30.0,
                    "refresh_at": "2026-12-05T00:00:00+00:00",
                }}, "error": None,
            },
            self.bob.id: {
                "source": "kaggle", "status": "fresh", "fetched_at": "2026-12-04T00:00:00+00:00",
                "resources": {"GPU": {
                    "used_hours": 7.5, "remaining_hours": 22.5, "total_hours": 30.0,
                    "refresh_at": "2026-12-05T00:00:00+00:00",
                }}, "error": None,
            },
        }
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: snapshots[account_id]
        ) as actual_quota:
            early, due = reset - timedelta(hours=30), reset - timedelta(hours=2)
            self.assertFalse(self.wd.digest_due(early))
            self.assertTrue(self.wd.digest_due(due))
            result = self.wd.send_digest(due)

        self.assertTrue(result["sent"])
        self.assertTrue(result["actual_quota_complete"])
        self.assertEqual(result["available_accounts"], 2)
        self.assertEqual(result["gpu_hours"], 31.7)
        self.assertEqual(result["gpu_hours_left"], 28.3)
        self.assertEqual(result["gpu_quota_hours"], 60.0)
        self.assertEqual(actual_quota.call_count, 2)
        msg = self.events("QUOTA_DIGEST")[0].message
        self.assertIn("Actual Kaggle quota: 31.7 h used, 28.3 h remaining of 60.0 h", msg)
        self.assertIn("@alice: 5.8 h left (24.2 used / 30.0 total)", msg)
        self.assertIn("@bob: 22.5 h left (7.5 used / 30.0 total)", msg)
        self.assertNotIn("estimated from runs launched through KaggleFleet", msg)
        self.assertFalse(self.wd.digest_due(due + timedelta(minutes=30)))
        self.assertEqual(self.wd.send_digest(due + timedelta(minutes=30))["sent"], False)
        self.assertTrue(self.wd.status(due)["digest"]["sent_this_week"])
        self.assertTrue(self.wd.digest_due(due + timedelta(days=7)))     # next week again

    def test_digest_marks_unavailable_accounts_and_does_not_substitute_estimates(self):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=3, runtime=3 * 3600)
        snapshots = {
            self.alice.id: {
                "source": "kaggle", "status": "fresh", "fetched_at": "2026-12-04T00:00:00+00:00",
                "resources": {"GPU": {
                    "used_hours": 24.17, "remaining_hours": 5.83, "total_hours": 30.0,
                    "refresh_at": "2026-12-05T00:00:00+00:00",
                }}, "error": None,
            },
            self.bob.id: {
                "source": "kaggle", "status": "unavailable", "fetched_at": None,
                "resources": {}, "error": "Kaggle quota is currently unavailable.",
            },
        }
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: snapshots[account_id]
        ):
            digest = self.wd.build_digest()

        self.assertFalse(digest["actual_quota_complete"])
        self.assertEqual(digest["available_accounts"], 1)
        self.assertEqual(digest["total_accounts"], 2)
        self.assertEqual(digest["gpu_hours"], 24.2)
        self.assertIn("for 1/2 account(s)", digest["message"])
        self.assertIn("@bob: quota unavailable (unavailable)", digest["message"])
        self.assertIn("totals are incomplete", digest["message"])
        self.assertNotIn("3.0 used", digest["message"])

    def test_digest_labels_stale_kaggle_quota_snapshots(self):
        snapshots = {
            self.alice.id: {
                "source": "kaggle", "status": "stale", "fetched_at": "2026-12-03T00:00:00+00:00",
                "resources": {"GPU": {
                    "used_hours": 24.17, "remaining_hours": 5.83, "total_hours": 30.0,
                }}, "error": "refresh failed",
            },
            self.bob.id: {
                "source": "kaggle", "status": "stale", "fetched_at": "2026-12-03T00:00:00+00:00",
                "resources": {"GPU": {
                    "used_hours": 7.5, "remaining_hours": 22.5, "total_hours": 30.0,
                }}, "error": "refresh failed",
            },
        }
        with patch.object(
            self.mgr, "get_actual_quota", side_effect=lambda account_id: snapshots[account_id]
        ):
            digest = self.wd.build_digest()

        self.assertTrue(digest["actual_quota_complete"])
        self.assertIn("stale Kaggle snapshot", digest["message"])

    def test_digest_without_notifier(self):
        self.runner.notifier = None
        result = self.wd.send_digest(force=True)
        self.assertFalse(result["sent"])
        self.assertIn("notification", result["reason"])

    def test_worker_runs_watchdog_and_flag_turns_it_off(self):
        w = FleetWorker(self.runner, reload_notifier=False)
        w.start()
        try:
            summary = w.tick()
        finally:
            w.release()
        self.assertEqual(len(summary["watchdog"]["auth_checks"]), 2)
        self.assertIn(["kernels", "list", "--mine", "--page-size", "1"], self.kaggle.calls)
        w2 = FleetWorker(self.runner, reload_notifier=False, watchdog=False)
        self.assertIsNone(w2.watchdog)

    def test_watchdog_cli(self):
        code, data = self.cli_json("watchdog", "config", "--auth-every", "12", "--digest-before", "0")
        self.assertEqual(code, 0)
        code, data = self.cli_json("watchdog")
        self.assertEqual(data["settings"], {"auth_check_hours": 12.0, "digest_hours_before_reset": 0.0})
        self.assertIsNone(data["digest"]["next_digest_at"])
        code, data = self.cli_json("watchdog", "check", "--account", "bob")
        self.assertEqual([r["username"] for r in data["results"]], ["bob"])
        code, data = self.cli_json("watchdog", "digest")
        self.assertEqual(code, 0)
        self.assertFalse(data["sent"])
        self.assertIn("Actual Kaggle GPU quota is unavailable", data["message"])
        self.assertIn("no fleet estimate was substituted", data["message"])
        code, data = self.cli_json("watchdog", "config")
        self.assertEqual(code, 1)


class TestRunReportNotification(Phase4Base):
    def test_worker_sends_run_report_after_download_when_enabled(self):
        job = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="done")
        job.auto_download = True
        self.runner.save_job(job)
        self.kaggle.status["alice/done"] = "complete"
        self.runner.notifier.enabled_events = ["RUN_REPORT"]
        w = FleetWorker(self.runner, reload_notifier=False, watchdog=False)
        w.start()
        try:
            w.tick()
        finally:
            w.release()
        reports = self.events("RUN_REPORT")
        self.assertEqual(len(reports), 1)
        self.assertIn("alice/done", reports[0].message)


# -- queue priority ------------------------------------------------------------------

class TestQueuePriority(Phase4Base):
    def test_set_priority_pending_only(self):
        a = self.enqueue()
        b = self.enqueue()
        self.queue.set_priority(b.id, 5)
        self.assertEqual([i.id for i in self.queue.list()], [b.id, a.id])
        self.queue.cancel(a.id)
        with self.assertRaises(ValueError):
            self.queue.set_priority(a.id, 9)
        with self.assertRaises(LookupError):
            self.queue.set_priority("q_nope", 1)
        code, data = self.cli_json("queue", "priority", b.id, "-2")
        self.assertEqual((code, data["item"]["priority"]), (0, -2))

    def test_api_priority(self):
        item = self.enqueue()
        api = ApiDispatcher(self.mgr, self.runner.notebook_manager, self.runner, self.storage)
        code, data = api.dispatch("POST", f"/api/queue/{item.id}/priority", body_data={"priority": 3})
        self.assertEqual((code, data["item"]["priority"]), (200, 3))
        self.queue.cancel(item.id)
        code, _ = api.dispatch("POST", f"/api/queue/{item.id}/priority", body_data={"priority": 4})
        self.assertEqual(code, 400)
        self.assertEqual(self.queue.get(item.id).state, QueueState.CANCELLED)


# -- web API ---------------------------------------------------------------------------

class TestPanelApi(Phase4Base):
    def setUp(self):
        super().setUp()
        self.api = ApiDispatcher(self.mgr, self.runner.notebook_manager, self.runner, self.storage)

    def test_accounts_api_exposes_actual_quota_separately_from_fleet_usage(self):
        actual = {
            "source": "kaggle",
            "status": "fresh",
            "fetched_at": "2026-12-02T09:00:00+00:00",
            "resources": {
                "GPU": {
                    "used_hours": 24.17,
                    "remaining_hours": 5.83,
                    "total_hours": 30.0,
                    "refresh_at": "2026-12-05T00:00:00+00:00",
                }
            },
            "error": None,
        }
        fleet_usage = {
            self.alice.id: {
                "gpu_hours": 2.5,
                "tpu_hours": 0.0,
                "active_jobs": 3,
            }
        }

        with patch.object(
            self.mgr, "get_actual_quota", return_value=actual
        ) as get_quota, patch.object(
            self.runner, "gpu_usage_by_account", return_value=fleet_usage
        ):
            code, data = self.api.dispatch("GET", "/api/accounts")

        self.assertEqual(code, 200)
        alice = next(a for a in data["accounts"] if a["id"] == self.alice.id)
        self.assertEqual(alice["quota_actual"], actual)
        self.assertEqual(alice["usage"]["gpu_hours"], 2.5)
        self.assertEqual(alice["usage"]["active_jobs"], 3)
        self.assertEqual(get_quota.call_count, len(data["accounts"]))
        self.assertEqual(alice["credentials"], {})

    def test_manual_account_quota_refresh_endpoint(self):
        actual = {
            "source": "kaggle",
            "status": "fresh",
            "fetched_at": "2026-12-02T09:00:00+00:00",
            "resources": {},
            "error": None,
        }
        with patch.object(
            self.mgr, "get_actual_quota", return_value=actual
        ) as get_quota:
            code, data = self.api.dispatch(
                "POST",
                f"/api/accounts/{self.alice.id}/quota/refresh",
                body_data={},
            )

        self.assertEqual(code, 200)
        self.assertEqual(data["quota_actual"], actual)
        get_quota.assert_called_once_with(
            self.alice.id, force_refresh=True
        )

    def test_files_listing_preview_and_traversal(self):
        job = self.finished_job()
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files")
        self.assertEqual(code, 200)
        self.assertIn("plots/loss.png", [f["path"] for f in data["files"]])
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files", "path=history.csv")
        self.assertEqual((code, data["kind"]), (200, "table"))
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files", "path=plots/evil.svg")
        self.assertTrue(data["data_uri"].startswith("data:image/svg+xml;base64,"))
        for bad in ("../../hub/accounts.json", "/etc/passwd", "%2e%2e/x"):
            code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/files", f"path={bad}")
            self.assertIn(code, (403, 404), bad)
        code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/files", "path=missing.txt")
        self.assertEqual(code, 404)

    def test_outputs_outside_outputs_dir_are_not_served(self):
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "a.txt").write_text("x")
        job = self.add_job(self.alice, status=JobStatus.DOWNLOADED, slug="far", output_dir=str(elsewhere))
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/files")
        self.assertEqual(code, 403)
        code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=html")
        self.assertEqual(code, 403)

    def test_report_endpoints(self):
        job = self.finished_job()
        code, raw = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=html")
        self.assertEqual(code, 200)
        self.assertIsInstance(raw, RawResponse)
        self.assertIn("sandbox", raw.headers["Content-Security-Policy"])
        self.assertIn(b"data:image/png;base64,", raw.body)
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=md")
        self.assertIn("# Run report", data["rendered"])
        code, _ = self.api.dispatch("GET", f"/api/runs/{job.id}/report", "format=pdf")
        self.assertEqual(code, 400)
        self.finished_job("exp-2")
        code, data = self.api.dispatch("GET", "/api/reports/compare", f"jobs={job.id},exp-2")
        self.assertEqual((code, len(data["report"]["runs"])), (200, 2))
        code, _ = self.api.dispatch("GET", "/api/reports/compare", f"jobs={job.id}")
        self.assertEqual(code, 400)
        code, data = self.api.dispatch("GET", "/api/reports/usage")
        self.assertEqual(code, 200)
        self.assertNotIn("credentials", json.dumps(data))

    def test_runs_list_progress_and_logs_text(self):
        job = self.add_job(self.alice, status=JobStatus.RUNNING, slug="live")
        job.last_log_snippet = "Epoch 4/8 loss=0.7"
        self.runner.save_job(job)
        code, data = self.api.dispatch("GET", "/api/runs")
        live = [j for j in data["jobs"] if j["id"] == job.id][0]
        self.assertEqual(live["progress"]["current"], 4)
        code, data = self.api.dispatch("GET", f"/api/runs/{job.id}/logs")
        self.assertEqual(data["text"], "x")                         # FakeKaggle log entry data

    def test_runs_list_pagination_status_search_and_account_filters(self):
        for index in range(5):
            job = self.add_job(
                self.alice,
                status=JobStatus.ERROR,
                slug=f"broken-{index}",
            )
            job.error_message = "CUDA out of memory"
            self.runner.save_job(job)

        self.add_job(
            self.alice,
            status=JobStatus.DOWNLOADED,
            slug="good-run",
        )

        other_account_job = self.add_job(
            self.bob,
            status=JobStatus.ERROR,
            slug="other-account-error",
        )
        other_account_job.error_message = "Different failure"
        self.runner.save_job(other_account_job)

        code, first = self.api.dispatch(
            "GET", "/api/runs", "limit=2&offset=0"
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(first["jobs"]), 2)
        self.assertEqual(first["total"], 7)
        self.assertEqual(first["offset"], 0)
        self.assertEqual(first["limit"], 2)

        code, last = self.api.dispatch(
            "GET", "/api/runs", f"limit=2&offset={first['total'] - 1}"
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(last["jobs"]), 1)

        code, succeeded = self.api.dispatch(
            "GET", "/api/runs", "status=COMPLETE,DOWNLOADED&limit=50"
        )
        self.assertEqual(code, 200)
        self.assertEqual(
            [job["kernel_slug"] for job in succeeded["jobs"]],
            ["good-run"],
        )
        self.assertGreaterEqual(succeeded["counts"]["ERROR"], 6)

        code, searched = self.api.dispatch(
            "GET", "/api/runs", "q=out%20of%20MEMORY&limit=50"
        )
        self.assertEqual(code, 200)
        self.assertEqual(searched["total"], 5)

        code, exact = self.api.dispatch(
            "GET", "/api/runs", "q=broken-3&status=ERROR"
        )
        self.assertEqual(code, 200)
        self.assertEqual(
            [job["kernel_slug"] for job in exact["jobs"]],
            ["broken-3"],
        )

        code, account_page = self.api.dispatch(
            "GET", "/api/runs", f"account={self.alice.id}&limit=50"
        )
        self.assertEqual(code, 200)
        self.assertEqual(account_page["total"], 6)
        self.assertTrue(
            all(job["account_id"] == self.alice.id for job in account_page["jobs"])
        )

    def test_watchdog_endpoints(self):
        code, data = self.api.dispatch("GET", "/api/watchdog")
        self.assertEqual(code, 200)
        self.assertEqual(len(data["accounts"]), 2)
        self.assertNotIn("credentials", json.dumps(data))
        code, data = self.api.dispatch("POST", "/api/watchdog/check", body_data={})
        self.assertEqual({r["result"] for r in data["results"]}, {"valid"})
        code, data = self.api.dispatch("POST", "/api/watchdog/config",
                                       body_data={"auth_check_hours": 2})
        self.assertEqual(data["settings"]["auth_check_hours"], 2.0)
        code, _ = self.api.dispatch("POST", "/api/watchdog/config", body_data={"auth_check_hours": -1})
        self.assertEqual(code, 400)

    def test_selected_output_download_starts_background_task_and_task_is_queryable(self):
        job = self.finished_job("download-test")
        job.remote_version_after = "7"
        job.remote_version_source = "push_ack"
        self.runner.save_job(job)
        destination = self.runner.outputs_dir / "downloads"
        destination.mkdir(parents=True)
        task = {
            "id": "dl_test123", "job_id": job.id, "status": "queued",
            "files_total": 2, "files_completed": 0,
        }
        with patch.object(self.api.output_download_tasks, "start", return_value=task) as start:
            code, data = self.api.dispatch(
                "POST", f"/api/runs/{job.id}/download",
                body_data={"files": ["metrics.json", "history.csv"],
                           "destination": str(destination), "version": "7"},
            )
        self.assertEqual(code, 202)
        self.assertEqual(data["task"]["id"], "dl_test123")
        self.assertEqual(start.call_args.args[:3], (
            job.id, ["metrics.json", "history.csv"], str(destination),
        ))
        self.assertEqual(start.call_args.kwargs["version"], "7")

        with patch.object(self.api.output_download_tasks, "get", return_value=task):
            code, data = self.api.dispatch("GET", "/api/downloads/dl_test123")
        self.assertEqual(code, 200)
        self.assertEqual(data["task"]["status"], "queued")

    def test_selected_output_download_rejects_missing_file_list(self):
        job = self.finished_job("download-missing-files")
        code, data = self.api.dispatch(
            "POST", f"/api/runs/{job.id}/download", body_data={"files": []}
        )
        self.assertEqual(code, 400)
        self.assertIn("files", data["error"])

    def test_unknown_download_task_returns_404(self):
        code, data = self.api.dispatch("GET", "/api/downloads/dl_missing")
        self.assertEqual(code, 404)
        self.assertIn("not found", data["error"].lower())


class TestHttpLayer(Phase4Base):
    def setUp(self):
        super().setUp()
        self.server = KaggleFleetServer(host="127.0.0.1", port=0, account_manager=self.mgr,
                                        notebook_manager=self.runner.notebook_manager,
                                        runner=self.runner, storage=self.storage)
        self.server.httpd.RequestHandlerClass.log_stream_interval = 0.01
        self.server.start_background()
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def get(self, path, headers=None):
        req = urllib.request.Request(self.base + path, headers=headers or {})
        return urllib.request.urlopen(req, timeout=10)

    @staticmethod
    def events(body: str) -> list[tuple[str, dict]]:
        out = []
        for block in body.split("\n\n"):
            lines = dict(ln.split(": ", 1) for ln in block.splitlines() if ": " in ln)
            if "event" in lines:
                out.append((lines["event"], json.loads(lines["data"])))
        return out

    def test_account_stream_terminates_local_cli_on_exit(self):
        proc = MagicMock()
        proc.poll.return_value = None
        proc.stdout = MagicMock()

        with patch(
            "kaggle_fleet.account_manager.subprocess.Popen",
            return_value=proc,
        ), patch.object(self.mgr, "pull_refreshed_credentials") as pull:
            with self.mgr.stream_kaggle(
                self.alice,
                ["kernels", "logs", "alice/stream/2", "--follow"],
            ) as active:
                self.assertIs(active, proc)

        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=5)
        proc.stdout.close.assert_called_once()
        pull.assert_called_once_with(self.alice)

    def test_runner_stream_pins_acknowledged_version(self):
        job = self.add_job(
            self.alice, status=JobStatus.RUNNING, slug="pinned"
        )
        job.remote_version_source = "push_ack"
        job.remote_version_after = "2"
        self.runner.save_job(job)

        observed = {}
        sentinel = object()

        @contextmanager
        def fake_stream(account, command):
            observed["account"] = account.id
            observed["command"] = command
            yield sentinel

        with patch.object(self.mgr, "stream_kaggle", side_effect=fake_stream):
            with self.runner.stream_logs(job.id) as active:
                self.assertIs(active, sentinel)

        self.assertEqual(observed["account"], self.alice.id)
        self.assertEqual(
            observed["command"],
            ["kernels", "logs", f"{job.kernel_id}/2", "--follow"],
        )

    def test_runner_streams_external_latest_run_with_identity_guards(self):
        job = self.add_job(
            self.alice, status=JobStatus.RUNNING, slug="external-live"
        )
        job.run_origin = "external"
        job.external_run_key = "2026-12-03T12:00:00.000000+00:00"
        self.runner.save_job(job)

        observed = {}
        sentinel = object()

        @contextmanager
        def fake_stream(account, command):
            observed["account"] = account.id
            observed["command"] = command
            yield sentinel

        with patch.object(
            self.runner, "verify_external_run_identity", return_value=job
        ) as verify, patch.object(
            self.mgr, "stream_kaggle", side_effect=fake_stream
        ):
            with self.runner.stream_logs(job.id) as active:
                self.assertIs(active, sentinel)

        self.assertEqual(verify.call_count, 2)
        self.assertEqual(observed["account"], self.alice.id)
        self.assertEqual(
            observed["command"],
            ["kernels", "logs", job.kernel_id, "--follow"],
        )

    def test_log_stream_sends_deltas_until_finished(self):
        job = self.add_job(
            self.alice, status=JobStatus.RUNNING, slug="stream"
        )
        job.remote_version_source = "push_ack"
        job.remote_version_after = "2"
        self.runner.save_job(job)

        self.kaggle.status[job.kernel_id] = "complete"

        class ChunkReader:
            def __init__(self, chunks):
                self.chunks = iter(chunks)

            def read(self, _size):
                return next(self.chunks, b"")

        @contextmanager
        def fake_stream(job_id):
            self.assertEqual(job_id, job.id)
            proc = MagicMock()
            vietnamese = "Tiếng Việt".encode()
            proc.stdout = ChunkReader([
                b"Epoch 1/2\n",
                vietnamese[:4],
                vietnamese[4:],
                b"\nEpoch 2/2 loss=0.1\n",
            ])
            proc.wait.return_value = 0
            yield proc

        with patch.object(
            self.runner, "stream_logs", side_effect=fake_stream
        ):
            resp = self.get(f"/api/runs/{job.id}/logs/stream")
            self.assertEqual(
                resp.headers["Content-Type"],
                "text/event-stream; charset=utf-8",
            )
            body = resp.read().decode("utf-8")
            self.assertTrue(body.startswith("retry: 30000" + chr(10) * 2))

        evs = self.events(body)
        logs_ev = [data for event, data in evs if event == "log"]
        combined_logs = "".join(item["append"] for item in logs_ev)
        self.assertEqual(
            combined_logs,
            "Epoch 1/2\nTiếng Việt\nEpoch 2/2 loss=0.1\n",
        )
        progress_ev = [data for event, data in evs if event == "progress"]
        self.assertTrue(progress_ev)
        self.assertEqual(progress_ev[-1]["metrics"], {"loss": 0.1})
        self.assertEqual(
            self.runner.get_job(job.id).last_log_snippet,
            "Epoch 1/2" + chr(10) + "Tiếng Việt" + chr(10) + "Epoch 2/2 loss=0.1",
        )
        self.assertEqual(
            evs[-1],
            ("end", {"reason": "finished", "status": JobStatus.COMPLETE}),
        )

    def test_external_run_log_stream_is_available_to_dashboard(self):
        job = self.add_job(
            self.alice, status=JobStatus.RUNNING, slug="external-live-http"
        )
        job.run_origin = "external"
        job.external_run_key = "2026-12-03T12:00:00.000000+00:00"
        self.runner.save_job(job)

        class ChunkReader:
            def __init__(self):
                self.chunks = iter([b"external epoch 1/2\n", b"loss=0.25\n", b""])

            def read(self, _size):
                return next(self.chunks)

        @contextmanager
        def fake_stream(account, command):
            self.assertEqual(account.id, self.alice.id)
            self.assertEqual(command, ["kernels", "logs", job.kernel_id, "--follow"])
            proc = MagicMock()
            proc.stdout = ChunkReader()
            proc.wait.return_value = 0
            yield proc

        with patch.object(
            self.runner, "verify_external_run_identity", return_value=job
        ) as verify, patch.object(
            self.mgr, "stream_kaggle", side_effect=fake_stream
        ), patch(
            "kaggle_fleet.server.http_server.worker_status",
            return_value={"running": True},
        ):
            response = self.get(f"/api/runs/{job.id}/logs/stream")
            body = response.read().decode("utf-8")

        events = self.events(body)
        log_text_value = "".join(
            event["append"] for kind, event in events if kind == "log"
        )
        self.assertIn("external epoch 1/2", log_text_value)
        self.assertIn("loss=0.25", log_text_value)
        self.assertGreaterEqual(verify.call_count, 2)
        self.assertEqual(events[-1][0], "end")

    def test_external_log_stream_stops_when_a_newer_run_replaces_it(self):
        job = self.add_job(
            self.alice, status=JobStatus.RUNNING, slug="external-superseded-stream"
        )
        job.run_origin = "external"
        job.external_run_key = "2026-12-03T12:00:00.000000+00:00"
        self.runner.save_job(job)

        class DelayedReader:
            def __init__(self):
                self.index = 0

            def read(self, _size):
                self.index += 1
                if self.index == 1:
                    return b"old run: epoch 1\n"
                if self.index == 2:
                    time.sleep(0.25)
                    return b"new run content must not leak\n"
                return b""

        checks = {"count": 0}

        def verify_identity(job_id):
            self.assertEqual(job_id, job.id)
            checks["count"] += 1
            if checks["count"] >= 3:
                current = self.runner.get_job(job.id)
                current.status = JobStatus.UNKNOWN
                current.status_uncertain = True
                current.error_message = "A newer Kaggle run may have replaced this external run."
                self.runner.save_job(current)
                raise RuntimeError(current.error_message)
            return job

        @contextmanager
        def fake_stream(account, command):
            self.assertEqual(account.id, self.alice.id)
            self.assertEqual(command, ["kernels", "logs", job.kernel_id, "--follow"])
            proc = MagicMock()
            proc.stdout = DelayedReader()
            proc.wait.return_value = 0
            yield proc

        with patch.object(
            self.runner, "verify_external_run_identity", side_effect=verify_identity
        ), patch.object(
            self.mgr, "stream_kaggle", side_effect=fake_stream
        ), patch(
            "kaggle_fleet.server.http_server.worker_status",
            return_value={"running": True},
        ):
            response = self.get(f"/api/runs/{job.id}/logs/stream")
            body = response.read().decode("utf-8")

        events = self.events(body)
        log_text_value = "".join(
            event["append"] for kind, event in events if kind == "log"
        )
        self.assertIn("old run: epoch 1", log_text_value)
        self.assertNotIn("new run content", log_text_value)
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.UNKNOWN)
        self.assertTrue(self.runner.get_job(job.id).status_uncertain)
        self.assertEqual(events[-1][1]["reason"], "outcome_unknown")

    def test_log_stream_guards(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/runs/nope/logs/stream")
        self.assertEqual(ctx.exception.code, 404)
        job = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="x")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get(f"/api/runs/{job.id}/logs/stream", {"Origin": "https://evil.example"})
        self.assertEqual(ctx.exception.code, 403)
        handler = self.server.httpd.RequestHandlerClass
        for _ in range(4):
            handler.log_streams.acquire()
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.get(f"/api/runs/{job.id}/logs/stream")
            self.assertEqual(ctx.exception.code, 429)
        finally:
            for _ in range(4):
                handler.log_streams.release()

    def test_html_report_headers(self):
        job = self.finished_job()
        resp = self.get(f"/api/runs/{job.id}/report?format=html")
        self.assertTrue(resp.headers["Content-Type"].startswith("text/html"))
        self.assertIn("sandbox", resp.headers["Content-Security-Policy"])
        self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")
        self.assertIn(b"Run report", resp.read())


class TestPreflightQuotaAuthority(Phase4Base):
    def _fresh_quota(self, remaining, total=30.0):
        return {
            "source": "kaggle",
            "status": "fresh",
            "fetched_at": "2026-12-19T00:00:00+00:00",
            "resources": {"GPU": {
                "used_hours": total - remaining,
                "remaining_hours": remaining,
                "total_hours": total,
                "refresh_at": "2026-12-20T00:00:00+00:00",
            }},
            "error": None,
        }

    def test_fresh_actual_quota_overrides_higher_fleet_estimate(self):
        self.add_job(self.alice, status=JobStatus.COMPLETE, hours=20, runtime=20 * 3600)
        with patch.object(self.mgr, "get_actual_quota", return_value=self._fresh_quota(8.0)):
            checks = self.runner.preflight_check(
                __import__("kaggle_fleet.models", fromlist=["RunOptions"]).RunOptions(
                    notebook="train.ipynb"
                ),
                self.alice,
            )
        codes = {item["code"] for item in checks}
        self.assertNotIn("quota_exhausted", codes)
        self.assertNotIn("quota_unverified", codes)

    def test_fresh_actual_zero_remaining_is_hard_block(self):
        with patch.object(self.mgr, "get_actual_quota", return_value=self._fresh_quota(0.0)):
            checks = self.runner.preflight_check(
                __import__("kaggle_fleet.models", fromlist=["RunOptions"]).RunOptions(
                    notebook="train.ipynb"
                ),
                self.alice,
            )
        quota = [item for item in checks if item["code"] == "quota_exhausted"]
        self.assertEqual(len(quota), 1)
        self.assertEqual(quota[0]["level"], "error")
        self.assertIn("Kaggle reports", quota[0]["message"])

    def test_stale_or_unavailable_quota_never_hard_blocks_by_estimate(self):
        snapshots = [
            {
                "source": "kaggle", "status": "stale", "fetched_at": "2026-12-18T00:00:00+00:00",
                "resources": {"GPU": {
                    "used_hours": 29.0, "remaining_hours": 1.0, "total_hours": 30.0,
                }}, "error": "offline",
            },
            {"source": "kaggle", "status": "unavailable", "resources": {}, "error": "offline"},
        ]
        for snapshot in snapshots:
            with self.subTest(status=snapshot["status"]), patch.object(
                self.mgr, "get_actual_quota", return_value=snapshot
            ), patch.object(
                self.runner,
                "gpu_usage_by_account",
                return_value={self.alice.id: {"gpu_hours": 35.0, "tpu_hours": 0.0,
                                              "active_jobs": 0, "active_accelerator_jobs": 0}},
            ):
                checks = self.runner.preflight_check(
                    RunOptions(notebook="train.ipynb"),
                    self.alice,
                )
            self.assertNotIn("quota_exhausted", {item["code"] for item in checks})
            self.assertIn("quota_unverified", {item["code"] for item in checks})

    def test_unavailable_quota_with_no_usage_does_not_add_warning(self):
        with patch.object(
            self.mgr,
            "get_actual_quota",
            return_value={"source": "kaggle", "status": "unavailable", "resources": {}},
        ):
            checks = self.runner.preflight_check(
                RunOptions(notebook="train.ipynb"), self.alice
            )
        codes = {item["code"] for item in checks}
        self.assertNotIn("quota_unverified", codes)
        self.assertNotIn("quota_low", codes)

    def test_estimated_low_quota_is_warning_not_unverified_or_hard_block(self):
        with patch.object(
            self.mgr,
            "get_actual_quota",
            return_value={"source": "kaggle", "status": "unavailable", "resources": {}},
        ), patch.object(
            self.runner,
            "gpu_usage_by_account",
            return_value={self.alice.id: {"gpu_hours": 28.5, "tpu_hours": 0.0,
                                          "active_jobs": 0, "active_accelerator_jobs": 0}},
        ):
            checks = self.runner.preflight_check(
                RunOptions(notebook="train.ipynb"), self.alice
            )
        quota = [item for item in checks if item["code"].startswith("quota_")]
        self.assertEqual([item["code"] for item in quota], ["quota_low"])
        self.assertEqual(quota[0]["level"], "warning")
        self.assertIn("not a hard limit", quota[0]["message"])

    def test_blocked_notebook_does_not_fetch_kaggle_quota(self):
        with patch.object(self.mgr, "get_actual_quota") as get_quota:
            checks = self.runner.preflight_check(
                RunOptions(notebook="empty.ipynb"), self.alice
            )
        self.assertIn("no_code", {item["code"] for item in checks})
        get_quota.assert_not_called()
