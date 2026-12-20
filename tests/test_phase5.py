"""
Roadmap phase 5 plus `kfleet run stop`:

* stopping a run (delete the kernel on Kaggle), from the runner, CLI and REST API;
* account inventory export and encrypted migration bundles (`account export|restore`);
* the stdio MCP server (`kfleet mcp`).

Kaggle is the in-memory fake from phase 2. Bundle tests use the real `openssl`
executable and are skipped where it is missing or lacks `enc -pbkdf2`.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from kaggle_fleet import account_bundle as ab
from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.mcp_server import McpServer
from kaggle_fleet.models import JobStatus, QueueState, RunOptions
from kaggle_fleet.scheduler import stop_run
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.storage import StorageEngine

from tests.test_phase1 import Phase1Base
from tests.test_phase2 import FakeKaggle, Phase2Base

SRC = str(Path(__file__).resolve().parents[1] / "src")


class StopKaggle(FakeKaggle):
    """FakeKaggle that also understands `kernels delete`."""

    def __init__(self) -> None:
        super().__init__()
        self.delete_reply = (0, "Kernel {} deleted successfully")
        self.deleted: list[str] = []

    def __call__(self, cmd, *a, **kw):
        args = list(cmd[1:])
        if args[:2] == ["kernels", "delete"]:
            self.calls.append(args)
            code, text = self.delete_reply
            if code == 0:
                self.deleted.append(args[2])
                self.status.pop(args[2], None)
            return MagicMock(returncode=code, stdout=text.format(args[2]), stderr="")
        if args[:2] == ["kernels", "status"] and args[2] in self.deleted:
            self.calls.append(args)
            return MagicMock(returncode=1, stdout="", stderr="404 Not Found")
        return super().__call__(cmd, *a, **kw)


class StopBase(Phase2Base):
    def setUp(self):
        super().setUp()
        self.kaggle = StopKaggle()
        patcher = patch("subprocess.run", side_effect=self.kaggle)
        patcher.start()
        self.addCleanup(patcher.stop)

    def pushed_job(self, account="alice", slug=None):
        job = self.runner.submit_job(RunOptions(notebook="train.ipynb", account_id=account, slug=slug))
        return self.runner.push_job(job.id)

    def deletes(self):
        return [c for c in self.kaggle.calls if c[:2] == ["kernels", "delete"]]


class TestStopRun(StopBase):
    def test_stop_deletes_kernel_and_marks_cancelled(self):
        job = self.pushed_job()
        self.assertEqual(job.status, JobStatus.SUBMITTED)
        self.assertIsNotNone(job.submitted_at)
        self.assertIsNone(job.started_at)
        result = stop_run(self.runner, job.id)
        self.assertTrue(result["stopped"])
        self.assertEqual(self.deletes(), [["kernels", "delete", job.kernel_id, "-y"]])
        stored = self.runner.get_job(job.id)
        self.assertEqual(stored.status, JobStatus.CANCELLED)
        self.assertIsNotNone(stored.stopped_at)
        self.assertIsNotNone(stored.completed_at)
        self.assertIn("deleted on Kaggle", stored.error_message)
        self.assertEqual(len(self.events("CANCELLED")), 1)

        # Reclaiming the same lifecycle event after reload must not resend it.
        self.runner._notify_once(
            "CANCELLED", stored,
            f"Kernel {job.kernel_id} was stopped (kernel deleted).",
        )
        self.assertEqual(len(self.events("CANCELLED")), 1)

        # Output Kaggle still had was saved first, in a folder of its own.
        saved = result["saved_outputs"]
        self.assertEqual(saved["files"], ["out.txt"])
        self.assertIn(f"before-stop-{job.id}", saved["output_dir"])
        calls = [c[:2] for c in self.kaggle.calls]
        self.assertLess(calls.index(["kernels", "output"]), calls.index(["kernels", "delete"]))

    def test_no_save_outputs(self):
        job = self.pushed_job()
        result = stop_run(self.runner, job.id, save_outputs=False)
        self.assertIsNone(result["saved_outputs"])
        self.assertFalse([c for c in self.kaggle.calls if c[:2] == ["kernels", "output"]])

    def test_run_that_already_finished_is_not_deleted(self):
        job = self.pushed_job()
        self.kaggle.status[job.kernel_id] = "complete"
        result = stop_run(self.runner, job.id)
        self.assertFalse(result["stopped"])
        self.assertEqual(self.deletes(), [])
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.COMPLETE)

    def test_finished_and_superseded_jobs_are_refused(self):
        done = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="done")
        with self.assertRaises(ValueError):
            stop_run(self.runner, done.id)
        first = self.pushed_job(slug="same-slug")
        second = self.pushed_job(slug="same-slug")
        with self.assertRaisesRegex(ValueError, "newer job"):
            stop_run(self.runner, first.id)
        self.assertEqual(self.deletes(), [])
        self.assertTrue(stop_run(self.runner, second.id)["stopped"])

    def test_failed_delete_leaves_job_running(self):
        job = self.pushed_job()
        self.kaggle.delete_reply = (1, "403 Forbidden")
        with self.assertRaisesRegex(RuntimeError, "still going"):
            stop_run(self.runner, job.id)
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.RUNNING)
        # Exit code 0 with an error message is a failure too.
        self.kaggle.delete_reply = (0, "Error: kernel not found")
        with self.assertRaises(RuntimeError):
            stop_run(self.runner, job.id)
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.RUNNING)

    def test_stale_poll_cannot_revive_a_stopped_job(self):
        job = self.pushed_job()
        stale = self.runner.get_job(job.id)              # a poller's copy from before the stop
        stop_run(self.runner, job.id)
        stale.last_log_snippet = "Status check failed: 404"
        self.runner.save_job(stale)
        stored = self.runner.get_job(job.id)
        self.assertEqual(stored.status, JobStatus.CANCELLED)
        self.assertEqual(stored.last_log_snippet, "Status check failed: 404")
        # And polling the deleted kernel leaves it alone.
        self.assertEqual(self.runner.check_status(job.id).status, JobStatus.CANCELLED)

    def test_stopped_run_counts_as_finished_for_quota(self):
        job = self.pushed_job()
        self.assertEqual(self.runner.gpu_usage_by_account()[self.alice.id]["active_jobs"], 1)
        stop_run(self.runner, job.id)
        self.assertEqual(self.runner.gpu_usage_by_account()[self.alice.id]["active_jobs"], 0)

    def test_warns_about_undownloaded_earlier_runs(self):
        earlier = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="train")
        job = self.pushed_job(slug="train")
        result = stop_run(self.runner, job.id, save_outputs=False)
        self.assertTrue(any(earlier.id in w for w in result["warnings"]))

    def test_stopping_a_chunk_cancels_the_rest_of_the_chain(self):
        item = self.enqueue(account="alice", max_chains=3)
        self.queue.dispatch_ready()
        item = self.item(item.id)
        self.assertEqual(item.state, QueueState.DISPATCHED)
        successors = [i for i in self.queue.list() if i.chain_parent == item.id]
        self.assertEqual(len(successors), 1)
        result = stop_run(self.runner, item.job_id, save_outputs=False)
        self.assertEqual(result["cancelled_chunks"], [successors[0].id])
        self.assertEqual(self.item(successors[0].id).state, QueueState.CANCELLED)
        self.assertEqual(self.queue.dispatch_ready(), [])
        self.assertEqual(len(self.kaggle.pushes()), 1)

    def test_queue_cancel_hint_points_to_run_stop(self):
        item = self.enqueue(account="alice")
        self.queue.dispatch_ready()
        with self.assertRaisesRegex(ValueError, "kfleet run stop"):
            self.queue.cancel(item.id)


class TestStopInterfaces(StopBase):
    def run_cli(self, *argv):
        from kaggle_fleet import cli

        buf = io.StringIO()
        with patch.dict(os.environ, {"KAGGLE_FLEET_DIR": str(self.storage.base_dir)}), \
                patch.object(cli, "StorageEngine", lambda: self.storage), redirect_stdout(buf):
            code = cli.main(list(argv) + ["--notebooks-dir", str(self.nb_dir),
                                          "--outputs-dir", str(self.tmp / "out")])
        return code, json.loads(buf.getvalue())

    def test_cli_requires_yes(self):
        job = self.pushed_job()
        code, data = self.run_cli("run", "stop", job.id, "--json")
        self.assertEqual(code, 1)
        self.assertIn("--yes", data["error"])
        self.assertEqual(self.deletes(), [])
        code, data = self.run_cli("run", "stop", job.kernel_slug, "--yes", "--json")
        self.assertEqual(code, 0, data)
        self.assertTrue(data["stopped"])
        self.assertEqual(data["job"]["status"], JobStatus.CANCELLED)
        self.assertEqual(data["kernel_deleted"], job.kernel_id)

    def test_cli_unknown_job(self):
        code, data = self.run_cli("run", "stop", "nope", "--yes", "--json")
        self.assertEqual(code, 1)
        self.assertIn("not found", data["error"])

    def test_api_requires_confirm(self):
        api = ApiDispatcher(account_manager=self.mgr, runner=self.runner, storage=self.storage)
        job = self.pushed_job()
        code, data = api.dispatch("POST", f"/api/runs/{job.id}/stop", body_data={})
        self.assertEqual(code, 400)
        self.assertEqual(self.deletes(), [])
        code, _ = api.dispatch("GET", f"/api/runs/{job.id}/stop")
        self.assertEqual(code, 405)
        code, data = api.dispatch("POST", f"/api/runs/{job.id}/stop",
                                  body_data={"confirm": True, "save_outputs": False})
        self.assertEqual(code, 200, data)
        self.assertTrue(data["stopped"])
        code, data = api.dispatch("POST", f"/api/runs/{job.id}/stop", body_data={"confirm": True})
        self.assertEqual(code, 400)                       # already CANCELLED
        code, data = api.dispatch("POST", "/api/runs/missing/stop", body_data={"confirm": True})
        self.assertEqual(code, 404)


def _openssl_works() -> bool:
    exe = ab.openssl_bin()
    if not exe:
        return False
    try:
        proc = subprocess.run([exe, "enc", "-e", "-aes-256-cbc", "-pbkdf2", "-iter", "1000", "-md",
                               "sha256", "-salt", "-pass", "pass:probe"], input=b"x",
                              capture_output=True, timeout=30)
    except OSError:
        return False
    return proc.returncode == 0


@unittest.skipUnless(_openssl_works(), "openssl with `enc -pbkdf2` is required")
class TestAccountBundle(Phase1Base):
    PASS = "correct horse battery staple"

    def setUp(self):
        super().setUp()
        self.oauth = self.mgr.add_account(
            "Carol", "carol", "oauth_token",
            {"username": "carol", "refresh_token": "rt-secret", "access_token": "at-secret"})
        # Keep the tests fast: the format allows down to MIN_ITERATIONS.
        patcher = patch.object(ab, "PBKDF2_ITERATIONS", ab.MIN_ITERATIONS)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fresh_manager(self, name="new") -> AccountManager:
        return AccountManager(storage=StorageEngine(base_dir=self.tmp / name))

    def bundle(self, **kw):
        return ab.encrypt_bundle(ab.bundle_payload(self.mgr, **kw), self.PASS,
                                 iterations=ab.MIN_ITERATIONS)

    def test_metadata_export_has_no_secrets(self):
        doc = ab.export_metadata(self.mgr)
        text = json.dumps(doc) + ab.metadata_csv(doc)
        for secret in ("k1", "k2", "rt-secret", "at-secret"):
            self.assertNotIn(f'"{secret}"', text)
            self.assertNotIn(f",{secret},", text)
        self.assertNotIn("credentials", text)
        self.assertEqual({a["username"] for a in doc["accounts"]}, {"alice", "bob", "carol"})
        self.assertIn("usage", doc["accounts"][0])
        self.assertIn("quota_reset_at", doc)

    def test_csv_neutralizes_formulas(self):
        self.mgr.update_account("bob", label="=HYPERLINK(\"x\")")
        csv_text = ab.metadata_csv(ab.export_metadata(self.mgr))
        self.assertIn("'=HYPERLINK", csv_text)
        self.assertNotIn(",',", csv_text)                 # empty values stay empty

    def test_roundtrip_and_tamper_detection(self):
        blob = self.bundle()
        self.assertTrue(blob.startswith(ab.MAGIC))
        for secret in (b"rt-secret", b"alice"):
            self.assertNotIn(secret, blob)
        payload = ab.decrypt_bundle(blob, self.PASS)
        by_name = {a["username"]: a for a in payload["accounts"]}
        self.assertEqual(by_name["alice"]["credentials"], {"key": "k1"})
        self.assertEqual(by_name["carol"]["credentials"]["refresh_token"], "rt-secret")

        with self.assertRaisesRegex(ab.BundleError, "Wrong passphrase"):
            ab.decrypt_bundle(blob, self.PASS + "x")
        tampered = bytearray(blob)
        tampered[-5] ^= 1
        with self.assertRaisesRegex(ab.BundleError, "Wrong passphrase"):
            ab.decrypt_bundle(bytes(tampered), self.PASS)
        weak = blob.replace(f'"iter": {ab.MIN_ITERATIONS}'.encode(), b'"iter": 1')
        with self.assertRaises(ab.BundleError):
            ab.decrypt_bundle(weak, self.PASS)
        with self.assertRaisesRegex(ab.BundleError, "not a KaggleFleet"):
            ab.decrypt_bundle(b"hello", self.PASS)

    def test_passphrase_rules_and_never_in_argv(self):
        with self.assertRaises(ab.BundleError):
            ab.encrypt_bundle({"kind": "x"}, "short")
        with self.assertRaises(ab.BundleError):
            ab.encrypt_bundle({"kind": "x"}, "a long passphrase\nwith a newline")
        seen = []
        real_run = subprocess.run

        def spy(cmd, *a, **kw):
            seen.append(list(cmd))
            return real_run(cmd, *a, **kw)

        with patch("subprocess.run", side_effect=spy):
            ab.decrypt_bundle(self.bundle(), self.PASS)
        self.assertTrue(seen)
        for cmd in seen:
            self.assertFalse(any(self.PASS in part for part in cmd), cmd)
            self.assertTrue(any(part.startswith("fd:") for part in cmd))

    def test_bundle_file_is_private_and_not_clobbered(self):
        path = self.tmp / "fleet.enc"
        ab.write_bundle(path, b"data")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        with self.assertRaisesRegex(ab.BundleError, "already exists"):
            ab.write_bundle(path, b"other")
        os.chmod(path, 0o644)
        ab.write_bundle(path, b"other", overwrite=True)
        self.assertEqual(path.read_bytes(), b"other")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        link = self.tmp / "link.enc"
        link.symlink_to(self.tmp / "target.enc")
        with self.assertRaises(ab.BundleError):
            ab.write_bundle(link, b"x", overwrite=True)
        self.assertFalse((self.tmp / "target.enc").exists())

    def test_restore_into_new_machine(self):
        payload = ab.decrypt_bundle(self.bundle(), self.PASS)
        new = self.fresh_manager()
        result = new.restore_accounts(ab.restore_records(payload),
                                      active_id=payload["active_account_id"])
        self.assertEqual(sorted(result["added"]), ["alice", "bob", "carol"])
        alice = new.get_account("alice")
        self.assertEqual(alice.id, self.alice.id)              # ids survive, so do job references
        self.assertEqual(alice.status, "untested")
        self.assertEqual(new.get_active_account_id(), self.alice.id)
        key_file = new.envs_dir / alice.id / "kaggle.json"
        self.assertEqual(json.loads(key_file.read_text())["key"], "k1")
        self.assertEqual(stat.S_IMODE(key_file.stat().st_mode), 0o600)
        carol = new.envs_dir / self.oauth.id / "credentials.json"
        self.assertEqual(json.loads(carol.read_text())["refresh_token"], "rt-secret")

    def test_restore_skips_or_overwrites_existing(self):
        new = self.fresh_manager()
        mine = new.add_account("Alice here", "alice", "api_key", {"key": "old"})
        payload = ab.decrypt_bundle(self.bundle(), self.PASS)
        result = new.restore_accounts(ab.restore_records(payload))
        self.assertIn("alice", result["skipped"])
        self.assertEqual(new.get_account("alice").credentials, {"key": "old"})
        result = new.restore_accounts(ab.restore_records(payload), overwrite=True)
        self.assertIn("alice", result["replaced"])
        alice = new.get_account("alice")
        self.assertEqual((alice.id, alice.label), (mine.id, "Alice here"))
        self.assertEqual(alice.credentials, {"key": "k1"})

    def test_restore_rejects_path_like_ids_and_bad_records(self):
        payload = {"kind": ab.PAYLOAD_KIND, "version": 1, "accounts": [
            {"id": "../../evil", "username": "eve", "auth_type": "api_key",
             "credentials": {"key": "x"}}]}
        records = ab.restore_records(payload)
        new = self.fresh_manager()
        new.restore_accounts(records)
        eve = new.get_account("eve")
        self.assertTrue(eve.id.startswith("acc_eve_"))
        self.assertFalse((self.tmp / "evil").exists())
        for bad in ({"username": "../x", "auth_type": "api_key", "credentials": {}},
                    {"username": "ok", "auth_type": "magic", "credentials": {}},
                    {"username": "ok", "auth_type": "api_key", "credentials": "nope"}):
            with self.assertRaises(ab.BundleError):
                ab.restore_records({"accounts": [bad]})

    def run_cli(self, *argv, state=None):
        from kaggle_fleet import cli

        storage = state or self.storage
        buf = io.StringIO()
        with patch.object(cli, "StorageEngine", lambda: storage), redirect_stdout(buf):
            code = cli.main(list(argv))
        return code, buf.getvalue()

    def test_cli_export_and_restore(self):
        phrase_file = self.tmp / "phrase.txt"
        phrase_file.write_text(self.PASS + "\n")
        out = self.tmp / "backup.enc"
        code, text = self.run_cli("account", "export", "--include-secrets", "--json")
        self.assertEqual(code, 1)
        self.assertIn("-o FILE", json.loads(text)["error"])

        code, text = self.run_cli("account", "export", "--include-secrets", "-o", str(out),
                                  "--passphrase-file", str(phrase_file), "--json")
        self.assertEqual(code, 0, text)
        data = json.loads(text)
        self.assertTrue(data["encrypted"])
        # The CLI echoes the caller-selected path; do not scan it for secrets.
        public_result = {key: value for key, value in data.items() if key != "path"}
        public_text = json.dumps(public_result)
        self.assertNotIn("k1", public_text)
        self.assertNotIn("rt-secret", public_text)

        code, text = self.run_cli("account", "export", "--format", "csv", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(text)["content"].startswith("id,username"))
        code, text = self.run_cli("account", "export", "--json")
        self.assertEqual({a["username"] for a in json.loads(text)["accounts"]},
                         {"alice", "bob", "carol"})

        new_storage = StorageEngine(base_dir=self.tmp / "restored")
        with patch.dict(os.environ, {ab.PASSPHRASE_ENV: "wrong passphrase here"}):
            code, text = self.run_cli("account", "restore", str(out), "--json", state=new_storage)
        self.assertEqual(code, 1)
        self.assertIn("Wrong passphrase", json.loads(text)["error"])
        with patch.dict(os.environ, {ab.PASSPHRASE_ENV: self.PASS}):
            code, text = self.run_cli("account", "restore", str(out), "--json", state=new_storage)
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(json.loads(text)["added"]), ["alice", "bob", "carol"])
        self.assertNotIn("k1", text)


class FakeCli:
    def __init__(self, reply=(0, {"ok": True})):
        self.reply = reply
        self.calls: list[list[str]] = []

    def __call__(self, argv):
        self.calls.append(argv)
        return self.reply


class TestMcpProtocol(unittest.TestCase):
    def rpc(self, server, method, params=None, msg_id=1):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if msg_id is not None:
            msg["id"] = msg_id
        return server.handle(msg)

    def call(self, server, name, arguments):
        return self.rpc(server, "tools/call", {"name": name, "arguments": arguments})["result"]

    def test_initialize_and_list(self):
        server = McpServer(runner=FakeCli())
        reply = self.rpc(server, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                                "clientInfo": {"name": "t", "version": "1"}})
        self.assertEqual(reply["result"]["protocolVersion"], "2025-03-26")
        self.assertIn("tools", reply["result"]["capabilities"])
        self.assertIn("GPU quota", reply["result"]["instructions"])
        reply = self.rpc(server, "initialize", {"protocolVersion": "1999-01-01"})
        self.assertEqual(reply["result"]["protocolVersion"], "2025-11-25")
        self.assertIsNone(self.rpc(server, "notifications/initialized", msg_id=None))
        self.assertEqual(self.rpc(server, "ping")["result"], {})

        tools = {t["name"]: t for t in self.rpc(server, "tools/list")["result"]["tools"]}
        for name in ("list_accounts", "push_notebook", "queue_job", "run_status", "run_logs",
                     "download_outputs", "run_report", "stop_run"):
            self.assertIn(name, tools)
        # Sign-in, account changes and credential export stay with humans.
        for word in ("login", "add_account", "remove", "export", "restore", "notify", "serve"):
            self.assertFalse(any(word in n for n in tools), word)
        self.assertTrue(tools["stop_run"]["annotations"]["destructiveHint"])
        self.assertTrue(tools["list_accounts"]["annotations"]["readOnlyHint"])
        self.assertFalse(tools["push_notebook"]["annotations"]["readOnlyHint"])
        self.assertEqual(tools["stop_run"]["inputSchema"]["required"], ["job", "confirm"])

    def test_rpc_errors(self):
        server = McpServer(runner=FakeCli())
        self.assertEqual(self.rpc(server, "nope")["error"]["code"], -32601)
        reply = self.rpc(server, "tools/call", {"name": "format_disk", "arguments": {}})
        self.assertEqual(reply["error"]["code"], -32602)
        reply = self.rpc(server, "tools/call", {"name": "run_status", "arguments": {"bogus": 1}})
        self.assertEqual(reply["error"]["code"], -32602)
        self.assertEqual(server.handle({"id": 1})["error"]["code"], -32600)
        self.assertEqual(server.handle([])["error"]["code"], -32600)
        batch = server.handle([{"jsonrpc": "2.0", "id": 1, "method": "ping"},
                               {"jsonrpc": "2.0", "method": "notifications/initialized"}])
        self.assertEqual(len(batch), 1)

    def test_serve_loop(self):
        server = McpServer(runner=FakeCli())
        stdin = io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\n\nnot json\n'
                            '{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        stdout = io.StringIO()
        server.serve(stdin, stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(lines[0], {"jsonrpc": "2.0", "id": 1, "result": {}})
        self.assertEqual(lines[1]["error"]["code"], -32700)
        self.assertEqual(len(lines), 2)

    def test_push_arguments(self):
        cli = FakeCli((0, {"success": True, "job": {"id": "job_1"}}))
        server = McpServer(runner=cli)
        self.rpc(server, "initialize", {"protocolVersion": "2025-06-18"})
        result = self.call(server, "push_notebook", {
            "notebook": "train.ipynb", "account": "auto", "params": {"lr": 0.0003, "name": "-x"},
            "datasets": ["a/b"], "strip_outputs": True, "auto_download": False,
            "accelerator": "NvidiaTeslaP100"})
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"]["job"]["id"], "job_1")
        argv = cli.calls[0]
        self.assertEqual(argv[:3], ["run", "push", "train.ipynb"])
        for part in ("--account=auto", "--param=lr=0.0003", '--param=name="-x"', "--dataset=a/b",
                     "--strip-outputs", "--no-download", "--accelerator=NvidiaTeslaP100"):
            self.assertIn(part, argv)

    def test_bad_arguments_never_reach_the_cli(self):
        cli = FakeCli()
        server = McpServer(runner=cli)
        for name, args in (("push_notebook", {"notebook": "--force"}),
                           ("push_notebook", {"notebook": "a.ipynb", "accelerator": "H100"}),
                           ("push_notebook", {"notebook": "a.ipynb", "max_runtime": "10"}),
                           ("push_notebook", {}),
                           ("compare_runs", {"jobs": ["one"]}),
                           ("stop_run", {"job": "job_1"}),
                           ("stop_run", {"job": "job_1", "confirm": "yes"})):
            result = self.call(server, name, args)
            self.assertTrue(result["isError"], (name, args))
        self.assertEqual(cli.calls, [])

    def test_stop_run_with_confirm(self):
        cli = FakeCli((0, {"success": True, "stopped": True}))
        server = McpServer(runner=cli)
        result = self.call(server, "stop_run", {"job": "job_1", "confirm": True, "save_outputs": False})
        self.assertFalse(result["isError"])
        self.assertEqual(cli.calls[0], ["run", "stop", "job_1", "--yes", "--no-save-outputs"])

    def test_failures_and_secret_scrubbing(self):
        server = McpServer(runner=FakeCli((1, {"error": "Job 'x' not found"})))
        self.assertTrue(self.call(server, "run_status", {"job": "x"})["isError"])
        server = McpServer(runner=FakeCli((1, {"success": False, "preflight": []})))
        self.assertTrue(self.call(server, "push_notebook", {"notebook": "a.ipynb"})["isError"])
        leaky = {"accounts": [{"credentials": {"key": "k"}, "nested": {"refresh_token": "r"}}]}
        server = McpServer(runner=FakeCli((0, leaky)))
        self.rpc(server, "initialize", {"protocolVersion": "2024-11-05"})
        text = self.call(server, "list_accounts", {})["content"][0]["text"]
        self.assertNotIn('"k"', text)
        self.assertNotIn('"r"', text)
        self.assertNotIn("structuredContent", self.call(server, "list_accounts", {}))   # old protocol


class TestMcpIntegration(Phase1Base):
    def test_tools_run_the_real_cli(self):
        from kaggle_fleet import cli

        server = McpServer(global_args=[f"--notebooks-dir={self.nb_dir}",
                                        f"--outputs-dir={self.tmp / 'out'}"])
        with patch.object(cli, "StorageEngine", lambda: self.storage):
            accounts = server.call_tool("list_accounts", {})
            notebooks = server.call_tool("list_notebooks", {})
            missing = server.call_tool("run_status", {"job": "nope"})
        data = json.loads(accounts["content"][0]["text"])
        self.assertEqual({a["username"] for a in data["accounts"]}, {"alice", "bob"})
        self.assertTrue(all(a["credentials"] == {} for a in data["accounts"]))
        self.assertNotIn("k1", accounts["content"][0]["text"])
        self.assertIn("train.ipynb", notebooks["content"][0]["text"])
        self.assertTrue(missing["isError"])

    @unittest.skipIf(sys.platform == "win32", "POSIX only")
    def test_stdio_process_keeps_stdout_clean(self):
        env = {**os.environ, "KAGGLE_FLEET_DIR": str(self.storage.base_dir), "PYTHONPATH": SRC,
               "KAGGLE_FLEET_KAGGLE_BIN": shutil.which("false") or "/bin/false"}
        frames = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "list_accounts", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
             "params": {"name": "doctor", "arguments": {}}},
        ]
        proc = subprocess.run(
            [sys.executable, "-m", "kaggle_fleet", "mcp", "--notebooks-dir", str(self.nb_dir)],
            input="".join(json.dumps(f) + "\n" for f in frames), capture_output=True, text=True,
            env=env, timeout=120, cwd=self.tmp)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]   # every line is a frame
        self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4])
        accounts = replies[2]["result"]["structuredContent"]["accounts"]
        self.assertEqual({a["username"] for a in accounts}, {"alice", "bob"})
        self.assertIn("ready on stdio", proc.stderr)


if __name__ == "__main__":
    unittest.main()
