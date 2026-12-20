"""Web panel configuration endpoints: notifications, account edits, datasets,
launch options (params, bridge, local data) and the digest. No network."""

from __future__ import annotations

import json
import os
import stat
from unittest.mock import patch

from kaggle_fleet.models import JobStatus
from kaggle_fleet.server.api_handlers import ApiDispatcher, RawResponse

from tests.test_phase3 import Phase3Base

_ENV = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_FLEET_TELEGRAM")}
TOKEN = "123456789:TEST_ONLY_INVALID_TELEGRAM_TOKEN_000000"


class WebBase(Phase3Base):
    def setUp(self):
        super().setUp()
        env = patch.dict(os.environ, _ENV, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.api = self.make_api()

    def make_api(self, **kw):
        return ApiDispatcher(self.mgr, self.runner.notebook_manager, self.runner, self.storage, **kw)


class TestNotificationApi(WebBase):
    def test_configure_channels_without_leaking_secrets(self):
        code, data = self.api.dispatch("GET", "/api/notifications")
        self.assertEqual((code, data["channels"]), (200, []))
        self.assertTrue(data["command_allowed"])
        self.assertTrue({
            "QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "EXTERNAL_RUN_DETECTED",
            "KAGGLE_QUEUED", "RUNNING"
        }.issubset(set(data["available_events"])))

        code, data = self.api.dispatch("POST", "/api/notifications/telegram",
                                       body_data={"bot_token": TOKEN, "chat_id": "42"})
        self.assertEqual(code, 200)
        code, data = self.api.dispatch("POST", "/api/notifications/webhook",
                                       body_data={"url": "https://hooks.example.com/T0/B0/secretpath"})
        self.assertEqual(code, 200)
        dumped = json.dumps(self.api.dispatch("GET", "/api/notifications")[1])
        self.assertNotIn(TOKEN, dumped)
        self.assertNotIn("secretpath", dumped)
        self.assertIn('"chat_id": "42"', dumped)
        path = self.storage.base_dir / "notifications.json"
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        # The server's runner picks up the new channels right away.
        self.assertTrue(self.runner.notifier.is_configured)

        code, data = self.api.dispatch("POST", "/api/notifications/events",
                                       body_data={"events": ["ERROR", "RUN_REPORT"]})
        self.assertEqual(data["events"], ["ERROR", "RUN_REPORT"])
        code, _ = self.api.dispatch("POST", "/api/notifications/events", body_data={"events": ["NOPE"]})
        self.assertEqual(code, 400)
        code, _ = self.api.dispatch("POST", "/api/notifications/webhook", body_data={"url": "ftp://x"})
        self.assertEqual(code, 400)

        code, data = self.api.dispatch("DELETE", "/api/notifications/webhook")
        self.assertEqual([c["type"] for c in data["channels"]], ["telegram"])
        code, _ = self.api.dispatch("DELETE", "/api/notifications/webhook")
        self.assertEqual(code, 404)

    def test_test_message_reports_results(self):
        self.api.dispatch("POST", "/api/notifications/telegram", body_data={"bot_token": TOKEN, "chat_id": "1"})
        with patch("kaggle_fleet.notifications.Notifier._post_json",
                   side_effect=OSError(f"failed for https://api.telegram.org/bot{TOKEN}/sendMessage")):
            code, data = self.api.dispatch("POST", "/api/notifications/test", body_data={})
        self.assertEqual(code, 200)
        self.assertFalse(data["success"])
        self.assertNotIn(TOKEN, json.dumps(data))

    def test_command_channel_refused_when_exposed(self):
        exposed = self.make_api(allow_command_config=False)
        code, data = exposed.dispatch("POST", "/api/notifications/command", body_data={"run": "touch /tmp/x"})
        self.assertEqual(code, 403)
        self.assertFalse(exposed.dispatch("GET", "/api/notifications")[1]["command_allowed"])
        code, _ = self.api.dispatch("POST", "/api/notifications/command", body_data={"run": "true"})
        self.assertEqual(code, 200)
        code, _ = exposed.dispatch("DELETE", "/api/notifications/command")
        self.assertEqual(code, 403)

    def test_server_binding_controls_command_permission(self):
        from kaggle_fleet.server.http_server import KaggleFleetServer
        srv = KaggleFleetServer(host="127.0.0.1", port=0, account_manager=self.mgr,
                                notebook_manager=self.runner.notebook_manager, runner=self.runner,
                                storage=self.storage)
        self.addCleanup(srv.httpd.server_close)
        self.assertTrue(srv.dispatcher.allow_command_config)


class TestAccountAndLaunchApi(WebBase):
    def test_update_account(self):
        code, data = self.api.dispatch("POST", f"/api/accounts/{self.bob.id}/update",
                                       body_data={"label": "Bob B", "quota_notes": "40h weekly GPU"})
        self.assertEqual((code, data["account"]["label"]), (200, "Bob B"))
        self.assertEqual(data["account"]["credentials"], {})
        self.assertEqual(self.mgr.get_account("bob").quota_notes, "40h weekly GPU")
        code, _ = self.api.dispatch("POST", f"/api/accounts/{self.bob.id}/update", body_data={"label": " "})
        self.assertEqual(code, 400)
        code, _ = self.api.dispatch("POST", "/api/accounts/nope/update", body_data={"label": "x"})
        self.assertEqual(code, 404)

    def test_params_as_lines_and_bridge_implies_attach(self):
        prep = self.add_job(self.alice, status=JobStatus.COMPLETE, slug="prep")
        code, data = self.api.dispatch("POST", "/api/queue", body_data={
            "notebook": "tune.ipynb", "account_id": "auto", "params": ["lr=3e-4", "name=resnet"],
            "depends_on": [prep.id], "bridge_outputs": True})
        self.assertEqual(code, 201, data)
        item = data["item"]
        self.assertEqual(item["options"]["params"], {"lr": 3e-4, "name": "resnet"})
        self.assertTrue(item["attach_outputs"] and item["bridge_outputs"])
        code, data = self.api.dispatch("POST", "/api/queue", body_data={
            "notebook": "tune.ipynb", "params": ["not a param"]})
        self.assertEqual(code, 400)

    def test_local_data_upload_is_rejected_by_confirmation_flow(self):
        data_dir = self.tmp / "localdata"
        data_dir.mkdir()
        (data_dir / "a.csv").write_text("x\\n1\\n")

        code, data = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "tune.ipynb",
            "account_id": "bob",
            "local_data": [str(data_dir)],
            "auto_download": False,
        })
        self.assertEqual(code, 422, data)
        self.assertIn("local_data", data["error"])
        self.assertEqual(self.kaggle.datasets, {})
        self.assertEqual(self.kaggle.pushes(), [])

        code, missing = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "tune.ipynb",
            "account_id": "bob",
            "local_data": [str(self.tmp / "missing")],
            "auto_download": False,
        })
        self.assertEqual(code, 422, missing)
        self.assertIn("local_data", missing["error"])
        self.assertEqual(self.kaggle.datasets, {})
        self.assertEqual(self.kaggle.pushes(), [])

    def test_local_data_not_uploaded_when_preflight_blocks(self):
        data_dir = self.tmp / "d2"
        data_dir.mkdir()
        (data_dir / "a.txt").write_text("x")

        code, data = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "empty.ipynb",
            "account_id": "bob",
            "local_data": [str(data_dir)],
        })
        self.assertEqual(code, 422, data)
        self.assertIn("local_data", data["error"])
        self.assertEqual(self.kaggle.datasets, {})
        self.assertEqual(self.kaggle.pushes(), [])


class TestDatasetAndReportApi(WebBase):
    def test_dataset_sync_and_status(self):
        folder = self.tmp / "My Data"
        folder.mkdir()
        (folder / "f.txt").write_text("x")
        code, data = self.api.dispatch("POST", "/api/datasets/sync",
                                       body_data={"path": str(folder), "account_id": "alice"})
        self.assertEqual(code, 201, data)
        ref = data["dataset"]["ref"]
        self.assertTrue(ref.startswith("alice/"))
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["f.txt"])   # folder untouched
        code, data = self.api.dispatch("GET", "/api/datasets/status", f"ref={ref}&account_id=alice")
        self.assertEqual((code, data["exists"]), (200, True))
        code, _ = self.api.dispatch("POST", "/api/datasets/sync", body_data={"path": str(self.tmp / "nope")})
        self.assertEqual(code, 404)
        code, _ = self.api.dispatch("POST", "/api/datasets/sync",
                                    body_data={"path": str(folder), "slug": "mallory/x"})
        self.assertEqual(code, 400)

    def test_usage_html_and_digest(self):
        code, raw = self.api.dispatch("GET", "/api/reports/usage", "format=html&since=all")
        self.assertIsInstance(raw, RawResponse)
        self.assertIn("sandbox", raw.headers["Content-Security-Policy"])
        code, data = self.api.dispatch("POST", "/api/watchdog/digest", body_data={})
        self.assertEqual(code, 200)
        self.assertFalse(data["sent"])
        self.assertIn(
            "Actual Kaggle GPU quota is unavailable for all 2 account(s)",
            data["message"],
        )
        self.assertIn("no fleet estimate was substituted", data["message"])
        self.assertNotIn("Unused this week", data["message"])
        self.runner.notifier = None
        code, data = self.api.dispatch("POST", "/api/watchdog/digest", body_data={"send": True})
        self.assertEqual(code, 409)
