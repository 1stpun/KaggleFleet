"""Telegram Control Center: private-chat authorization and read-only actions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from kaggle_fleet.models import JobStatus
from kaggle_fleet.notifications import Notifier, NotificationEvent
from kaggle_fleet.telegram_control import TelegramControlBot


class TelegramControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state_dir = Path(self.temp.name)
        self.notifier = Notifier(self.state_dir / "notifications.json")
        self.notifier.configure_telegram(
            "123456:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "12345",
        )
        self.job = SimpleNamespace(
            id="ext_0123456789abcdef01234567",
            account_id="acc_alice",
            username="alice",
            kernel_slug="demo-training",
            kernel_id="alice/demo-training",
            title="Demo training",
            status=JobStatus.RUNNING,
            run_origin="external",
            status_uncertain=False,
        )
        self.runner = Mock()
        self.runner.notifier = self.notifier
        self.runner.list_jobs.return_value = [self.job]
        self.runner.get_job.return_value = self.job
        self.runner.get_logs.return_value = "epoch 1\naccuracy=0.91\n"
        self.runner.check_status.return_value = self.job
        self.account = SimpleNamespace(
            id="acc_alice", username="alice", label="Alice", status="valid", enabled=True,
        )
        self.account_manager = Mock()
        self.account_manager.list_accounts.return_value = [self.account]
        self.account_manager.get_active_account_id.return_value = self.account.id
        self.account_manager.get_account.return_value = self.account
        self.account_manager.get_actual_quota.return_value = {
            "source": "kaggle", "status": "fresh", "resources": {
                "GPU": {
                    "used_hours": 1.5, "total_hours": 30,
                    "remaining_hours": 28.5, "refresh_at": "2026-12-05T00:00:00Z",
                }
            },
        }
        self.output_manager = Mock()
        self.output_manager.list_outputs.return_value = {
            "remote_version": "7",
            "outputs": [{"name": "predictions.zip", "size_bytes": 1234}],
        }
        self.dispatcher = SimpleNamespace(
            output_manager=self.output_manager,
            monitor=SimpleNamespace(status_provider=None),
        )
        self.api_calls = []

        def fake_api(method, payload, timeout):
            self.api_calls.append((method, payload, timeout))
            return {"ok": True, "result": True}

        self.bot = TelegramControlBot(
            self.notifier,
            self.runner,
            self.account_manager,
            self.dispatcher,
            self.state_dir,
            api_call=fake_api,
        )

    def _message_update(self, text: str, *, chat_id: int = 12345,
                        user_id: int = 12345, chat_type: str = "private"):
        return {
            "update_id": 10,
            "message": {
                "chat": {"id": chat_id, "type": chat_type},
                "from": {"id": user_id},
                "text": text,
            },
        }

    def _callback_update(self, data: str, *, chat_id: int = 12345,
                         user_id: int = 12345, chat_type: str = "private"):
        return {
            "update_id": 11,
            "callback_query": {
                "id": "callback-1",
                "from": {"id": user_id},
                "data": data,
                "message": {"chat": {"id": chat_id, "type": chat_type}},
            },
        }

    def _last_message_payload(self):
        messages = [payload for method, payload, _ in self.api_calls if method == "sendMessage"]
        self.assertTrue(messages)
        return messages[-1]

    def test_private_chat_start_sends_inline_main_menu(self):
        self.assertTrue(self.bot.process_update(self._message_update("/start")))
        payload = self._last_message_payload()
        self.assertIn("KaggleFleet", payload["text"])
        keyboard = payload["reply_markup"]["inline_keyboard"]
        callbacks = [button["callback_data"] for row in keyboard for button in row]
        self.assertIn("menu:status", callbacks)
        self.assertIn("menu:runs", callbacks)
        self.assertIn("menu:quota", callbacks)
        self.assertIn("menu:accounts", callbacks)

    def test_unauthorized_user_group_and_other_chat_are_ignored(self):
        self.assertFalse(self.bot.process_update(self._message_update("/status", user_id=999)))
        self.assertFalse(self.bot.process_update(self._message_update("/status", chat_id=999)))
        self.assertFalse(self.bot.process_update(self._message_update("/status", chat_type="group", chat_id=-100)))
        self.assertEqual(self.api_calls, [])

    def test_unauthorized_callback_query_is_ignored(self):
        self.assertFalse(
            self.bot.process_update(
                self._callback_update("menu:status", user_id=999)
            )
        )
        self.assertFalse(
            self.bot.process_update(
                self._callback_update("menu:status", chat_type="group", chat_id=-100)
            )
        )
        self.assertEqual(self.api_calls, [])


    def test_runs_menu_lists_internal_external_and_select_buttons(self):
        self.bot.process_update(self._message_update("/runs"))
        payload = self._last_message_payload()
        self.assertIn("External", payload["text"])
        self.assertIn("alice", payload["text"])
        callbacks = [button.get("callback_data") for row in payload["reply_markup"]["inline_keyboard"] for button in row]
        self.assertIn(f"job:select:{self.job.id}", callbacks)

    def test_job_select_shows_status_logs_outputs_and_kaggle(self):
        self.bot.process_update(self._callback_update(f"job:select:{self.job.id}"))
        payload = self._last_message_payload()
        self.assertIn("External · Kaggle.com", payload["text"])
        callbacks = [button.get("callback_data") for row in payload["reply_markup"]["inline_keyboard"] for button in row]
        self.assertIn(f"job:status:{self.job.id}", callbacks)
        self.assertIn(f"job:logs:{self.job.id}", callbacks)
        self.assertNotIn(f"job:outputs:{self.job.id}", callbacks)
        urls = [button.get("url") for row in payload["reply_markup"]["inline_keyboard"] for button in row]
        self.assertIn("https://www.kaggle.com/code/alice/demo-training", urls)

    def test_logs_callback_fetches_snapshot_and_sends_readable_text(self):
        self.bot.process_update(self._callback_update(f"job:logs:{self.job.id}"))
        payload = self._last_message_payload()
        self.assertIn("epoch 1", payload["text"])
        self.runner.get_logs.assert_called_once_with(self.job.id, follow=False)

    def test_outputs_callback_only_lists_outputs(self):
        self.job.status = JobStatus.COMPLETE
        self.bot.process_update(self._callback_update(f"job:outputs:{self.job.id}"))
        payload = self._last_message_payload()
        self.assertIn("predictions.zip", payload["text"])
        self.output_manager.list_outputs.assert_called_once_with(self.job.id)

    def test_outputs_are_not_queried_until_run_is_terminal(self):
        self.job.status = JobStatus.RUNNING
        self.bot.process_update(self._callback_update(f"job:outputs:{self.job.id}"))
        payload = self._last_message_payload()
        self.assertIn("after Kaggle confirms", payload["text"])
        self.output_manager.list_outputs.assert_not_called()

    def test_quota_callback_uses_actual_kaggle_quota(self):
        self.bot.process_update(self._callback_update(f"quota:{self.account.id}"))
        payload = self._last_message_payload()
        self.assertIn("Actual Kaggle quota", payload["text"])
        self.assertIn("28.5h remaining", payload["text"])
        self.account_manager.get_actual_quota.assert_called_once_with(self.account.id)

    def test_accounts_menu_displays_status_without_credentials(self):
        self.bot.process_update(self._message_update("/accounts"))
        payload = self._last_message_payload()
        self.assertIn("alice: valid, enabled", payload["text"])
        self.assertNotIn("credentials", payload["text"].lower())

    def test_dashboard_requires_explicit_https_url(self):
        self.bot.process_update(self._message_update("/dashboard"))
        self.assertIn("not configured", self._last_message_payload()["text"].lower())

    def test_server_wires_control_bot_when_telegram_is_configured(self):
        from kaggle_fleet.account_manager import AccountManager
        from kaggle_fleet.kaggle_runner import KaggleRunner
        from kaggle_fleet.notebook_manager import NotebookManager
        from kaggle_fleet.server.http_server import KaggleFleetServer
        from kaggle_fleet.storage import StorageEngine
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            storage = StorageEngine(base_dir=root / "state")
            manager = AccountManager(storage=storage)
            notebooks = NotebookManager(notebooks_dir=root / "notebooks")
            notifier = Notifier(storage.base_dir / "notifications.json")
            notifier.configure_telegram(
                "123456:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "12345"
            )
            runner = KaggleRunner(
                account_manager=manager,
                notebook_manager=notebooks,
                storage=storage,
                notifier=notifier,
            )
            with patch.object(TelegramControlBot, "start_background", return_value=True) as start:
                server = KaggleFleetServer(
                    host="127.0.0.1", port=0,
                    account_manager=manager,
                    notebook_manager=notebooks,
                    runner=runner,
                    storage=storage,
                    background_worker=False,
                )
                try:
                    start.assert_called_once_with()
                    self.assertIsInstance(server.telegram_control, TelegramControlBot)
                finally:
                    server.shutdown()
                    server.httpd.server_close()

    def test_dashboard_url_is_only_https_and_is_exposed_as_button(self):
        bot = TelegramControlBot(
            self.notifier, self.runner, self.account_manager, self.dispatcher,
            self.state_dir, dashboard_url="https://fleet.example.org/",
            api_call=lambda method, payload, timeout: {"ok": True, "result": True},
        )
        calls = []
        bot._api_call_override = lambda method, payload, timeout: (
            calls.append((method, payload)) or {"ok": True, "result": True}
        )
        bot.process_update(self._message_update("/dashboard"))
        messages = [payload for method, payload in calls if method == "sendMessage"]
        self.assertTrue(messages)
        dashboard_button = messages[-1]["reply_markup"]["inline_keyboard"][0][0]
        self.assertEqual(dashboard_button["url"], "https://fleet.example.org")

    def test_dashboard_rejects_non_https_url(self):
        bot = TelegramControlBot(
            self.notifier, self.runner, self.account_manager, self.dispatcher,
            self.state_dir, dashboard_url="http://fleet.example.org",
        )
        self.assertIsNone(bot.dashboard_url)

    def test_notification_messages_include_job_action_buttons(self):
        from unittest.mock import MagicMock, patch

        response = MagicMock(status=200)
        response.read.return_value = b'{"ok": true}'
        with patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value = response
            result = self.notifier.send(NotificationEvent(
                event_type="COMPLETE",
                message="Training completed.",
                job_id=self.job.id,
                kernel_slug=self.job.kernel_slug,
                username=self.job.username,
                kernel_url="https://www.kaggle.com/code/alice/demo-training",
            ))
        self.assertTrue(result[0]["ok"])
        payload = json.loads(urlopen.call_args.args[0].data)
        keyboard = payload["reply_markup"]["inline_keyboard"]
        callbacks = [button.get("callback_data") for row in keyboard for button in row]
        self.assertIn(f"job:status:{self.job.id}", callbacks)
        self.assertIn(f"job:logs:{self.job.id}", callbacks)
        self.assertIn(f"job:outputs:{self.job.id}", callbacks)
        urls = [button.get("url") for row in keyboard for button in row]
        self.assertIn("https://www.kaggle.com/code/alice/demo-training", urls)

    def test_update_offset_is_persisted_with_restrictive_permissions(self):
        self.bot._save_offset(42)
        saved = json.loads(self.bot.offset_path.read_text())
        self.assertEqual(saved["next_offset"], 42)
        self.assertIn("token_fingerprint", saved)
        self.assertNotIn("AAAAAAAA", self.bot.offset_path.read_text())
        self.assertEqual(self.bot.offset_path.stat().st_mode & 0o777, 0o600)
        second = TelegramControlBot(
            self.notifier, self.runner, self.account_manager, self.dispatcher,
            self.state_dir,
        )
        self.assertEqual(second._offset, 42)

    def test_poll_loop_does_not_remove_or_override_existing_webhook(self):
        calls = []

        def fake_api(method, payload, timeout):
            calls.append((method, payload))
            if method == "getWebhookInfo":
                self.bot._stop.set()
                return {"ok": True, "result": {"url": "https://example.invalid/hook"}}
            return {"ok": True, "result": True}

        self.bot._api_call_override = fake_api
        self.bot._poll_loop()
        methods = [method for method, _ in calls]
        self.assertIn("getWebhookInfo", methods)
        self.assertNotIn("deleteWebhook", methods)
        self.assertNotIn("getUpdates", methods)


    def test_removed_telegram_channel_disables_existing_controller(self):
        self.assertTrue(self.bot.configured)
        self.runner.notifier = None
        self.assertIsNone(self.bot._telegram_config())
        self.assertFalse(self.bot.configured)

    def test_poll_loop_registers_commands_and_processes_private_updates(self):
        calls = []

        def fake_api(method, payload, timeout):
            calls.append((method, payload))
            if method == "getWebhookInfo":
                return {"ok": True, "result": {"url": ""}}
            if method == "getUpdates":
                return {"ok": True, "result": [self._message_update("/start")]}
            if method == "sendMessage":
                self.bot._stop.set()
            return {"ok": True, "result": True}

        self.bot._api_call_override = fake_api
        self.bot._poll_loop()
        methods = [method for method, _ in calls]
        self.assertIn("setMyCommands", methods)
        self.assertIn("getWebhookInfo", methods)
        self.assertIn("getUpdates", methods)
        self.assertIn("sendMessage", methods)
        saved = json.loads(self.bot.offset_path.read_text())
        self.assertEqual(saved["next_offset"], 11)

    def test_dynamic_mock_notifier_is_not_treated_as_telegram_configuration(self):
        runner = Mock()
        runner.notifier = Mock()
        bot = TelegramControlBot(
            runner.notifier, runner, self.account_manager, self.dispatcher,
            self.state_dir,
        )
        self.assertIsNone(bot._telegram_config())
        self.assertIsNone(bot._token_fingerprint())
        self.assertFalse(bot.configured)

    def test_private_chat_sender_must_match_configured_chat_id(self):
        self.assertFalse(self.bot._authorized(self._message_update("/start", user_id=12346)))

    def test_command_help_is_read_only(self):
        self.bot.process_update(self._message_update("/help"))
        text = self._last_message_payload()["text"]
        self.assertIn("/runs", text)
        self.assertIn("/quota", text)
        self.assertIn("cannot push, stop, delete kernels", text)


if __name__ == "__main__":
    unittest.main()
