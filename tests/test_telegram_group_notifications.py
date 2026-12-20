"""Regression tests for separate Telegram group notifications/private control."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kaggle_fleet.notifications import Notifier, NotificationEvent
from kaggle_fleet.telegram_control import TelegramControlBot


class TelegramGroupNotificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "notifications.json"
        self.notifier = Notifier(self.path)
        self.notifier.configure_telegram("123456:TEST_TOKEN", "9090319095")
        self.event = NotificationEvent("ERROR", "test notification")

    def _sent_chat_id(self) -> str:
        with patch.object(
            self.notifier,
            "_send_telegram",
            return_value={"channel": "telegram", "ok": True},
        ) as send:
            result = self.notifier.send(self.event)
        self.assertEqual(result, [{"channel": "telegram", "ok": True}])
        return send.call_args.args[2]

    def test_legacy_configuration_defaults_notifications_to_private_chat(self) -> None:
        self.assertEqual(self._sent_chat_id(), "9090319095")
        self.assertEqual(
            self.notifier.telegram_control_credentials(),
            ("123456:TEST_TOKEN", "9090319095"),
        )

    def test_group_target_changes_outgoing_only_and_keeps_private_control(self) -> None:
        self.notifier.configure_telegram_target("-1001234567890")
        self.assertEqual(self._sent_chat_id(), "-1001234567890")
        self.assertEqual(
            self.notifier.telegram_control_credentials(),
            ("123456:TEST_TOKEN", "9090319095"),
        )
        channel = self.notifier.public_config()["channels"][0]
        self.assertEqual(channel["notification_chat_id"], "-1001234567890")
        self.assertEqual(channel["control_chat_id"], "9090319095")
        self.assertEqual(channel["chat_id"], "9090319095")
        self.assertNotIn("TEST_TOKEN", json.dumps(self.notifier.public_config()))

    def test_clear_restores_private_chat_as_notification_destination(self) -> None:
        self.notifier.configure_telegram_target("-1001234567890")
        self.notifier.configure_telegram_target(None)
        self.assertEqual(self._sent_chat_id(), "9090319095")
        self.assertNotIn("telegram_notification_chat_id", self.path.read_text(encoding="utf-8"))

    def test_target_can_be_saved_without_persisting_environment_token(self) -> None:
        path = Path(self.temp.name) / "env-notifications.json"
        with patch.dict(
            os.environ,
            {
                "KAGGLE_FLEET_TELEGRAM_BOT_TOKEN": "654321:ENV_SECRET",
                "KAGGLE_FLEET_TELEGRAM_CHAT_ID": "9090319095",
            },
        ):
            notifier = Notifier(path)
            notifier.load_env()
            notifier.configure_telegram_target("-1001234567890")
            persisted = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(persisted["telegram_notification_chat_id"], "-1001234567890")
        self.assertNotIn("telegram", persisted)
        self.assertNotIn("ENV_SECRET", path.read_text(encoding="utf-8"))
        self.assertEqual(
            notifier.telegram_control_credentials(),
            ("654321:ENV_SECRET", "9090319095"),
        )

    def test_removing_telegram_channel_also_clears_group_destination(self) -> None:
        self.notifier.configure_telegram_target("-1001234567890")
        self.assertTrue(self.notifier.remove_channel("telegram"))
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertNotIn("telegram_notification_chat_id", saved)

    def test_groupid_command_returns_group_id_but_other_group_commands_are_ignored(self) -> None:
        runner = SimpleNamespace(notifier=self.notifier)
        bot = TelegramControlBot(
            self.notifier, runner, object(), object(), self.temp.name,
            api_call=lambda _method, _payload, _timeout: {"ok": True, "result": True},
        )
        group_update = {
            "message": {
                "chat": {"id": -1001234567890, "type": "supergroup"},
                "from": {"id": 12345},
                "text": "/groupid@kagglefleet_bot",
            }
        }
        with patch.object(bot, "_send_message") as send:
            self.assertTrue(bot.process_update(group_update))
            send.assert_called_once()
            self.assertEqual(send.call_args.args[0], "-1001234567890")
            self.assertIn("-1001234567890", send.call_args.args[1])
            self.assertIn("not authorized", send.call_args.args[1])
        other_group_update = {
            "message": {
                "chat": {"id": -1001234567890, "type": "supergroup"},
                "from": {"id": 12345},
                "text": "/status@kagglefleet_bot",
            }
        }
        self.assertFalse(bot.process_update(other_group_update))


if __name__ == "__main__":
    unittest.main()
