"""Regression tests for safe, actionable Telegram polling diagnostics."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kaggle_fleet.notifications import Notifier
from kaggle_fleet.telegram_control import TelegramControlBot


TOKEN = "123456:abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"


def _bot(tmp_path: Path, api_call=None) -> TelegramControlBot:
    notifier = Notifier(tmp_path / "notifications.json")
    notifier.configure_telegram(TOKEN, "123456789")
    return TelegramControlBot(
        notifier=notifier,
        runner=SimpleNamespace(notifier=notifier),
        account_manager=None,
        dispatcher=None,
        state_dir=tmp_path,
        api_call=api_call,
    )


def test_api_network_error_reports_safe_os_reason_without_token(tmp_path):
    bot = _bot(tmp_path)
    failure = urllib.error.URLError(
        ConnectionResetError(104, "Connection reset by peer")
    )

    with patch(
        "kaggle_fleet.telegram_control.urllib.request.urlopen",
        side_effect=failure,
    ):
        with pytest.raises(RuntimeError) as caught:
            bot._api("getUpdates", {}, timeout=10)

    message = str(caught.value)
    assert "getUpdates" in message
    assert "ConnectionResetError" in message
    assert "errno=104" in message
    assert "Connection reset by peer" in message
    assert TOKEN not in message


def test_api_http_error_reports_telegram_description_without_token(tmp_path):
    bot = _bot(tmp_path)
    body = json.dumps({
        "ok": False,
        "description": "Conflict: terminated by other getUpdates request",
    }).encode()
    failure = urllib.error.HTTPError(
        "https://api.telegram.org/botSECRET/getUpdates",
        409,
        "Conflict",
        {},
        io.BytesIO(body),
    )

    with patch(
        "kaggle_fleet.telegram_control.urllib.request.urlopen",
        side_effect=failure,
    ):
        with pytest.raises(RuntimeError) as caught:
            bot._api("getUpdates", {}, timeout=10)

    message = str(caught.value)
    assert "HTTP 409" in message
    assert "terminated by other getUpdates request" in message
    assert "SECRET" not in message
    assert TOKEN not in message


def test_poll_loop_logs_failure_reason_and_uses_backoff(tmp_path):
    logs: list[str] = []
    calls: list[str] = []

    def api_call(method, payload, timeout):
        calls.append(method)
        if method == "getWebhookInfo":
            return {"ok": True, "result": {"url": ""}}
        if method == "getUpdates":
            raise RuntimeError(
                "getUpdates network error (ConnectionResetError errno=104)"
            )
        return {"ok": True, "result": True}

    bot = _bot(tmp_path, api_call=api_call)
    bot.log = logs.append

    class StopAfterWait:
        stopped = False
        delays: list[float] = []

        def is_set(self):
            return self.stopped

        def wait(self, delay):
            self.delays.append(delay)
            self.stopped = True
            return True

    stop = StopAfterWait()
    bot._stop = stop
    bot._poll_loop_main()

    assert calls == ["setMyCommands", "getWebhookInfo", "getUpdates"]
    assert stop.delays == [3]
    assert any(
        "ConnectionResetError" in message and "errno=104" in message
        for message in logs
    )
    assert any("retrying in 3s" in message for message in logs)
