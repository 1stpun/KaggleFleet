"""Regression tests for bounded retries in Telegram outbound delivery."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

from kaggle_fleet.notifications import Notifier

TOKEN = "123456:abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"


def _notifier(tmp_path: Path) -> Notifier:
    notifier = Notifier(tmp_path / "notifications.json")
    notifier.configure_telegram(TOKEN, "123456789")
    return notifier


def _success():
    return 200, b'{"ok": true}'


def test_send_telegram_retries_connection_reset_then_succeeds(tmp_path):
    notifier = _notifier(tmp_path)
    failure = urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
    with (
        patch.object(Notifier, "_post_json", side_effect=[failure, _success()]) as post,
        patch("kaggle_fleet.notifications.time.sleep") as sleep,
    ):
        result = notifier.test()

    assert result == [{"channel": "telegram", "ok": True}]
    assert post.call_count == 2
    sleep.assert_called_once_with(1.0)


def test_send_telegram_retries_retryable_http_error_then_succeeds(tmp_path):
    notifier = _notifier(tmp_path)
    body = json.dumps({"description": "Telegram temporarily unavailable"}).encode()
    failure = urllib.error.HTTPError(
        "https://api.telegram.org/botSECRET/sendMessage",
        503, "Service Unavailable", {}, io.BytesIO(body),
    )
    with (
        patch.object(Notifier, "_post_json", side_effect=[failure, _success()]) as post,
        patch("kaggle_fleet.notifications.time.sleep") as sleep,
    ):
        result = notifier.test()

    assert result == [{"channel": "telegram", "ok": True}]
    assert post.call_count == 2
    sleep.assert_called_once_with(1.0)


def test_send_telegram_returns_safe_diagnostic_after_retry_limit(tmp_path):
    notifier = _notifier(tmp_path)
    failure = urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
    with (
        patch.object(Notifier, "_post_json", side_effect=failure) as post,
        patch("kaggle_fleet.notifications.time.sleep") as sleep,
    ):
        result = notifier.test()

    assert result[0]["channel"] == "telegram"
    assert result[0]["ok"] is False
    assert "ConnectionResetError" in result[0]["error"]
    assert "errno=104" in result[0]["error"]
    assert "Connection reset by peer" in result[0]["error"]
    assert TOKEN not in json.dumps(result)
    assert post.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1.0, 2.0]


def test_send_telegram_does_not_retry_non_retryable_http_error(tmp_path):
    notifier = _notifier(tmp_path)
    body = json.dumps({"description": "Unauthorized"}).encode()
    failure = urllib.error.HTTPError(
        "https://api.telegram.org/botSECRET/sendMessage",
        401, "Unauthorized", {}, io.BytesIO(body),
    )
    with (
        patch.object(Notifier, "_post_json", side_effect=failure) as post,
        patch("kaggle_fleet.notifications.time.sleep") as sleep,
    ):
        result = notifier.test()

    assert result[0]["ok"] is False
    assert "HTTP 401: Unauthorized" == result[0]["error"]
    post.assert_called_once()
    sleep.assert_not_called()
