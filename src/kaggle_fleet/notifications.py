"""
Notifications for KaggleFleet: Telegram, generic HTTP webhooks and local shell
commands, all fed the same `NotificationEvent`.

Standard library only (`urllib.request`, `subprocess`). Configuration lives in
`<state dir>/notifications.json` (mode 0600) or, for Telegram, in the
environment variables KAGGLE_FLEET_TELEGRAM_BOT_TOKEN and
KAGGLE_FLEET_TELEGRAM_CHAT_ID.

Security rules:
  * Bot tokens and webhook URLs are secrets. `Notifier.public_config()` is the
    only view that may reach `--json`, stdout, logs or `/api/*`.
  * Message text is passed through `redact()` before it leaves the machine, so
    an error snippet that happens to contain a key or token is masked.
  * Notifications are fired by the process that observes a job change
    (`kfleet worker`, `kfleet serve`, `--watch`, `kfleet run status`). Nothing is
    sent while no such process runs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import config
from .models import utc_now_iso

# Event types the notification system recognizes.
NOTIFICATION_EVENTS = (
    "QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "EXTERNAL_RUN_DETECTED",
    "KAGGLE_QUEUED", "RUNNING",
    "COMPLETE", "DOWNLOADED", "ERROR", "CANCELLED", "QUEUE_EMPTY", "TOKEN_INVALID",
    "PIPELINE_DONE", "QUOTA_DIGEST", "RUN_REPORT",
)
_LEGACY_DEFAULT_EVENTS = [
    "COMPLETE", "ERROR", "CANCELLED", "PIPELINE_DONE", "TOKEN_INVALID", "QUOTA_DIGEST",
]

# Exact default list used after lifecycle notifications were introduced,
# before SUBMISSION_UNKNOWN was added. Only this untouched default is upgraded.
_PRE_SUBMISSION_UNKNOWN_DEFAULT_EVENTS = [
    "QUEUE_ADDED", "PUSHED", "KAGGLE_QUEUED", "RUNNING",
    "COMPLETE", "ERROR", "CANCELLED", "PIPELINE_DONE", "TOKEN_INVALID", "QUOTA_DIGEST",
]

_PRE_EXTERNAL_RUN_DEFAULT_EVENTS = [
    "QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "KAGGLE_QUEUED", "RUNNING",
    "COMPLETE", "ERROR", "CANCELLED", "PIPELINE_DONE", "TOKEN_INVALID", "QUOTA_DIGEST",
]

DEFAULT_EVENTS = [
    "QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "EXTERNAL_RUN_DETECTED",
    "KAGGLE_QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCELLED",
    "PIPELINE_DONE", "TOKEN_INVALID", "QUOTA_DIGEST",
]
CHANNELS = ("telegram", "webhook", "command")

_TELEGRAM_LIMIT = 4000          # Telegram rejects messages over 4096 characters
_HTTP_TIMEOUT = 15
_TELEGRAM_SEND_RETRY_DELAYS = (1.0, 2.0)
_TELEGRAM_RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}
_COMMAND_TIMEOUT = 120

_ICONS = {"QUEUE_ADDED": "🕒", "PUSHED": "📤", "SUBMISSION_UNKNOWN": "⚠️", "EXTERNAL_RUN_DETECTED": "🔎",\
          "KAGGLE_QUEUED": "⏳", "RUNNING": "▶️",
          "COMPLETE": "✅", "DOWNLOADED": "📥", "ERROR": "❌", "CANCELLED": "🚫",
          "QUEUE_EMPTY": "📭", "TOKEN_INVALID": "🔑", "PIPELINE_DONE": "🏁",
          "QUOTA_DIGEST": "📊", "RUN_REPORT": "📝"}

# key=value / "key": "value" pairs whose name suggests a secret, long hex runs
# (Kaggle API keys are 32 hex chars) and Telegram bot tokens.
_SECRET_PATTERNS = [
    re.compile(r"""(?i)((?:api[_-]?key|key|token|secret|password|authorization)["']?\s*[:=]\s*["']?)"""
               r"""(?:bearer\s+)?[^\s"',;}]{6,}"""),
    re.compile(r"\b\d{6,12}:[A-Za-z0-9_-]{30,}\b"),
    re.compile(r"\b[0-9a-fA-F]{32,}\b"),
]


def redact(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    """Mask known secret values and anything that looks like a credential."""
    out = text or ""
    for s in secrets:
        if s and len(s) >= 4:
            out = out.replace(s, "****")
    out = _SECRET_PATTERNS[0].sub(lambda m: m.group(1) + "****", out)
    for pattern in _SECRET_PATTERNS[1:]:
        out = pattern.sub("****", out)
    return out


@dataclass
class NotificationEvent:
    """A single notification payload, shared by every channel."""

    event_type: str
    message: str
    job_id: str | None = None
    kernel_slug: str | None = None
    username: str | None = None
    kernel_url: str | None = None
    timestamp: str = field(default_factory=utc_now_iso)
    kaggle_version: str | None = None
    version_label: str | None = None
    version_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def text(self) -> str:
        """Plain-text rendering used by Telegram, webhooks and the command channel."""
        lines = [f"{_ICONS.get(self.event_type, 'ℹ️')} KaggleFleet: {self.event_type}"]
        if self.kernel_slug:
            lines.append(f"Kernel: {self.kernel_slug}")
        if self.username:
            lines.append(f"Account: {self.username}")
        if self.job_id:
            lines.append(f"Job: {self.job_id}")
        if self.kaggle_version:
            version_title = (
                "Operator-verified Kaggle version"
                if self.version_source == "operator_attestation"
                else "Kaggle version"
            )
            lines.append(f"{version_title}: {self.kaggle_version}")
        if self.version_label:
            lines.append(f"KaggleFleet version label: {self.version_label}")
        elif not self.kaggle_version:
            lines.append("Kaggle version: not confirmed")
        lines += ["", self.message]
        if self.kernel_url:
            lines.append(self.kernel_url)
        return "\n".join(lines)


def job_version_context(job: Any) -> dict[str, str | None]:
    """Return safe, persisted version context for a job-linked notification."""
    raw_source = getattr(job, "remote_version_source", None)
    version_source = str(raw_source).strip() if raw_source is not None else None
    if not version_source:
        version_source = None
    raw_version = getattr(job, "remote_version_after", None)
    kaggle_version = str(raw_version).strip() if raw_version is not None else None
    if not kaggle_version or version_source not in {"push_ack", "operator_attestation"}:
        kaggle_version = None
    raw_label = getattr(job, "version_label", None)
    version_label = str(raw_label).strip() if raw_label is not None else None
    if not version_label:
        version_label = None
    return {
        "kaggle_version": kaggle_version,
        "version_label": version_label,
        "version_source": version_source,
    }


def _mask_url(url: str) -> str:
    """Webhook URLs embed their secret in the path; show only scheme and host."""
    p = urlparse(url)
    return f"{p.scheme}://{p.hostname}/****" if p.scheme and p.hostname else "****"


class CommandHook:
    """
    Runs a local shell command for selected events.

    The command string is the user's own (from their 0600 config or a CLI
    flag) and is run by the shell. Event data is never interpolated into it:
    it arrives as JSON on stdin and in KFLEET_* environment variables.
    """

    def __init__(self, command: str, events: list[str] | None = None) -> None:
        self.command = command
        self.events = events

    def send(self, event: NotificationEvent, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
        if self.events is not None and event.event_type not in self.events:
            return {"channel": "command", "ok": True, "skipped": True}
        data = event.to_dict()
        data["message"] = redact(event.message, secrets)
        env = dict(os.environ)
        env.update({
            "KFLEET_EVENT": event.event_type,
            "KFLEET_JOB_ID": event.job_id or "",
            "KFLEET_KERNEL_SLUG": event.kernel_slug or "",
            "KFLEET_USERNAME": event.username or "",
            "KFLEET_KERNEL_URL": event.kernel_url or "",
            "KFLEET_KAGGLE_VERSION": event.kaggle_version or "",
            "KFLEET_VERSION_LABEL": event.version_label or "",
            "KFLEET_VERSION_SOURCE": event.version_source or "",
            "KFLEET_MESSAGE": data["message"],
        })
        try:
            proc = subprocess.run(self.command, shell=True, input=json.dumps(data), text=True,
                                  env=env, capture_output=True, timeout=_COMMAND_TIMEOUT)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"channel": "command", "ok": False, "error": str(exc)}
        result: dict[str, Any] = {"channel": "command", "ok": proc.returncode == 0}
        if proc.returncode != 0:
            result["error"] = f"exit code {proc.returncode}"
        return result


class Notifier:
    """
    Dispatches events to the channels configured in `notifications.json`
    (plus Telegram from the environment and any per-run `CommandHook`s).
    """

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = Path(config_path or (config.KAGGLE_FLEET_DIR / "notifications.json"))
        self._cfg: dict[str, Any] = self._load()
        self._env_telegram = False
        self.hooks: list[CommandHook] = []

    # -- persistence -----------------------------------------------------------

    def _load(self) -> dict[str, Any]:
        try:
            with open(self.config_path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self) -> None:
        """Atomic write; the file is created 0600 so secrets are never world-readable."""
        self.config_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = self.config_path.with_name(self.config_path.name + ".tmp")
        cfg = {k: v for k, v in self._cfg.items() if not (k == "telegram" and self._env_telegram)}
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.config_path)
        finally:
            if tmp.exists():
                tmp.unlink()

    def load_env(self) -> None:
        """Use Telegram settings from the environment when the file has none."""
        token = os.environ.get("KAGGLE_FLEET_TELEGRAM_BOT_TOKEN", "").strip()
        chat = os.environ.get("KAGGLE_FLEET_TELEGRAM_CHAT_ID", "").strip()
        if token and chat and not self._cfg.get("telegram"):
            self._cfg["telegram"] = {"bot_token": token, "chat_id": chat}
            self._env_telegram = True

    # -- configuration ---------------------------------------------------------

    def configure_telegram(self, bot_token: str, chat_id: str) -> None:
        if not bot_token or not chat_id:
            raise ValueError("Both a bot token and a chat id are required.")
        self._env_telegram = False
        self._cfg["telegram"] = {"bot_token": bot_token.strip(), "chat_id": str(chat_id).strip()}
        self._save()

    def configure_telegram_target(self, chat_id: str | None) -> None:
        """Set or clear the outgoing destination without changing private control."""
        if chat_id is None:
            self._cfg.pop("telegram_notification_chat_id", None)
        else:
            target = str(chat_id).strip()
            if not target:
                raise ValueError("Telegram notification chat id must not be empty.")
            tg = self._cfg.get("telegram") or {}
            if not tg.get("bot_token") or not tg.get("chat_id"):
                raise ValueError("Configure the Telegram bot and private control chat first.")
            self._cfg["telegram_notification_chat_id"] = target
        self._save()

    def configure_webhook(self, url: str) -> None:
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ValueError("Webhook URL must start with http:// or https://")
        self._cfg["webhook"] = {"url": url}
        self._save()

    def configure_command(self, command: str) -> None:
        if not command.strip():
            raise ValueError("Command must not be empty.")
        self._cfg["command"] = {"run": command}
        self._save()

    def set_events(self, events: list[str]) -> list[str]:
        wanted = [e.strip().upper() for e in events if e.strip()]
        unknown = [e for e in wanted if e not in NOTIFICATION_EVENTS]
        if unknown:
            raise ValueError(f"Unknown event(s): {', '.join(unknown)}. "
                             f"Choose from {', '.join(NOTIFICATION_EVENTS)}.")
        self._cfg["events"] = list(dict.fromkeys(wanted))
        self._save()
        return self._cfg["events"]

    def remove_channel(self, channel: str) -> bool:
        if channel not in self._cfg or channel not in CHANNELS:
            return False
        del self._cfg[channel]
        if channel == "telegram":
            self._env_telegram = False
            self._cfg.pop("telegram_notification_chat_id", None)
        self._save()
        return True

    @property
    def is_configured(self) -> bool:
        return any(self._cfg.get(c) for c in CHANNELS) or bool(self.hooks)

    @property
    def enabled_events(self) -> list[str]:
        events = self._cfg.get("events")
        if events in (
            _LEGACY_DEFAULT_EVENTS,
            _PRE_SUBMISSION_UNKNOWN_DEFAULT_EVENTS,
            _PRE_EXTERNAL_RUN_DEFAULT_EVENTS,
        ):
            # Upgrade only recognized untouched defaults; preserve custom selections.
            self._cfg["events"] = list(DEFAULT_EVENTS)
            self._save()
            return list(DEFAULT_EVENTS)
        return list(events) if isinstance(events, list) else list(DEFAULT_EVENTS)

    def telegram_control_credentials(self) -> tuple[str, str] | None:
        """Return private Telegram credentials to the in-process control receiver.

        This method is intentionally excluded from ``public_config`` and must
        never be used for display or logging.
        """
        tg = self._cfg.get("telegram") or {}
        token = str(tg.get("bot_token") or "").strip()
        chat_id = str(tg.get("chat_id") or "").strip()
        if not token or not chat_id:
            return None
        return token, chat_id

    def _secrets(self) -> tuple[str, ...]:
        tg = self._cfg.get("telegram") or {}
        wh = self._cfg.get("webhook") or {}
        return tuple(s for s in (tg.get("bot_token"), wh.get("url")) if s)

    def public_config(self) -> dict[str, Any]:
        """Configuration safe for `--json` and `/api/*`: secrets are masked."""
        channels: list[dict[str, Any]] = []
        tg = self._cfg.get("telegram")
        if tg:
            control_chat_id = str(tg.get("chat_id", ""))
            notification_chat_id = str(
                self._cfg.get("telegram_notification_chat_id") or control_chat_id
            )
            channels.append({
                "type": "telegram",
                # Keep chat_id for backward compatibility; it remains private control.
                "chat_id": control_chat_id,
                "control_chat_id": control_chat_id,
                "notification_chat_id": notification_chat_id,
                "bot_token": "****" if tg.get("bot_token") else "",
                "source": "env" if self._env_telegram else "file",
            })
        wh = self._cfg.get("webhook")
        if wh:
            channels.append({"type": "webhook", "url": _mask_url(wh.get("url", ""))})
        cmd = self._cfg.get("command")
        if cmd:
            channels.append({"type": "command", "run": cmd.get("run", "")})
        return {"configured": bool(channels), "events": self.enabled_events,
                "available_events": list(NOTIFICATION_EVENTS), "channels": channels,
                "config_file": str(self.config_path)}

    # -- sending ---------------------------------------------------------------

    def send(
        self,
        event: NotificationEvent,
        force: bool = False,
        only_channels: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Send to every channel (if the event type is enabled, or `force`) and
        to per-run hooks (which filter on their own events). When `only_channels`
        is supplied, retry only those channels. Never raises.
        """
        results: list[dict[str, Any]] = []
        secrets = self._secrets()
        if force or event.event_type in self.enabled_events:
            tg = self._cfg.get("telegram") or {}
            notification_chat_id = str(
                self._cfg.get("telegram_notification_chat_id") or tg.get("chat_id") or ""
            ).strip()
            if (
                (only_channels is None or "telegram" in only_channels)
                and tg.get("bot_token") and notification_chat_id
            ):
                results.append(
                    self._send_telegram(event, tg["bot_token"], notification_chat_id, secrets)
                )
            wh = self._cfg.get("webhook") or {}
            if (only_channels is None or "webhook" in only_channels) and wh.get("url"):
                results.append(self._send_webhook(event, wh["url"], secrets))
            cmd = self._cfg.get("command") or {}
            if (only_channels is None or "command" in only_channels) and cmd.get("run"):
                results.append(CommandHook(cmd["run"]).send(event, secrets))
        for hook in self.hooks:
            if only_channels is None or "command" in only_channels:
                results.append(hook.send(event, secrets))
        return [r for r in results if not r.get("skipped")]

    def test(self) -> list[dict[str, Any]]:
        """Send a test message to every configured channel."""
        results = self.send(NotificationEvent(
            event_type="COMPLETE",
            message="Test notification from KaggleFleet. This channel works."), force=True)
        return results or [{"channel": "none", "ok": False, "error": "No channels configured."}]

    @staticmethod
    def _post_json(url: str, payload: dict[str, Any]) -> Any:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "KaggleFleet"})
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            return resp.status, resp.read()

    @classmethod
    def _post_telegram_json(cls, url: str, payload: dict[str, Any]) -> tuple[int, bytes]:
        """Retry transient Telegram transport failures a bounded number of times.

        A connection reset can happen while Telegram is processing a request, so
        retries are deliberately limited. Durable notification outbox handling
        remains responsible for retrying after this method gives up.
        """
        for attempt in range(len(_TELEGRAM_SEND_RETRY_DELAYS) + 1):
            try:
                return cls._post_json(url, payload)
            except urllib.error.HTTPError as exc:
                retryable = exc.code in _TELEGRAM_RETRYABLE_HTTP_CODES
                if not retryable or attempt >= len(_TELEGRAM_SEND_RETRY_DELAYS):
                    raise
            except (urllib.error.URLError, OSError):
                if attempt >= len(_TELEGRAM_SEND_RETRY_DELAYS):
                    raise
            time.sleep(_TELEGRAM_SEND_RETRY_DELAYS[attempt])
        raise RuntimeError("Telegram send failed after bounded retries.")

    @staticmethod
    def _telegram_transport_error(exc: BaseException) -> str:
        """Return a useful transport error without exposing a token-bearing URL."""
        if isinstance(exc, urllib.error.HTTPError):
            detail = f"HTTP {exc.code}"
            try:
                body = exc.read(4096)
                payload = json.loads(body.decode("utf-8") or "{}")
                if isinstance(payload, dict) and payload.get("description"):
                    detail += f": {payload['description']}"
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                pass
            return detail
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, OSError):
            detail = f"{type(reason).__name__} (errno={reason.errno})"
            if reason.strerror:
                detail += f": {reason.strerror}"
            return detail
        return f"{type(reason).__name__}: {reason}"

    @classmethod
    def _send_telegram(cls, event: NotificationEvent, bot_token: str, chat_id: str,
                       secrets: tuple[str, ...]) -> dict[str, Any]:
        """Bot API `sendMessage`. Plain text, so error snippets can't break Markdown parsing."""
        text = redact(event.text(), secrets)[:_TELEGRAM_LIMIT]
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        if event.job_id:
            rows: list[list[dict[str, str]]] = [
                [
                    {"text": "📊 Status", "callback_data": f"job:status:{event.job_id}"},
                    {"text": "📜 Logs", "callback_data": f"job:logs:{event.job_id}"},
                ]
            ]
            if event.event_type in ("COMPLETE", "DOWNLOADED"):
                rows.append([{"text": "📦 Outputs", "callback_data": f"job:outputs:{event.job_id}"}])
            candidate_url = str(event.kernel_url or "").strip()
            parsed = urlparse(candidate_url)
            if (
                parsed.scheme == "https"
                and parsed.hostname in {"kaggle.com", "www.kaggle.com"}
                and parsed.path.startswith("/code/")
                and not parsed.username
                and not parsed.password
            ):
                rows.append([{"text": "🌐 Open Kaggle", "url": candidate_url}])
            dashboard_url = str(os.environ.get("KAGGLE_FLEET_DASHBOARD_URL", "")).strip()
            dashboard = urlparse(dashboard_url)
            if (
                dashboard.scheme == "https"
                and dashboard.hostname
                and not dashboard.username
                and not dashboard.password
                and not dashboard.query
                and not dashboard.fragment
            ):
                rows.append([{"text": "🖥 Open Dashboard", "url": dashboard_url.rstrip("/")}])
            rows.append([{"text": "⌂ Main menu", "callback_data": "menu:home"}])
            if all(len(button.get("callback_data", "").encode("utf-8")) <= 64 for row in rows for button in row):
                payload["reply_markup"] = {"inline_keyboard": rows}
        try:
            _, body = cls._post_telegram_json(
                f"https://api.telegram.org/bot{bot_token}/sendMessage", payload
            )
            result = json.loads(body.decode("utf-8") or "{}")
            if isinstance(result, dict) and result.get("ok") is False:
                description = redact(str(result.get("description") or "Telegram API rejected sendMessage."), secrets)
                return {"channel": "telegram", "ok": False, "error": description}
            return {"channel": "telegram", "ok": True}
        except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
            detail = cls._telegram_transport_error(exc) if not isinstance(exc, ValueError) else str(exc)
            return {"channel": "telegram", "ok": False, "error": redact(detail, secrets)}

    @classmethod
    def _send_webhook(cls, event: NotificationEvent, url: str,
                      secrets: tuple[str, ...]) -> dict[str, Any]:
        """POST the event as JSON. `text`/`content` make Slack and Discord render it as-is."""
        payload = event.to_dict()
        payload["message"] = redact(event.message, secrets)
        payload["text"] = payload["content"] = redact(event.text(), secrets)[:1900]
        try:
            status, _ = cls._post_json(url, payload)
            return {"channel": "webhook", "ok": status < 400}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"channel": "webhook", "ok": False, "error": redact(str(exc), secrets)}


def get_notifier(config_path: Path | None = None) -> Notifier | None:
    """The configured `Notifier` (file + environment), or None if nothing is set up."""
    notifier = Notifier(config_path)
    notifier.load_env()
    return notifier if notifier.is_configured else None
