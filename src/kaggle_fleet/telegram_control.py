"""Read-only Telegram Control Center with a private-chat authorization boundary.

The bot uses Telegram long polling (getUpdates). Only the matching private
chat/user may access Control Center commands. Groups may use only the harmless
`/groupid` helper to discover their own notification destination; all other
group commands and data requests are ignored. The bot cannot submit, stop, or
delete kernels, switch accounts, or change credentials.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .models import JobStatus
from .notifications import Notifier, redact
from .worker import worker_status

_API_BASE = "https://api.telegram.org/bot{token}/{method}"
_LONG_POLL_SECONDS = 8
_HTTP_TIMEOUT_SECONDS = 15
_MESSAGE_LIMIT = 3900
_MAX_RUNS = 8

BOT_COMMANDS = [
    {"command": "start", "description": "Open the KaggleFleet menu"},
    {"command": "menu", "description": "Show the interactive menu"},
    {"command": "help", "description": "Show available commands"},
    {"command": "status", "description": "Server and worker status"},
    {"command": "runs", "description": "Recent internal and external runs"},
    {"command": "quota", "description": "GPU/TPU quota by linked account"},
    {"command": "accounts", "description": "Linked account status"},
    {"command": "logs", "description": "View logs: /logs JOB_ID"},
    {"command": "outputs", "description": "List outputs: /outputs JOB_ID"},
    {"command": "dashboard", "description": "Open the configured Dashboard URL"},
    {"command": "groupid", "description": "Show this group's chat ID for notification setup"},
]


class TelegramControlBot:
    """A private-chat-only, read-only Telegram controller for KaggleFleet."""

    def __init__(
        self,
        notifier: Notifier | None,
        runner: Any,
        account_manager: Any,
        dispatcher: Any,
        state_dir: str | Path,
        dashboard_url: str | None = None,
        log: Callable[[str], None] | None = None,
        api_call: Callable[[str, dict[str, Any], int], dict[str, Any]] | None = None,
    ) -> None:
        self.notifier = notifier
        self.runner = runner
        self.account_manager = account_manager
        self.dispatcher = dispatcher
        self.state_dir = Path(state_dir)
        self.offset_path = self.state_dir / "telegram-control.json"
        self.lock_path = self.state_dir / "telegram-control.lock"
        self.dashboard_url = self._validate_dashboard_url(
            dashboard_url or os.environ.get("KAGGLE_FLEET_DASHBOARD_URL", "")
        )
        self.log = log or (lambda message: None)
        self._api_call_override = api_call
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock_handle: Any = None
        self._offset_lock = threading.Lock()
        self._offset_token_fingerprint = self._token_fingerprint()
        self._offset = self._load_offset(self._offset_token_fingerprint)
        self._disabled_reason: str | None = None

    @staticmethod
    def _validate_dashboard_url(value: str | None) -> str | None:
        raw = str(value or "").strip()
        if not raw:
            return None
        parsed = urllib.parse.urlsplit(raw)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            return None
        return raw.rstrip("/")

    def _telegram_config(self) -> tuple[str, str] | None:
        # Follow the server's current notifier so Telegram settings changed in
        # the Dashboard take effect without restarting the service.
        current = getattr(self.runner, "notifier", None)
        # Mirror the live runner configuration, including removal of its last
        # notification channel. Retaining an older notifier here would keep
        # polling with a bot token after Telegram was removed in the Dashboard.
        if isinstance(current, Notifier) or current is None:
            self.notifier = current
        # Some tests and embedding applications use dynamic mock objects for
        # the runner. Never treat an arbitrary mock as a real notifier or let
        # mock-generated values reach the token fingerprint code.
        notifier = self.notifier
        if not isinstance(notifier, Notifier):
            return None
        credentials = notifier.telegram_control_credentials()
        if (
            not isinstance(credentials, tuple)
            or len(credentials) != 2
            or not all(isinstance(value, str) and value for value in credentials)
        ):
            return None
        return credentials

    @property
    def configured(self) -> bool:
        return self._telegram_config() is not None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start_background(self) -> bool:
        """Start polling once; return False if Telegram is not configured/locked."""
        if not self.configured or self.running:
            return False
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        handle = os.fdopen(fd, "a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            self.log("Telegram control is already running in another process.")
            return False
        self._lock_handle = handle
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="kfleet-telegram-control",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        if thread is None or not thread.is_alive():
            self._release_lock()
            self._thread = None

    def _release_lock(self) -> None:
        handle = self._lock_handle
        self._lock_handle = None
        if handle is None:
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            handle.close()
        except OSError:
            pass

    def _token_fingerprint(self) -> str | None:
        credentials = self._telegram_config()
        if credentials is None:
            return None
        return hashlib.sha256(credentials[0].encode("utf-8")).hexdigest()

    def _load_offset(self, fingerprint: str | None = None) -> int:
        try:
            payload = json.loads(self.offset_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("token_fingerprint") != fingerprint:
                return 0
            return max(0, int(payload.get("next_offset", 0)))
        except (OSError, ValueError, TypeError):
            return 0

    def _save_offset(self, value: int) -> None:
        self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.offset_path.with_name(self.offset_path.name + ".tmp")
        data = json.dumps({
            "schema_version": 1,
            "token_fingerprint": self._token_fingerprint(),
            "next_offset": int(value),
        })
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.offset_path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        with self._offset_lock:
            self._offset = value
            self._offset_token_fingerprint = self._token_fingerprint()

    def _api(self, method: str, payload: dict[str, Any] | None = None,
             timeout: int = _HTTP_TIMEOUT_SECONDS) -> dict[str, Any]:
        if self._api_call_override is not None:
            return self._api_call_override(method, payload or {}, timeout)
        credentials = self._telegram_config()
        if credentials is None:
            raise RuntimeError("Telegram notification channel is not configured.")
        token, _ = credentials
        url = _API_BASE.format(token=token, method=method)
        request = urllib.request.Request(
            url,
            data=json.dumps(payload or {}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "KaggleFleet",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            # HTTPError is also a URLError, so handle it first. Its response
            # body often explains conflicts (for example, another getUpdates
            # consumer) without exposing the token-bearing request URL.
            detail = f"HTTP {exc.code}"
            try:
                error_body = exc.read(4096)
                error_payload = json.loads(error_body.decode("utf-8") or "{}")
                description = error_payload.get("description")
                if description:
                    detail += f": {redact(str(description), (token,))}"
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                pass
            raise RuntimeError(f"Telegram {method} request failed ({detail}).") from None
        except (urllib.error.URLError, OSError) as exc:
            # Never include the request URL: it contains the bot token. Keep
            # only the safe OS-level reason so connection resets and DNS errors
            # are distinguishable in the service journal.
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, OSError):
                detail = f"{type(reason).__name__} (errno={reason.errno})"
                if reason.strerror:
                    detail += f": {reason.strerror}"
            else:
                detail = type(reason).__name__
            raise RuntimeError(
                f"Telegram {method} network error ({redact(detail, (token,))})."
            ) from None
        try:
            result = json.loads(body.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RuntimeError(f"Telegram {method} returned invalid JSON.") from None
        if not isinstance(result, dict) or result.get("ok") is not True:
            description = result.get("description", "Telegram API returned an error.") if isinstance(result, dict) else "Telegram API returned an invalid response."
            # Telegram descriptions do not contain the token, but redact anyway.
            secrets = (self._telegram_config() or ("", ""))[0:1]
            raise RuntimeError(redact(str(description), secrets))
        return result

    def _poll_loop(self) -> None:
        try:
            self._poll_loop_main()
        finally:
            self._release_lock()

    def _poll_loop_main(self) -> None:
        initialized_token: str | None = None
        retry_delay = 3
        while not self._stop.is_set():
            credentials = self._telegram_config()
            if credentials is None:
                self._stop.wait(5)
                continue
            token, _ = credentials
            fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
            if fingerprint != self._offset_token_fingerprint:
                with self._offset_lock:
                    self._offset = self._load_offset(fingerprint)
                    self._offset_token_fingerprint = fingerprint
            try:
                if initialized_token != token:
                    self._api("setMyCommands", {"commands": BOT_COMMANDS}, timeout=10)
                    hook = self._api("getWebhookInfo", {}, timeout=10).get("result", {})
                    if isinstance(hook, dict) and hook.get("url"):
                        self.log("Telegram control polling is disabled because a webhook is already configured.")
                        self._disabled_reason = "webhook_configured"
                        self._stop.wait(30)
                        continue
                    initialized_token = token
                    self._disabled_reason = None
                    self.log("Telegram control is polling the configured private chat.")
                with self._offset_lock:
                    offset = self._offset
                response = self._api(
                    "getUpdates",
                    {
                        "offset": offset,
                        "timeout": _LONG_POLL_SECONDS,
                        "allowed_updates": ["message", "callback_query"],
                    },
                    timeout=_LONG_POLL_SECONDS + 5,
                )
                # A successful long-poll request restores the normal retry
                # delay after a previous transient network failure.
                retry_delay = 3
                updates = response.get("result", [])
                if not isinstance(updates, list):
                    continue
                for update in updates:
                    if self._stop.is_set():
                        break
                    if not isinstance(update, dict):
                        continue
                    update_id = update.get("update_id")
                    try:
                        self.process_update(update)
                    except Exception as exc:  # keep the receiver alive
                        safe_error = redact(str(exc), (token,))[:240]
                        self.log(
                            f"Telegram update handling failed ({type(exc).__name__}): "
                            f"{safe_error or 'no detail'}"
                        )
                    if isinstance(update_id, int):
                        self._save_offset(update_id + 1)
            except Exception as exc:
                if not self._stop.is_set():
                    safe_error = redact(str(exc), (token,))[:240]
                    self.log(
                        f"Telegram polling error ({type(exc).__name__}): "
                        f"{safe_error or 'no detail'}; retrying in {retry_delay}s."
                    )
                    self._stop.wait(retry_delay)
                    retry_delay = min(retry_delay * 2, 60)
        self.log("Telegram control polling stopped.")

    @staticmethod
    def _chat_and_user(update: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        message = update.get("message")
        callback = update.get("callback_query")
        if not isinstance(message, dict) and isinstance(callback, dict):
            message = callback.get("message")
        if not isinstance(message, dict):
            return {}, {}
        chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
        sender = (
            callback.get("from") if isinstance(callback, dict)
            else message.get("from")
        )
        return chat, sender if isinstance(sender, dict) else {}

    def _authorized(self, update: dict[str, Any]) -> bool:
        credentials = self._telegram_config()
        if credentials is None:
            return False
        _, configured_chat_id = credentials
        chat, sender = self._chat_and_user(update)
        chat_id = str(chat.get("id", ""))
        sender_id = str(sender.get("id", ""))
        # Strict default: commands only from the configured one-to-one chat.
        # Group chats/channels are intentionally not trusted because every
        # group member could otherwise read logs and quota information.
        return (
            chat.get("type") == "private"
            and chat_id == configured_chat_id
            and sender_id == configured_chat_id
        )

    def _handle_group_id_request(self, update: dict[str, Any]) -> bool:
        """Reply to /groupid in a group without authorizing group control."""
        message = update.get("message")
        if not isinstance(message, dict):
            return False
        chat = message.get("chat")
        if not isinstance(chat, dict) or chat.get("type") not in {"group", "supergroup"}:
            return False
        raw_text = str(message.get("text") or "").strip()
        if not raw_text:
            return False
        command = raw_text.split(maxsplit=1)[0].split("@", 1)[0].casefold()
        if command != "/groupid":
            return False
        chat_id = str(chat.get("id", "")).strip()
        if not chat_id:
            return False
        self._send_message(
            chat_id,
            f"This group's Telegram chat ID is: {chat_id}\n\n"
            "Use this ID only with `kfleet notify telegram-target --chat-id`. "
            "The group is not authorized to access KaggleFleet Control Center; "
            "private-chat authorization remains unchanged.",
        )
        return True

    def process_update(self, update: dict[str, Any]) -> bool:
        """Process one Telegram update; only private chat can use control features."""
        if self._handle_group_id_request(update):
            return True
        if not self._authorized(update):
            return False
        callback = update.get("callback_query")
        if isinstance(callback, dict):
            self._handle_callback(callback)
            return True
        message = update.get("message")
        if isinstance(message, dict):
            text = message.get("text")
            if isinstance(text, str) and text.strip():
                self._handle_command(text, str(message.get("chat", {}).get("id", "")))
                return True
        return False

    def _send_message(
        self,
        chat_id: str,
        text: str,
        keyboard: list[list[dict[str, str]]] | None = None,
    ) -> None:
        secrets: tuple[str, ...] = ()
        credentials = self._telegram_config()
        if credentials:
            secrets = (credentials[0],)
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": redact(str(text), secrets)[:_MESSAGE_LIMIT],
            "disable_web_page_preview": True,
        }
        if keyboard:
            payload["reply_markup"] = {"inline_keyboard": keyboard}
        self._api("sendMessage", payload, timeout=10)

    @staticmethod
    def _button(text: str, callback_data: str) -> dict[str, str] | None:
        if len(callback_data.encode("utf-8")) > 64:
            return None
        return {"text": text, "callback_data": callback_data}

    def _menu_keyboard(self) -> list[list[dict[str, str]]]:
        rows = [
            [self._button("🖥 Status", "menu:status"), self._button("📋 Runs", "menu:runs")],
            [self._button("📊 Quota", "menu:quota"), self._button("👥 Accounts", "menu:accounts")],
            [self._button("❔ Help", "menu:help"), self._button("🌐 Dashboard", "menu:dashboard")],
        ]
        return [[button for button in row if button] for row in rows]

    def _back_keyboard(self) -> list[list[dict[str, str]]]:
        return [[{"text": "⬅️ Main menu", "callback_data": "menu:home"}]]

    def _menu(self, chat_id: str, intro: str = "KaggleFleet Control Center") -> None:
        self._send_message(chat_id, f"{intro}\nChoose an action:", self._menu_keyboard())

    def _help_text(self) -> str:
        return (
            "KaggleFleet Telegram commands (read-only):\n"
            "/start or /menu — open the button menu\n"
            "/status — server and worker status\n"
            "/runs — recent internal and external runs\n"
            "/quota — choose an account to view GPU/TPU quota\n"
            "/accounts — linked account status\n"
            "/logs JOB_ID — view a run's current logs\n"
            "/outputs JOB_ID — list available output files\n"
            "/dashboard — open the configured Dashboard URL\n\n"
            "This bot is read-only. It cannot push, stop, delete kernels, or change accounts."
        )

    def _handle_command(self, raw_text: str, chat_id: str) -> None:
        pieces = raw_text.strip().split()
        command = pieces[0].split("@", 1)[0].lower()
        args = pieces[1:]
        if command in ("/start", "/menu"):
            self._menu(chat_id, "Welcome to KaggleFleet.")
        elif command in ("/help",):
            self._send_message(chat_id, self._help_text(), self._back_keyboard())
        elif command == "/status":
            self._show_status(chat_id)
        elif command == "/runs":
            self._show_runs(chat_id)
        elif command == "/quota":
            self._show_quota_accounts(chat_id)
        elif command == "/accounts":
            self._show_accounts(chat_id)
        elif command == "/logs":
            if args:
                self._show_logs(chat_id, args[0])
            else:
                self._show_runs(chat_id, title="Select a run to view logs")
        elif command == "/outputs":
            if args:
                self._show_outputs(chat_id, args[0])
            else:
                self._show_runs(chat_id, title="Select a completed run to view outputs")
        elif command == "/dashboard":
            self._show_dashboard(chat_id)
        else:
            self._menu(chat_id, "Unknown command. Use the buttons below.")

    def _handle_callback(self, callback: dict[str, Any]) -> None:
        query_id = str(callback.get("id", ""))
        message = callback.get("message") if isinstance(callback.get("message"), dict) else {}
        chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
        chat_id = str(chat.get("id", ""))
        data = callback.get("data")
        if not isinstance(data, str):
            data = ""
        if query_id:
            try:
                self._api("answerCallbackQuery", {"callback_query_id": query_id}, timeout=8)
            except Exception:
                pass

        if data == "menu:home":
            self._menu(chat_id)
        elif data == "menu:status":
            self._show_status(chat_id)
        elif data == "menu:runs":
            self._show_runs(chat_id)
        elif data == "menu:quota":
            self._show_quota_accounts(chat_id)
        elif data == "menu:accounts":
            self._show_accounts(chat_id)
        elif data == "menu:help":
            self._send_message(chat_id, self._help_text(), self._back_keyboard())
        elif data == "menu:dashboard":
            self._show_dashboard(chat_id)
        elif data.startswith("quota:"):
            self._show_quota(chat_id, data.split(":", 1)[1])
        elif data.startswith("job:"):
            parts = data.split(":", 2)
            if len(parts) == 3:
                action, job_id = parts[1], parts[2]
                if action == "select":
                    self._show_job(chat_id, job_id)
                elif action == "status":
                    self._show_job_status(chat_id, job_id)
                elif action == "logs":
                    self._show_logs(chat_id, job_id)
                elif action == "outputs":
                    self._show_outputs(chat_id, job_id)
                else:
                    self._send_message(chat_id, "Unsupported action.", self._back_keyboard())
        else:
            self._send_message(chat_id, "That button is no longer available.", self._back_keyboard())

    def _show_status(self, chat_id: str) -> None:
        state = worker_status(self.state_dir)
        jobs = self.runner.list_jobs(limit=100_000)
        counts = Counter(str(job.status) for job in jobs)
        active = sum(counts.get(status, 0) for status in (
            JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING
        ))
        age = state.get("heartbeat_age_seconds")
        age_text = f"{age}s ago" if isinstance(age, int) else "unknown"
        text = (
            "KaggleFleet server: running\n"
            f"Worker: {'running' if state.get('running') else 'stopped'}\n"
            f"Worker PID: {state.get('pid') or '—'}\n"
            f"Last heartbeat: {age_text}\n"
            f"Jobs tracked: {len(jobs)}\n"
            f"Active jobs: {active}\n"
            f"RUNNING: {counts.get(JobStatus.RUNNING, 0)} | "
            f"COMPLETE: {counts.get(JobStatus.COMPLETE, 0)} | "
            f"ERROR: {counts.get(JobStatus.ERROR, 0)}"
        )
        self._send_message(chat_id, text, self._back_keyboard())

    def _show_runs(self, chat_id: str, title: str = "Recent KaggleFleet runs") -> None:
        jobs = self.runner.list_jobs(limit=_MAX_RUNS)
        if not jobs:
            self._send_message(chat_id, "No runs are recorded yet.", self._back_keyboard())
            return
        rows: list[list[dict[str, str]]] = []
        lines = [title]
        for job in jobs:
            origin = "External" if getattr(job, "run_origin", "internal") == "external" else "Internal"
            kernel = getattr(job, "kernel_slug", None) or getattr(job, "kernel_id", None) or "kernel"
            label = f"{job.username} · {origin} · {job.status}"
            lines.append(f"• {kernel} — {label}")
            button = self._button(label[:55], f"job:select:{job.id}")
            if button:
                rows.append([button])
        rows.append(self._back_keyboard()[0])
        self._send_message(chat_id, "\n".join(lines), rows)

    def _show_job(self, chat_id: str, job_id: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            self._send_message(chat_id, "Run not found.", self._back_keyboard())
            return
        origin = "External · Kaggle.com" if getattr(job, "run_origin", "internal") == "external" else "Internal · KaggleFleet"
        kernel = getattr(job, "kernel_id", None) or getattr(job, "kernel_slug", "—")
        text = (
            f"{job.title or job.kernel_slug}\n"
            f"Account: {job.username}\n"
            f"Origin: {origin}\n"
            f"Status: {job.status}\n"
            f"Job ID: {job.id}\n"
            f"Kernel: {kernel}"
        )
        rows = [
            [self._button("📊 Status", f"job:status:{job.id}"),
             self._button("📜 Logs", f"job:logs:{job.id}")],
        ]
        if job.status in (JobStatus.COMPLETE, JobStatus.DOWNLOADED):
            rows.append([self._button("📦 Outputs", f"job:outputs:{job.id}")])
        kaggle_url = self._kaggle_url(job)
        if kaggle_url:
            rows.append([{"text": "🌐 Open Kaggle", "url": kaggle_url}])
        if self.dashboard_url:
            rows.append([{"text": "🖥 Open Dashboard", "url": self.dashboard_url}])
        rows.append(self._back_keyboard()[0])
        self._send_message(chat_id, text, [[b for b in row if b] for row in rows])

    @staticmethod
    def _kaggle_url(job: Any) -> str | None:
        kernel_id = str(getattr(job, "kernel_id", "") or "").strip()
        if not kernel_id or "/" not in kernel_id or any(part in kernel_id for part in ("..", "?", "#")):
            return None
        return "https://www.kaggle.com/code/" + urllib.parse.quote(kernel_id, safe="/")

    def _show_job_status(self, chat_id: str, job_id: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            self._send_message(chat_id, "Run not found.", self._back_keyboard())
            return
        if job.status in (JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING):
            try:
                provider = getattr(getattr(self.dispatcher, "monitor", None), "status_provider", None)
                job = provider.check_status(job_id) if provider is not None else self.runner.check_status(job_id)
            except Exception:
                # The stored status remains useful if Kaggle is temporarily unavailable.
                job = self.runner.get_job(job_id) or job
        self._show_job(chat_id, job.id)

    def _show_logs(self, chat_id: str, job_id: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            self._send_message(chat_id, "Run not found.", self._back_keyboard())
            return
        try:
            logs = self.runner.get_logs(job_id, follow=False)
        except Exception as exc:
            logs = f"Could not retrieve logs ({type(exc).__name__})."
        if not isinstance(logs, str) or not logs.strip():
            logs = "Kaggle has not returned log lines for this run yet."
        text = (
            f"Logs — {job.kernel_slug} ({job.status})\n\n"
            + logs[-3300:]
        )
        rows = [[self._button("🔄 Refresh logs", f"job:logs:{job.id}")], self._back_keyboard()[0]]
        self._send_message(chat_id, text, rows)

    def _show_outputs(self, chat_id: str, job_id: str) -> None:
        job = self.runner.get_job(job_id)
        if job is None:
            self._send_message(chat_id, "Run not found.", self._back_keyboard())
            return
        if job.status not in (JobStatus.COMPLETE, JobStatus.DOWNLOADED):
            self._send_message(
                chat_id,
                "Outputs are available after Kaggle confirms that the run has finished.",
                self._back_keyboard(),
            )
            return
        try:
            listing = self.dispatcher.output_manager.list_outputs(job_id)
        except Exception as exc:
            self._send_message(
                chat_id,
                f"Outputs are unavailable ({type(exc).__name__}).",
                self._back_keyboard(),
            )
            return
        outputs = listing.get("outputs", [])
        lines = [f"Outputs — {job.kernel_slug}", f"Kaggle version: {listing.get('remote_version', '—')}"]
        if outputs:
            lines.extend(
                f"• {item.get('name', 'unnamed')}"
                + (f" ({item['size_bytes']} bytes)" if isinstance(item.get("size_bytes"), int) else "")
                for item in outputs[:25]
            )
        else:
            lines.append(listing.get("listing_error") or "No output files were returned.")
        rows = []
        kaggle_url = self._kaggle_url(job)
        if kaggle_url:
            rows.append([{"text": "🌐 Open Kaggle", "url": kaggle_url}])
        rows.append(self._back_keyboard()[0])
        self._send_message(chat_id, "\n".join(lines), rows)

    def _show_accounts(self, chat_id: str) -> None:
        accounts = self.account_manager.list_accounts()
        active_id = self.account_manager.get_active_account_id()
        if not accounts:
            self._send_message(chat_id, "No linked Kaggle accounts.", self._back_keyboard())
            return
        lines = ["Linked Kaggle accounts"]
        rows: list[list[dict[str, str]]] = []
        for account in accounts[:20]:
            marker = "★ " if account.id == active_id else ""
            enabled = "enabled" if account.enabled else "disabled"
            lines.append(f"• {marker}{account.username}: {account.status}, {enabled}")
            rows.append([self._button(f"📊 {account.username} quota", f"quota:{account.id}")])
        rows.append(self._back_keyboard()[0])
        self._send_message(chat_id, "\n".join(lines), rows)

    def _show_quota_accounts(self, chat_id: str) -> None:
        accounts = self.account_manager.list_accounts()
        if not accounts:
            self._send_message(chat_id, "No linked Kaggle accounts.", self._back_keyboard())
            return
        rows = [
            [self._button(f"{account.username} · {account.status}", f"quota:{account.id}")]
            for account in accounts[:20]
        ]
        rows.append(self._back_keyboard()[0])
        self._send_message(chat_id, "Choose an account to read its actual Kaggle GPU/TPU quota:", rows)

    def _show_quota(self, chat_id: str, account_id: str) -> None:
        account = self.account_manager.get_account(account_id)
        if account is None:
            self._send_message(chat_id, "Account not found.", self._back_keyboard())
            return
        if not account.enabled or account.status != "valid":
            self._send_message(chat_id, f"{account.username} is not enabled and valid.", self._back_keyboard())
            return
        try:
            snapshot = self.account_manager.get_actual_quota(account.id)
        except Exception as exc:
            self._send_message(chat_id, f"Quota unavailable ({type(exc).__name__}).", self._back_keyboard())
            return
        resources = snapshot.get("resources", {})
        lines = [
            f"Actual Kaggle quota — {account.username}",
            f"Source: {snapshot.get('source', 'unknown')} ({snapshot.get('status', 'unknown')})",
        ]
        for name in ("GPU", "TPU"):
            value = resources.get(name)
            if isinstance(value, dict):
                lines.append(
                    f"{name}: {value.get('used_hours', '?')}h used / "
                    f"{value.get('total_hours', '?')}h total; "
                    f"{value.get('remaining_hours', '?')}h remaining"
                )
                if value.get("refresh_at"):
                    lines.append(f"  Reset: {value['refresh_at']}")
        if snapshot.get("error"):
            lines.append(f"Note: {snapshot['error']}")
        self._send_message(chat_id, "\n".join(lines), self._back_keyboard())

    def _show_dashboard(self, chat_id: str) -> None:
        if not self.dashboard_url:
            self._send_message(
                chat_id,
                "Dashboard URL is not configured. Set KAGGLE_FLEET_DASHBOARD_URL "
                "to an HTTPS URL reachable from your phone; localhost links are not sent.",
                self._back_keyboard(),
            )
            return
        self._send_message(
            chat_id,
            "Open KaggleFleet Dashboard:",
            [[{"text": "🖥 Open Dashboard", "url": self.dashboard_url}], self._back_keyboard()[0]],
        )
