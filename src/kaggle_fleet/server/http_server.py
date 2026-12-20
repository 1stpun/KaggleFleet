"""
Zero-dependency ThreadingHTTPServer with static routing and graceful shutdown.

Security model: the panel has no login, so keep it on loopback unless a trusted
reverse proxy provides authentication. Every /api request is checked against an
explicit Host allowlist (also when bound to a wildcard interface), and an Origin
header, when present, must match that Host authority. JSON request bodies are
size-limited; unsupported transfer encodings and form-style bodies are rejected.
No CORS headers are emitted.
"""

from __future__ import annotations

import codecs
import json
import mimetypes
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import Any
from urllib.parse import urlparse

from .api_handlers import ApiDispatcher, RawResponse
from ..account_manager import AccountManager
from ..kaggle_runner import KaggleRunner
from ..models import JobStatus
from ..monitor import MonitorStatusProvider
from ..notebook_manager import NotebookManager
from ..notifications import get_notifier
from ..output_manager import OutputAdapter
from ..run_reports import log_text, parse_progress
from ..storage import StorageEngine
from ..worker import FleetWorker, WorkerBusyError, worker_status


STATIC_DIR = Path(__file__).parent / "static"
MAX_REQUEST_BODY_BYTES = 1024 * 1024
_LOG_STREAM_PATH = re.compile(r"^/api/runs/([^/]+)/logs/stream$")
_FINISHED = (JobStatus.COMPLETE, JobStatus.DOWNLOADED, JobStatus.ERROR, JobStatus.CANCELLED, JobStatus.UNKNOWN)


class UnsafeDashboardBindError(ValueError):
    """Raised when a non-loopback Dashboard bind lacks an explicit opt-in."""


class KaggleFleetRequestHandler(BaseHTTPRequestHandler):
    """Handles HTTP requests for KaggleFleet REST API and Static UI."""

    # Injected by KaggleFleetServer
    dispatcher: ApiDispatcher
    allowed_hosts: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
    require_tailscale_identity: bool = False
    allowed_tailscale_users: frozenset[str] = frozenset()
    # Live log streams (SSE). Each open stream fetches logs from Kaggle every
    # `log_stream_interval` seconds, so both the rate and the count are capped.
    log_stream_interval: float = 15.0
    log_stream_max_seconds: float = 1800.0
    log_stream_heartbeat_interval: float = 1.0
    log_streams: threading.BoundedSemaphore = threading.BoundedSemaphore(4)

    server_version = "KaggleFleet"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        """Override to provide quiet or formatted terminal logging."""
        # Suppress noise during test execution or normal static asset polling
        if "GET /static/" in (args[0] if args else ""):
            return
        # sys.stdout.write(f"[HTTP] {self.address_string()} - {format % args}\n")

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    @staticmethod
    def _authority(netloc: str) -> tuple[str, int | None] | None:
        """Parse a Host/Origin authority without accepting userinfo or URL paths."""
        raw = (netloc or "").strip()
        if not raw or any(char.isspace() for char in raw):
            return None
        # A bare IPv6 literal is accepted for configured host names. HTTP Host
        # headers normally bracket IPv6 when a port is present.
        if raw.count(":") > 1 and not raw.startswith("["):
            raw = f"[{raw}]"
        try:
            parsed = urlparse(f"//{raw}")
            hostname = parsed.hostname
            port = parsed.port  # Also validates the port syntax and range.
        except ValueError:
            return None
        if (
            not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            return None
        return hostname.rstrip(".").lower(), port

    @classmethod
    def _hostname(cls, netloc: str) -> str:
        """Return a normalized hostname from 'host:port' or '[::1]:port'."""
        authority = cls._authority(netloc)
        return authority[0] if authority else ""

    def _origin_matches_host(self, origin: str, host_header: str) -> bool:
        """Compare Origin and Host authorities, including their effective ports."""
        try:
            parsed_origin = urlparse(origin)
            if (
                parsed_origin.scheme.lower() not in {"http", "https"}
                or not parsed_origin.netloc
                or parsed_origin.username is not None
                or parsed_origin.password is not None
                or parsed_origin.path
                or parsed_origin.query
                or parsed_origin.fragment
            ):
                return False
            host_authority = self._authority(host_header)
            origin_authority = self._authority(parsed_origin.netloc)
            if not host_authority or not origin_authority:
                return False
            default_port = 443 if parsed_origin.scheme.lower() == "https" else 80
            host_port = (
                host_authority[1]
                if host_authority[1] is not None else default_port
            )
            origin_port = (
                origin_authority[1]
                if origin_authority[1] is not None else default_port
            )
            return (
                host_authority[0] == origin_authority[0]
                and host_port == origin_port
            )
        except (TypeError, ValueError):
            return False

    def _validated_content_length(self) -> int | None:
        """Validate framing and cap request bodies before reading from the socket."""
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self._send_json(501, {"error": "Transfer-Encoding is not supported"})
            return None

        values = self.headers.get_all("Content-Length", [])
        if len(values) > 1:
            self.close_connection = True
            self._send_json(400, {"error": "Multiple Content-Length headers are not allowed"})
            return None
        if not values:
            return 0

        raw_length = values[0].strip()
        if not raw_length or not raw_length.isascii() or not raw_length.isdecimal():
            self.close_connection = True
            self._send_json(400, {"error": "Invalid Content-Length"})
            return None
        # Avoid converting arbitrarily long decimal strings to integers.
        if len(raw_length) > 20:
            self.close_connection = True
            self._send_json(413, {"error": "Request body exceeds the 1 MiB limit"})
            return None
        content_length = int(raw_length)
        if content_length > MAX_REQUEST_BODY_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": "Request body exceeds the 1 MiB limit"})
            return None
        return content_length

    def _tailscale_identity_allowed(self) -> bool:
        """Require a Serve-injected Tailscale identity when configured.

        This is intended for a loopback-only backend behind Tailscale Serve.
        Serve strips client-supplied identity headers before adding its own;
        direct remote access is prevented by keeping the backend on loopback.
        """
        required = bool(self.require_tailscale_identity or self.allowed_tailscale_users)
        if not required:
            return True
        login_values = self.headers.get_all("Tailscale-User-Login", [])
        login = str(login_values[0] if len(login_values) == 1 else "").strip()
        if (
            not login
            or len(login) > 320
            or any(character.isspace() or ord(character) < 32 for character in login)
        ):
            self.close_connection = True
            self._send_json(403, {"error": "Forbidden: a single valid Tailscale identity is required"})
            return False
        if self.allowed_tailscale_users and login.casefold() not in self.allowed_tailscale_users:
            self.close_connection = True
            self._send_json(403, {"error": "Forbidden: Tailscale user is not allowed"})
            return False
        return True

    def _api_request_allowed(self, method: str) -> bool:
        """Reject cross-site, DNS-rebinding, and unauthorized identity requests."""
        if not self._tailscale_identity_allowed():
            return False
        host_header = self.headers.get("Host", "")
        hostname = self._hostname(host_header)
        # This allowlist is always enforced. Wildcard binding changes which
        # interfaces accept TCP connections; it must never disable Host checks.
        if not hostname or hostname not in self.allowed_hosts:
            self.close_connection = True
            self._send_json(403, {"error": "Forbidden: unexpected Host header"})
            return False

        origin = self.headers.get("Origin")
        if origin == "null":
            self.close_connection = True
            self._send_json(403, {"error": "Forbidden: opaque origin"})
            return False
        if origin and not self._origin_matches_host(origin, host_header):
            self.close_connection = True
            self._send_json(403, {"error": "Forbidden: cross-origin request"})
            return False

        if method in ("POST", "DELETE"):
            content_length = self._validated_content_length()
            if content_length is None:
                return False
            if method == "DELETE" and content_length:
                self.close_connection = True
                self._send_json(400, {"error": "DELETE request bodies are not supported"})
                return False
            content_type = (
                (self.headers.get("Content-Type") or "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if (content_length or self.headers.get("Content-Type")) and content_type != "application/json":
                self.close_connection = True
                self._send_json(415, {"error": "Content-Type must be application/json"})
                return False
            self.request_body_length = content_length
        return True

    def do_OPTIONS(self) -> None:
        """No cross-origin access is offered, so preflights are refused."""
        self._send_json(405, {"error": "Method Not Allowed"})

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        query = parsed_url.query

        # Check API routes
        if path.startswith("/api/"):
            if not self._api_request_allowed("GET"):
                return
            m = _LOG_STREAM_PATH.match(path)
            if m:
                self._stream_logs(m.group(1))
                return
            status_code, response_data = self.dispatcher.dispatch("GET", path, query_string=query)
            self._send_json(status_code, response_data)
            return

        # Static files and the single-page application are gated too; otherwise
        # an unauthenticated caller could load the UI even when API access is denied.
        if not self._tailscale_identity_allowed():
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        query = parsed_url.query

        if not path.startswith("/api/"):
            self._send_json(404, {"error": "Not Found"})
            return
        if not self._api_request_allowed("POST"):
            return

        content_length = self.request_body_length
        body_data: Any = {}
        if content_length > 0:
            raw_body = self.rfile.read(content_length)
            if len(raw_body) != content_length:
                self.close_connection = True
                self._send_json(400, {"error": "Request body ended before Content-Length bytes were received"})
                return
            try:
                body_data = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Request body is not valid JSON"})
                return
        if not isinstance(body_data, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        if path.startswith("/api/"):
            status_code, response_data = self.dispatcher.dispatch("POST", path, query_string=query, body_data=body_data)
            if path.startswith("/api/notifications/") and status_code < 400:
                control = getattr(self, "telegram_control", None)
                if control is not None:
                    control.start_background()
            self._send_json(status_code, response_data)
            return

        self._send_json(404, {"error": "Not Found"})

    def do_DELETE(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        query = parsed_url.query

        if path.startswith("/api/"):
            if not self._api_request_allowed("DELETE"):
                return
            status_code, response_data = self.dispatcher.dispatch("DELETE", path, query_string=query)
            if path.startswith("/api/notifications/"):
                control = getattr(self, "telegram_control", None)
                if control is not None:
                    control.start_background()
            self._send_json(status_code, response_data)
            return

        self._send_json(404, {"error": "Not Found"})

    # -- live logs (Server-Sent Events) ------------------------------------------

    def _sse(self, event: str, data: Any) -> None:
        payload = json.dumps(data, separators=(",", ":"))      # one line, no raw newlines
        self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode())
        self.wfile.flush()

    def _stream_logs(self, job_id: str) -> None:
        """
        Stream live Kaggle CLI output to the browser.

        The reader thread keeps pipe reads from blocking SSE heartbeats.
        Closing the browser causes the handler to leave stream_kaggle(),
        which terminates only the local CLI process, not the Kaggle job.
        """
        runner = self.dispatcher.runner
        job = runner.get_job(job_id)
        if job is None:
            self._send_json(404, {"error": f"Job '{job_id}' not found"})
            return
        if not self.log_streams.acquire(blocking=False):
            self._send_json(
                429,
                {"error": "Too many live log streams are open; close one first."},
            )
            return

        client_closed = False
        stream_error = None
        timed_out = False
        return_code = None
        progress_text = ""
        external_identity_lost = False
        stop_reader = threading.Event()
        reader_thread = None

        try:
            self.send_response(200)
            self._send_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(b"retry: 30000\n\n")
            self.wfile.flush()

            if job.status in _FINISHED:
                completed_text = log_text(runner.get_logs(job.id))
                if completed_text:
                    self._sse("log", {"append": completed_text})
                progress = parse_progress(completed_text)
                if progress:
                    self._sse("progress", progress)
                self._sse("status", {"status": job.status})
                reason = (
                    "outcome_unknown"
                    if job.status == JobStatus.UNKNOWN else "finished"
                )
                self._sse("end", {"reason": reason, "status": job.status})
                return

            deadline = time.monotonic() + self.log_stream_max_seconds
            heartbeat = max(0.1, float(self.log_stream_heartbeat_interval))
            status_interval = max(0.1, float(self.log_stream_interval))
            next_status = time.monotonic() + status_interval
            # Recheck the latest-run timestamp during external streams. Kaggle's
            # follow endpoint is kernel-latest, so a new run must stop this stream.
            external_check_interval = status_interval
            next_external_check = time.monotonic() + external_check_interval
            last_status = job.status
            last_progress = None

            self._sse("status", {"status": job.status})

            try:
                try:
                    with runner.stream_logs(job.id) as proc:
                        if proc.stdout is None:
                            raise RuntimeError(
                                "Kaggle CLI did not provide a stdout pipe."
                            )

                        chunks: queue.Queue[Any] = queue.Queue(maxsize=32)

                        def enqueue(item: Any) -> bool:
                            while not stop_reader.is_set():
                                try:
                                    chunks.put(item, timeout=0.2)
                                    return True
                                except queue.Full:
                                    continue
                            return False

                        def pump_stdout() -> None:
                            try:
                                while not stop_reader.is_set():
                                    chunk = proc.stdout.read(4096)
                                    if not chunk:
                                        break
                                    if not enqueue(chunk):
                                        return
                            except Exception as exc:
                                enqueue(exc)
                            finally:
                                enqueue(None)

                        reader_thread = threading.Thread(
                            target=pump_stdout,
                            name=f"kfleet-log-reader-{job.id}",
                            daemon=True,
                        )
                        reader_thread.start()

                        decoder = codecs.getincrementaldecoder("utf-8")(
                            errors="replace"
                        )
                        reached_eof = False

                        try:
                            while True:
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    timed_out = True
                                    break

                                try:
                                    item = chunks.get(
                                        timeout=min(heartbeat, remaining)
                                    )
                                except queue.Empty:
                                    # Heartbeats also let us notice a newer external
                                    # run even while Kaggle is not producing log lines.
                                    if (
                                        job.run_origin == "external"
                                        and time.monotonic() >= next_external_check
                                    ):
                                        runner.verify_external_run_identity(job.id)
                                        next_external_check = (
                                            time.monotonic() + external_check_interval
                                        )
                                    self.wfile.write(b": keep-alive\n\n")
                                    self.wfile.flush()
                                    item = ...

                                if item is None:
                                    reached_eof = True
                                    break

                                if item is not ...:
                                    if isinstance(item, Exception):
                                        raise item

                                    if (
                                        job.run_origin == "external"
                                        and time.monotonic() >= next_external_check
                                    ):
                                        # Verify before forwarding this chunk. If the
                                        # kernel has a newer run, discard the chunk
                                        # rather than mixing the two sessions' logs.
                                        runner.verify_external_run_identity(job.id)
                                        next_external_check = (
                                            time.monotonic() + external_check_interval
                                        )

                                    decoded = decoder.decode(item)
                                    if decoded:
                                        self._sse("log", {"append": decoded})
                                        progress_text = (
                                            progress_text + decoded
                                        )[-131072:]

                                        progress = parse_progress(progress_text)
                                        if progress and progress != last_progress:
                                            self._sse("progress", progress)
                                            last_progress = progress

                                now = time.monotonic()
                                if now >= next_status:
                                    latest = runner.get_job(job.id) or job
                                    if latest.status != last_status:
                                        job = latest
                                        last_status = job.status
                                        self._sse(
                                            "status", {"status": job.status}
                                        )
                                    next_status = now + status_interval

                            if reached_eof:
                                if job.run_origin == "external":
                                    # Final guard closes the race between the last
                                    # chunk and normal stream termination.
                                    runner.verify_external_run_identity(job.id)
                                trailing = decoder.decode(b"", final=True)
                                if trailing:
                                    self._sse("log", {"append": trailing})
                                    progress_text = (
                                        progress_text + trailing
                                    )[-131072:]
                                    progress = parse_progress(progress_text)
                                    if progress and progress != last_progress:
                                        self._sse("progress", progress)
                                        last_progress = progress

                                try:
                                    return_code = proc.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    timed_out = True
                        finally:
                            stop_reader.set()
                finally:
                    stop_reader.set()
                    if reader_thread is not None:
                        reader_thread.join(timeout=1)

            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                client_closed = True
            except Exception as exc:
                stream_error = str(exc)
                if job.run_origin == "external":
                    latest_after_error = runner.get_job(job.id)
                    if (
                        latest_after_error is not None
                        and latest_after_error.status == JobStatus.UNKNOWN
                        and latest_after_error.status_uncertain
                    ):
                        external_identity_lost = True
                        progress_text = ""

            # The follow process has now exited or been terminated. Refresh
            # status only after its credential refresh/cleanup has completed.
            latest = runner.get_job(job.id) or job
            if latest.status not in _FINISHED:
                try:
                    if not worker_status(runner.storage.base_dir)["running"]:
                        latest = runner.check_status(job.id)
                except Exception:
                    pass
            latest = runner.get_job(job.id) or latest

            if progress_text and not external_identity_lost:
                lines = progress_text.strip().splitlines()
                if lines:
                    latest.last_log_snippet = "\n".join(lines[-10:])
                    runner.save_job(latest)

            if client_closed:
                return

            self._sse("status", {"status": latest.status})
            final_progress = parse_progress(progress_text)
            if final_progress:
                self._sse("progress", final_progress)

            if latest.status in _FINISHED:
                reason = (
                    "outcome_unknown"
                    if latest.status == JobStatus.UNKNOWN else "finished"
                )
            elif timed_out:
                reason = "timeout"
            elif stream_error or (
                return_code is not None and return_code != 0
            ):
                reason = "error"
            else:
                reason = "stream_closed"

            end_data = {"reason": reason, "status": latest.status}
            if stream_error:
                end_data["error"] = stream_error
            if return_code not in (None, 0):
                end_data["exit_code"] = return_code
            self._sse("end", end_data)

        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            try:
                self._sse("end", {"reason": "error", "error": str(exc)})
            except OSError:
                pass
        finally:
            stop_reader.set()
            self.log_streams.release()

    def _send_raw(self, status_code: int, raw: RawResponse) -> None:
        self.send_response(status_code)
        self._send_security_headers()
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", raw.content_type)
        for k, v in raw.headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw.body)))
        self.end_headers()
        self.wfile.write(raw.body)

    def _send_json(self, status_code: int, data: Any) -> None:
        if isinstance(data, RawResponse):
            self._send_raw(status_code, data)
            return
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self._send_security_headers()
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, req_path: str) -> None:
        # Normalize request path
        if req_path in ["", "/", "/index.html"]:
            file_path = STATIC_DIR / "index.html"
        elif req_path.startswith("/static/"):
            rel = req_path[len("/static/"):].lstrip("/")
            file_path = (STATIC_DIR / rel).resolve()
        elif req_path in ["/app.js", "/styles.css"]:
            file_path = (STATIC_DIR / req_path.lstrip("/")).resolve()
        else:
            file_path = (STATIC_DIR / req_path.lstrip("/")).resolve()

        # Prevent directory traversal
        try:
            file_path.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_json(403, {"error": "Forbidden"})
            return

        if not file_path.is_file():
            self._send_json(404, {"error": f"File not found: {req_path}"})
            return

        content_type, _ = mimetypes.guess_type(str(file_path))
        if not content_type:
            if file_path.suffix == ".css":
                content_type = "text/css"
            elif file_path.suffix == ".js":
                content_type = "application/javascript"
            else:
                content_type = "text/plain"

        try:
            with open(file_path, "rb") as f:
                content = f.read()

            self.send_response(HTTPStatus.OK)
            self._send_security_headers()
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self._send_json(500, {"error": f"Failed to read file: {e}"})


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that ignores clients hanging up mid-response.

    A browser reload, closed tab or aborted fetch closes the socket while the
    response is still being written. That is normal, so it is not worth the
    traceback that socketserver prints by default.
    """

    def server_bind(self) -> None:
        """Bind without HTTPServer's potentially blocking reverse-DNS lookup."""
        TCPServer.server_bind(self)
        self.server_name = self.server_address[0]
        self.server_port = self.server_address[1]

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class KaggleFleetServer:
    """Zero-dependency ThreadingHTTPServer wrapper with lifecycle control."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        account_manager: AccountManager | None = None,
        notebook_manager: NotebookManager | None = None,
        runner: KaggleRunner | None = None,
        storage: StorageEngine | None = None,
        notebooks_dir: str | Path | None = None,
        outputs_dir: str | Path | None = None,
        allowed_hosts: list[str] | None = None,
        background_worker: bool = False,
        output_adapter: OutputAdapter | None = None,
        status_provider: MonitorStatusProvider | None = None,
        skip_auto_download_account_ids: tuple[str, ...] = (),
        discover_external_runs: bool = False,
        session_controllers: dict[str, Any] | None = None,
        allow_unauthenticated_expose: bool = False,
        require_tailscale_identity: bool = False,
        allowed_tailscale_users: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.storage = storage or StorageEngine()
        self.account_manager = account_manager or AccountManager(storage=self.storage)
        self.notebook_manager = notebook_manager or NotebookManager(
            notebooks_dir=Path(notebooks_dir) if notebooks_dir else None)
        self.runner = runner or KaggleRunner(
            account_manager=self.account_manager,
            notebook_manager=self.notebook_manager,
            storage=self.storage,
            outputs_dir=outputs_dir,
            notifier=get_notifier(self.storage.base_dir / "notifications.json"),
        )
        if getattr(self.runner, "notifier", None) is None:
            self.runner.notifier = get_notifier(self.storage.base_dir / "notifications.json")

        self.is_exposed = host not in ("127.0.0.1", "localhost", "::1")
        raw_tailscale_users = tuple(allowed_tailscale_users or ())
        if any(
            not isinstance(value, str)
            or not value.strip()
            or len(value.strip()) > 320
            or any(character.isspace() or ord(character) < 32 for character in value.strip())
            for value in raw_tailscale_users
        ):
            raise ValueError("Tailscale user identities must be non-empty login strings without whitespace.")
        normalized_user_list = [value.strip().casefold() for value in raw_tailscale_users]
        normalized_tailscale_users = frozenset(normalized_user_list)
        if len(normalized_tailscale_users) != len(normalized_user_list):
            raise ValueError("Tailscale user allowlist contains duplicate identities.")
        if normalized_tailscale_users:
            require_tailscale_identity = True
        if require_tailscale_identity and self.is_exposed:
            raise UnsafeDashboardBindError(
                "Tailscale identity verification requires a loopback backend; "
                "do not trust proxy identity headers on a non-loopback listener."
            )
        self.require_tailscale_identity = bool(require_tailscale_identity)
        self.allowed_tailscale_users = normalized_tailscale_users
        if self.is_exposed and not allow_unauthenticated_expose:
            raise UnsafeDashboardBindError(
                "Refusing to bind KaggleFleet Dashboard to a non-loopback address: "
                "the Dashboard has no built-in user authentication. Keep the server "
                "on 127.0.0.1 and use a trusted private reverse proxy (for example, "
                "Tailscale Serve), or explicitly pass "
                "--allow-unauthenticated-expose only on a network protected by an "
                "independent access-control layer. --allow-host is not authentication."
            )
        self.dispatcher = ApiDispatcher(
            account_manager=self.account_manager,
            notebook_manager=self.notebook_manager,
            runner=self.runner,
            storage=self.storage,
            allow_command_config=not self.is_exposed,
            output_adapter=output_adapter,
            status_provider=status_provider,
            # Restart is enabled only after this server proves it owns the worker.
            # A separate generic worker would not have the MCP cancellation client.
            session_controllers=None,
        )

        # Create handler class with injected dispatcher
        class Handler(KaggleFleetRequestHandler):
            pass

        Handler.dispatcher = self.dispatcher
        hosts = {"localhost", "127.0.0.1", "::1"}
        # A wildcard bind deliberately does not add 0.0.0.0 / :: as accepted
        # Host names. Remote interface names/IPs must be opted in explicitly.
        if host not in ("0.0.0.0", "::", ""):
            bound_hostname = Handler._hostname(host)
            if not bound_hostname:
                raise ValueError(f"Invalid server bind host: {host!r}")
            hosts.add(bound_hostname)
        for allowed_host in allowed_hosts or []:
            authority = Handler._authority(allowed_host)
            if not authority or authority[1] is not None:
                raise ValueError(
                    f"Allowed hosts must be hostnames or IP addresses without ports: {allowed_host!r}"
                )
            hosts.add(authority[0])
        Handler.allowed_hosts = frozenset(hosts)
        Handler.require_tailscale_identity = self.require_tailscale_identity
        Handler.allowed_tailscale_users = self.allowed_tailscale_users
        Handler.log_streams = threading.BoundedSemaphore(4)

        from ..telegram_control import TelegramControlBot

        self.telegram_control = TelegramControlBot(
            notifier=getattr(self.runner, "notifier", None),
            runner=self.runner,
            account_manager=self.account_manager,
            dispatcher=self.dispatcher,
            state_dir=self.storage.base_dir,
            log=lambda message: print(f"[telegram] {message}", flush=True),
        )
        Handler.telegram_control = self.telegram_control

        self.httpd = _QuietThreadingHTTPServer((self.host, self.port), Handler)
        # In case port was 0, retrieve bound port
        self.server_port = self.httpd.server_port
        if self.telegram_control.configured:
            self.telegram_control.start_background()
        self._server_thread: threading.Thread | None = None
        self._is_running = False
        self._shutdown_lock = threading.Lock()

        # The worker loop (polling, unattended downloads, queue dispatch) runs
        # here unless a separate `kfleet worker` already owns this state dir.
        self.worker: FleetWorker | None = None
        self.worker_note = "disabled"
        if background_worker:
            worker = FleetWorker(
                self.runner,
                owner="serve",
                log=lambda msg: print(f"[worker] {msg}", flush=True),
                status_provider=status_provider,
                skip_auto_download_account_ids=skip_auto_download_account_ids,
                discover_external_runs=discover_external_runs,
                session_controllers=session_controllers,
            )
            try:
                worker.start_background()
                self.worker, self.worker_note = worker, "running in this server"
                self.dispatcher.restarter.session_controllers = dict(session_controllers or {})
            except WorkerBusyError:
                self.worker_note = "a separate `kfleet worker` is handling runs"

    def start_background(self) -> None:
        """Starts server in a background daemon thread (useful for testing & embeddings)."""
        if self._is_running:
            return
        self._is_running = True
        self._server_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._server_thread.start()

    def serve_forever(self) -> None:
        """Starts server blocking current thread."""
        self._is_running = True
        try:
            self.httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """
        Gracefully stop the server and its worker. Safe to call more than once.

        Never call this from a request handler or from the thread running
        `serve_forever()` while that loop is still running: `httpd.shutdown()`
        waits for the loop to exit, so it would wait forever. Signal handlers
        raise KeyboardInterrupt instead (see `run_server`).
        """
        with self._shutdown_lock:
            if self._is_running:
                self._is_running = False
                self.httpd.shutdown()
                self.httpd.server_close()
                if self._server_thread and self._server_thread.is_alive():
                    self._server_thread.join(timeout=2)
            if self.worker is not None:
                self.worker.stop()
                self.worker.join(timeout=5)
                self.worker.release()
                self.worker = None
            if self.telegram_control is not None:
                self.telegram_control.stop()
                self.telegram_control.join(timeout=15)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = False,
    notebooks_dir: str | Path | None = None,
    outputs_dir: str | Path | None = None,
    allowed_hosts: list[str] | None = None,
    background_worker: bool = True,
    output_adapter: OutputAdapter | None = None,
    status_provider: MonitorStatusProvider | None = None,
    skip_auto_download_account_ids: tuple[str, ...] = (),
    account_manager: AccountManager | None = None,
    notebook_manager: NotebookManager | None = None,
    runner: KaggleRunner | None = None,
    storage: StorageEngine | None = None,
    discover_external_runs: bool = False,
    session_controllers: dict[str, Any] | None = None,
    allow_unauthenticated_expose: bool = False,
    require_tailscale_identity: bool = False,
    allowed_tailscale_users: list[str] | tuple[str, ...] | None = None,
) -> int:
    """CLI runner helper for serving the web dashboard."""
    server = KaggleFleetServer(
        host=host,
        port=port,
        notebooks_dir=notebooks_dir,
        outputs_dir=outputs_dir,
        allowed_hosts=allowed_hosts,
        background_worker=background_worker,
        output_adapter=output_adapter,
        status_provider=status_provider,
        skip_auto_download_account_ids=skip_auto_download_account_ids,
        account_manager=account_manager,
        notebook_manager=notebook_manager,
        runner=runner,
        storage=storage,
        discover_external_runs=discover_external_runs,
        session_controllers=session_controllers,
        allow_unauthenticated_expose=allow_unauthenticated_expose,
        require_tailscale_identity=require_tailscale_identity,
        allowed_tailscale_users=allowed_tailscale_users,
    )
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{shown_host}:{server.server_port}"
    print(f"\n KaggleFleet web panel is running at: {url}")
    print(f" Notebooks: {server.notebook_manager.notebooks_dir}")
    print(f" Outputs:   {server.runner.outputs_dir}")
    print(f" Worker:    {server.worker_note}")
    if server.require_tailscale_identity:
        if server.allowed_tailscale_users:
            print(
                " Tailscale Serve identity required; "
                f"{len(server.allowed_tailscale_users)} login(s) allowlisted."
            )
        else:
            print(" Tailscale Serve identity required for Dashboard and API requests.")
    if server.is_exposed:
        print("\n WARNING: the panel has no authentication and is listening on a non-loopback")
        print(" address. Anyone who can reach this port can use every configured Kaggle")
        print(" account. Prefer an SSH tunnel: ssh -L 8080:127.0.0.1:8080 <host>")
    print(" Press Ctrl+C to stop the server.\n")

    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    # The handler runs in the main thread, which is inside serve_forever().
    # Calling server.shutdown() here would wait for that same loop to finish
    # and hang. Raising KeyboardInterrupt unwinds the loop instead, and
    # serve_forever()'s `finally` then stops the HTTP server and the worker.
    def sig_handler(sig: Any, frame: Any) -> None:
        # A second Ctrl+C / SIGTERM during cleanup then kills the process outright.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    server.serve_forever()
    print("\nKaggleFleet server stopped.")
    return 0
