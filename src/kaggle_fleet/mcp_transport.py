"""Minimal authenticated MCP Streamable HTTP client for Kaggle.

The transport is intentionally limited to the read-only Kaggle tools used by
the adapter plus one narrowly scoped exact-session cancellation tool. It does
not expose generic arbitrary URL fetching, server-initiated subscriptions, or
other Kaggle write tools.

The bearer token is accepted only in memory, is never persisted, and is never
included in string representations or exception messages.
"""

from __future__ import annotations

import json
import ssl
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


class MCPHTTPTransportError(RuntimeError):
    """A safe, redacted transport/protocol error."""

class _MCPSessionExpired(MCPHTTPTransportError):
    """A request using an active MCP session received HTTP 404."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Do not let urllib forward request headers to a redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

@dataclass(frozen=True)
class _SSEParseResult:
    """Parsed JSON messages and resumability metadata from an SSE stream."""

    messages: tuple[Any, ...]
    last_event_id: str | None
    retry_ms: int | None


class MCPHTTPTransport:
    """Authenticated JSON-RPC client for Kaggle's MCP Streamable HTTP endpoint.

    Production use is pinned to ``https://www.kaggle.com/mcp``. Tests may opt
    into loopback HTTP explicitly; no other clear-text endpoint is accepted.
    The implementation speaks protocol version 2025-11-25, which is the
    version observed from the Kaggle endpoint during the M21 verification.
    """

    DEFAULT_ENDPOINT = "https://www.kaggle.com/mcp"
    DEFAULT_PROTOCOL_VERSION = "2025-11-25"
    READ_ONLY_TOOLS = frozenset({
        "get_notebook_info",
        "get_notebook_session_status",
        "list_notebook_session_output",
        "download_notebook_output",
    })
    ALLOWED_TOOLS = READ_ONLY_TOOLS

    def __init__(
        self,
        bearer_token: str,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        protocol_version: str = DEFAULT_PROTOCOL_VERSION,
        timeout: float = 30.0,
        max_response_bytes: int = 8 * 1024 * 1024,
        allow_insecure_localhost: bool = False,
    ) -> None:
        token = str(bearer_token or "").strip()
        if not token or any(char in token for char in "\r\n"):
            raise ValueError("A non-empty bearer token is required.")
        if timeout <= 0:
            raise ValueError("timeout must be positive.")
        if max_response_bytes < 1024:
            raise ValueError("max_response_bytes must be at least 1024.")
        self.endpoint = self._validate_endpoint(endpoint, allow_insecure_localhost)
        self.protocol_version = str(protocol_version).strip()
        if not self.protocol_version or any(c in self.protocol_version for c in "\r\n"):
            raise ValueError("protocol_version must be a non-empty header-safe string.")

        self._bearer_token = token
        self.timeout = float(timeout)
        self.max_response_bytes = int(max_response_bytes)
        self._session_id: str | None = None
        self._request_id = 0
        self._initialized = False
        self._lock = threading.RLock()
        self._opener = urllib.request.build_opener(
            _NoRedirectHandler(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )

    @staticmethod
    def _validate_endpoint(endpoint: str, allow_insecure_localhost: bool) -> str:
        raw = str(endpoint or "").strip()
        parsed = urlsplit(raw)
        try:
            port = parsed.port
        except ValueError:
            raise ValueError("MCP endpoint contains an invalid port.") from None
        if (
            parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or not parsed.hostname
            or parsed.path not in ("/mcp", "")
        ):
            raise ValueError("MCP endpoint must be a plain /mcp URL without userinfo/query/fragment.")

        host = parsed.hostname.lower()
        if parsed.scheme.lower() == "https" and host == "www.kaggle.com" and port in (None, 443):
            return raw.rstrip("/")
        if (
            allow_insecure_localhost
            and parsed.scheme.lower() == "http"
            and host in {"127.0.0.1", "::1", "localhost"}
            and port is not None
        ):
            return raw.rstrip("/")
        raise ValueError("MCP endpoint must use HTTPS at www.kaggle.com.")

    def __repr__(self) -> str:
        return (
            f"MCPHTTPTransport(endpoint={self.endpoint!r}, "
            f"protocol_version={self.protocol_version!r}, bearer_token=<redacted>)"
        )

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _post(
        self,
        message: dict[str, Any],
        *,
        initializing: bool = False,
        allow_empty_accepted: bool = False,
    ) -> tuple[Any, Mapping[str, str]]:
        encoded = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._bearer_token}",
            "User-Agent": "KaggleFleet/0.1 MCP client",
        }
        if not initializing:
            headers["MCP-Protocol-Version"] = self.protocol_version
            if self._session_id:
                headers["MCP-Session-Id"] = self._session_id

        request = urllib.request.Request(
            self.endpoint,
            data=encoded,
            headers=headers,
            method="POST",
        )
        try:
            response = self._opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            exc.close()
            if status == 404 and not initializing and self._session_id:
                raise _MCPSessionExpired(
                    "MCP session expired (HTTP 404)."
                ) from None
            if 300 <= status < 400:
                raise MCPHTTPTransportError(
                    f"MCP endpoint returned HTTP {status}; redirects are not followed."
                ) from None
            if status in (401, 403):
                raise MCPHTTPTransportError(
                    f"MCP authentication/authorization failed (HTTP {status})."
                ) from None
            raise MCPHTTPTransportError(f"MCP endpoint returned HTTP {status}.") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # Do not stringify URLError: nested messages can contain request URLs.
            raise MCPHTTPTransportError(
                f"MCP endpoint request failed ({type(exc).__name__})."
            ) from None

        with response:
            response_status = getattr(response, "status", None)
            status = int(response_status if response_status is not None else response.getcode())
            response_headers = dict(response.headers.items())
            body = response.read(self.max_response_bytes + 1)

        if len(body) > self.max_response_bytes:
            raise MCPHTTPTransportError("MCP response exceeded the configured size limit.")
        if not 200 <= status < 300:
            raise MCPHTTPTransportError(f"MCP endpoint returned HTTP {status}.")
        if allow_empty_accepted and status in (200, 202) and not body:
            return None, response_headers
        if not body:
            raise MCPHTTPTransportError("MCP endpoint returned an empty response.")

        content_type = ""
        for key, value in response_headers.items():
            if key.lower() == "content-type":
                content_type = value.split(";", 1)[0].strip().lower()
                break
        try:
            if content_type == "text/event-stream":
                parsed_body = self._parse_sse(body)
            elif content_type in ("application/json", "application/json-rpc", ""):
                parsed_body = json.loads(body.decode("utf-8"))
            else:
                raise MCPHTTPTransportError("MCP endpoint returned an unsupported content type.")
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise MCPHTTPTransportError("MCP endpoint returned malformed JSON/SSE data.") from None
        return parsed_body, response_headers



    @staticmethod
    def _parse_sse_details(body: bytes) -> _SSEParseResult:
        """Parse JSON messages and SSE reconnect metadata.

        Implements the relevant SSE field parsing rules:
        - data fields are joined with newline characters.
        - id persists across events and an empty id resets it.
        - id values containing NUL are ignored.
        - retry accepts ASCII digits only.
        - comments are ignored.
        - an event is dispatched only when terminated by a blank line.
        """
        text_body = body.decode("utf-8-sig")

        messages: list[Any] = []
        data_buffer = ""
        last_event_id = ""
        event_id_seen = False
        retry_ms: int | None = None

        for line in text_body.splitlines():
            if line == "":
                if data_buffer:
                    payload = data_buffer[:-1]
                    data_buffer = ""

                    # Empty-data events can carry an event ID but no
                    # JSON-RPC message.
                    if payload:
                        try:
                            messages.append(json.loads(payload))
                        except json.JSONDecodeError:
                            raise MCPHTTPTransportError(
                                "MCP SSE contained malformed JSON data."
                            ) from None

                continue

            if line.startswith(":"):
                continue

            field, separator, value = line.partition(":")

            if separator:
                if value.startswith(" "):
                    value = value[1:]
            else:
                value = ""

            if field == "data":
                data_buffer += value + "\n"

            elif field == "id":
                if "\x00" not in value:
                    last_event_id = value
                    event_id_seen = True

            elif field == "retry":
                if value and all("0" <= char <= "9" for char in value):
                    try:
                        retry_ms = int(value)
                    except ValueError:
                        raise MCPHTTPTransportError(
                            "MCP SSE retry value exceeds the supported integer range."
                        ) from None

        return _SSEParseResult(
            messages=tuple(messages),
            last_event_id=last_event_id if event_id_seen else None,
            retry_ms=retry_ms,
        )

    @staticmethod
    def _parse_sse(body: bytes) -> list[Any]:
        """Parse JSON-RPC messages from an SSE response."""
        result = MCPHTTPTransport._parse_sse_details(body)

        if not result.messages:
            raise MCPHTTPTransportError(
                "MCP SSE response did not contain a JSON message."
            )

        return list(result.messages)


    def _extract_response(self, payload: Any, request_id: int) -> Mapping[str, Any]:
        candidates = payload if isinstance(payload, list) else [payload]
        for item in candidates:
            if not isinstance(item, Mapping) or item.get("id") != request_id:
                continue
            if "error" in item:
                error = item.get("error")
                code = error.get("code") if isinstance(error, Mapping) else "unknown"
                raise MCPHTTPTransportError(f"MCP JSON-RPC returned an error (code={code}).")
            result = item.get("result")
            if not isinstance(result, Mapping):
                raise MCPHTTPTransportError("MCP JSON-RPC response omitted its result object.")
            return result
        raise MCPHTTPTransportError("MCP response did not match the outstanding request id.")


    def _initialize(self, *, _restart_count: int = 0) -> None:
        if self._initialized:
            return

        # A new InitializeRequest must never carry an old session ID.
        self._session_id = None
        self._initialized = False

        request_id = self._next_id()
        message = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "KaggleFleet", "version": "0.1.0"},
            },
        }

        payload, headers = self._post(message, initializing=True)
        result = self._extract_response(payload, request_id)

        server_protocol = result.get("protocolVersion")
        if server_protocol != self.protocol_version:
            raise MCPHTTPTransportError(
                "Kaggle MCP negotiated an unexpected protocol version."
            )

        session_id = next(
            (
                value
                for key, value in headers.items()
                if key.lower() == "mcp-session-id"
            ),
            None,
        )

        if session_id is not None:
            session_id = str(session_id)
            if not session_id or any(
                not 0x21 <= ord(char) <= 0x7E for char in session_id
            ):
                raise MCPHTTPTransportError(
                    "MCP returned an invalid session identifier."
                )
            self._session_id = session_id

        notification = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }

        try:
            self._post(notification, allow_empty_accepted=True)
        except _MCPSessionExpired:
            self._session_id = None
            self._initialized = False

            if _restart_count >= 1:
                raise MCPHTTPTransportError(
                    "MCP session expired repeatedly during initialization."
                ) from None

            self._initialize(_restart_count=_restart_count + 1)
            return

        self._initialized = True


    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Mapping[str, Any]:
        """Call one allow-listed Kaggle MCP tool.

        Only read-only Kaggle MCP tools are permitted by this transport.
        A stale stateful session is reinitialized once and the same request is
        retried with a fresh JSON-RPC ID.
        """
        tool_name = str(name or "").strip()

        if not tool_name or not isinstance(arguments, dict):
            raise ValueError(
                "A tool name and an arguments object are required."
            )

        if tool_name not in self.ALLOWED_TOOLS:
            raise ValueError(
                "The MCP transport permits read-only tools only."
            )

        with self._lock:
            self._initialize()

            request_id = self._next_id()
            message = {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": arguments,
                },
            }

            try:
                payload, _ = self._post(message)

            except _MCPSessionExpired:
                # Discard the expired session before starting a new one.
                self._session_id = None
                self._initialized = False

                self._initialize()

                # Use a fresh JSON-RPC request ID for the retry.
                request_id = self._next_id()
                retry_message = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "tools/call",
                    "params": {
                        "name": tool_name,
                        "arguments": arguments,
                    },
                }

                try:
                    payload, _ = self._post(retry_message)
                except _MCPSessionExpired:
                    self._session_id = None
                    self._initialized = False

                    raise MCPHTTPTransportError(
                        "MCP session expired again after one reinitialization; "
                        "retry limit reached."
                    ) from None

            return self._extract_response(payload, request_id)
