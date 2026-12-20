"""Local fake-HTTP tests for the Kaggle MCP Streamable HTTP transport."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kaggle_fleet.mcp_transport import MCPHTTPTransport, MCPHTTPTransportError


class _FakeMCPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address, handler_class):
        super().__init__(server_address, handler_class)
        self.requests = []
        self.behavior = None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            message = json.loads(body.decode("utf-8"))
        except Exception:
            self.send_error(400)
            return
        self.server.requests.append((message, dict(self.headers.items())))

        if self.server.behavior is not None:
            status, headers, payload = self.server.behavior(message, self.headers)
        elif message.get("method") == "initialize":
            status = 200
            headers = {
                "Content-Type": "application/json",
                "MCP-Session-Id": "fake-session-1",
            }
            payload = {
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "Kaggle.Web", "version": "1.0.0.0"},
                },
            }
        elif message.get("method") == "notifications/initialized":
            status, headers, payload = 202, {}, None
        else:
            status, headers, payload = 200, {"Content-Type": "application/json"}, {
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": {"structuredContent": {"ok": True}},
            }

        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        if payload is None:
            encoded = b""
        elif isinstance(payload, bytes):
            encoded = payload
        else:
            encoded = json.dumps(payload).encode("utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        if encoded:
            self.wfile.write(encoded)


class TestMCPHTTPTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _FakeMCPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}/mcp"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.server.requests.clear()
        self.server.behavior = None

    def transport(self, **kwargs):
        return MCPHTTPTransport(
            "KGAT-test-secret-value",
            endpoint=self.endpoint,
            allow_insecure_localhost=True,
            timeout=2,
            **kwargs,
        )

    def test_sse_parser_does_not_dispatch_incomplete_event(self):
        response = {
            "jsonrpc": "2.0",
            "id": 4,
            "result": {"ok": True},
        }

        body = (
            f"data: {json.dumps(response)}\n"
        ).encode()

        result = MCPHTTPTransport._parse_sse_details(body)

        self.assertEqual(result.messages, ())
        self.assertIsNone(result.last_event_id)

        with self.assertRaisesRegex(
            MCPHTTPTransportError,
            "did not contain a JSON message",
        ):
            MCPHTTPTransport._parse_sse(body)

    def test_sse_parser_empty_event_id_resets_previous_id(self):
        response = {
            "jsonrpc": "2.0",
            "id": 3,
            "result": {"ok": True},
        }

        body = (
            "id: old-event-id\n"
            "\n"
            "id:\n"
            f"data: {json.dumps(response)}\n"
            "\n"
        ).encode()

        result = MCPHTTPTransport._parse_sse_details(body)

        self.assertEqual(result.messages, (response,))
        self.assertEqual(result.last_event_id, "")

    def test_sse_parser_ignores_invalid_id_and_retry(self):
        response = {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"ok": True},
        }

        body = (
            "id: valid-event-id\n"
            "retry: 2000\n"
            "\n"
            "id: invalid\x00event-id\n"
            "retry: 12ms\n"
            "\n"
            f"data: {json.dumps(response)}\n"
            "\n"
        ).encode()

        result = MCPHTTPTransport._parse_sse_details(body)

        self.assertEqual(result.messages, (response,))
        self.assertEqual(result.last_event_id, "valid-event-id")
        self.assertEqual(result.retry_ms, 2000)

    def test_sse_parser_captures_event_id_and_retry(self):
        response = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"ok": True},
        }

        body = (
            "id: priming-event-1\r\n"
            "retry: 1500\r\n"
            "data:\r\n"
            "\r\n"
            "event: message\r\n"
            f"data: {json.dumps(response)}\r\n"
            "\r\n"
        ).encode()

        result = MCPHTTPTransport._parse_sse_details(body)

        self.assertEqual(result.messages, (response,))
        self.assertEqual(result.last_event_id, "priming-event-1")
        self.assertEqual(result.retry_ms, 1500)

        def test_reinitializes_once_when_session_expires(self):
            session_count = [0]

            def behavior(message, headers):
                method = message.get("method")
                normalized_headers = {
                    key.lower(): value for key, value in headers.items()
                }

                if method == "initialize":
                    session_count[0] += 1
                    session_id = f"fake-session-{session_count[0]}"

                    return 200, {
                        "Content-Type": "application/json",
                        "MCP-Session-Id": session_id,
                    }, {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "serverInfo": {},
                        },
                    }

                if method == "notifications/initialized":
                    return 202, {}, None

                if method == "tools/call":
                    if normalized_headers.get("mcp-session-id") == "fake-session-1":
                        return 404, {}, b""

                    return 200, {
                        "Content-Type": "application/json",
                    }, {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "result": {"structuredContent": {"ok": True}},
                    }

                return 400, {}, b""

            self.server.behavior = behavior

            transport = self.transport()
            arguments = {
                "request": {
                    "userName": "alice",
                    "kernelSlug": "demo",
                }
            }

            result = transport.call_tool("get_notebook_info", arguments)

            self.assertEqual(result["structuredContent"], {"ok": True})
            self.assertEqual(session_count[0], 2)
            self.assertEqual(len(self.server.requests), 6)

            methods = [
                message.get("method")
                for message, _ in self.server.requests
            ]

            self.assertEqual(
                methods,
                [
                    "initialize",
                    "notifications/initialized",
                    "tools/call",
                    "initialize",
                    "notifications/initialized",
                    "tools/call",
                ],
            )

            _, old_init_headers = self.server.requests[0]
            _, new_init_headers = self.server.requests[3]

            self.assertNotIn(
                "mcp-session-id",
                {key.lower() for key in old_init_headers},
            )
            self.assertNotIn(
                "mcp-session-id",
                {key.lower() for key in new_init_headers},
            )

            first_call, first_headers = self.server.requests[2]
            second_call, second_headers = self.server.requests[5]

            first_headers = {
                key.lower(): value for key, value in first_headers.items()
            }
            second_headers = {
                key.lower(): value for key, value in second_headers.items()
            }

            self.assertEqual(
                first_headers["mcp-session-id"],
                "fake-session-1",
            )
            self.assertEqual(
                second_headers["mcp-session-id"],
                "fake-session-2",
            )

            self.assertEqual(
                first_call["params"]["arguments"],
                second_call["params"]["arguments"],
            )
            self.assertNotEqual(first_call["id"], second_call["id"])


    def test_session_expiration_retry_is_bounded(self):
        session_count = [0]
        tool_call_count = [0]

        def behavior(message, _headers):
            method = message.get("method")

            if method == "initialize":
                session_count[0] += 1
                return 200, {
                    "Content-Type": "application/json",
                    "MCP-Session-Id": f"fake-session-{session_count[0]}",
                }, {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "serverInfo": {},
                    },
                }

            if method == "notifications/initialized":
                return 202, {}, None

            if method == "tools/call":
                tool_call_count[0] += 1
                return 404, {}, b""

            return 400, {}, b""

        self.server.behavior = behavior

        transport = self.transport()

        with self.assertRaisesRegex(
            MCPHTTPTransportError,
            "retry limit reached",
        ):
            transport.call_tool("get_notebook_info", {})

        self.assertEqual(session_count[0], 2)
        self.assertEqual(tool_call_count[0], 2)
        self.assertEqual(len(self.server.requests), 6)

        self.assertIsNone(transport._session_id)
        self.assertFalse(transport._initialized)


    def test_http_404_without_session_does_not_reinitialize(self):
        def behavior(message, _headers):
            method = message.get("method")

            if method == "initialize":
                return 200, {
                    "Content-Type": "application/json",
                }, {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "serverInfo": {},
                    },
                }

            if method == "notifications/initialized":
                return 202, {}, None

            if method == "tools/call":
                return 404, {}, b""

            return 400, {}, b""

        self.server.behavior = behavior

        transport = self.transport()

        with self.assertRaisesRegex(
            MCPHTTPTransportError,
            "HTTP 404",
        ):
            transport.call_tool("get_notebook_info", {})

        self.assertEqual(len(self.server.requests), 3)
        self.assertEqual(
            self.server.requests[-1][0]["method"],
            "tools/call",
        )

    def test_transport_rejects_non_allowlisted_write_tool_before_network(self):
        transport = self.transport()
        with self.assertRaisesRegex(ValueError, "read-only"):
            transport.call_tool("save_notebook", {"request": {"text": "..."}})
        self.assertEqual(self.server.requests, [])

    def test_transport_rejects_session_cancellation_before_network(self):
        transport = self.transport()
        with self.assertRaisesRegex(ValueError, "read-only"):
            transport.call_tool(
                "cancel_notebook_session", {"request": {"kernelSessionId": 17}}
            )
        self.assertEqual(self.server.requests, [])
        with self.assertRaisesRegex(ValueError, "read-only"):
            transport.call_tool("save_notebook", {"request": {"id": 1}})
        self.assertEqual(self.server.requests, [])

    def test_initializes_and_carries_auth_session_and_protocol_headers(self):
        transport = self.transport()
        result = transport.call_tool("get_notebook_info", {"request": {"userName": "alice"}})
        self.assertEqual(result["structuredContent"], {"ok": True})
        self.assertEqual(len(self.server.requests), 3)

        initialize, initialize_headers = self.server.requests[0]
        self.assertEqual(initialize["method"], "initialize")
        self.assertNotIn("MCP-Protocol-Version", initialize_headers)
        self.assertEqual(initialize_headers["Authorization"], "Bearer KGAT-test-secret-value")
        self.assertIn("application/json", initialize_headers["Accept"])
        self.assertIn("text/event-stream", initialize_headers["Accept"])

        notification, notification_headers = self.server.requests[1]
        notification_headers = {key.lower(): value for key, value in notification_headers.items()}
        self.assertEqual(notification["method"], "notifications/initialized")
        self.assertEqual(notification_headers["mcp-session-id"], "fake-session-1")
        self.assertEqual(notification_headers["mcp-protocol-version"], "2025-11-25")

        tool_call, call_headers = self.server.requests[2]
        call_headers = {key.lower(): value for key, value in call_headers.items()}
        self.assertEqual(tool_call["method"], "tools/call")
        self.assertEqual(tool_call["params"]["name"], "get_notebook_info")
        self.assertEqual(call_headers["mcp-session-id"], "fake-session-1")
        self.assertEqual(call_headers["mcp-protocol-version"], "2025-11-25")
        self.assertNotIn("KGAT-test-secret-value", repr(transport))

    def test_parses_sse_tool_response(self):
        def behavior(message, _headers):
            if message.get("method") == "initialize":
                return 200, {"Content-Type": "application/json"}, {
                    "jsonrpc": "2.0", "id": message["id"], "result": {
                        "protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": {}
                    }
                }
            if message.get("method") == "notifications/initialized":
                return 202, {}, None
            data = {
                "jsonrpc": "2.0", "id": message["id"],
                "result": {"content": [{"type": "text", "text": "{\\\"status\\\":\\\"COMPLETE\\\"}"}]},
            }
            stream = f"event: message\ndata: {json.dumps(data)}\n\n".encode()
            return 200, {"Content-Type": "text/event-stream"}, stream

        self.server.behavior = behavior
        result = self.transport().call_tool("get_notebook_session_status", {})
        self.assertEqual(result["content"][0]["type"], "text")


    def test_ignores_empty_sse_priming_event(self):
        body = (
            b"id: priming-event-1\n"
            b"data:\n"
            b"\n"
            b"event: message\n"
            b'data: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n'
            b"\n"
        )

        result = MCPHTTPTransport._parse_sse(body)

        self.assertEqual(
            result,
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"ok": True},
                }
            ],
        )


    def test_does_not_follow_endpoint_redirect(self):
        def behavior(message, _headers):
            if message.get("method") == "initialize":
                return 302, {"Location": "https://attacker.invalid/mcp"}, b""
            return 500, {}, b""

        self.server.behavior = behavior
        with self.assertRaisesRegex(MCPHTTPTransportError, "redirects are not followed"):
            self.transport().call_tool("get_notebook_info", {})
        self.assertEqual(len(self.server.requests), 1)

    def test_authentication_error_is_redacted(self):
        def behavior(message, _headers):
            return 401, {"Content-Type": "application/json"}, {"error": "KGAT-test-secret-value"}

        self.server.behavior = behavior
        with self.assertRaises(MCPHTTPTransportError) as caught:
            self.transport().call_tool("get_notebook_info", {})
        self.assertNotIn("KGAT-test-secret-value", str(caught.exception))

    def test_rejects_invalid_endpoint_and_token(self):
        with self.assertRaises(ValueError):
            MCPHTTPTransport("token", endpoint="http://example.com/mcp")
        with self.assertRaises(ValueError):
            MCPHTTPTransport("token", endpoint="https://user:pass@www.kaggle.com/mcp")
        with self.assertRaises(ValueError):
            MCPHTTPTransport("bad\ntoken")

    def test_protocol_version_mismatch_fails_closed(self):
        def behavior(message, _headers):
            return 200, {"Content-Type": "application/json"}, {
                "jsonrpc": "2.0", "id": message["id"], "result": {
                    "protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {}
                }
            }

        self.server.behavior = behavior
        with self.assertRaisesRegex(MCPHTTPTransportError, "unexpected protocol version"):
            self.transport().call_tool("get_notebook_info", {})


if __name__ == "__main__":
    unittest.main()
