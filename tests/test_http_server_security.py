"""HTTP boundary security tests; all requests stay on loopback."""

from __future__ import annotations

import http.client
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.server.http_server import (
    MAX_REQUEST_BODY_BYTES,
    KaggleFleetServer,
)
from kaggle_fleet.storage import StorageEngine


class TestHttpServerSecurity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kfleet-http-security-")
        root = Path(self.temp.name)
        self.storage = StorageEngine(base_dir=root / "state")
        self.accounts = AccountManager(storage=self.storage)
        self.notebooks = NotebookManager(
            notebooks_dir=root / "notebooks",
            staging_dir=root / "staging",
        )
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=self.notebooks,
            storage=self.storage,
            outputs_dir=root / "outputs",
        )
        self.server = self._start_server(allowed_hosts=["dashboard.example.test"])

    def tearDown(self):
        if getattr(self, "server", None) is not None:
            self.server.shutdown()
        self.temp.cleanup()

    def _start_server(
        self,
        allowed_hosts=None,
        *,
        host="0.0.0.0",
        require_tailscale_identity=False,
        allowed_tailscale_users=None,
    ):
        server = KaggleFleetServer(
            host=host,
            port=0,
            account_manager=self.accounts,
            notebook_manager=self.notebooks,
            runner=self.runner,
            storage=self.storage,
            allowed_hosts=allowed_hosts,
            allow_unauthenticated_expose=True,
            require_tailscale_identity=require_tailscale_identity,
            allowed_tailscale_users=allowed_tailscale_users,
        )
        server.dispatcher.dispatch = Mock(return_value=(200, {"ok": True}))
        server.start_background()
        return server

    def _request(self, method, path, *, host="127.0.0.1", headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        request_headers = {"Host": f"{host}:{self.server.server_port}"}
        request_headers.update(headers or {})
        try:
            conn.request(method, path, body=body, headers=request_headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_non_loopback_bind_requires_explicit_unauthenticated_exposure_opt_in(self):
        with self.assertRaisesRegex(ValueError, "no built-in user authentication"):
            KaggleFleetServer(
                host="0.0.0.0",
                port=0,
                account_manager=self.accounts,
                notebook_manager=self.notebooks,
                runner=self.runner,
                storage=self.storage,
                allowed_hosts=["dashboard.example.test"],
            )

    def test_server_defaults_to_loopback(self):
        server = KaggleFleetServer(
            port=0,
            account_manager=self.accounts,
            notebook_manager=self.notebooks,
            runner=self.runner,
            storage=self.storage,
        )
        try:
            self.assertEqual(server.host, "127.0.0.1")
            self.assertFalse(server.is_exposed)
            server.start_background()
        finally:
            server.shutdown()

    def test_tailscale_identity_gates_api_and_static_assets(self):
        self.server.shutdown()
        self.server = self._start_server(
            host="127.0.0.1",
            allowed_hosts=["dashboard.example.test"],
            allowed_tailscale_users=["alice@example.com"],
        )

        status, _ = self._request("GET", "/api/check")
        self.assertEqual(status, 403)
        status, _ = self._request("GET", "/")
        self.assertEqual(status, 403)

        wrong_identity = {"Tailscale-User-Login": "bob@example.com"}
        status, _ = self._request("GET", "/api/check", headers=wrong_identity)
        self.assertEqual(status, 403)
        duplicate_identity_request = (
            f"GET /api/check HTTP/1.0\r\n"
            f"Host: 127.0.0.1:{self.server.server_port}\r\n"
            "Tailscale-User-Login: alice@example.com\r\n"
            "Tailscale-User-Login: bob@example.com\r\n\r\n"
        ).encode("ascii")
        self.assertEqual(self._raw_status(duplicate_identity_request), 403)
        status, _ = self._request("GET", "/", headers=wrong_identity)
        self.assertEqual(status, 403)
        before = self.server.dispatcher.dispatch.call_count
        status, _ = self._request(
            "POST", "/api/check", headers=wrong_identity,
            body=b"{}",
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.server.dispatcher.dispatch.call_count, before)

        allowed_identity = {"Tailscale-User-Login": "Alice@Example.com"}
        status, body = self._request("GET", "/api/check", headers=allowed_identity)
        self.assertEqual(status, 200, body)
        status, body = self._request("GET", "/", headers=allowed_identity)
        self.assertEqual(status, 200, body)

    def test_tailscale_identity_mode_requires_loopback_backend(self):
        with self.assertRaisesRegex(ValueError, "requires a loopback backend"):
            KaggleFleetServer(
                host="0.0.0.0",
                port=0,
                account_manager=self.accounts,
                notebook_manager=self.notebooks,
                runner=self.runner,
                storage=self.storage,
                allow_unauthenticated_expose=True,
                require_tailscale_identity=True,
            )

    def test_tailscale_user_allowlist_rejects_empty_and_duplicate_values(self):
        for identities in (["alice@example.com", "alice@example.com"], [""]):
            with self.subTest(identities=identities):
                with self.assertRaises(ValueError):
                    KaggleFleetServer(
                        host="127.0.0.1",
                        port=0,
                        account_manager=self.accounts,
                        notebook_manager=self.notebooks,
                        runner=self.runner,
                        storage=self.storage,
                        allowed_tailscale_users=identities,
                    )

    def test_wildcard_bind_still_enforces_host_allowlist(self):
        self.assertTrue(self.server.is_exposed)
        status, _ = self._request("GET", "/api/check", host="evil.example.test")
        self.assertEqual(status, 403)

        status, body = self._request("GET", "/api/check", host="dashboard.example.test")
        self.assertEqual(status, 200, body)
        self.assertEqual(self.server.dispatcher.dispatch.call_count, 1)

    def test_wildcard_bind_keeps_loopback_host_accessible(self):
        status, _ = self._request("GET", "/api/check")
        self.assertEqual(status, 200)

    def test_origin_must_match_host_and_port(self):
        host = f"dashboard.example.test:{self.server.server_port}"
        status, _ = self._request(
            "GET", "/api/check", host="dashboard.example.test",
            headers={"Origin": f"http://{host}"},
        )
        self.assertEqual(status, 200)

        status, _ = self._request(
            "GET", "/api/check", host="dashboard.example.test",
            headers={"Origin": f"http://dashboard.example.test:{self.server.server_port + 1}"},
        )
        self.assertEqual(status, 403)

    def test_invalid_origin_authority_is_rejected(self):
        status, _ = self._request(
            "GET", "/api/check", host="dashboard.example.test",
            headers={"Origin": f"http://user@dashboard.example.test:{self.server.server_port}"},
        )
        self.assertEqual(status, 403)

    def test_malformed_host_port_is_rejected(self):
        request = (
            "GET /api/check HTTP/1.0\r\n"
            "Host: dashboard.example.test:99999\r\n\r\n"
        ).encode("ascii")
        self.assertEqual(self._raw_status(request), 403)

    def _raw_status(self, request_bytes):
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as sock:
            sock.sendall(request_bytes)
            response = bytearray()
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                response.extend(chunk)
        status_line = bytes(response).split(b"\r\n", 1)[0]
        return int(status_line.split()[1])

    def test_oversized_request_body_is_rejected_before_dispatch(self):
        before = self.server.dispatcher.dispatch.call_count
        request = (
            f"POST /api/check HTTP/1.0\r\n"
            f"Host: 127.0.0.1:{self.server.server_port}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {MAX_REQUEST_BODY_BYTES + 1}\r\n\r\n"
        ).encode("ascii")
        status = self._raw_status(request)
        self.assertEqual(status, 413)
        self.assertEqual(self.server.dispatcher.dispatch.call_count, before)

    def test_duplicate_content_length_is_rejected(self):
        request = (
            f"POST /api/check HTTP/1.0\r\n"
            f"Host: 127.0.0.1:{self.server.server_port}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 0\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode("ascii")
        self.assertEqual(self._raw_status(request), 400)

    def test_invalid_content_length_is_rejected(self):
        request = (
            f"POST /api/check HTTP/1.0\r\n"
            f"Host: 127.0.0.1:{self.server.server_port}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 1x\r\n\r\n"
        ).encode("ascii")
        self.assertEqual(self._raw_status(request), 400)

    def test_body_at_limit_is_accepted(self):
        body = b'{"x":"' + b"x" * (MAX_REQUEST_BODY_BYTES - 8) + b'"}'
        self.assertEqual(len(body), MAX_REQUEST_BODY_BYTES)
        status, _ = self._request(
            "POST", "/api/check",
            headers={"Content-Type": "application/json"}, body=body,
        )
        self.assertEqual(status, 200)

    def test_form_content_type_is_rejected_even_with_empty_body(self):
        status, _ = self._request(
            "POST", "/api/check",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 415)

    def test_chunked_transfer_encoding_is_rejected(self):
        status, _ = self._request(
            "POST", "/api/check",
            headers={"Transfer-Encoding": "chunked", "Content-Type": "application/json"},
        )
        self.assertEqual(status, 501)

    def test_delete_request_body_is_rejected(self):
        status, _ = self._request(
            "DELETE", "/api/check",
            headers={"Content-Type": "application/json"}, body=b"{}",
        )
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
