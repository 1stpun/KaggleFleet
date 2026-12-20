"""Fake-transport tests for documented, read-only Kaggle MCP tools."""

from __future__ import annotations

import unittest
from collections import defaultdict, deque

from kaggle_fleet.kaggle_mcp import (
    KaggleMCPReadOnlyAdapter,
    MCPResponseError,
    MCPToolError,
    MCPVersionError,
)
from kaggle_fleet.models import JobStatus


def _info(version=7):
    return {
        "metadata": {
            "id": 123,
            "ref": "alice/demo",
            "author": "Alice Example",
            "slug": "demo",
            "current_version_number": version,
        },
        "blob": {"source": "print('ok')", "language": "python", "kernel_type": "notebook"},
    }


class FakeMCPTransport:
    def __init__(self, responses=None):
        self.responses = defaultdict(deque)
        for name, items in (responses or {}).items():
            self.responses[name].extend(items if isinstance(items, list) else [items])
        self.calls = []

    def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        if not self.responses[name]:
            raise AssertionError(f"Unexpected MCP tool call: {name}")
        result = self.responses[name].popleft()
        if isinstance(result, Exception):
            raise result
        return result


class TestKaggleMCPReadOnlyAdapter(unittest.TestCase):
    def adapter(self, transport, **kwargs):
        return KaggleMCPReadOnlyAdapter(transport, **kwargs)

    def test_get_notebook_info_uses_documented_arguments(self):
        transport = FakeMCPTransport({"get_notebook_info": _info(7)})
        info = self.adapter(transport).get_notebook_info("alice", "demo")
        self.assertEqual(info.current_version, 7)
        self.assertEqual(info.kernel_id, 123)
        self.assertEqual(info.source, "print('ok')")
        self.assertEqual(transport.calls, [(
            "get_notebook_info",
            {"request": {
                "userName": "alice",
                "kernelSlug": "demo",
            }},
        )])

    def test_get_notebook_info_accepts_structured_content_envelope(self):
        transport = FakeMCPTransport({
            "get_notebook_info": {"structuredContent": _info(9), "content": []}
        })
        self.assertEqual(self.adapter(transport).get_notebook_info("alice", "demo").current_version, 9)


    def test_get_notebook_info_decodes_json_text_content(self):
        payload = _info(11)
        transport = FakeMCPTransport({
            "get_notebook_info": {
                "content": [{"type": "text", "text": __import__("json").dumps(payload)}],
                "isError": False,
            }
        })
        self.assertEqual(self.adapter(transport).get_notebook_info("alice", "demo").current_version, 11)

    def test_get_notebook_info_rejects_owner_slug_mismatch(self):
        payload = _info(7)
        payload["metadata"]["ref"] = "mallory/demo"
        transport = FakeMCPTransport({"get_notebook_info": payload})
        with self.assertRaisesRegex(MCPResponseError, "different notebook owner"):
            self.adapter(transport).get_notebook_info("alice", "demo")

    def test_get_notebook_info_uses_ref_not_display_author(self):
        payload = _info(7)
        payload["metadata"]["author"] = "To Tien Dat"
        transport = FakeMCPTransport({"get_notebook_info": payload})
        result = self.adapter(transport).get_notebook_info("alice", "demo")
        self.assertEqual(result.ref, "alice/demo")

    def test_get_notebook_info_rejects_missing_or_malformed_ref(self):
        for bad_ref in (None, "", "alice", "alice/demo/extra", "/demo", "alice/..", "alice\\demo"):
            with self.subTest(ref=bad_ref):
                payload = _info(7)
                payload["metadata"]["ref"] = bad_ref
                transport = FakeMCPTransport({"get_notebook_info": payload})
                with self.assertRaises(MCPResponseError):
                    self.adapter(transport).get_notebook_info("alice", "demo")

    def test_get_notebook_info_rejects_inconsistent_slug_metadata(self):
        payload = _info(7)
        payload["metadata"]["slug"] = "another-notebook"
        transport = FakeMCPTransport({"get_notebook_info": payload})
        with self.assertRaisesRegex(MCPResponseError, "inconsistent notebook slug"):
            self.adapter(transport).get_notebook_info("alice", "demo")

    def test_status_uses_captured_version_selector_when_available(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(7)],
            "get_notebook_session_status": {
                "status": "COMPLETE",
                "failure_message": "",
            },
        })

        result = self.adapter(transport).get_status_for_version(
            "alice", "demo", 7
        )

        self.assertEqual(result.status, JobStatus.COMPLETE)
        self.assertFalse(result.uncertain)
        self.assertEqual(result.scope, "server_version_label")
        self.assertEqual(
            transport.calls,
            [
                ("get_notebook_info", {"request": {
                    "userName": "alice", "kernelSlug": "demo"
                }}),
                ("get_notebook_session_status", {"request": {
                    "userName": "alice",
                    "kernelSlug": "demo",
                    "versionLabel": "v7",
                    "hasVersionLabel": True,
                }}),
                ("get_notebook_info", {"request": {
                    "userName": "alice", "kernelSlug": "demo"
                }}),
            ],
        )

    def test_status_falls_back_to_published_request_after_selector_rejection(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(7), _info(7)],
            "get_notebook_session_status": [
                MCPToolError("version selector is not supported by this runtime"),
                {"status": "QUEUED"},
            ],
        })

        result = self.adapter(transport).get_status_for_version(
            "alice", "demo", 7
        )

        self.assertEqual(result.status, JobStatus.QUEUED)
        self.assertEqual(
            result.scope, "latest_session_version_guarded_not_server_pinned"
        )
        status_calls = [call for call in transport.calls if call[0] == "get_notebook_session_status"]
        self.assertEqual(
            [call[1]["request"] for call in status_calls],
            [
                {
                    "userName": "alice",
                    "kernelSlug": "demo",
                    "versionLabel": "v7",
                    "hasVersionLabel": True,
                },
                {"userName": "alice", "kernelSlug": "demo"},
            ],
        )

    def test_status_fallback_refuses_if_version_changes_before_retry(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(8)],
            "get_notebook_session_status": [
                MCPToolError("version selector unsupported")
            ],
        })
        with self.assertRaisesRegex(MCPVersionError, "before unversioned status fallback"):
            self.adapter(transport).get_status_for_version("alice", "demo", 7)
        self.assertEqual(
            [call[0] for call in transport.calls],
            ["get_notebook_info", "get_notebook_session_status", "get_notebook_info"],
        )

    def test_status_refuses_version_mismatch_before_status_call(self):
        transport = FakeMCPTransport({"get_notebook_info": _info(8)})
        with self.assertRaisesRegex(MCPVersionError, "before status lookup"):
            self.adapter(transport).get_status_for_version("alice", "demo", 7)
        self.assertEqual([call[0] for call in transport.calls], ["get_notebook_info"])

    def test_status_refuses_version_drift_during_status_call(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(8)],
            "get_notebook_session_status": {"status": "QUEUED"},
        })
        with self.assertRaisesRegex(MCPVersionError, "after status lookup"):
            self.adapter(transport).get_status_for_version("alice", "demo", 7)
        self.assertEqual(
            [call[0] for call in transport.calls],
            ["get_notebook_info", "get_notebook_session_status", "get_notebook_info"],
        )

    def test_cancel_session_for_version_fails_closed_without_session_id(self):
        transport = FakeMCPTransport({"cancel_notebook_session": {"error_message": ""}})
        client = self.adapter(transport)
        self.assertFalse(client.supports_exact_session_cancellation)
        with self.assertRaisesRegex(
            MCPToolError,
            "not session IDs.*no cancellation request was sent",
        ):
            client.cancel_session_for_version("alice", "demo", 17)
        # Never send a notebook version or metadata ID as a kernel session ID.
        self.assertEqual(transport.calls, [])

    def test_cancel_session_for_version_requires_positive_version(self):
        transport = FakeMCPTransport()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.adapter(transport).cancel_session_for_version("alice", "demo", 0)
        self.assertEqual(transport.calls, [])

    def test_cancel_status_enums_are_mapped_conservatively(self):
        for raw_status, expected in (
            ("CANCEL_REQUESTED", JobStatus.QUEUED),
            ("CANCEL_ACKNOWLEDGED", JobStatus.CANCELLED),
            ("NEW_SCRIPT", JobStatus.UNKNOWN),
        ):
            with self.subTest(raw_status=raw_status):
                transport = FakeMCPTransport({
                    "get_notebook_info": [_info(7), _info(7)],
                    "get_notebook_session_status": {"status": raw_status},
                })
                result = self.adapter(transport).get_status_for_version("alice", "demo", 7)
                self.assertEqual(result.status, expected)

    def test_status_unknown_future_enum_is_uncertain(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(7)],
            "get_notebook_session_status": {
                "status": "NEW_SCRIPT",
            },
        })

        result = self.adapter(transport).get_status_for_version(
            "alice", "demo", 7
        )

        self.assertEqual(result.status, JobStatus.UNKNOWN)
        self.assertTrue(result.uncertain)

    def test_status_rejects_nonexistent_version(self):
        transport = FakeMCPTransport({
            "get_notebook_info": _info(7),
        })

        with self.assertRaises(MCPVersionError):
            self.adapter(transport).get_status_for_version(
                "alice", "demo", 999
            )

        self.assertEqual(
            [call[0] for call in transport.calls],
            ["get_notebook_info"],
        )

    def test_output_listing_paginates_and_never_exposes_signed_urls(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(7)],
            "list_notebook_session_output": [
                {
                    "files": [{"file_name": "stats.zip", "url": "https://signed.example/secret?sig=abc"}],
                    "next_page_token": "page-2",
                    "log": "do not return logs",
                },
                {
                    "files": [{"file_name": "metrics.json", "url": "https://signed.example/other"}],
                    "next_page_token": "",
                    "log": "also private",
                },
            ],
        })
        result = self.adapter(transport, page_size=25).list_session_output_for_version(
            "alice", "demo", 7
        )
        self.assertEqual([item.name for item in result.files], ["stats.zip", "metrics.json"])
        self.assertEqual(result.scope, "latest_session_version_guarded_not_server_pinned")
        self.assertEqual(transport.calls[1][1]["request"]["pageSize"], 25)
        self.assertTrue(transport.calls[1][1]["request"]["hasVersionLabel"])
        self.assertEqual(transport.calls[1][1]["request"]["versionLabel"], "v7")
        self.assertFalse(transport.calls[1][1]["request"]["hasPageToken"])
        self.assertEqual(transport.calls[2][1]["request"]["pageToken"], "page-2")
        self.assertTrue(transport.calls[2][1]["request"]["hasPageToken"])
        self.assertNotIn("signed.example", repr(result))
        self.assertNotIn("do not return logs", repr(result))

    def test_output_listing_rejects_unsafe_relative_paths(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7)],
            "list_notebook_session_output": [{
                "files": [{"file_name": "../outside.zip"}],
                "next_page_token": "",
            }],
        })
        with self.assertRaisesRegex(MCPResponseError, "unsafe relative"):
            self.adapter(transport).list_session_output_for_version("alice", "demo", 7)

    def test_output_listing_rejects_duplicate_filename(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7)],
            "list_notebook_session_output": [{
                "files": [
                    {"file_name": "stats.zip"},
                    {"file_name": "stats.zip"},
                ],
                "next_page_token": "",
            }],
        })
        with self.assertRaisesRegex(MCPResponseError, "repeated filename"):
            self.adapter(transport).list_session_output_for_version("alice", "demo", 7)

    def test_output_listing_rejects_repeated_page_token(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7)],
            "list_notebook_session_output": [
                {"files": [], "next_page_token": "same"},
                {"files": [], "next_page_token": "same"},
            ],
        })
        with self.assertRaisesRegex(MCPResponseError, "repeated or returned an empty"):
            self.adapter(transport).list_session_output_for_version("alice", "demo", 7)

    def test_output_listing_rejects_version_drift_after_pages(self):
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(8)],
            "list_notebook_session_output": [{"files": [], "next_page_token": ""}],
        })
        with self.assertRaisesRegex(MCPVersionError, "after output listing"):
            self.adapter(transport).list_session_output_for_version("alice", "demo", 7)

    def test_exact_version_download_returns_redacted_redirect_handle(self):
        signed = "https://storage.example/download?signature=secret-value"
        transport = FakeMCPTransport({
            "download_notebook_output": {"url": signed},
        })
        redirect = self.adapter(transport).get_output_download_redirect(
            "alice", "demo", "reports/stats.zip", 7
        )
        self.assertEqual(redirect.url, signed)
        self.assertNotIn("secret-value", repr(redirect))
        self.assertEqual(transport.calls[0], (
            "download_notebook_output",
            {
                "request": {
                    "ownerSlug": "alice",
                    "kernelSlug": "demo",
                    "filePath": "reports/stats.zip",
                    "hasFilePath": True,
                    "versionNumber": 7,
                    "hasVersionNumber": True,
                }
            },
        ))

    def test_download_rejects_path_traversal_and_non_zip(self):
        adapter = self.adapter(FakeMCPTransport())
        for path in ("../stats.zip", "/stats.zip", "./stats.zip", "folder\\stats.zip", "weights.pt"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    adapter.get_output_download_redirect("alice", "demo", path, 7)

    def test_download_rejects_non_https_redirect(self):
        transport = FakeMCPTransport({
            "download_notebook_output": {"url": "http://storage.example/file.zip"},
        })
        with self.assertRaisesRegex(MCPResponseError, "unsafe redirect"):
            self.adapter(transport).get_output_download_redirect("alice", "demo", "stats.zip", 7)

    def test_transport_error_does_not_echo_exception_text(self):
        transport = FakeMCPTransport({
            "get_notebook_info": RuntimeError("Authorization: Bearer very-secret-token")
        })
        with self.assertRaises(MCPToolError) as caught:
            self.adapter(transport).get_notebook_info("alice", "demo")
        self.assertNotIn("very-secret-token", str(caught.exception))

    def test_invalid_version_and_pagination_configuration_are_rejected(self):
        with self.assertRaises(ValueError):
            self.adapter(FakeMCPTransport(), page_size=201)
        for version in ("0", "-1", "1.5", "٧"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    KaggleMCPReadOnlyAdapter._positive_version(version)


if __name__ == "__main__":
    unittest.main()
