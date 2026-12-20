"""Local/fake tests for safe Kaggle MCP ZIP output handling."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from kaggle_fleet.kaggle_mcp import KaggleMCPReadOnlyAdapter
from kaggle_fleet.mcp_output import MCPDownloadError, MCPOutputAdapter, MCPRedirectDownloader
from kaggle_fleet.models import JobRecord
from kaggle_fleet.output_manager import AccountRoutedOutputAdapter, OutputError


def _zip_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("run_manifest.json", '{"status":"ok"}')
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, body=b"", status=200, headers=None):
        self.body = io.BytesIO(body)
        self.status = status
        self.headers = headers or {}
        self.closed = False

    def getcode(self):
        return self.status

    def read(self, size=-1):
        return self.body.read(size)

    def close(self):
        self.closed = True
        self.body.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class FakeOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if not self.responses:
            raise AssertionError("Unexpected network request")
        return self.responses.pop(0)


class FakeMCPTransport:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        response = self.responses[name].pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _info(version=7):
    return {"metadata": {
        "id": 1, "ref": "alice/demo", "author": "Alice Example",
        "slug": "demo", "current_version_number": version,
    }}


class TestMCPRedirectDownloader(unittest.TestCase):
    def test_downloads_valid_zip_and_never_sends_authorization(self):
        archive = _zip_bytes()
        opener = FakeOpener([
            FakeResponse(status=302, headers={
                "Location": "https://www.kaggleusercontent.com/final.zip?sig=private"
            }),
            FakeResponse(archive, headers={"Content-Length": str(len(archive))}),
        ])
        downloader = MCPRedirectDownloader(opener=opener, max_bytes=1024 * 1024)
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            dest = Path(directory) / "stats.zip"
            result = downloader.download(
                "https://www.kaggleusercontent.com/start?signature=private", dest
            )
            self.assertEqual(result, dest)
            self.assertTrue(zipfile.is_zipfile(dest))
            self.assertEqual(dest.read_bytes(), archive)
        self.assertEqual(len(opener.requests), 2)
        for request, timeout in opener.requests:
            self.assertNotIn("Authorization", request.headers)
            self.assertNotIn("Cookie", request.headers)
            self.assertGreater(timeout, 0)

    def test_revalidates_redirect_host_before_second_request(self):
        opener = FakeOpener([FakeResponse(status=302, headers={
            "Location": "https://attacker.invalid/steal.zip"
        })])
        downloader = MCPRedirectDownloader(opener=opener)
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            with self.assertRaisesRegex(MCPDownloadError, "host allow-list"):
                downloader.download(
                    "https://www.kaggleusercontent.com/start.zip?sig=secret",
                    Path(directory) / "stats.zip",
                )
        self.assertEqual(len(opener.requests), 1)

    def test_rejects_http_userinfo_nonstandard_port_and_untrusted_hosts(self):
        downloader = MCPRedirectDownloader(opener=FakeOpener([]))
        bad_urls = (
            "http://www.kaggleusercontent.com/file.zip",
            "https://user:pass@www.kaggleusercontent.com/file.zip",
            "https://www.kaggleusercontent.com:444/file.zip",
            "https://example.com/file.zip",
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            for url in bad_urls:
                with self.subTest(url=url):
                    with self.assertRaises(MCPDownloadError):
                        downloader.download(url, Path(directory) / "stats.zip")
        self.assertEqual(downloader.allowed_hosts, frozenset({"www.kaggleusercontent.com"}))

    def test_rejects_oversize_and_invalid_zip_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            too_large = FakeOpener([FakeResponse(
                b"x" * 100,
                headers={"Content-Length": "100"},
            )])
            with self.assertRaisesRegex(MCPDownloadError, "size limit"):
                MCPRedirectDownloader(opener=too_large, max_bytes=50).download(
                    "https://www.kaggleusercontent.com/oversize.zip",
                    Path(directory) / "oversize.zip",
                )
            invalid = FakeOpener([FakeResponse(b"not a zip")])
            with self.assertRaisesRegex(MCPDownloadError, "valid ZIP"):
                MCPRedirectDownloader(opener=invalid).download(
                    "https://www.kaggleusercontent.com/invalid.zip",
                    Path(directory) / "invalid.zip",
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_rejects_length_mismatch_and_redirect_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            truncated = FakeOpener([FakeResponse(
                _zip_bytes(), headers={"Content-Length": str(len(_zip_bytes()) + 10)}
            )])
            with self.assertRaisesRegex(MCPDownloadError, "truncated"):
                MCPRedirectDownloader(opener=truncated).download(
                    "https://www.kaggleusercontent.com/truncated.zip",
                    Path(directory) / "truncated.zip",
                )
            loop = FakeOpener([
                FakeResponse(status=302, headers={"Location": "https://www.kaggleusercontent.com/a.zip"}),
            ])
            with self.assertRaisesRegex(MCPDownloadError, "redirect loop"):
                MCPRedirectDownloader(opener=loop).download(
                    "https://www.kaggleusercontent.com/a.zip",
                    Path(directory) / "loop.zip",
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_refuses_existing_destination_and_accepts_individual_file_name(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            dest = Path(directory) / "exists.zip"
            dest.write_bytes(b"existing")
            downloader = MCPRedirectDownloader(opener=FakeOpener([]))
            with self.assertRaisesRegex(MCPDownloadError, "already exists"):
                downloader.download("https://www.kaggleusercontent.com/a.zip", dest)

            csv_dest = Path(directory) / "metrics.csv"
            csv_downloader = MCPRedirectDownloader(
                opener=FakeOpener([FakeResponse(b"epoch,loss\n1,0.2\n")])
            )
            result = csv_downloader.download(
                "https://www.kaggleusercontent.com/metrics.csv", csv_dest
            )
            self.assertEqual(result, csv_dest)
            self.assertEqual(csv_dest.read_text(), "epoch,loss\n1,0.2\n")


class TestAccountRoutedOutputAdapter(unittest.TestCase):
    def test_missing_account_mapping_fails_closed_without_cli_fallback(self):
        adapter = AccountRoutedOutputAdapter({
            "account-a": type("Adapter", (), {
                "list_outputs": lambda self, job, version: [],
                "download_output_zip": lambda self, job, version, name, destination: destination,
            })()
        })
        job = JobRecord(
            id="job-2", account_id="account-b", username="bob", kernel_slug="demo",
            kernel_id="1", title="Demo", notebook_path="demo.ipynb", staging_path="/tmp/demo.ipynb",
            remote_version_after="7",
        )
        with self.assertRaisesRegex(OutputError, "No output backend"):
            adapter.list_outputs(job, "7")


class TestMCPOutputAdapter(unittest.TestCase):
    def test_lists_and_downloads_only_exact_version_zip_through_redirect(self):
        archive = _zip_bytes()
        transport = FakeMCPTransport({
            "get_notebook_info": [_info(7), _info(7), _info(7), _info(7)],
            "list_notebook_session_output": [{
                "files": [{"file_name": "stats.zip", "url": "https://example.invalid/redacted"}],
                "next_page_token": "",
            }],
            "download_notebook_output": [{"url": "https://www.kaggleusercontent.com/stats.zip?sig=secret"}],
        })
        client = KaggleMCPReadOnlyAdapter(transport)
        downloader = MCPRedirectDownloader(opener=FakeOpener([
            FakeResponse(archive, headers={"Content-Length": str(len(archive))})
        ]))
        adapter = MCPOutputAdapter(client, account_id="acc-1", downloader=downloader)
        job = JobRecord(
            id="job-1", account_id="acc-1", username="alice", kernel_slug="demo",
            kernel_id="1", title="Demo", notebook_path="demo.ipynb", staging_path="/tmp/demo.ipynb",
            remote_version_after="7", remote_version_source="push_ack",
        )
        listed = adapter.list_outputs(job, "7")
        self.assertEqual([item.name for item in listed], ["stats.zip"])
        with tempfile.TemporaryDirectory() as directory:
            directory = str(Path(directory).resolve())
            dest = Path(directory) / "stats.zip"
            self.assertEqual(adapter.download_output_zip(job, "7", "stats.zip", dest), dest)
            self.assertTrue(zipfile.is_zipfile(dest))
        download_call = [call for call in transport.calls if call[0] == "download_notebook_output"][0]
        request = download_call[1]["request"]
        self.assertEqual(request["ownerSlug"], "alice")
        self.assertEqual(request["kernelSlug"], "demo")
        self.assertEqual(request["filePath"], "stats.zip")
        self.assertEqual(request["versionNumber"], 7)
        self.assertTrue(request["hasVersionNumber"])

    def test_refuses_version_not_matching_the_job_record(self):
        transport = FakeMCPTransport({})
        client = KaggleMCPReadOnlyAdapter(transport)
        adapter = MCPOutputAdapter(client, account_id="acc-1")
        job = JobRecord(
            id="job-3", account_id="acc-1", username="alice", kernel_slug="demo",
            kernel_id="1", title="Demo", notebook_path="demo.ipynb", staging_path="/tmp/demo.ipynb",
            remote_version_after="7", remote_version_source="push_ack",
        )
        with self.assertRaisesRegex(MCPDownloadError, "exact recorded"):
            adapter.list_outputs(job, "8")
        self.assertEqual(transport.calls, [])

    def test_operator_attested_version_authorizes_only_its_exact_mcp_output(self):
        transport = FakeMCPTransport({})
        client = KaggleMCPReadOnlyAdapter(transport)
        adapter = MCPOutputAdapter(client, account_id="acc-1")
        job = JobRecord(
            id="job-attested", account_id="acc-1", username="alice", kernel_slug="demo",
            kernel_id="alice/demo", title="Demo", notebook_path="demo.ipynb",
            staging_path="/tmp/demo.ipynb", remote_version_after="7",
            remote_version_source="operator_attestation",
        )

        adapter._assert_job_binding(job, "7")
        with self.assertRaisesRegex(MCPDownloadError, "exact recorded"):
            adapter._assert_job_binding(job, "8")
        self.assertEqual(transport.calls, [])

    def test_unverified_run_version_cannot_authorize_mcp_output(self):
        transport = FakeMCPTransport({})
        client = KaggleMCPReadOnlyAdapter(transport)
        adapter = MCPOutputAdapter(client, account_id="acc-1")
        job = JobRecord(
            id="job-4", account_id="acc-1", username="alice", kernel_slug="demo",
            kernel_id="1", title="Demo", notebook_path="demo.ipynb",
            staging_path="/tmp/demo.ipynb",
            remote_version_after="7", remote_version_source="unverified",
        )

        with self.assertRaisesRegex(MCPDownloadError, "exact recorded"):
            adapter._assert_job_binding(job, "7")

        self.assertEqual(transport.calls, [])

        job.output_version_selected = "8"
        adapter._assert_job_binding(job, "8")

    def test_refuses_to_use_connection_for_a_different_account(self):
        transport = FakeMCPTransport({})
        client = KaggleMCPReadOnlyAdapter(transport)
        adapter = MCPOutputAdapter(
            client, account_id="account-a", downloader=MCPRedirectDownloader(opener=FakeOpener([]))
        )
        job = JobRecord(
            id="job-2", account_id="account-b", username="alice", kernel_slug="demo",
            kernel_id="1", title="Demo", notebook_path="demo.ipynb", staging_path="/tmp/demo.ipynb",
            remote_version_after="7",
        )
        with self.assertRaisesRegex(MCPDownloadError, "does not belong"):
            adapter.list_outputs(job, "7")
        self.assertEqual(transport.calls, [])


if __name__ == "__main__":
    unittest.main()
