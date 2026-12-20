"""Version-pinned Kaggle MCP output adapter and constrained file downloader."""

from __future__ import annotations

import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from .kaggle_mcp import KaggleMCPReadOnlyAdapter
from .models import JobRecord
from .output_manager import RemoteOutput


class MCPDownloadError(RuntimeError):
    """A signed output redirect or file download failed a safety check."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class MCPRedirectDownloader:
    """Download one selected file from an exact allow-listed HTTPS host.

    Redirects are handled manually. Every target is revalidated, and no Kaggle
    bearer token, cookies, or other authorization headers are sent to the file
    host. The signed URL is never included in diagnostics.
    """

    DEFAULT_ALLOWED_HOSTS = ("www.kaggleusercontent.com",)
    REDIRECT_CODES = {301, 302, 303, 307, 308}

    def __init__(
        self,
        *,
        allowed_hosts: tuple[str, ...] | list[str] = DEFAULT_ALLOWED_HOSTS,
        timeout: float = 60.0,
        max_bytes: int = 256 * 1024 * 1024,
        max_redirects: int = 3,
        opener: Any | None = None,
    ) -> None:
        hosts = {str(host).strip().lower() for host in allowed_hosts if str(host).strip()}
        if not hosts or any("*" in host or "/" in host for host in hosts):
            raise ValueError("allowed_hosts must contain exact hostnames, not patterns.")
        if timeout <= 0 or max_bytes < 1 or max_redirects < 0:
            raise ValueError("Invalid download timeout, size limit, or redirect limit.")
        self.allowed_hosts = frozenset(hosts)
        self.timeout = float(timeout)
        self.max_bytes = int(max_bytes)
        self.max_redirects = int(max_redirects)
        self._opener = opener or urllib.request.build_opener(_NoRedirectHandler())

    def _validate_url(self, url: str) -> str:
        parsed = urlsplit(str(url or ""))
        try:
            port = parsed.port
        except ValueError:
            raise MCPDownloadError("Output download URL contains an invalid port.") from None
        host = (parsed.hostname or "").lower()
        if (
            parsed.scheme.lower() != "https"
            or host not in self.allowed_hosts
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
            or port not in (None, 443)
        ):
            raise MCPDownloadError("Output download URL is outside the HTTPS host allow-list.")
        return str(url)

    @staticmethod
    def _header(headers: Any, name: str) -> str | None:
        if headers is None:
            return None
        getter = getattr(headers, "get", None)
        if callable(getter):
            value = getter(name)
            if value is not None:
                return str(value)
        if isinstance(headers, dict):
            for key, value in headers.items():
                if str(key).lower() == name.lower():
                    return str(value)
        return None

    def _open(self, url: str):
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/octet-stream, */*;q=0.8",
                "Accept-Encoding": "identity",
                "User-Agent": "KaggleFleet/0.1 output downloader",
            },
            method="GET",
        )
        try:
            return self._opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in self.REDIRECT_CODES:
                return exc
            status = int(exc.code)
            exc.close()
            raise MCPDownloadError(f"Output download host returned HTTP {status}.") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise MCPDownloadError(
                f"Output download failed ({type(exc).__name__})."
            ) from None

    def download(
        self,
        signed_url: str,
        destination: str | Path,
        *,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> Path:
        """Download a selected file atomically, reporting actual transferred bytes."""
        current_url = self._validate_url(signed_url)
        dest = Path(destination)
        parent = Path(os.path.abspath(dest.parent))
        if not parent.is_dir():
            raise MCPDownloadError("Output download destination must be an existing regular directory.")
        for component in (parent, *parent.parents):
            if component.is_symlink():
                raise MCPDownloadError("Symbolic links are not accepted in the output destination path.")
        dest = parent / dest.name
        if dest.is_symlink() or dest.exists():
            raise MCPDownloadError("Output download destination already exists or is a symbolic link.")

        seen_urls = {current_url}
        response = None
        for redirect_index in range(self.max_redirects + 1):
            response = self._open(current_url)
            response_status = getattr(response, "status", None)
            status = int(response_status if response_status is not None else response.getcode())
            if status not in self.REDIRECT_CODES:
                break
            location = self._header(getattr(response, "headers", None), "Location")
            response.close()
            response = None
            if redirect_index >= self.max_redirects or not location:
                raise MCPDownloadError("Output download exceeded the redirect limit or omitted Location.")
            next_url = self._validate_url(urljoin(current_url, location))
            if next_url in seen_urls:
                raise MCPDownloadError("Output download returned a redirect loop.")
            seen_urls.add(next_url)
            current_url = next_url
        else:  # pragma: no cover - loop exits through break or raise
            raise MCPDownloadError("Output download exceeded the redirect limit.")

        if response is None:
            raise MCPDownloadError("Output download returned no response.")

        fd = -1
        temporary: Path | None = None
        try:
            with response:
                response_status = getattr(response, "status", None)
                status = int(response_status if response_status is not None else response.getcode())
                if status != 200:
                    raise MCPDownloadError(f"Output download host returned HTTP {status}.")
                encoding = self._header(getattr(response, "headers", None), "Content-Encoding")
                if encoding and encoding.lower() not in ("identity",):
                    raise MCPDownloadError("Compressed HTTP transfer encoding is not accepted.")
                content_length = self._header(getattr(response, "headers", None), "Content-Length")
                expected_length: int | None = None
                if content_length is not None:
                    try:
                        expected_length = int(content_length)
                    except ValueError:
                        raise MCPDownloadError("Output download returned an invalid Content-Length.") from None
                    if expected_length < 0 or expected_length > self.max_bytes:
                        raise MCPDownloadError("Output file exceeds the configured size limit.")

                fd, temporary_name = tempfile.mkstemp(
                    prefix=".kfleet-mcp-output-", suffix=".tmp", dir=dest.parent
                )
                temporary = Path(temporary_name)
                total = 0
                with os.fdopen(fd, "wb") as handle:
                    fd = -1
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise MCPDownloadError("Output file exceeds the configured size limit.")
                        handle.write(chunk)
                        if progress_callback is not None:
                            try:
                                progress_callback(total, expected_length)
                            except Exception:
                                # UI progress reporting must never interrupt a download.
                                pass
                    handle.flush()
                    os.fsync(handle.fileno())
                if expected_length is not None and total != expected_length:
                    raise MCPDownloadError("Output file transfer was truncated or had an unexpected length.")

            if temporary is None or not temporary.is_file():
                raise MCPDownloadError("Downloaded output is not a regular file.")
            if dest.suffix.lower() == ".zip" and not zipfile.is_zipfile(temporary):
                raise MCPDownloadError("Downloaded output has a .zip extension but is not a valid ZIP archive.")
            if dest.is_symlink() or dest.exists():
                raise MCPDownloadError("Output download destination changed during the transfer.")
            os.chmod(temporary, 0o644)
            os.link(temporary, dest)
            return dest
        except MCPDownloadError:
            raise
        except FileExistsError:
            raise MCPDownloadError("Output download destination already exists.") from None
        except OSError as exc:
            raise MCPDownloadError(f"Could not safely install output file ({type(exc).__name__}).") from None
        finally:
            if fd >= 0:
                os.close(fd)
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass


class MCPOutputAdapter:
    """OutputAdapter implementation backed by Kaggle's read-only MCP tools."""

    def __init__(
        self,
        client: KaggleMCPReadOnlyAdapter,
        *,
        account_id: str,
        downloader: MCPRedirectDownloader | None = None,
    ) -> None:
        if not str(account_id).strip():
            raise ValueError("MCP output adapter requires an explicit Kaggle account_id.")
        self.client = client
        self.account_id = str(account_id)
        self.downloader = downloader or MCPRedirectDownloader()

    def _assert_account(self, job: JobRecord) -> None:
        if job.account_id != self.account_id:
            raise MCPDownloadError(
                "The configured Kaggle MCP connection does not belong to this run's account."
            )

    def _assert_job_binding(self, job: JobRecord, version: str) -> None:
        self._assert_account(job)

        run_version = (
            job.remote_version_after
            if job.remote_version_source in {"push_ack", "operator_attestation"}
            else None
        )
        expected_version = str(
            run_version or job.output_version_selected or ""
        ).strip()
        requested_version = str(version or "").strip()

        if not expected_version or requested_version != expected_version:
            raise MCPDownloadError(
                "MCP output access must match the exact recorded Kaggle version or explicit output version."
            )

    def list_outputs(self, job: JobRecord, version: str) -> list[RemoteOutput]:
        self._assert_job_binding(job, version)
        listing = self.client.list_session_output_for_version(
            job.username, job.kernel_slug, version
        )
        return [RemoteOutput(file.name) for file in listing.files]

    def download_output_file(
        self,
        job: JobRecord,
        version: str,
        remote_name: str,
        destination: Path,
        *,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> Path:
        self._assert_job_binding(job, version)
        redirect = self.client.get_output_download_redirect(
            job.username, job.kernel_slug, remote_name, version
        )
        return self.downloader.download(
            redirect.url, destination, progress_callback=progress_callback
        )

    # Backwards-compatible adapter method used by older integrations.
    def download_output_zip(
        self, job: JobRecord, version: str, remote_name: str, destination: Path
    ) -> Path:
        return self.download_output_file(job, version, remote_name, destination)
