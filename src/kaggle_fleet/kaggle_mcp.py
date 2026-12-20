"""Read-only Kaggle MCP adapter with explicit version guards.

This module deliberately does not implement ``save_notebook``. Public MCP

documentation describes that tool as saving and running the notebook, while
the runtime tool schema and accepted ``text`` serialization have not yet been
verified for this installation. Read-only calls are isolated behind an
injected transport so tests never need a network connection or Kaggle account.

The adapter treats status/output listing tools as "latest session" APIs: their
requests do not accept a version number. It checks the notebook's current
version both before and after those calls and rejects any version drift. A
single-file output download is requested with an explicit ``version_number``.
The adapter sends the runtime's top-level ``request`` envelope and camelCase
field names; notebook identity is anchored to ``metadata.ref`` rather than the
display-name field ``metadata.author``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.parse import urlsplit

from .models import JobStatus


class KaggleMCPError(RuntimeError):
    """Base error for invalid or unsuccessful Kaggle MCP operations."""


class MCPToolError(KaggleMCPError):
    """The MCP transport or tool returned an error."""


class MCPVersionError(KaggleMCPError):
    """The notebook version cannot be tied safely to the requested run."""


class MCPResponseError(KaggleMCPError):
    """A response does not match the documented public shape."""


class MCPToolTransport(Protocol):
    """Minimal injectable transport; auth and network live outside this module."""

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        ...


@dataclass(frozen=True)
class MCPNotebookInfo:
    owner: str
    slug: str
    kernel_id: int | None
    ref: str
    current_version: int
    metadata: Mapping[str, Any]
    source: str | None


@dataclass(frozen=True)
class MCPVersionStatus:
    owner: str
    slug: str
    version: int
    raw_status: str
    status: str
    uncertain: bool
    failure_message: str | None = None
    scope: str = "latest_session_version_guarded_not_server_pinned"


@dataclass(frozen=True)
class MCPOutputFile:
    name: str
    url_available: bool


@dataclass(frozen=True)
class MCPOutputListing:
    owner: str
    slug: str
    version: int
    files: tuple[MCPOutputFile, ...]
    version_guard: str = "current_version_checked_before_and_after"
    scope: str = "latest_session_version_guarded_not_server_pinned"


class MCPDownloadRedirect:
    """An exact-version redirect. Its representation never exposes signed URLs."""

    __slots__ = ("_url", "owner", "slug", "version", "file_path")

    def __init__(self, url: str, owner: str, slug: str, version: int, file_path: str) -> None:
        self._url = url
        self.owner = owner
        self.slug = slug
        self.version = version
        self.file_path = file_path

    @property
    def url(self) -> str:
        """Return the signed redirect only to the caller performing the download."""
        return self._url

    def __repr__(self) -> str:
        return (
            "MCPDownloadRedirect(url=<redacted>, "
            f"owner={self.owner!r}, slug={self.slug!r}, "
            f"version={self.version!r}, file_path={self.file_path!r})"
        )

    def __str__(self) -> str:
        return (
            f"MCPDownloadRedirect({self.owner}/{self.slug}/{self.version}/"
            f"{self.file_path}, url=<redacted>)"
        )


_STATUS_MAP = {
    "QUEUED": JobStatus.QUEUED,
    "CANCEL_REQUESTED": JobStatus.QUEUED,
    "CANCEL_ACKNOWLEDGED": JobStatus.CANCELLED,
    "RUNNING": JobStatus.RUNNING,
    "COMPLETE": JobStatus.COMPLETE,
    "ERROR": JobStatus.ERROR,
}


class KaggleMCPReadOnlyAdapter:
    """Read/status/output adapter for the public Kaggle MCP API.

    The injected transport must implement ``call_tool(name, arguments)`` and
    return a mapping corresponding to the tool's structured response. No
    credential is accepted or stored by this adapter. Exact-session cancellation
    is disabled because public notebook/version/status responses do not expose
    the ``kernelSessionId`` required by Kaggle's cancellation tool.
    """

    supports_exact_session_cancellation = False

    def __init__(
        self,
        transport: MCPToolTransport,
        *,
        page_size: int = 200,
        max_pages: int = 100,
    ) -> None:
        if not 1 <= page_size <= 200:
            raise ValueError("page_size must be between 1 and 200.")
        if not 1 <= max_pages <= 1000:
            raise ValueError("max_pages must be between 1 and 1000.")
        self.transport = transport
        self.page_size = page_size
        self.max_pages = max_pages

    @staticmethod
    def _positive_version(value: int | str) -> int:
        text = str(value).strip()
        if not text.isascii() or not text.isdigit() or int(text) < 1:
            raise ValueError("Kaggle version must be a positive integer.")
        return int(text)

    @staticmethod
    def _validate_owner_slug(owner: str, slug: str) -> tuple[str, str]:
        clean_owner = str(owner or "").strip()
        clean_slug = str(slug or "").strip()
        if (
            not clean_owner
            or not clean_slug
            or "/" in clean_owner
            or "/" in clean_slug
            or "\\" in clean_owner
            or "\\" in clean_slug
        ):
            raise ValueError("owner and kernel slug must be non-empty path components.")
        return clean_owner, clean_slug

    def _call(self, name: str, arguments: dict[str, Any]) -> Mapping[str, Any]:
        try:
            raw = self.transport.call_tool(name, arguments)
        except Exception as exc:
            # Avoid reflecting exception text: MCP transports may include
            # request headers or other sensitive diagnostic material.
            raise MCPToolError(
                f"Kaggle MCP tool '{name}' failed ({type(exc).__name__})."
            ) from None

        if not isinstance(raw, Mapping):
            raise MCPResponseError(f"Kaggle MCP tool '{name}' returned a non-object response.")
        if raw.get("isError"):
            raise MCPToolError(f"Kaggle MCP tool '{name}' reported an error.")

        # MCP transports commonly surface structuredContent alongside content.
        structured = raw.get("structuredContent")
        if isinstance(structured, Mapping):
            return structured

        # Kaggle's runtime has also returned JSON objects in text content blocks.
        # Decode those without exposing the full raw block in exception text.
        content = raw.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping) or block.get("type") != "text":
                    continue
                text = block.get("text")
                if not isinstance(text, str):
                    continue
                try:
                    decoded = json.loads(text)
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(decoded, Mapping):
                    return decoded
        return raw

    def get_notebook_info(self, owner: str, slug: str) -> MCPNotebookInfo:
        owner, slug = self._validate_owner_slug(owner, slug)
        response = self._call(
            "get_notebook_info",
            {
                "request": {
                    "userName": owner,
                    "kernelSlug": slug,
                }
            },
        )
        metadata = response.get("metadata")
        blob = response.get("blob")
        if not isinstance(metadata, Mapping):
            raise MCPResponseError("get_notebook_info response is missing metadata.")
        if blob is not None and not isinstance(blob, Mapping):
            raise MCPResponseError("get_notebook_info blob must be an object.")

        try:
            version = self._positive_version(metadata.get("current_version_number"))
        except (TypeError, ValueError) as exc:
            raise MCPResponseError(
                "get_notebook_info did not provide a valid current_version_number."
            ) from exc

        # `author` is a display name, not a Kaggle username. Identity must be
        # verified against the canonical `owner/slug` reference returned by
        # Kaggle. A missing or malformed ref is never repaired from the request.
        metadata_ref_value = metadata.get("ref")
        if not isinstance(metadata_ref_value, str) or not metadata_ref_value.strip():
            raise MCPResponseError("get_notebook_info did not provide a canonical metadata.ref.")
        metadata_ref = metadata_ref_value.strip()
        ref_parts = metadata_ref.split("/")
        if (
            len(ref_parts) != 2
            or not ref_parts[0]
            or not ref_parts[1]
            or "\\" in metadata_ref
            or any(part in (".", "..") for part in ref_parts)
        ):
            raise MCPResponseError("get_notebook_info returned a malformed metadata.ref.")
        metadata_owner, metadata_slug = ref_parts
        if metadata_owner.lower() != owner.lower() or metadata_slug != slug:
            raise MCPResponseError(
                "get_notebook_info returned a different notebook owner or slug."
            )
        returned_slug = metadata.get("slug")
        if isinstance(returned_slug, str) and returned_slug.strip() and returned_slug.strip() != slug:
            raise MCPResponseError("get_notebook_info returned inconsistent notebook slug metadata.")

        kernel_id = metadata.get("id")
        if kernel_id is not None:
            try:
                kernel_id = int(kernel_id)
            except (TypeError, ValueError) as exc:
                raise MCPResponseError("Notebook metadata id is not an integer.") from exc

        return MCPNotebookInfo(
            owner=owner,
            slug=slug,
            kernel_id=kernel_id,
            ref=metadata_ref,
            current_version=version,
            metadata=dict(metadata),
            source=str(blob.get("source")) if isinstance(blob, Mapping) else None,
        )

    def get_status_for_version(
        self,
        owner: str,
        slug: str,
        version: int | str,
    ) -> MCPVersionStatus:
        """Read status using the captured version selector, with a guarded fallback.

        The user's 30-Nov runtime capture exposed ``versionLabel``. The currently
        published Kaggle MCP reference documents only owner/slug for this tool.
        Prefer the captured exact-version request; if the tool rejects it, retry
        with the published request shape only while current_version_number still
        matches the push acknowledgement. Both paths are checked before/after.
        """
        owner, slug = self._validate_owner_slug(owner, slug)
        expected = self._positive_version(version)
        self._assert_current_version(owner, slug, expected, "before status lookup")

        # The user's 30-Nov runtime capture exposed a versionLabel selector,
        # while Kaggle's published MCP reference currently documents only the
        # owner/slug fields. Prefer the captured selector, but fall back to the
        # published shape only after re-checking the current version. Both paths
        # are bracketed by version checks; neither silently reads a newer run.
        try:
            response = self._call(
                "get_notebook_session_status",
                {
                    "request": {
                        "userName": owner,
                        "kernelSlug": slug,
                        "versionLabel": f"v{expected}",
                        "hasVersionLabel": True,
                    }
                },
            )
            scope = "server_version_label"
        except MCPToolError:
            self._assert_current_version(
                owner, slug, expected, "before unversioned status fallback"
            )
            response = self._call(
                "get_notebook_session_status",
                {
                    "request": {
                        "userName": owner,
                        "kernelSlug": slug,
                    }
                },
            )
            scope = "latest_session_version_guarded_not_server_pinned"

        self._assert_current_version(owner, slug, expected, "after status lookup")

        raw_status = response.get("status")
        if not isinstance(raw_status, str) or not raw_status.strip():
            raise MCPResponseError(
                "get_notebook_session_status omitted status."
            )

        raw_status = raw_status.strip().upper()
        normalized = _STATUS_MAP.get(raw_status, JobStatus.UNKNOWN)
        uncertain = normalized == JobStatus.UNKNOWN

        failure = response.get("failure_message")

        return MCPVersionStatus(
            owner=owner,
            slug=slug,
            version=expected,
            raw_status=raw_status,
            status=normalized,
            uncertain=uncertain,
            failure_message=str(failure) if failure else None,
            scope=scope,
        )

    def cancel_session_for_version(
        self,
        owner: str,
        slug: str,
        version: int | str,
    ) -> Mapping[str, Any]:
        """Fail closed rather than treating a notebook version as a session ID.

        Kaggle's public cancellation request requires ``kernelSessionId``.
        The ``kernels push`` acknowledgement contains a notebook version, while
        public notebook metadata and session-status responses do not expose the
        active session ID. A notebook version or metadata ID is not a session ID.
        No cancellation request is sent by this method.
        """
        self._validate_owner_slug(owner, slug)
        self._positive_version(version)
        raise MCPToolError(
            "Safe Kaggle session cancellation is unavailable: the public MCP API "
            "requires kernelSessionId, but KaggleFleet only has the acknowledged "
            "notebook version. Version numbers and notebook metadata IDs are not "
            "session IDs; no cancellation request was sent."
        )

    def list_session_output_for_version(
        self,
        owner: str,
        slug: str,
        version: int | str,
    ) -> MCPOutputListing:
        """List candidate output names with before/after current-version guards.

        Public MCP docs do not expose a version argument on this listing method.
        The returned scope is therefore explicitly *not* represented as a
        server-pinned version listing.
        """
        owner, slug = self._validate_owner_slug(owner, slug)
        expected = self._positive_version(version)
        self._assert_current_version(owner, slug, expected, "before output listing")

        page_token: str | None = None
        seen_tokens: set[str] = set()
        seen_names: set[str] = set()
        collected: list[MCPOutputFile] = []

        for _ in range(self.max_pages):
            arguments: dict[str, Any] = {
                "request": {
                    "userName": owner,
                    "kernelSlug": slug,
                    "pageSize": self.page_size,
                    "hasPageSize": True,
                    "pageToken": page_token or "",
                    "hasPageToken": bool(page_token),
                    "versionLabel": f"v{expected}",
                    "hasVersionLabel": True,
                }
            }
            response = self._call("list_notebook_session_output", arguments)
            files = response.get("files")
            if not isinstance(files, list):
                raise MCPResponseError("list_notebook_session_output files must be an array.")

            for item in files:
                if not isinstance(item, Mapping):
                    raise MCPResponseError("Output listing contains a non-object file entry.")
                name = item.get("file_name")
                if not isinstance(name, str) or not name or name in (".", ".."):
                    raise MCPResponseError("Output listing contains an invalid file_name.")
                relative_name = PurePosixPath(name)
                raw_parts = name.split("/")
                if (
                    relative_name.is_absolute()
                    or "\\" in name
                    or any(part in ("", ".", "..") for part in raw_parts)
                ):
                    raise MCPResponseError("Output listing contains an unsafe relative file_name.")
                if name in seen_names:
                    raise MCPResponseError(
                        f"Output listing repeated filename '{name}' across pages."
                    )
                seen_names.add(name)
                # Never propagate signed output URLs into UI/API responses.
                collected.append(
                    MCPOutputFile(name=name, url_available=bool(item.get("url")))
                )

            next_token = response.get("next_page_token")
            if next_token in (None, ""):
                break
            if not isinstance(next_token, str):
                raise MCPResponseError("Output listing next_page_token must be a string.")
            next_token = next_token.strip()
            if not next_token or next_token in seen_tokens:
                raise MCPResponseError("Output listing repeated or returned an empty page token.")
            seen_tokens.add(next_token)
            page_token = next_token
        else:
            raise MCPResponseError(
                f"Output listing exceeded the {self.max_pages}-page safety limit."
            )

        self._assert_current_version(owner, slug, expected, "after output listing")
        return MCPOutputListing(
            owner=owner,
            slug=slug,
            version=expected,
            files=tuple(collected),
        )

    def get_output_download_redirect(
        self,
        owner: str,
        slug: str,
        file_path: str,
        version: int | str,
    ) -> MCPDownloadRedirect:
        """Request one file for one exact version; return an unlogged redirect handle.

        Unlike status and session-output listing, Kaggle documents an explicit
        ``version_number`` on download_notebook_output. The requested version
        is therefore pinned by the download request itself; requiring it to be
        the notebook's *current* version incorrectly blocks historical outputs.
        """
        owner, slug = self._validate_owner_slug(owner, slug)
        expected = self._positive_version(version)
        path = str(file_path or "").strip()
        relative = PurePosixPath(path)
        raw_parts = path.split("/")
        if (
            not path
            or relative.is_absolute()
            or "\\" in path
            or any(part in ("", ".", "..") for part in raw_parts)
        ):
            raise ValueError("file_path must be a safe relative path to one output file.")
        if relative.suffix.lower() in {".pt", ".pth", ".ckpt", ".bin"}:
            raise ValueError("Checkpoint outputs are excluded from remote downloads.")

        response = self._call(
            "download_notebook_output",
            {
                "request": {
                    "ownerSlug": owner,
                    "kernelSlug": slug,
                    "filePath": path,
                    "hasFilePath": True,
                    "versionNumber": expected,
                    "hasVersionNumber": True,
                }
            },
        )
        url = response.get("url") or response.get("redirect_url")
        if not isinstance(url, str) or not url:
            raise MCPResponseError("download_notebook_output omitted its redirect URL.")
        try:
            parsed = urlsplit(url)
            safe_redirect = (
                parsed.scheme.lower() == "https"
                and bool(parsed.hostname)
                and parsed.username is None
                and parsed.password is None
                and not parsed.fragment
                and parsed.port in (None, 443)
            )
        except ValueError:
            safe_redirect = False
        if not safe_redirect:
            raise MCPResponseError("download_notebook_output returned an unsafe redirect URL.")

        return MCPDownloadRedirect(url, owner, slug, expected, path)

    def _assert_current_version(
        self,
        owner: str,
        slug: str,
        expected: int,
        stage: str,
    ) -> None:
        info = self.get_notebook_info(owner, slug)
        if info.current_version != expected:
            raise MCPVersionError(
                f"Notebook version changed {stage}: expected {expected}, "
                f"observed {info.current_version}. The result is not safe to associate "
                "with the requested run; mark it UNKNOWN and reconcile."
            )
