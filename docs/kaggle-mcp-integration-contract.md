# KaggleFleet – Kaggle MCP Integration Contract

> **Trạng thái:** Read-only integration uses the published status/output request fields with current-version guards; application integration is opt-in. Write/submit tools intentionally unavailable.
> **Ngày capture/review:** 06/12/2026
> **Endpoint:** `https://www.kaggle.com/mcp`
> **Negotiated protocol:** `2025-11-25`
> **Server info captured:** `Kaggle.Web`, version `1.0.0.0`

## 1. Runtime evidence boundary

The user's earlier MCP Inspector session established that the endpoint initializes, exposes 76 tool definitions over completed `tools/list` pagination, and accepts read-only authenticated calls. The captured runtime schema included `versionLabel` for status/output reads. The currently published Kaggle MCP reference documents `get_notebook_session_status` without a version selector, however. The adapter therefore prefers the captured exact-version request and falls back to the published owner/slug-only status request only if the runtime rejects the version-selector call.

Both status paths check `get_notebook_info.current_version_number` before and after the status read. The fallback repeats the version check immediately before the unversioned request. It is explicitly reported as a guarded latest-session read, not a server-pinned historical-version result. The adapter never silently associates a result after version drift.

## 2. Authentication and transport

- Production endpoint is pinned to `https://www.kaggle.com/mcp`.
- `MCPHTTPTransport` sends the caller-provided bearer token in the Authorization header, performs MCP `initialize`, sends `notifications/initialized`, stores an optional MCP session id in memory, and applies `MCP-Protocol-Version` to subsequent calls.
- JSON and `text/event-stream` responses are accepted; malformed/oversized responses, protocol mismatch and endpoint redirects fail closed.
- Only the following tool names are transport-allow-listed: `get_notebook_info`, `get_notebook_session_status`, `list_notebook_session_output`, `download_notebook_output`.
- The token is never persisted by this stack. The caller must obtain it through a hidden prompt and must not log it or pass it on a command line.
- The default CLI keeps its existing Kaggle CLI backend. MCP is provided through dependency injection, not activated globally by this patch.

## 3. Verified runtime request shapes

Every tool call uses a top-level `request` envelope.

### `get_notebook_info`

```json
{
  "request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug"
  }
}
```

The adapter requires `metadata.ref` exactly shaped as `owner/slug`; owner comparison is case-insensitive and slug comparison exact. It does not use `metadata.author` as identity. Optional `metadata.slug`, if supplied, must agree with the requested slug. Missing/malformed/mismatched ref fails closed.

### `get_notebook_session_status`

Preferred request from the user's captured runtime schema:

```json
{
  "request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug",
    "versionLabel": "v7",
    "hasVersionLabel": true
  }
}
```

If the runtime rejects that request, the adapter retries using the published owner/slug-only shape after rechecking the current version. Both paths check current version before and after; the fallback scope is marked `latest_session_version_guarded_not_server_pinned`. Unknown status strings map to `UNKNOWN`; a version mismatch is rejected.

### `list_notebook_session_output`

```json
{
  "request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug",
    "pageSize": 200,
    "hasPageSize": true,
    "pageToken": "",
    "hasPageToken": false
  }
}
```

Pagination is bounded; repeated tokens, duplicate/unsafe names and malformed pages fail closed. The captured runtime's version label is passed, and current version is checked before and after the full listing; if it changes, the listing is rejected. This remains guarded latest-session output listing, not a claim that the endpoint can enumerate an arbitrary historical version.

### `download_notebook_output`

```json
{
  "request": {
    "ownerSlug": "owner",
    "kernelSlug": "notebook-slug",
    "filePath": "stats.zip",
    "hasFilePath": true,
    "versionNumber": 7,
    "hasVersionNumber": true
  }
}
```

Only a safe relative output-file path is accepted; traversal, absolute paths, and checkpoint extensions are rejected. The returned redirect is represented by a handle whose `repr` and `str` redact its signed URL.

## 4. Output downloader contract

- Default allow-list: exact host `www.kaggleusercontent.com` (the user's observed redirect host); HTTPS only; port 443/default; no userinfo or fragment.
- Redirects are handled manually and each target is revalidated. Cross-host redirects are blocked.
- Download requests do not carry Kaggle Authorization or Cookie headers.
- Timeout, redirect-count and streamed-byte limits are enforced; `Content-Length` is checked when present.
- A `.zip` payload must be a valid ZIP archive; other selected regular files are installed as opaque bytes. The download is staged in the destination directory and atomically installed without overwrite. No extraction occurs.
- Checkpoint files with `.pt`, `.pth`, `.ckpt`, or `.bin` extensions are never downloaded. ZIP archives are not extracted; the caller selects each allowed output file explicitly.

## 5. Account identity boundary

A built MCP integration requires one explicit KaggleFleet account id and one in-memory token. `MCPStatusProvider` and `MCPOutputAdapter` check the job's `account_id` before calling MCP. Build a separate stack for each distinct account/token pair. A mismatch becomes `UNKNOWN` or an output error; there is no silent cross-account token reuse or CLI fallback during an MCP operation.

For mixed-account dashboards, `build_account_routed_backends(...)` combines a mapping of MCP integrations and an explicit list of accounts assigned to the CLI backend. Every account must be mapped exactly once. Unmapped accounts fail closed rather than silently using another backend.

`ApiDispatcher`, `KaggleFleetServer`, and programmatic `run_server(...)` accept `output_adapter` and `status_provider` injection. The stock CLI server remains CLI-backed and unchanged by default.

## 6. Save & Run All remains disabled

Public docs describe `save_notebook` as a save-and-run operation, but local notebook text serialization and data-source attachment semantics are not proven by the read-only tests. The user's research notebooks depend on datasets. The reported issue https://github.com/Kaggle/kaggle-cli/issues/1140 is user-reported upstream behavior, not proof of a universal defect, but is a risk signal requiring a separate disposable test authorized by the user.

The MCP transport refuses all tool names outside the four read-only allow-listed tools. `McpKaggleAdapter` remains fail-closed. Do not call `save_notebook`, `cancel_notebook_session`, `create_notebook_session`, or another write/interactive tool as part of this phase.

## 7. Automated verification boundary

All automated tests use fake transports and local fake HTTP servers. They do not contact Kaggle and do not perform remote writes. The status document must distinguish these tests from live Kaggle verification.
