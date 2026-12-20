# Kaggle MCP read-only integration

> **Implementation checkpoint:** M22 development patch (30/11/2026)
> **Scope:** authenticated read-only MCP calls, exact-version guards, monitor/output injection.
> **Not included:** Kaggle notebook save/submit, Save & Run All, cancellation, or remote source mutation.

## 1. Current state

The application now has an opt-in read-only stack made of:

- `MCPHTTPTransport`: authenticated MCP Streamable HTTP client for `https://www.kaggle.com/mcp`, protocol version `2025-11-25`, session handling, JSON/SSE response parsing, request-size/time limits, redirect refusal and redacted errors.
- `KaggleMCPReadOnlyAdapter`: notebook identity, status, output listing and exact-version output redirect business logic.
- `MCPRedirectDownloader`: HTTPS redirect validation against an exact host allow-list, no credential forwarding, streaming size limit, ZIP validation and atomic no-clobber installation.
- `MCPOutputAdapter`: implements the existing `OutputAdapter` contract.
- `MCPStatusProvider`: implements the monitor provider contract and maps unavailable/ambiguous results to `UNKNOWN`.
- `CliOutputAdapter`: uses version-qualified `kernels files` pagination and one-file `kernels output --file-pattern` commands; the manager does not use the CLI's implicit latest-version output path.
- `build_mcp_readonly_integration(...)`: assembles one stack for one explicit KaggleFleet `account_id`.

The `ApiDispatcher`, `KaggleFleetServer`, and programmatic `run_server(...)` accept optional output/status adapters. The REST API exposes `GET /api/runs/:id/monitor`, `GET /api/runs/:id/outputs`, and `POST /api/runs/:id/download-zip`; the legacy REST bulk-download route returns `410`. Existing CLI/queue auto-download behavior is unchanged. The normal CLI `kfleet serve` path continues using the Kaggle CLI by default. The MCP path is opt-in through Python embedding/injection; no token is read from or stored in KaggleFleet's account database by this patch.

## 2. Runtime schema contract

The current runtime shape was captured by the user from Kaggle MCP Inspector on 30/11/2026. Tool arguments are passed under a top-level `request` object and use camelCase fields. This supersedes the earlier public-doc-only snake_case examples in the pre-M21 notes.

Examples:

```python
# get_notebook_info
{"request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug"
}}

# status (preferred captured runtime schema; version checked before and after)
{"request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug",
    "versionLabel": "v7",
    "hasVersionLabel": True
}}

# fallback if the published schema rejects the optional version selector
{"request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug"
}}

# paginated output list
{"request": {
    "userName": "owner",
    "kernelSlug": "notebook-slug",
    "pageSize": 200,
    "hasPageSize": True,
    "pageToken": "",
    "hasPageToken": False,
    "versionLabel": "v7",
    "hasVersionLabel": True
}}

# exact version single-file redirect
{"request": {
    "ownerSlug": "owner",
    "kernelSlug": "notebook-slug",
    "filePath": "stats.zip",
    "hasFilePath": True,
    "versionNumber": 7,
    "hasVersionNumber": True
}}
```

For notebook identity, the adapter validates `metadata.ref` as exactly `owner/slug`. The `metadata.author` display label is not used as a username. Missing/malformed ref, owner mismatch or slug mismatch fails closed.

## 3. Version semantics and limitations

- `get_notebook_session_status` first uses the user's captured runtime request with `versionLabel="vN"`. If that call is rejected, it rechecks the current version and retries using the published owner/slug-only shape. Both paths check `get_notebook_info.current_version_number` before and after. A mismatch raises a version error; unknown future status values become `UNKNOWN`.
- `list_notebook_session_output` paginates with `pageSize`/`pageToken`, includes the version selector from the captured runtime schema, validates filenames and repeated tokens, and checks the notebook version before and after listing. The listing is **not advertised as historical-version-pinned** unless Kaggle provides a stronger runtime guarantee.
- `download_notebook_output` receives the exact `versionNumber` and safe relative `filePath`.
- The adapter downloads one explicitly selected regular output file at a time. Checkpoint extensions (`.pt`, `.pth`, `.ckpt`, `.bin`) are rejected. ZIP files are validated but never extracted.
- Historical non-`push_ack` version metadata is never used for MCP status; the prior value is migrated to `output_version_selected` and the run-version identity is cleared.
- Status observations are stored with provenance and the exact acknowledged version. A temporary status lookup failure preserves a known same-version state as stale/uncertain instead of replacing it with `UNKNOWN`; version-safe internal jobs retry with persisted exponential backoff. Ambiguous submissions and external runs are not auto-retried.
- During an exact-version queued-session restart, KaggleFleet can also accept a `QUEUED` observation from the Kaggle CLI only after MCP notebook identity/version checks before and after the CLI request. This `kaggle_cli_guarded` observation restores visibility but does not clear `cancel_unconfirmed`, acknowledge cancellation, or queue a replacement. MCP retry backoff is preserved independently.
- A manual `Verify status` observation is bound to the job's push-acknowledged version and persisted as an operator attestation. Subsequent transient MCP failures retain that observation; a later successful version-safe MCP poll replaces its provenance.
- The guarded `QUEUED` observation above is not a cancellation acknowledgement. Restart requires a session controller that explicitly supports exact-session cancellation and resolves a verified `kernelSessionId`. The current MCP adapter sets `supports_exact_session_cancellation = False` and refuses cancellation because a numeric notebook version is not a session ID. Queued-session restart is therefore unavailable for MCP-backed accounts with this adapter.

## 4. Account isolation and dependency injection

Every stack is bound to one `account_id`. The monitor provider and output adapter reject jobs belonging to another account before making an MCP call. Create a separate integration with the matching token for every MCP-enabled account; do not reuse one connection across account identities.

For a multi-account dashboard, `build_account_routed_backends(...)` combines the per-account MCP stacks with explicitly selected CLI account ids. Every account must be mapped to exactly one backend. An unmapped account becomes `UNKNOWN` for monitoring and an output-backend error; there is no implicit fallback.

Minimal embedding example (token entry should be hidden, e.g. `getpass`; never print or persist it):

```python
from getpass import getpass
from kaggle_fleet.mcp_integration import (
    build_account_routed_backends,
    build_mcp_readonly_integration,
)
from kaggle_fleet.server.api_handlers import ApiDispatcher

# `runner`, `storage`, `account_manager`, and `notebook_manager` are the
# existing application objects for the selected KaggleFleet account.
integration = build_mcp_readonly_integration(
    runner,
    account_id=selected_account_id,
    bearer_token=getpass("Kaggle MCP token: "),
)
# Explicitly route all other configured accounts through CLI.
backends = build_account_routed_backends(
    runner,
    mcp_integrations={selected_account_id: integration},
    cli_account_ids=other_cli_account_ids,
)
api = ApiDispatcher(
    account_manager=account_manager,
    notebook_manager=notebook_manager,
    runner=runner,
    storage=storage,
    output_adapter=backends.output_adapter,
    status_provider=backends.status_provider,
)
```

`KaggleFleetServer` and `run_server(...)` expose the same two injection parameters for an embedding that constructs the server. The stock `kfleet serve` command remains CLI-backed until an explicit account-selection and secure token-entry UX is implemented. Do not put a token in command-line arguments or environment variables.

The routed provider selects a backend solely from the run's stored `account_id`. It does not silently fall back when an MCP call fails. A backend map must be complete for all accounts the dashboard should monitor or fetch outputs for. Missing exact version, version drift and transport failure remain explicit failures/`UNKNOWN`.

## 5. Redirect downloader controls

Default exact host allow-list: `www.kaggleusercontent.com`, based on the user's observed download redirect host. The allow-list can be explicitly extended only after verifying a legitimate Kaggle redirect host from a safe runtime sample.

The downloader enforces:

- HTTPS, exact hostname match, default TLS port, no URL userinfo and no fragment;
- manual redirect handling with revalidation of every `Location`; redirects to any other host are refused;
- no Authorization or Cookie headers on download requests;
- connection timeout, maximum redirect count and maximum streamed bytes;
- `Content-Length` validation when supplied and identity content encoding;
- temporary file in the destination directory, ZIP format check, `fsync`, no-clobber link install and cleanup on failure;
- no signed URL in normal error messages or object representations.

The signed redirect exists in memory only between MCP response parsing and downloader invocation. Do not log it, place it in API output, or ask a user to paste it into chat.

## 6. Explicitly disabled boundary

`save_notebook`, Save & Run All, cancel and interactive-session tools are absent from the transport allow-list. `McpKaggleAdapter` in the run controller remains fail-closed. The recorded live `tools/list` and read-only calls do not establish that the `save_notebook.text` serialization or dataset-source attachment semantics are safe for research runs. No submit action is part of this patch.

## 7. Tests

The new tests use fake MCP responses and a local fake HTTP server only:

- `tests/test_mcp_transport.py`: initialize/session/protocol headers, JSON/SSE handling, redirect refusal, auth failure redaction, protocol mismatch and write-tool allow-list.
- `tests/test_kaggle_mcp.py`: runtime request shape, `metadata.ref` identity, version drift, status mapping, pagination, path validation and redirect redaction.
- `tests/test_mcp_output.py`: exact version arguments, redirect host validation, no auth forwarding, size/length checks, ZIP integrity, no-overwrite and account isolation.
- `tests/test_mcp_integration.py`: account-scoped stack construction and token redaction.
- `tests/test_m22_monitor_outputs.py`: MCP monitor provenance, account routing, selected-file output manager and version-qualified CLI output calls.
- `tests/test_experiment_api.py`: dispatcher injection, monitor route, output listing/download route and bulk API deprecation.

These are local tests, not a live Kaggle end-to-end test. There is no Kaggle submission or write operation in the test suite.


## Personal Dashboard mode (local, opt-in)

For personal use, enable read-only MCP for one configured KaggleFleet account:

```bash
kfleet serve --mcp-account <ACCOUNT_ID_OR_USERNAME>
```

The terminal prompts for the Kaggle MCP bearer token with input hidden. The token
is kept in process memory only; it is not written to the KaggleFleet account file,
project config, shell command line, or logs. The token must belong to the same
Kaggle account selected with `--mcp-account`. The first Dashboard poll performs the
first authenticated MCP tool request; startup alone does not validate the token.
Restart the server to discard it.

For internal runs started by KaggleFleet on that account, the Dashboard uses MCP for
version-safe monitoring, output listing, and downloading one explicitly selected regular output file. Checkpoint files are excluded and ZIP archives are never extracted. The
embedded worker does not use the Kaggle CLI bulk-output download path for this account. Other
configured accounts continue to use the Kaggle CLI. Notebook submission and queued-run dispatch
remain CLI-based; MCP does not submit, save, stop, or delete notebooks.

Runs started directly on Kaggle.com are discovered separately by the worker through each linked
account's isolated Kaggle CLI credentials (`kernels list --mine --sort-by dateRun --csv`). The
external job is marked `run_origin="external"`. It is intentionally not passed to
`MCPStatusProvider`, whose status contract requires the exact `push_ack` version recorded for an
internal KaggleFleet submission. External status and latest-only logs/outputs use the CLI with
`lastRunTime` checks before and after requests; external runs cannot be stopped or bulk-downloaded
from KaggleFleet. This separate routing leaves the existing internal MCP status/output and actual
Kaggle quota paths unchanged.

Without `--mcp-account`, `kfleet serve` keeps its existing CLI-backed behavior.
