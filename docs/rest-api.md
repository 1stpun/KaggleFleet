# REST API

`kfleet serve` exposes the JSON API that the web panel uses. It is meant for the panel and for local
scripts. For automation, the CLI with `--json` is usually simpler (see [`AGENTS.md`](../AGENTS.md)).

**Access rules.** Requests must arrive with a `Host` header naming the server (`127.0.0.1`, `localhost`,
`::1`, the bind address, or a name added with `--allow-host`). Requests that carry an `Origin` header must be
same-origin. `POST` bodies must be `Content-Type: application/json`. There is no CORS support and no
built-in user authentication, so keep the server on loopback. Non-loopback binds are refused by
default; bypassing that guard requires the explicit `--allow-unauthenticated-expose` flag and an
independent private-network access-control layer. `--allow-host` only validates Host headers; it is
not authentication. For Tailscale, keep KaggleFleet bound to `127.0.0.1` and use Tailscale Serve.

Responses are JSON, except the live log stream (`text/event-stream`) and `format=html` reports. Errors look like `{"error": "..."}` with a 4xx or 5xx status.
Account objects never include credentials: `credentials` is always `{}`.

## Status

For internally submitted runs with a push-acknowledged or operator-attested numeric version, KaggleFleet polls and reads logs/output through Kaggle CLI's exact selector `owner/kernel-slug/version`. This permits historical version status, logs and output reads without attributing a newer version's data to an older job. The CLI `delete` command is kernel-wide, so stop/delete remains blocked for superseded/older pinned versions.

| Method | Path | Description |
|---|---|---|
| GET | `/api/status` | Version, Kaggle CLI info, active account, counts, notebook/output/staging dirs, and `worker` (`running`, `pid`, `owner`, `heartbeat_at`, `heartbeat_age_seconds`, `stale`, `last_tick`) |

## Accounts

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/accounts` | | All accounts with `usage` (`gpu_hours`, `tpu_hours`, `active_jobs`) for the current quota week, plus `quota_window_start`, `quota_reset_at` and `quota_resets_in_seconds` |
| POST | `/api/accounts` | `{username, api_key, label?, make_active?, notes?}` | Add an API-key account |
| POST | `/api/accounts/import` | | Import `~/.kaggle/kaggle.json` / `credentials.json` |
| POST | `/api/accounts/login` | `{label?, make_active?}` | Browser sign-in on the server machine (blocks until done) |
| POST | `/api/accounts/login/start` | `{label?, make_active?}` | Start a link sign-in. Returns `{session, url}`. |
| POST | `/api/accounts/login/finish` | `{session, code}` | Finish it with the code Kaggle shows |
| POST | `/api/accounts/login/cancel` | `{session}` | Abandon a link sign-in |
| GET | `/api/accounts/:id` | | One account (`:id` may be the username) |
| DELETE | `/api/accounts/:id` | | Remove the account's local sandbox |
| POST | `/api/accounts/:id/switch` | | Make it the active account |
| POST | `/api/accounts/:id/test` | | Check that the credentials authenticate as this account |

## Notebooks

| Method | Path | Description |
|---|---|---|
| GET | `/api/notebooks` | Discovered notebooks (`?path=DIR` to scan another directory) |
| GET | `/api/notebooks/:name` | Metadata plus a preview of the first 5 cells |

## Confirmed Save & Run All

The Experiment Controller uses a two-step flow. `POST /api/runs` is disabled (410); it cannot be used to bypass the confirmation boundary.

| Method | Path | Body | Description |
|---|---|---|---|
| POST | `/api/preflight` | Notebook and run options | Read-only checks and a short-lived, single-use confirmation token; no job is submitted |
| GET | `/api/confirmations` | | Confirmation records with tokens redacted |
| GET | `/api/confirmations/:id` | | One confirmation with its token redacted |
| GET | `/api/confirmations/recovery-required` | | Ambiguous submissions and orphaned reservations requiring operator review; tokens are redacted |
| POST | `/api/confirmations/:id/confirm` | `{"token": "..."}` | Consume the confirmation and submit once |
| POST | `/api/confirmations/:id/cancel` | `{}` | Cancel an unconsumed pending confirmation |
| POST | `/api/confirmations/:id/reconcile` | See below | Manually record a no-submit, ambiguous-submit, or push-acknowledged status outcome; this never submits a run |

A `202` response from `confirm` means the result is uncertain. Do not retry. Inspect the exact kernel's Kaggle version history. If no run was created, the operator can send:

```json
{
  "resolution": "not_submitted",
  "acknowledgement": "I_VERIFIED_NO_RUN_ON_KAGGLE",
  "note": "Checked the exact kernel version history; no matching run exists."
}
```

If a run exists, it can be attached to the local UNKNOWN job only after the operator inspects that exact kernel and version and submits:

```json
{
  "resolution": "submitted",
  "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
  "remote_version_id": "123456789",
  "observed_status": "RUNNING",
  "note": "Checked this exact kernel version page in Kaggle UI; it is running."
}
```

`remote_version_id` must be the numeric Kaggle version ID. `observed_status` must be `SUBMITTED`, `QUEUED`, `RUNNING`, `COMPLETE`, `ERROR` or `CANCELLED`. The local job must be linked to the same confirmation, account, notebook and kernel. A different version cannot later be attached to that job. Repeated attestation may update the observed state for the same version while the job is non-terminal; terminal states cannot be moved backwards.

This submitted resolution is an operator attestation, not an automated Kaggle verification. After the exact numeric version is attached, Kaggle CLI status, logs and output commands use `owner/kernel-slug/version`, so those reads are version-specific. Stop/delete remains disabled because Kaggle deletion removes the entire kernel rather than one version. The exact version ID and evidence note are retained in the confirmation history. An orphaned confirmation without a local job record cannot be resolved as submitted; keep its target blocked and investigate/restore local job storage.

A third resolution is available when the original push was already acknowledged but a later status poll became `UNKNOWN`:

```json
{
  "resolution": "acknowledged_status",
  "acknowledgement": "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
  "remote_version_id": "7",
  "observed_status": "QUEUED",
  "note": "Verified the same push-acknowledged version on Kaggle; it is queued."
}
```

This path is restricted to a consumed confirmation with `outcome_uncertain=false` and a linked job whose status is `UNKNOWN`, `status_uncertain=true`, `submission_phase=acknowledged`, and `remote_version_source=push_ack`. The supplied version ID must exactly equal the existing push acknowledgement; it cannot be changed. The operation preserves `push_ack` and records a separate status-observation history. A terminal observed status (`COMPLETE`, `ERROR` or `CANCELLED`) stops counting as an active accelerator session; a non-terminal status (`SUBMITTED`, `QUEUED` or `RUNNING`) continues to reserve a session. The consumed confirmation remains single-use and is never reset. It must not be used to claim that a run was submitted when no push acknowledgement exists.

## Runs

| Method | Path | Body / query | Description |
|---|---|---|---|
| GET | `/api/runs` | `?limit=50&offset=0&account=ACCOUNT_ID&status=QUEUED,RUNNING&q=term` | Paginated internal and discovered external jobs, newest first. `limit` is clamped to 1–500 (default 50); `offset` defaults to 0; `account` filters by account ID; `status` accepts comma-separated or repeated values; `q` performs a case-insensitive search. Response includes `jobs`, `total`, `offset`, `limit`, and per-status `counts`. |
| POST | `/api/runs` | | Disabled (410); use the confirmed Save & Run All flow above |
| GET | `/api/runs/:id` | `?refresh=1` | One job. Submitted, queued or running jobs are refreshed from Kaggle automatically. |
| GET | `/api/runs/:id/logs` | | Kernel logs: raw `logs`, plain `text` and parsed `progress` |
| GET | `/api/runs/:id/logs/stream` | | Live logs as Server-Sent Events (see below) |
| GET | `/api/runs/:id/monitor` | | Poll through the injected status provider and return an uncertainty-aware snapshot |
| GET | `/api/runs/:id/outputs` | Internal: `?version=<positive integer>`; external: omit `version` | List files for the exact internal version or the guarded latest external run |
| POST | `/api/runs/:id/download-zip` | `{"zip": "metrics.zip", "destination": "...", "version"?, "overwrite"?}` or `{"zips": ["metrics.zip"], ...}` | Legacy synchronous ZIP-only download; never extracts archives or downloads checkpoints |
| POST | `/api/runs/:id/download` | `{"files": ["metrics.json", "history.csv"], "destination": "...", "version"?, "overwrite"?}` | Start a background download task; returns `202` with `task.id` |
| GET | `/api/downloads/:task_id` | | Read task status, current file, transferred bytes, percentage when available, and final result |
| POST | `/api/runs/:id/stop` | `{confirm: true, save_outputs?}` | Stop an internal run by **deleting its kernel** on Kaggle; external runs return `409` |
| GET | `/api/runs/:id/files` | `?path=rel/path` | Without `path`: the downloaded files. With it: a preview |
| GET | `/api/runs/:id/report` | `?format=json\|md\|html` | Run report (`html` is a standalone page) |

The Jobs Dashboard currently requests `limit=100` and exposes account and status filters, auto-refresh, and manual refresh. It does not expose the API's `offset` page navigation or `q` search control.

**Monitor and output downloads.** `GET /api/runs/:id/monitor` uses the injected monitor provider. The normal
server remains CLI-backed unless a programmatic caller supplies an account-routed provider. Internal runs
require a positive exact version (recorded by push acknowledgement or explicitly selected for outputs).
Discovered external runs use their `lastRunTime` identity and the account-isolated CLI's latest-run
output listing; omit `version` for them. `GET /api/runs` includes `run_origin` (`kagglefleet` or `external`)
and, for external jobs, `external_run_key`. `POST /api/runs/:id/download` accepts a non-empty `files` array
of names returned by the exact-version output listing, then downloads the selected files independently in
a background task. The server returns `202` with a task ID; poll `GET /api/downloads/:task_id` for the
current file, transferred bytes, and percentage only when the backend reports enough data. The task ends
as `complete`, `partial`, or `failed`. Task snapshots currently live in process memory: a service restart
can make an existing task ID unavailable (404), and an interrupted transfer is not resumed. Avoid
restarting KaggleFleet while output downloads are running; persistent task recovery is not part of this API
contract yet. Existing files are not overwritten unless `overwrite=true`; ZIPs
are saved as-is and never extracted. Checkpoint extensions (`.pt`, `.pth`, `.ckpt`, `.bin`) remain excluded.
Both API download endpoints constrain caller-supplied destinations to `runner.outputs_dir`: relative paths
are resolved beneath that root, absolute paths are accepted only when beneath it, and symlink components
are rejected before the Kaggle transfer begins. `POST /api/runs/:id/download-zip` remains as a synchronous
ZIP-only compatibility endpoint. This does not disable the existing CLI/queue auto-download behavior for
eligible internal runs.

**Stopping a run.** Kaggle has no public cancel call, so `POST /api/runs/:id/stop` deletes an internal
run's kernel on Kaggle, with its earlier versions and their outputs. The body must contain `"confirm": true`
(otherwise `400`). Output Kaggle still has for the kernel is downloaded first unless
`"save_outputs": false`. External runs return `409` and are never deleted by KaggleFleet; the member stops
them directly on Kaggle.com. For an internal run, the reply is `{"success": true, "stopped", "job",
"kernel_deleted", "saved_outputs", "warnings", "cancelled_chunks"}`. `stopped` is `false`, and nothing
is deleted, when the run had already ended on Kaggle. A job that is not `QUEUED`/`RUNNING` gives `400`,
and a delete Kaggle refuses gives `502` with the job unchanged.

`GET /api/runs` adds `progress` to queued and running jobs, parsed from the stored log snippet (no Kaggle
call): `{"kind": "epoch", "current": 3, "total": 10, "percent": 30.0, "metrics": {"loss": 0.41}}`, or
`null`. `kind` is `epoch`, `step` or `percent`.

**Live logs.** `GET /api/runs/:id/logs/stream` is a `text/event-stream` for internal jobs. Every 15 seconds
the server fetches the log from Kaggle and sends `log` (`{"append": "new text"}`, or `{"reset": "full text"}`
when the log no longer starts with what was sent), `status` (`{"status": "RUNNING"}`) and `progress`
events. It ends with `end` (`{"reason": "finished" | "timeout" | "error", "status": ...}`) when the run
finishes or after 30 minutes. At most 4 streams can be open at once (`429` otherwise). External-run logs
are snapshot refreshes only; the latest-run timestamp is verified before and after each request.

**Files.** Only outputs inside the server's outputs directory are served (`403` otherwise). Paths with
`..`, absolute paths and symbolic links are refused with `403`. A preview is `{"kind": "text", "text",
"truncated"}` (first 64 KB), `{"kind": "table", "columns", "rows", "truncated"}` (first 50 rows),
`{"kind": "image", "data_uri"}` (up to 4 MB) or `{"kind": "binary", "note"}`.

**Reports.** `format=html` returns the self-contained HTML page with
`Content-Security-Policy: default-src 'none'; img-src data:; style-src 'unsafe-inline'; sandbox`, so the
page cannot run scripts. `json` returns `{"report": {...}}` and `md` also has `rendered`.

Direct submission through `POST /api/runs` is intentionally disabled so a caller cannot skip the
Preflight → Review → Confirm boundary. The endpoint returns `410` with the confirmation workflow path.
Queued runs continue to use the separate `/api/queue` API below.

## Queue

Queued runs are pushed by the background worker when their dependencies have finished and their account
has a free session. See the README's "Queue and background worker" section for the rules.

| Method | Path | Body / query | Description |
|---|---|---|---|
| GET | `/api/queue` | `?all=1` | Pending items (all items with `all=1`), `counts` per state, and `worker` status |
| POST | `/api/queue` | see below | Queue a run. Nothing is pushed yet. |
| DELETE | `/api/queue` | `?pending=1` | Remove finished items; with `pending=1` also cancel pending ones |
| GET | `/api/queue/:id` | | One item |
| DELETE | `/api/queue/:id` | | Cancel a `PENDING` item (`409` if it was already pushed) |
| POST | `/api/queue/:id/priority` | `{"priority": 3}` | Change a `PENDING` item's priority (`400` otherwise) |

`POST /api/queue` accepts the standard run options plus queue-specific fields:

```jsonc
{
  "notebook": "02_train.ipynb",
  "account_id": "auto",
  "depends_on": ["q_20261130_101200_nb-00-data-p_3f2a"],   // queue item ids or job ids / slugs
  "on_failure": "stop",          // or "continue"
  "priority": 0,
  "attach_outputs": true,        // attach dependencies' outputs; runs on their account
  "bridge_outputs": false,       // allow another account: copy outputs there as a private dataset
  "params": {"lr": 0.0003},
  "max_chains": 3,               // maximum number of chained segments
  "long_run": true               // manifest-gated checkpoint resume; do not combine with stop_file/max_runtime
}
```

It returns `201 {"success": true, "item": {...}}`. Notebook preflight failures return `409` with
`preflight`, an unknown notebook `404`, and an unknown account or dependency `400`.

`long_run: true` opts into the manifest-gated Long-Run protocol and requires `max_chains >= 2`, automatic
output downloads, and no `max_runtime_hours` or `stop_file`. The notebook must implement
`kagglefleet.longrun.v1`; arbitrary notebooks are not auto-detected. The current implementation requires
a CLI-backed account because MCP output retrieval does not assemble, extract, or validate the complete checkpoint bundle.
See [`LONG_RUN.md`](LONG_RUN.md) for the protocol and the live-Kaggle validation gate.

## Sweeps

| Method | Path | Body | Description |
|---|---|---|---|
| POST | `/api/sweeps` | see below | Queue one run per combination of `grid` values |
| GET | `/api/sweeps/:id` | | The sweep's queue items |

```jsonc
{
  "notebook": "train.ipynb",
  "account_id": "auto",
  "grid": {"lr": [0.0001, 0.0003], "seed": [1, 2]},
  "params": {"epochs": 10},      // shared by every run
  "max_runs": 16,                // refuse larger grids
  "dry_run": false               // true: return the plan, queue nothing (200)
}
```

Any other `POST /api/queue` field is also accepted. Each run gets its own kernel slug (for example
`nb-train-lr-0-0001-seed-1`). The response is `201 {"success": true, "sweep_id": "sw_...", "count": 4,
"runs": [{"item_id", "slug", "params"}]}`.

## Pipelines

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/pipelines` | | Pipeline runs, newest first |
| POST | `/api/pipelines` | `{"definition": {...}, "validate_only": false}` | Validate, then queue every stage |
| GET | `/api/pipelines/:id` | | Overall `state` and `stages_detail` |
| DELETE | `/api/pipelines/:id` | | Cancel the stages that have not started |

`definition` is the content of a `fleet.json` file (see the README). Notebook paths are resolved against
the server's notebooks directory. An invalid definition returns `400 {"error", "errors": [...]}` and
queues nothing.

## Reports

| Method | Path | Query | Description |
|---|---|---|---|
| GET | `/api/reports/usage` | `?since=week` | The `kfleet report usage` data |
| GET | `/api/reports/compare` | `?jobs=id1,id2[&format=html]` | Compare two or more runs |

## Watchdog

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/watchdog` | | Settings, last sign-in check per account, next digest time |
| POST | `/api/watchdog/check` | `{"account_id"?}` | Check sign-ins now (one read-only Kaggle call per account) |
| POST | `/api/watchdog/config` | `{"auth_check_hours"?, "digest_hours_before_reset"?}` | Change settings (`0` = off) |

Check results are `{"account_id", "username", "result": "valid" | "invalid" | "unknown", "message",
"previous_status", "status", "alerted"}`. `unknown` means Kaggle could not be asked (network error, rate
limit); it never changes the account's status.
| POST | `/api/watchdog/digest` | `{"send": false}` | The quota digest; `send: true` sends it now (`409` without a channel) |

## Notifications

| Method | Path | Body | Description |
|---|---|---|---|
| GET | `/api/notifications` | | Channels with secrets masked, `events`, `available_events`, `command_allowed` |
| POST | `/api/notifications/telegram` | `{"bot_token", "chat_id"}` | Set the Telegram channel |
| POST | `/api/notifications/webhook` | `{"url"}` | Set the webhook channel |
| POST | `/api/notifications/command` | `{"run"}` | Set the shell-command channel (`403` unless the server is bound to loopback) |
| POST | `/api/notifications/events` | `{"events": ["QUEUE_ADDED", "PUSHED", "SUBMISSION_UNKNOWN", "KAGGLE_QUEUED", "RUNNING", ...]}` | Choose the events that notify |
| POST | `/api/notifications/test` | | Send a test message; `{"success", "results"}` |
| DELETE | `/api/notifications/:channel` | | Remove `telegram`, `webhook` or `command` |

Every change returns the masked settings. Bot tokens and webhook URLs are never returned.

## Datasets

| Method | Path | Body / query | Description |
|---|---|---|---|
| POST | `/api/datasets/sync` | `{"path", "account_id"?, "slug"?, "title"?, "message"?}` | Upload a folder on the server as a private dataset (or a new version); waits until Kaggle has processed it |
| GET | `/api/datasets/status` | `?ref=owner/slug&account_id=` | Whether the dataset exists and its status |

## Accounts (editing)

`POST /api/accounts/:id/update` with `{"label"?, "quota_notes"?, "notes"?}` changes those fields. A number
of hours in `quota_notes` sets the account's weekly GPU quota estimate.
