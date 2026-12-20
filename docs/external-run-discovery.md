# External Kaggle Run Discovery and Offline Recovery

**Updated:** 2026-12-20
**Implementation:** `src/kaggle_fleet/external_runs.py`, `worker.py`, `kaggle_runner.py`, `storage.py`

## 1. Purpose

KaggleFleet can track two run origins in one Dashboard history:

- `kagglefleet`: submitted through KaggleFleet.
- `external`: started directly on Kaggle.com by an enabled, valid account already linked to KaggleFleet.

External runs are persisted as normal `JobRecord` objects with `run_origin="external"` and an `external_run_key`. The external record identity is based on account ID, kernel reference and normalized Kaggle `lastRunTime`.

## 2. Account isolation and scan loop

The discovery worker queries each account through that account's own `AccountManager.run_kaggle()` credential context. It does not borrow another member's Kaggle credentials.

- Default interval: 120 seconds.
- Runs from `kfleet serve` when the embedded worker is enabled, and from `kfleet worker`.
- Uses Kaggle's owned-kernel listing sorted by run date in CSV mode.
- Page size is at most 100; the updated scanner follows pages up to a defensive 1000-page ceiling.
- A repeated page fingerprint is treated as a pagination error instead of looping indefinitely.
- Only rows whose kernel owner matches the linked account's username are considered.

Illustrative CLI query shape:

```bash
kaggle kernels list --mine --page 1 --page-size 100 --sort-by dateRun --csv
```

The implementation increments `--page` while rows continue to fill the page. Kaggle's list endpoint reports each kernel's latest run, not an immutable list of every execution event.

## 3. Discovery checkpoint

Private runtime checkpoint:

```text
~/.kaggle_fleet/external_discovery.json
```

The per-account map stores the last observed run timestamp for each kernel reference. Candidate runs that may belong to an active Fleet submission are held separately in `pending_internal_runs` until the internal job reaches a terminal state; they are not imported or checkpointed prematurely. The offline-sync update also stores:

```text
_last_successful_scan_at
```

This watermark is advanced only after a successful account listing/processing pass. Accounts with an empty kernel list still receive a watermark after a successful scan.

## 4. Offline catch-up behavior

On a later scan, if a kernel reference was not present in the prior account checkpoint and its latest run timestamp is after the previous successful-scan watermark (with the internal-run match tolerance), KaggleFleet imports it as a recovery candidate. This catch-up path is not limited to the 12-hour first-install bootstrap window, so a laptop that remained off for more than 12 hours can still recover newly observed kernels, subject to Kaggle's available latest-run data.

### Legacy checkpoint migration

For a checkpoint that predates watermarks, the scanner derives a conservative prior-scan lower bound from the newest valid `lastRunTime` already persisted for that account. After a successful scan, it writes the new watermark. This is a migration heuristic based on the old checkpoint contents, not an exact timestamp of the previous machine scan.

### First-install bootstrap

When an account has no previous checkpoint, KaggleFleet avoids importing all historical kernels:

- only recent runs inside the 12-hour bootstrap window are considered;
- Kaggle status must resolve to a recognized active or terminal status before import;
- at most 25 status checks per account are attempted per scan;
- pending candidates are persisted and retried on later scans;
- candidates are not discarded solely because the host stayed offline or the status endpoint remained temporarily unavailable beyond 12 hours;
- deferred and temporarily unresolved candidates are rotated so repeated failures do not starve later candidates.

## 5. Import and lifecycle behavior

The external importer creates a stable job ID derived from the account ID, kernel reference and normalized run timestamp. Repeated scans of the same latest run do not create duplicate records.

- Initial notification: `EXTERNAL_RUN_DETECTED`.
- Later observed transitions: `KAGGLE_QUEUED`, `RUNNING`, `COMPLETE`, `ERROR`, `CANCELLED` as applicable.
- External runs do not emit `PUSHED`, because KaggleFleet did not perform the push.
- The worker reconciles external jobs even before `started_at` is known.
- Imported jobs are visible through the existing `/api/runs` endpoint and Dashboard run history.
- When an account-scoped read-only MCP client is available, the importer reads `enable_gpu`, `enable_tpu` and `machine_shape` from that account's canonical notebook metadata. Before using those fields, it also requires the metadata `last_run_time` to match the CLI discovery row (within two seconds for timestamp precision). A stale metadata response, a missing timestamp or an owner/slug mismatch leaves the accelerator as `Unknown`; discovery does not infer CPU/GPU from the notebook title.
- `kfleet serve --mcp-account USERNAME` provides this metadata client only for the selected account. `kfleet serve --mcp-account all` attempts to initialize separate MCP clients for every configured account with an existing per-account token in GNOME Keyring. Accounts without a working MCP token remain CLI-only and their external accelerator metadata remains `Unknown`.
- On startup, the CLI prints which accounts lack MCP metadata access. Run `kf mcp-login` for those accounts and use `kfleet serve --mcp-account all` to initialize account-scoped connections. Tokens are read from GNOME Keyring; they are not printed or placed in the service command line.
- An active external `Unknown` run is tracked in `active_unknown_hardware_jobs`, separately from confirmed GPU/TPU sessions. It is not added to `active_accelerator_jobs` and is not counted as GPU/TPU quota hours unless accelerator use was positively identified. GPU/TPU preflight emits `accelerator_hardware_unknown` as a warning instead of hard-blocking solely on unknown records; auto-routing prefers accounts with fewer unknown-hardware runs. This avoids false `account_busy` errors when a CLI-only account is running CPU notebooks. It also means an unknown run could in fact use an accelerator and Kaggle may reject a new run at submission time. Verify those runs in Kaggle or connect per-account MCP metadata before relying on available capacity. Never rewrite `Unknown` as CPU without authoritative metadata.

## 6. Notification delivery recovery

Lifecycle notifications use the durable notification outbox implemented in `KaggleRunner` and `StorageEngine`.

- Outbox file: `~/.kaggle_fleet/notification_outbox.json`.
- Each event is persisted before send attempts.
- Event identity is derived from the job ID and event type.
- Failed channel state and attempt count are stored for later retries.
- A notification lock serializes delivery attempts for one event across processes.
- The worker retries pending events before scanning and reconciling more jobs, up to 200 entries per tick.
- Successfully delivered channels are not needlessly repeated when another channel is still failing.
- After successful delivery, the event is recorded in the job's `notification_events` list and removed from the outbox.

The delivery model is at-least-once oriented, not exactly-once. A duplicate can occur if the remote service accepted the message but its response was lost before the local outbox receipt was committed.

## 7. External monitoring and output safeguards

External jobs do not have a KaggleFleet push acknowledgement and therefore use the account-isolated Kaggle CLI status/log/output path rather than the internal MCP exact-version path.

- Status, logs, output listing and individual ZIP operations verify `lastRunTime` before and after requests.
- If a new run supersedes the requested run during an operation, the old record is marked uncertain and the response/download is discarded.
- Live logs use `kaggle kernels logs OWNER/SLUG --follow` with repeated latest-run identity checks during streaming.
- Automatic/bulk output downloads are disabled for external jobs.
- Individual output ZIPs are available only while that external run remains the latest run for the kernel.
- Stop/delete is refused for external runs because the existing Kaggle CLI stop path is destructive to the kernel and its history. The owner stops the external run on Kaggle.com.

## 8. Limits and interpretation

1. Kaggle exposes the latest run timestamp per kernel, not a complete run-event history. Multiple external launches of the same kernel between two scans may collapse to the latest one.
2. The listing scanner is bounded to 1000 pages of up to 100 rows per page. This is a defensive ceiling, not unlimited history coverage.
3. First-install bootstrap intentionally imports only recent history; the 12-hour window applies to first-seen legacy history, not to the post-watermark catch-up path.
4. Kaggle's owned-kernel listing reports the latest run timestamp but does not identify the launcher or provide an immutable execution ID. Fleet correlation therefore uses the complete push-to-terminal-observation interval, not only a five-minute comparison against push/submit/start timestamps. If a candidate timestamp falls after an internal push while that job is still active, discovery defers it and retries after the job reaches a terminal state. A later timestamp beyond the internal job's terminal boundary is imported as a new external execution, including a rerun of the same Kaggle version. Exact attribution is still impossible when independent and internal executions overlap before Fleet can observe a terminal boundary.
5. External run history remains visible after supersession, but latest-run-only logs and outputs are refused for the old record.
6. Offline recovery depends on Kaggle still exposing the kernel in its owned-kernel listing and the latest timestamp/status being queryable after the host returns.

## 9. Local validation recorded on 2026-12-03

| Check | Result |
|---|---:|
| Focused external/worker/notification/Telegram integration group | **176 passed** |
| Full suite after offline-sync patch | **605 passed, 27 subtests passed** |
| Notification regression group after Ruff correction | **95 passed** |
| Python `compileall` | Passed |
| `ruff check src tests` | All checks passed |
| `git diff --check` | Passed |

The 605-test full suite was run before the later Telegram polling-diagnostics and send-retry patches. Those later changes were covered by separate Telegram-focused test runs (25 passed and 60 passed respectively); the full suite was not rerun after those last Telegram-only changes in this record.

## 10. E11 lifecycle and accelerator correction candidate (2026-12-08)

The 2026-12-08 candidate extends correlation from a narrow five-minute point match
across the full internal push-to-terminal-observation interval. If Kaggle reports a
possible start while the corresponding Fleet job is still active, the timestamp is
stored in `pending_internal_runs` and retried after the job reaches a terminal state.
This avoids importing a delayed internal start as external while preserving later
same-version Kaggle.com reruns after the internal completion boundary.

External hardware fields are populated from `get_notebook_info` through the
account-scoped MCP client already constructed for that Fleet account. The metadata
call is made only when importing a new external record. Missing or mismatched
metadata leaves the accelerator as `Unknown`.

Validation in the isolated copy of the uploaded source archive:

| Check | Result |
|---|---:|
| All non-browser test modules | **727 passed, 35 subtests passed** |
| Browser E2E | Not run in this review environment; Playwright loopback access is restricted |
| Python `compileall` | Passed |
| Dashboard JavaScript syntax (`node --check`) | Passed |
| Patch apply-check and application to a pristine copy | Passed |
| Ruff | Not run; Ruff is not installed in this review environment |

The uploaded source archive does not contain `.git` metadata. The patch was
validated by applying it to a pristine copy of the same archive; the user's local
worktree still needs `git apply --check`, `ruff check src tests`, and Browser E2E
validation before deployment or release.
