# KaggleFleet — Project Handoff and Deployment Status

**Updated:** 2026-12-03 (Asia/Ho_Chi_Minh)
**Repository:** `~/Agents_NCKH/KaggleFleet-main-audit`
**Branch recorded during this work:** `feat/experiment-controller-main-audit`
**Application version reported by Dashboard API:** `0.5.0`
**Original audit base recorded in earlier handoff:** `8b6cbd32855f65fb1eedef899bb3cfa40fa0fd7d` (`chore: prepare release v0.5.0`)

> The base commit above is historical context, not a claim about the current `HEAD`. The current commit hash was not re-read during this documentation update. The working tree contains accumulated modified and untracked project files. No commit, push, merge, reset, or cleanup is recorded as part of this work.

## 1. Executive summary

KaggleFleet is deployed from the audit source tree as a user-level systemd service. The deployed configuration includes the embedded worker, the read-only MCP account integration, external Kaggle run discovery, Telegram notifications and private Telegram control, durable notification recovery, and a private Tailscale HTTPS entry point for the Dashboard.

| Area | Current status | Evidence recorded during this work |
|---|---|---|
| KaggleFleet Dashboard | Running | Local Dashboard returned HTTP 200 |
| systemd service | Active | Latest observed main PID: `115285` |
| Audit source selection | Configured | Service drop-in sets `PYTHONPATH` to the audit repository's `src` directory |
| Embedded worker | Enabled in `kfleet serve` | Worker was observed running with zero errors before the last Tailscale configuration restart |
| External discovery checkpoint | Migrated | 8/8 account entries had successful-scan watermarks; 276 kernel refs; 0 pending bootstrap items |
| Offline catch-up | Implemented and tested | New kernels discovered since the previous successful per-account scan are imported on recovery |
| Notification outbox | Implemented and tested | Durable `notification_outbox.json` retry path integrated into worker ticks |
| Telegram outgoing notifications | Verified | User ran `kfleet notify test` and confirmed Telegram displayed `OK`; webhook also returned `OK` |
| Telegram control receiver | User-confirmed stable | User reported the bot was stable after the polling and send-retry patches were deployed |
| Tailscale devices | Connected | Laptop `kfleet-hub` and iPhone `iphone-13` appeared in the same Tailnet |
| Tailscale Serve | Configured | Serve status reported `tailnet only`, proxying HTTPS to `http://127.0.0.1:8080` |
| Host-header validation | Fixed | API request with the Tailscale Host header changed from HTTP 403 to HTTP 200 |
| Dashboard URL in service | Configured | Main process environment contained `KAGGLE_FLEET_DASHBOARD_URL=https://kfleet-hub.tailc984e4.ts.net` |

The final service configuration was reloaded and restarted after adding the Tailscale hostname allow-list. The latest reported process was PID `115285`, started at `2026-12-03 23:36:45 +07:00`.

## 2. Product scope and operating principles

The implementation preserves these boundaries:

1. Internal notebook submission and queue dispatch remain Kaggle CLI-based.
2. The optional MCP integration is read-only and is bound to an explicitly selected Kaggle account. It is used for supported monitoring and exact-version output operations, not for notebook submission or destructive operations.
3. Runs launched directly on Kaggle.com can be discovered for enabled, valid accounts already linked to KaggleFleet.
4. Internal and external jobs share the Dashboard history but retain explicit run-origin metadata.
5. Account isolation is preserved for status, logs and output access.
6. Kaggle's actual GPU/TPU quota remains distinct from locally estimated GPU-hour totals.
7. Telegram controls are intentionally read-only. Submission, stop/delete, account switching, credential edits and settings mutation are not exposed as Telegram commands.
8. The Dashboard is reachable remotely through Tailscale Serve within the Tailnet; it is not published through Tailscale Funnel.

## 3. Core implementation

### 3.1 Internal runs, worker and queue

- The service runs `kfleet serve` with the embedded background worker enabled.
- The worker performs periodic reconciliation, queue dispatch, optional output handling and watchdog work.
- The worker writes heartbeat state to `~/.kaggle_fleet/worker.json`.
- A process lock protects the state directory from a second worker. Do not start a separate worker while the embedded service worker is active.
- The queue state file is `~/.kaggle_fleet/queue.json`; the file was absent during the most recent pre-restart check, and the recent nine-job listing contained only terminal states (`COMPLETE`, `CANCELLED`, `ERROR`).

### 3.2 Read-only Kaggle MCP integration

- MCP mode is opt-in through `kfleet serve --mcp-account <ACCOUNT_ID_OR_USERNAME>`.
- The MCP bearer token is held in memory by the server process and is not intended to be written to the project repository or account database.
- MCP calls use the captured runtime tool schema and account binding; monitoring/output access is guarded by an exact remote version proven by the internal push acknowledgement (`push_ack`).
- Internal submission remains CLI-based. Do not document MCP as a notebook push or Save & Run All transport.
- The service's existing selected account configuration was preserved when adding `--allow-host` to the command line.

### 3.3 External Kaggle run discovery

`src/kaggle_fleet/external_runs.py` is enabled by the embedded worker. It queries valid, enabled linked accounts through each account's isolated Kaggle CLI credential context.

- Default scan interval: 120 seconds.
- Kaggle CLI listing is paginated with a page size up to 100 and a defensive maximum of 1000 pages. Repeated-page detection protects against a broken pagination response.
- A run identity combines account ID, kernel reference and normalized `lastRunTime`.
- `JobRecord.run_origin` distinguishes KaggleFleet-launched jobs from direct Kaggle.com runs; external records also carry `external_run_key`.
- Discovery state is stored in `~/.kaggle_fleet/external_discovery.json`.
- The Dashboard `/api/runs` history includes imported external jobs and labels them as external.
- External jobs emit `EXTERNAL_RUN_DETECTED` and subsequently use observed lifecycle events; they do not emit a false `PUSHED` event.

### 3.4 Offline catch-up and checkpoint migration

The offline-sync update adds a successful-scan watermark per account (`_last_successful_scan_at`). This allows a later scan to distinguish kernels that appeared after the last successful scan from old history.

- When a kernel is first seen after a previous successful account scan and its run timestamp falls after the prior-scan lower bound (with the internal-run matching tolerance), it is imported as a catch-up candidate even if the laptop was offline for more than 12 hours.
- Existing legacy checkpoints without a watermark are migrated using the newest valid run timestamp already stored for that account as a conservative baseline.
- First-install bootstrap remains bounded to recent history (12 hours) to avoid importing the account's entire old kernel inventory.
- At most 25 bootstrap status checks per account are made per scan. Candidates that cannot be checked are retained and rotated so repeatedly failing early candidates do not starve later candidates.
- A successful account scan writes its watermark even when the account currently has no kernels.
- The user verified the migration on the live state directory: all 8 account entries had watermarks after restart, 276 kernel refs were recorded, and `pending_bootstrap` was 0.

This improves recovery of external work done while the laptop is off; it is not a full immutable event-history API from Kaggle. See `external-run-discovery.md` for identity, recovery and known limits.

### 3.5 Monitoring, logs and outputs

- Internal jobs retain their existing MCP/CLI routing and exact-version safeguards.
- External jobs use the linked account's isolated Kaggle CLI path because they do not have a KaggleFleet `push_ack` version.
- External status, logs, output listing and individual ZIP operations verify that Kaggle's latest `lastRunTime` still identifies the requested external run before and after the operation.
- If a newer run supersedes the target during a request, the old record is marked uncertain and the potentially misattributed response/download is discarded.
- External live logs use `kaggle kernels logs OWNER/SLUG --follow` with repeated latest-run identity checks during the stream.
- Automatic/bulk output downloads and destructive stop/delete are disabled for external records. Individual ZIP downloads are only available while the external run remains the latest run for that kernel.

## 4. Notification reliability

### 4.1 Durable notification outbox

The offline-sync patch adds a durable outbox in `~/.kaggle_fleet/notification_outbox.json`.

- A per-job event key is derived from the job ID and event type.
- The event is written to the outbox before attempting delivery.
- The outbox stores event data, attempt count and failed-channel state.
- On retry, channels that already succeeded are not needlessly sent the same notification again; retry is restricted to the failed channels.
- A process-wide notification lock serializes delivery attempts for a given event.
- `FleetWorker.tick()` retries pending outbox events before external discovery and job reconciliation, with a bounded batch size of 200 per tick.
- A successfully delivered event is recorded in the job's `notification_events` and removed from the outbox.

The outbox provides durable, at-least-once-style recovery, not a mathematical exactly-once guarantee. If Telegram accepted a message but the client lost the response before recording success locally, a later retry can produce a duplicate message.

### 4.2 Telegram Control Center

The receiver runs as a background thread inside `kfleet serve`, separately from the worker but owned by the same service process. See `telegram-control.md` for the complete command reference.

Supported commands:

| Command | Function |
|---|---|
| `/start`, `/menu` | Open the inline-button menu |
| `/help` | Show command help and safety limits |
| `/status` | Service/worker heartbeat and job counts |
| `/runs` | Recent internal and external runs |
| `/quota` | Select an account and read its actual Kaggle GPU/TPU quota |
| `/accounts` | Linked account status and quota shortcuts |
| `/logs JOB_ID` | Bounded log snapshot |
| `/outputs JOB_ID` | List output files for a completed run |
| `/dashboard` | Open the configured HTTPS Dashboard URL |

Security boundaries:

- Only the configured one-to-one private chat is authorized. The configured chat ID and sender ID must match; groups, channels and other users are ignored.
- The bot is read-only. It cannot push notebooks, stop/delete kernels, switch accounts, change credentials or edit settings.
- `/logs` is bounded and snapshot-only; the Dashboard remains the place for live logs.
- `/outputs` lists files only; exact-version ZIP download remains in the Dashboard.
- Tokens are not included in messages or logs. The offset checkpoint stores a SHA-256 token fingerprint, not the token.
- One poller lock per state directory prevents concurrent consumers. If a webhook is already configured, KaggleFleet does not delete/replace it or begin long polling.

### 4.3 Telegram transport diagnostics and retry

Two follow-up changes were applied and locally tested:

- Incoming polling diagnostics identify the Telegram method and safe HTTP/network cause. HTTP status and Telegram error description are captured without exposing the token-bearing request URL. Network diagnostics can include exception type and OS error number.
- Polling retry uses exponential backoff beginning at 3 seconds and capped at 60 seconds; a successful request resets the delay to 3 seconds.
- Outgoing `sendMessage` retries transient transport errors and selected temporary HTTP codes (`408`, `425`, `429`, `500`, `502`, `503`, `504`) with delays of 1 and 2 seconds (three total attempts). Non-retryable errors such as HTTP 401 are not retried.
- The durable outbox remains responsible for later retries after the bounded send retry gives up.
- The user ran the real `kfleet notify test` command against the audit source and confirmed Telegram returned `OK`; webhook also returned `OK`.
- After the service restart, the user confirmed the Telegram bot was stable.

## 5. Private Dashboard access through Tailscale

### 5.1 Topology

The laptop runs the Dashboard locally on `127.0.0.1:8080`. Tailscale Serve publishes an HTTPS endpoint inside the Tailnet and proxies it back to that local service. The iPhone joins the same Tailnet and can use a different Internet connection (for example, 4G/5G) from the laptop.

Current endpoint:

```text
https://kfleet-hub.tailc984e4.ts.net/
```

Current Serve mapping:

```text
https://kfleet-hub.tailc984e4.ts.net (tailnet only)
  / -> http://127.0.0.1:8080
```

This is Tailscale Serve, not Funnel. The endpoint is intended to be reachable by authorized Tailnet devices, not by arbitrary public Internet clients. The laptop must remain powered on, connected to the Internet, with `tailscaled`, Tailscale Serve and `kagglefleet.service` running.

### 5.2 Host-header protection

The first phone test loaded the Dashboard shell but its API requests failed with `403 Forbidden: unexpected Host header`. The app already supported `kfleet serve --allow-host`; the deployed service command now includes:

```text
--allow-host kfleet-hub.tailc984e4.ts.net
```

After restart, the following request returned HTTP 200:

```bash
curl -sS -i \
  -H 'Host: kfleet-hub.tailc984e4.ts.net' \
  http://127.0.0.1:8080/api/status
```

### 5.3 systemd configuration

The service has a separate drop-in:

`~/.config/systemd/user/kagglefleet.service.d/zzz-kagglefleet-tailscale.conf`

It adds the Dashboard URL and allow-list entry while preserving the existing keyring, worker and audit-source drop-ins. The relevant non-secret settings are:

```ini
[Service]
Environment="KAGGLE_FLEET_DASHBOARD_URL=https://kfleet-hub.tailc984e4.ts.net"
ExecStart=
ExecStart=/home/tiendat/anaconda3/bin/python -u -c "from kaggle_fleet.cli import main; raise SystemExit(main(['serve', '--mcp-account', '<EXISTING_MCP_ACCOUNT>', '--allow-host', 'kfleet-hub.tailc984e4.ts.net']))"
```

The actual existing MCP account argument was preserved in the user's service drop-in. Do not replace it with a different account when maintaining the unit. The environment variable is required by Telegram to construct the Dashboard URL button.

Serve was configured with:

```bash
sudo tailscale serve --bg http://127.0.0.1:8080
sudo tailscale serve status
```

The local `tailscale serve` command initially returned `Access denied: serve config denied`; using `sudo` succeeded. If changing Serve permissions later, review Tailscale's operator permission model rather than broadening access unnecessarily.

### 5.4 TLS and public naming note

MagicDNS and HTTPS Certificates were enabled in the Tailscale Admin DNS settings. Tailscale HTTPS certificates can make device/Tailnet names visible in Certificate Transparency records. The machine was renamed to the neutral hostname `kfleet-hub` before enabling the HTTPS endpoint. Do not put personal names, usernames, email addresses or project secrets in publicly logged DNS labels.

## 6. Deployment and operational configuration

- User-level service: `kagglefleet.service`.
- Unit file: `~/.config/systemd/user/kagglefleet.service`.
- Source path: `~/Agents_NCKH/KaggleFleet-main-audit/src` through the audit-source drop-in.
- Python interpreter: `/home/tiendat/anaconda3/bin/python`.
- CLI entry point: `/home/tiendat/anaconda3/bin/kfleet` (the user's `~/.local/bin/kfleet` was an older v0.1.2 executable; prefer the Anaconda v0.2.0 executable for this service environment).
- Service command preserves `--mcp-account` and adds `--allow-host` for the Tailscale hostname.
- `KAGGLE_FLEET_DASHBOARD_URL` is set in the service environment, not in source code.
- The current service's most recent observed `MainPID` was `115285` and systemd reported it active after the Tailscale-host configuration restart.

Read-only operational checks:

```bash
systemctl --user is-active kagglefleet.service
systemctl --user show --no-pager kagglefleet.service \\
  -p MainPID -p ActiveEnterTimestamp -p ExecStart -p DropInPaths

sudo tailscale serve status
tailscale status

curl -sS -i \\
  -H 'Host: kfleet-hub.tailc984e4.ts.net' \\
  http://127.0.0.1:8080/api/status | head -n 15
```

Before any planned restart, inspect recent job states and the queue state. Do not restart the service while a run is in a critical transition or a queued dispatch is in progress. Do not launch a second worker against the same state directory.

## 7. Validation record

The following results were reported by the user on the local audit repository. Test counts belong to different checkpoints and must not be summed as if they were one full-suite run.

| Checkpoint | Command/scope | Result |
|---|---|---:|
| Offline-sync integration | `test_external_runs.py`, `test_phase1.py`, `test_phase2.py`, `test_phase5.py`, `test_m22_monitor_outputs.py`, `test_telegram_control.py` | **176 passed** |
| Full suite after offline-sync patch | `PYTHONPATH="$PWD/src" pytest -q` | **605 passed, 27 subtests passed** |
| Full Ruff after UP012 correction | `ruff check src tests` | **All checks passed** |
| Notification regression group after UP012 correction | `test_phase1.py`, `test_phase2.py`, `test_phase5.py` | **95 passed** |
| Python compile after offline-sync patch | `python -m compileall -q src tests` | Passed |
| Git whitespace check after offline-sync patch | `git diff --check` | Passed |
| Telegram polling diagnostics patch | `test_telegram_control.py` + `test_telegram_transport_diagnostics.py` | **25 passed** |
| Telegram send-retry patch | send-retry, transport diagnostics, control and phase1 tests | **60 passed** |
| Ruff for final Telegram-touched files | `ruff check notifications.py telegram_control.py` and new test files | **All checks passed** |
| Git whitespace check after Telegram changes | `git diff --check` | Passed |
| Real notification test | `kfleet notify test` using audit `PYTHONPATH` and Anaconda `kfleet` | **Telegram OK; webhook OK** |
| Tailscale Host allow-list acceptance | Local API request with `Host: kfleet-hub.tailc984e4.ts.net` | **HTTP 200** |
| Dashboard URL environment | Inspect service process environment | **Configured** |

Important validation scope note: the 605-test full suite was run after the offline-sync patch but before the two later Telegram transport/send-retry patches. The later Telegram changes were validated by the separate 25-test and 60-test focused runs; a fresh complete 605+ full-suite run after those final Telegram patches was not reported in this work. Do not represent the 60 focused tests as a second complete-suite run.

## 8. Known limits and failure semantics

1. Kaggle's kernel listing provides the latest run timestamp per kernel, not a complete immutable event stream. Multiple external launches of the same kernel between two scans can collapse to the latest observed run.
2. Discovery is paginated, with a defensive maximum of 1000 pages at up to 100 rows per page. This is a safety bound, not a promise that Kaggle will expose unlimited history.
3. First-install bootstrap is bounded to 12 hours and 25 status checks per account per scan. Pending candidates are retained across scans; old history is intentionally not bulk-imported on first use.
4. The five-minute correlation between a run timestamp and an internal submission/start is heuristic. Closely timed independent launches of the same kernel can be ambiguous.
5. External logs/outputs remain latest-run-only. If superseded, historical logs/outputs are refused rather than risking a wrong run's data.
6. External runs cannot be stopped/deleted through KaggleFleet. The owner must manage them on Kaggle.com.
7. Outbox and bounded HTTP retries improve delivery reliability but do not guarantee exactly-once delivery. Duplicate notification is possible if the remote service accepted a message but the acknowledgement was lost before the local receipt was persisted.
8. Telegram long polling is not started when the bot has an existing webhook. KaggleFleet deliberately does not delete a webhook owned by another deployment.
9. Tailscale Dashboard access requires both the laptop and phone to be online and authorized in the same Tailnet. If the laptop is off or its Dashboard service is stopped, the phone cannot reach the local Dashboard.
10. The Dashboard's Tailscale URL is private to the Tailnet; it is not a public website. Do not switch to Funnel or open the local Dashboard port to the public Internet unless a separate security review explicitly approves it.

## 9. Current completion state and next maintenance actions

The user marked the project complete after the Telegram reliability work and the Tailscale Dashboard setup. The server-side configuration was verified as active, the Host-header API check returned HTTP 200, the Telegram bot was reported stable, and the actual test-notification send succeeded.

No further source patch is required for the Tailscale Dashboard route: `--allow-host` and `KAGGLE_FLEET_DASHBOARD_URL` use existing application support. Future maintenance should focus on normal operation and monitoring:

- Keep Tailscale installed and enabled on the laptop; ensure iPhone Tailscale is connected when remote access is needed.
- Keep the systemd Dashboard service active while remote Dashboard use is required.
- Monitor worker heartbeat and discovery errors after longer offline intervals.
- Check `notification_outbox.json` only when investigating delayed/failed notifications; an absent file is normal when there are no pending events.
- Re-run the complete test suite and Ruff before future source changes.
- Preserve all current modified/untracked files. Do not use `git clean`, `git reset --hard`, or broad restore operations to tidy the repository.
- No commit, push or merge is included in this handoff.

## 10. Related documentation

- [Member setup guide (Windows via WSL 2 and Linux)](../README_SETUP.md)
- [Agent runbook for setting up a member server](AGENT_SERVER_SETUP.md)
- [External Kaggle run discovery](external-run-discovery.md)
- [Telegram Control Center](telegram-control.md)
- [Kaggle MCP integration](kaggle-mcp-integration.md)
- [REST API](rest-api.md)


## 2026-12-19 audit clarification — exact-version reconciliation

Operator status reconciliation is version-specific. When the operator verifies one exact numeric Kaggle version, Kaggle CLI status/log/output requests can continue to use that version selector even after a later version is pushed. A terminal observation for that exact version releases only its reservation; a non-terminal or uncertain observation continues to reserve one slot. The consumed confirmation remains single-use. A different active job for the same kernel no longer blocks reconciliation when that other job has its own distinct, acknowledged or operator-attested numeric version identity. An active job without a separate verified version remains a blocker. Stop/delete stays disabled for an older pinned version because Kaggle deletion removes the entire kernel, not one version.
