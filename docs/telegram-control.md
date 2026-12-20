# Telegram Control Center and Private Dashboard Access

**Updated:** 2026-12-03
**Implementation:** `src/kaggle_fleet/telegram_control.py`, `notifications.py`, `kaggle_runner.py`, `worker.py`

## 1. Overview

KaggleFleet supports two Telegram directions:

1. Outgoing lifecycle notifications via the existing `Notifier.send()` path.
2. Incoming private commands and inline-button callbacks via a background long-polling receiver started by `kfleet serve`.

The Telegram receiver and run worker are separate threads owned by the same `kfleet serve` process. The receiver is read-only; it is not a remote job-control shell.

No Telegram SDK is required; the integration uses the Python standard-library HTTP client.

## 2. Initial setup

Configure the bot with its existing private one-to-one chat ID:

```bash
kfleet notify telegram --chat-id YOUR_PRIVATE_TELEGRAM_CHAT_ID
kfleet notify test
```

Open the bot's private chat and send `/start`. This private chat remains the only authorized Control Center destination. In a private chat, the chat ID and sender ID match.

To send lifecycle notifications to a group without moving Control Center into that group, add the bot to the group and send `/groupid@YOUR_BOT_USERNAME`. The bot replies with that group's chat ID. Configure it as the outgoing destination:

```bash
kfleet notify telegram-target --chat-id YOUR_GROUP_CHAT_ID
kfleet notify test
```

The notification destination is stored separately from the private control chat. To send notifications to the private chat again, run `kfleet notify telegram-target --clear`. Older configurations without a separate notification destination continue to send notifications to the existing private chat.

Only `/groupid` is handled in groups. Group commands, callbacks and other senders are not authorized to use Control Center. If a webhook is already configured for the bot, the receiver checks `getWebhookInfo` and does not delete or replace the webhook. Long polling will not start until the deployment that owns the webhook removes or migrates it.

## 3. Commands and menu

Use `/start` or `/menu` for the inline-button menu. Commands are registered using Telegram `setMyCommands`.

| Command | Function |
|---|---|
| `/start`, `/menu` | Open the menu |
| `/help` | Show help and safety boundaries |
| `/status` | Service/worker heartbeat and job counts |
| `/runs` | Recent internal and external runs |
| `/quota` | Select an account and read actual Kaggle GPU/TPU quota |
| `/accounts` | Linked account status and quota shortcuts |
| `/logs JOB_ID` | Fetch a bounded log snapshot |
| `/outputs JOB_ID` | List output names/sizes for a completed run |
| `/dashboard` | Open the configured HTTPS Dashboard URL |

Job notifications can include Status and Logs callback buttons, an Outputs button for completed/downloaded jobs, a valid Kaggle notebook URL, and—when configured—a Dashboard HTTPS URL button.

## 4. Authentication and privacy

- Only the configured private chat is authorized for Control Center. Both Telegram `chat.id` and `from.id` must match the configured private chat ID.
- Groups may invoke only `/groupid` to discover their own chat ID for notification setup. Other group commands, callbacks and data requests are ignored.
- Outgoing lifecycle notifications may target a separate group chat ID; this does not grant that group access to private Control Center data.
- The bot is read-only: it cannot push notebooks, stop/delete kernels, switch accounts, enable/disable members, edit credentials or change settings.
- `/quota` uses the existing `AccountManager.get_actual_quota` path and its five-minute cache. It does not substitute local GPU-hour estimates for Kaggle's actual quota.
- `/logs` is bounded and snapshot-only. Live logs remain in the Dashboard.
- `/outputs` lists output files; exact-version ZIP download remains in the Dashboard.
- `telegram-control.json` persists the update offset and a SHA-256 token fingerprint, not the token itself. Runtime state and lock files are created in the private state directory.
- One process lock per state directory prevents concurrent pollers from consuming the same bot updates.
- If the Telegram channel is removed/reconfigured through Dashboard settings, the receiver follows the current notifier and stops polling with the old token.

## 5. Polling diagnostics and reconnection policy

The polling diagnostics update improves observability without logging token-bearing request URLs.

- HTTP failures include a safe HTTP status and, when available, Telegram's description.
- Network failures include the API method and safe exception/OS details such as exception type and `errno`.
- The bot token is redacted from diagnostic text.
- Retry starts at 3 seconds and doubles after failures, capped at 60 seconds (`3, 6, 12, 24, 48, 60`). A successful polling request resets the delay to 3 seconds.
- A transient update-handling failure is logged without terminating the polling thread.

If logs show HTTP 409 for `getUpdates`, check whether another process or webhook consumer is polling the same bot. Do not start another KaggleFleet service instance against the same state directory. If logs show `ConnectionResetError`, DNS or TLS errors, check the network path; retries can recover transient failures but cannot repair a persistent upstream/network block.

## 6. Outgoing Telegram send retry

The outgoing `sendMessage` path uses bounded retry for transient failures:

- Retryable HTTP codes: `408`, `425`, `429`, `500`, `502`, `503`, `504`.
- Connection-level `URLError` and `OSError` failures are retried.
- Delays are 1 and 2 seconds, giving at most three attempts in one send call.
- Authentication/configuration failures such as HTTP 401 are not retried.
- Error details are sanitized so the bot token is not exposed through the token-bearing API URL.

This local retry is intentionally bounded. The durable notification outbox is responsible for subsequent recovery if all three attempts fail.

## 7. Durable notification outbox

The run lifecycle notification pipeline persists events to:

```text
~/.kaggle_fleet/notification_outbox.json
```

An event is stored before delivery, keyed by job ID and event type. The record tracks the payload, attempts and failed channels. When only one channel fails, retry targets that channel instead of repeatedly sending to channels that already succeeded.

The worker calls `retry_pending_notifications()` at the beginning of each tick, before external discovery and status reconciliation, with a maximum batch size of 200 events per tick. Successfully delivered events are added to the job's `notification_events` receipt list and removed from the outbox.

The outbox improves recovery across temporary outages and service restarts but does not provide exactly-once delivery. If Telegram accepts a message and the response is lost before local success is persisted, a retry can produce a duplicate.

## 8. Private Dashboard button through Tailscale

KaggleFleet only sends a Dashboard URL to Telegram when `KAGGLE_FLEET_DASHBOARD_URL` contains a valid HTTPS URL. `localhost` and `127.0.0.1` must not be used for a phone link.

The deployed private endpoint is:

```text
https://kfleet-hub.tailc984e4.ts.net/
```

Tailscale topology:

- Ubuntu 24.04.5 LTS laptop, Tailscale hostname `kfleet-hub`.
- iPhone Tailscale device `iphone-13`.
- Both devices are members of the same Tailnet.
- Tailscale MagicDNS and HTTPS Certificates are enabled.
- Tailscale Serve proxies the HTTPS endpoint to `http://127.0.0.1:8080` and reports `tailnet only`.
- This is Tailscale Serve, not Funnel; it is not intended to expose the Dashboard to arbitrary public Internet clients.

The laptop must remain powered on, online and running both `tailscaled` and `kagglefleet.service` for the phone to reach the Dashboard. The phone can use Wi-Fi or cellular data, provided Tailscale is connected.

Serve configuration used on the laptop:

```bash
sudo tailscale serve --bg http://127.0.0.1:8080
sudo tailscale serve status
```

### Host-header allow-list

The first mobile attempt loaded the page shell but the Dashboard displayed `Server unreachable`. The API was rejecting the Tailscale hostname with:

```text
403 Forbidden: unexpected Host header
```

The service now starts with the existing CLI option:

```text
--allow-host kfleet-hub.tailc984e4.ts.net
```

After restart, the local API probe with the Tailscale Host header returned HTTP 200:

```bash
curl -sS -i \
  -H 'Host: kfleet-hub.tailc984e4.ts.net' \
  http://127.0.0.1:8080/api/status
```

### systemd Dashboard URL configuration

The systemd user service uses a separate drop-in:

```text
~/.config/systemd/user/kagglefleet.service.d/zzz-kagglefleet-tailscale.conf
```

Relevant non-secret settings:

```ini
[Service]
Environment="KAGGLE_FLEET_DASHBOARD_URL=https://kfleet-hub.tailc984e4.ts.net"
ExecStart=
ExecStart=/home/tiendat/anaconda3/bin/python -u -c "from kaggle_fleet.cli import main; raise SystemExit(main(['serve', '--mcp-account', '<EXISTING_MCP_ACCOUNT>', '--allow-host', 'kfleet-hub.tailc984e4.ts.net']))"
```

Preserve the existing MCP account option and the other systemd drop-ins (keyring, worker and audit-source configuration) when maintaining the service. Do not copy secrets into Markdown or commit them to source control.

### Dashboard troubleshooting

| Symptom | Check |
|---|---|
| Telegram notification has no Dashboard button | Confirm the systemd process environment contains `KAGGLE_FLEET_DASHBOARD_URL` and it is HTTPS |
| Dashboard opens but says `Server unreachable` | Confirm `--allow-host kfleet-hub.tailc984e4.ts.net` is active and the `/api/status` Host-header probe returns HTTP 200 |
| iPhone cannot connect | Check iPhone Tailscale is connected, laptop is online, Serve status is active and the local Dashboard returns HTTP 200 |
| Dashboard is offline when laptop is off | Expected: Serve proxies to a local service, so the laptop and KaggleFleet must be running |

## 9. Useful operational checks

```bash
# Telegram receiver and worker are threads inside the same service process
systemctl --user is-active kagglefleet.service
systemctl --user show --no-pager kagglefleet.service -p MainPID -p ExecStart

# Tailnet device list and private Serve mapping
tailscale status
sudo tailscale serve status

# Check local Dashboard API through its approved Tailscale Host header
curl -sS -i \
  -H 'Host: kfleet-hub.tailc984e4.ts.net' \
  http://127.0.0.1:8080/api/status | head -n 15
```

A service restart reloads the Telegram receiver, worker and Dashboard URL environment. Before restarting, check for active or queued runs. Do not start a second worker for the same state directory.

## 10. Validation recorded on 2026-12-03

| Check | Result |
|---|---:|
| Telegram Control Center + transport diagnostics | **25 passed** |
| Telegram send retry + transport diagnostics + control + phase1 notification tests | **60 passed** |
| Ruff on Telegram-touched source/tests | Passed |
| `git diff --check` after Telegram patches | Passed |
| Real `kfleet notify test` | Telegram **OK**, webhook **OK** |
| Telegram runtime | User-confirmed stable after service restart |
| Dashboard host allow-list probe | HTTP **200** |
| Service environment Dashboard URL | Configured |

The full 605-test suite was run after the offline-sync patch but before the later Telegram diagnostics/send-retry patches. The 25- and 60-test runs are focused regressions, not additional full-suite runs.

## 11. Relevant files

- `src/kaggle_fleet/telegram_control.py`
- `src/kaggle_fleet/notifications.py`
- `src/kaggle_fleet/kaggle_runner.py`
- `src/kaggle_fleet/worker.py`
- `src/kaggle_fleet/storage.py`
- `tests/test_telegram_control.py`
- `tests/test_telegram_transport_diagnostics.py`
- `tests/test_telegram_send_retry.py`
- `docs/external-run-discovery.md`
