# Agent Runbook — Set Up a KaggleFleet Server on a Member's Machine

**Audience:** coding agents, terminal agents and AI agents asked to install or configure KaggleFleet for a team member who cannot complete the setup in `README_SETUP.md`.
**Target:** an authorized member's own Linux machine, or Ubuntu under WSL 2 on Windows.
**Primary goal:** install and validate a member-owned KaggleFleet instance without exposing credentials, destroying existing state, or disrupting active jobs.

This is an operational runbook, not permission to take over the member's Kaggle account. The member remains the owner of their Kaggle, GitHub, Telegram and Tailscale identities.

## 1. Agent operating rules

The agent must follow these rules throughout setup:

1. **Work in the member's authorized clone and OS account.** Do not deploy to another host or another member's account without explicit authorization.
2. **Inspect before changing.** Check the OS, repository path, Git status, Python, existing virtual environment, KaggleFleet processes, user service, state directory and port 8080.
3. **Preserve existing work.** Never run `git reset --hard`, `git clean`, broad `git restore`, or overwrite the working tree to make setup easier. Do not switch branches or change remotes unless specifically asked.
4. **Do not expose secrets.** Never ask the member to paste Kaggle API keys, OAuth refresh tokens, Telegram bot tokens, MCP bearer tokens, account JSON files or Tailscale auth keys into chat. Do not print credential files, process environments wholesale, or secret-bearing logs.
5. **Let the account owner authenticate.** Prefer `kfleet account login` in the member's interactive terminal so the member completes Kaggle's browser sign-in. If a browser flow is unavailable, use the documented `--no-browser` flow. The agent must not impersonate the member.
6. **Do not write secrets into Git or unit files.** Use KaggleFleet's credential handling and hidden prompts. For optional MCP, preserve only an existing approved keyring-based setup; do not invent a token provisioning procedure or put a bearer token in `ExecStart`.
7. **Do not expose the Dashboard publicly.** Keep the default bind at `127.0.0.1`. The server now refuses non-loopback binds unless `--allow-unauthenticated-expose` is explicitly supplied; that flag is only for an independently access-controlled private network and is not a login mechanism. For Tailscale remote access, proxy the loopback service with Tailscale Serve. Do not use public port forwarding or Tailscale Funnel. `--allow-host` is not authentication.
8. **Do not run two workers against one state directory.** `kfleet serve` starts an embedded worker by default. Do not also start `kfleet worker` unless the server is explicitly run with `--no-worker` and the separate worker plan is approved.
9. **Do not restart a live service blindly.** Inspect jobs and queue first. Ask the operator before restarting an existing server or changing its unit.
10. **Report evidence, not assumptions.** Distinguish installation success, account authentication success, local Dashboard success, Telegram success and remote-phone success. Never claim a step was verified without its check output.

## 2. Decide which installation mode applies

### Linux host

Use native Linux with a user-local virtual environment and, when requested, a `systemd --user` service.

### Windows host

The project relies on POSIX symlink-based account sandboxes and is not documented/tested as a native Windows PowerShell installation. Use **WSL 2 + Ubuntu 24.04**. Keep the clone, virtual environment, notebooks and outputs under the WSL Linux home (for example `/home/member/src/KaggleFleet`), not on `/mnt/c`.

For a continuously available team server, prefer a native Linux host or VM. WSL may stop when Windows shuts down, the distro is terminated, or the host sleeps.

## 3. Phase A — Read-only preflight

Run checks as the target member, not as root unless a specific package installation needs elevation.

### Linux / WSL shell

```bash
printf '\n===== OS =====\n'
cat /etc/os-release | grep -E '^(PRETTY_NAME|ID|VERSION_ID)='
printf '\n===== ARCH =====\n'
uname -m
printf '\n===== PYTHON =====\n'
python3 --version 2>&1 || true
printf '\n===== GIT =====\n'
git --version 2>&1 || true
printf '\n===== KAGGLEFLEET COMMAND =====\n'
type -a kfleet 2>&1 || true
printf '\n===== TAILSCALE =====\n'
command -v tailscale || true
printf '\n===== SERVICE =====\n'
systemctl --user is-active kagglefleet.service 2>/dev/null || true
systemctl --user show --no-pager kagglefleet.service \
  -p MainPID -p ExecStart -p FragmentPath -p DropInPaths 2>/dev/null || true
printf '\n===== DASHBOARD PORT =====\n'
ss -ltnp 2>/dev/null | grep ':8080' || true
printf '\n===== REPOSITORY =====\n'
pwd
git status --short --branch 2>/dev/null || true
```

If the target path is not a Git repository, do not initialize Git or overwrite it automatically. Confirm the requested destination first.

Inspect only state-file names/metadata initially. Do not `cat accounts.json`, credential JSON, notifications config or process environments. The default state path is `~/.kaggle_fleet`; it may contain active account credentials and operational state.

### Preflight decision points

- If an existing `kagglefleet.service` is active, treat it as a live deployment. Do not create a second service; inspect it and obtain approval before changing it.
- If port 8080 is occupied, identify the owning process before selecting another port. Do not kill it automatically.
- If the target repository contains modified or untracked files, preserve them. Do not pull, reset, clean or overwrite them.
- If a KaggleFleet state directory already exists, retain it. Do not replace it with an empty state directory or copy another member's state over it.

## 4. Phase B — Install prerequisites and create an isolated environment

### Ubuntu / Debian / Ubuntu under WSL 2

Ask before using `sudo` if the member has not already authorized package installation.

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip python3-dev build-essential xdg-utils ca-certificates
```

The package requires Python `>=3.11` and Kaggle CLI `>=2.2.5` for exact-version status, logs and output operations. Do not install Python dependencies into system Python with `sudo pip`.

### Clone only when no authorized clone exists

```bash
mkdir -p ~/src
cd ~/src
git clone https://github.com/totiendat5101103024/KaggleFleet.git
cd KaggleFleet
```

If the remote is private or the member uses a fork, stop and ask them to authenticate/configure repository access. Never ask them to paste a GitHub token into the agent chat.

### Create/install the environment

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development work or test execution:

```bash
python -m pip install -e '.[dev]'
```

If `.venv` already exists, inspect its interpreter and installed package before replacing it. Do not delete an existing environment as a shortcut.

Verify the executable resolves to this repository's environment:

```bash
command -v python
command -v kfleet
kfleet --version
kfleet --help
```

Expected command path: `<repo>/.venv/bin/kfleet`. If another older `kfleet` is earlier in `PATH`, use the explicit path `<repo>/.venv/bin/kfleet` in subsequent commands and document the conflict; do not uninstall the other version without approval.

Create the default folders only when absent:

```bash
mkdir -p notebooks outputs
```

Do not overwrite existing notebook/output data.

## 5. Phase C — Kaggle account onboarding

### Preferred browser sign-in

The member must run this interactively and complete the Kaggle authorization themselves:

```bash
<repo>/.venv/bin/kfleet account login --active
```

If browser handoff fails, ask the member to run:

```bash
<repo>/.venv/bin/kfleet account login --active --no-browser
```

They open the printed URL and complete the code exchange in their terminal. The `login` flow tests the account after it has been added.

### Existing Kaggle CLI credentials

If the member explicitly says they already have credentials in their own `~/.kaggle/`, the supported import command is:

```bash
<repo>/.venv/bin/kfleet account import
```

Then test the intended account:

```bash
<repo>/.venv/bin/kfleet account list
<repo>/.venv/bin/kfleet account test ACCOUNT_OR_USERNAME
```

Do not inspect or display the credential file. Do not ask for the API key to be pasted into chat. Avoid `account add --key ...` in shell history; prefer the interactive OAuth flow.

### Multiple member accounts

Only add accounts that the member/admin is authorized to manage and whose owners have consented. Each account must pass its own `kfleet account test`. Use the application account isolation; do not merge accounts by copying one member's raw `~/.kaggle_fleet` directory. For an authorized host migration, use the application's encrypted account bundle export/restore flow and keep its passphrase separate from the bundle.

## 6. Phase D — Validate before starting the server

Run:

```bash
<repo>/.venv/bin/kfleet doctor
<repo>/.venv/bin/kfleet account list
<repo>/.venv/bin/kfleet account test
```

Also verify the intended notebooks and outputs directories exist and are owned by the member's OS user.

If checks fail, diagnose and report the precise failure. Do not create fake accounts, bypass authentication, edit `accounts.json` manually, or continue to a live service with invalid credentials.

## 7. Phase E — Start and validate an interactive server

Start with the safe loopback bind:

```bash
cd <repo>
<repo>/.venv/bin/kfleet serve \
  --host 127.0.0.1 \
  --port 8080 \
  --notebooks-dir <repo>/notebooks \
  --outputs-dir <repo>/outputs
```

The embedded worker is enabled by default. Do not also start a standalone worker.

In a second terminal, run:

```bash
curl -sS -o /dev/null -w 'Dashboard HTTP %{http_code}\n' http://127.0.0.1:8080/
curl -sS http://127.0.0.1:8080/api/status
<repo>/.venv/bin/kfleet worker status
```

Expected: Dashboard page and API respond successfully; the worker is reported running. Stop the foreground server with `Ctrl+C` after the smoke test if not moving to a managed service.

Do not bind to `0.0.0.0` as a quick fix for mobile access. Use a private access gateway such as Tailscale Serve after separate authorization and configuration.

## 8. Phase F — Optional Telegram configuration

Only configure the Telegram bot when the member has been given the correct bot and private-chat instructions.

```bash
<repo>/.venv/bin/kfleet notify telegram --chat-id PRIVATE_CHAT_ID
<repo>/.venv/bin/kfleet notify test
```

In an interactive terminal, if the token is not provided through the supported environment variable, the CLI asks for it using hidden input. Do not put the bot token in command arguments, unit files, Markdown or chat. The chat ID must correspond to the authorized one-to-one private conversation for control commands.

Ask the member to send `/start`, then validate `/status` and `/menu`. Report outgoing-notification delivery and inbound-command polling as separate checks. If a webhook already exists, do not delete it; the bot owner must decide whether to migrate/remove it.

See [`telegram-control.md`](telegram-control.md) for commands, retry and outbox semantics.

## 9. Phase G — Optional systemd user service on Linux

Only create a persistent service after the member requests it and the interactive server smoke test succeeds.

### 9.1 Preserve existing configuration

Before writing anything, inspect:

```bash
systemctl --user cat kagglefleet.service 2>/dev/null || true
systemctl --user show --no-pager kagglefleet.service \
  -p MainPID -p ExecStart -p FragmentPath -p DropInPaths 2>/dev/null || true
```

If a service already exists, do not replace it with the template below. Back up its unit and drop-ins, understand every existing argument (especially `--mcp-account`, `--allow-host`, environment settings and `PYTHONPATH`), and add a separate drop-in or propose a reviewed change. Never erase keyring/MCP/worker/source-path configuration.

### 9.2 Create a service for a new installation

Substitute the real absolute path for `<REPO_ABSOLUTE_PATH>` before saving the file. Do not leave angle-bracket placeholders in the unit.

```ini
[Unit]
Description=KaggleFleet Dashboard and background worker
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
WorkingDirectory=<REPO_ABSOLUTE_PATH>
Environment=PYTHONUNBUFFERED=1
UMask=0077
ExecStart=<REPO_ABSOLUTE_PATH>/.venv/bin/kfleet serve --host 127.0.0.1 --port 8080 --notebooks-dir <REPO_ABSOLUTE_PATH>/notebooks --outputs-dir <REPO_ABSOLUTE_PATH>/outputs
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

Write the unit to:

```text
~/.config/systemd/user/kagglefleet.service
```

Then:

```bash
systemctl --user daemon-reload
systemctl --user enable --now kagglefleet.service
systemctl --user is-active kagglefleet.service
systemctl --user status --no-pager kagglefleet.service
journalctl --user -u kagglefleet.service -n 60 --no-pager
```

Optional: if the member explicitly wants the user service to start at boot and continue after logout, explain the behavior and ask permission before enabling linger:

```bash
sudo loginctl enable-linger "$USER"
```

A user service on a laptop is not an always-on cloud service. It stops when the computer is powered off and is unavailable while the host has no network.

### 9.3 Service acceptance

```bash
systemctl --user is-active kagglefleet.service
systemctl --user show --no-pager kagglefleet.service -p MainPID -p ExecStart -p DropInPaths
curl -sS -o /dev/null -w 'Dashboard HTTP %{http_code}\n' http://127.0.0.1:8080/
<repo>/.venv/bin/kfleet worker status
```

Inspect logs for startup errors, but redact credentials and token-bearing URLs before sharing output.

## 10. Phase H — Optional private remote access through Tailscale

Proceed only if the member asks to open the Dashboard from a phone or another network.

1. Install Tailscale using its official OS-specific instructions and have the member sign in to their own Tailnet.
2. Connect the phone/client device to the same Tailnet and verify both devices appear in `tailscale status`.
3. Enable MagicDNS and HTTPS Certificates in the Tailscale admin DNS settings. Warn that the device hostname and Tailnet DNS name may be visible in public Certificate Transparency logs. Use a neutral hostname, not a person's full name or email.
4. Configure **Tailscale Serve**, not Funnel, to proxy the existing loopback Dashboard:

   ```bash
   sudo tailscale serve --bg http://127.0.0.1:8080
   sudo tailscale serve status
   ```

5. Set `KAGGLE_FLEET_DASHBOARD_URL` in the service environment to the exact HTTPS Serve URL.
6. Add the exact DNS hostname to the KaggleFleet `serve` command with `--allow-host HOSTNAME`. This is necessary because the API Host-header check rejects unapproved reverse-proxy hostnames.
7. For an additional identity gate, add `--require-tailscale-identity`. To restrict access to the member's own Tailscale login, prefer `--tailscale-user LOGIN` (repeatable); this automatically enables the identity gate. Tailscale Serve injects `Tailscale-User-Login` for user traffic and strips client-supplied copies. Tagged-device requests do not include user identity headers and will be denied in this mode. KaggleFleet rejects identity mode on a non-loopback backend, so keep `--host 127.0.0.1`. Tailnet grants/ACLs remain important; without a `--tailscale-user` allowlist, any Tailnet identity allowed by the network policy can access the Dashboard.
8. For an existing unit, create a new systemd drop-in only after backing up and inspecting all current unit/drop-in settings. When overriding `ExecStart`, reset and re-declare the **entire** original command, preserving existing MCP and worker arguments. Do not replace the command with a generic sample if it previously used `--mcp-account`.
9. Run `systemctl --user daemon-reload`, inspect the effective `ExecStart`, check active/queued jobs and queue state, obtain approval, then restart once.
10. Verify the API with the exact Host header and test from the phone using cellular data with Tailscale connected:

   ```bash
   curl -sS -i -H 'Host: HOSTNAME' -H 'Tailscale-User-Login: LOGIN' http://127.0.0.1:8080/api/status
   ```

When identity mode is enabled, replace `LOGIN` with an allowlisted Tailscale login and include the identity header only for a local diagnostic; the real remote test must use Tailscale Serve so Serve supplies the trusted header. The API should return HTTP 200. Verify the phone can load the Dashboard and Telegram `/dashboard` returns the HTTPS URL. A successful Host-header curl does not prove the entire mobile UI works; test both.

Tailscale Serve is Tailnet-only. Do not use Funnel or expose port 8080 publicly as a workaround. The server must remain powered on and online for the local proxy to work.

For Windows WSL, do not assume that Tailscale running on the Windows host automatically configures Serve inside the WSL network namespace. Prefer a separately validated host/WSL networking plan rather than improvising or exposing ports publicly.

## 11. Optional MCP mode — do not assume it is required

The normal server works with the Kaggle CLI and does not need `--mcp-account`.

MCP is an opt-in read-only integration for one explicitly selected account. It requires an approved bearer token that the existing deployment provisions through a secure keyring mechanism. If the member's machine does not already have that secure MCP-token workflow, leave `--mcp-account` out and use the default CLI path. Do not place an MCP bearer token in a shell argument, environment dump, systemd unit, `.env` committed to Git, README or chat.

If adapting an existing MCP-enabled service, preserve its exact account selection and token-provider mechanism. Do not silently remove MCP flags or invent a new token storage mechanism.

## 12. Troubleshooting matrix

| Symptom | Agent response |
|---|---|
| `kfleet: command not found` | Activate the project's `.venv`; use `<repo>/.venv/bin/kfleet` explicitly. Check whether an older executable shadows it. |
| Kaggle login does not open a browser | Run the member-controlled `account login --no-browser` flow. Do not handle the code or credentials outside the owner's session. |
| Kaggle CLI says credentials invalid | Ask the owner to re-authenticate, then run `account test`. Do not inspect credential JSON. |
| `PermissionError` or symlink errors on Windows | Confirm the project is running inside WSL 2 and stored under the Linux home filesystem, not native PowerShell or `/mnt/c`. |
| Port 8080 is occupied | Identify the process; ask before stopping it or selecting another port. |
| Worker lock says another worker is running | Inspect `systemctl`, `kfleet worker status` and PIDs. Do not delete lock files while a process may still own them. |
| Dashboard page loads but API reports unexpected Host | Add the exact reverse-proxy hostname using `--allow-host`; this allow-list does not add authentication. |
| Telegram send works but bot commands fail | Inspect polling logs, private-chat configuration, process lock and webhook status. Do not delete a foreign webhook. |
| `Connection reset by peer` on Telegram | Use safe transport diagnostics and bounded retry; check network/DNS/TLS. Never print the token-bearing request URL. |
| MCP startup reports token unavailable | Keep MCP disabled until the approved local keyring/token provisioning path is available. Do not bypass or hard-code the token. |
| systemd service fails after update | Inspect effective unit and logs; check venv path, working directory and retained drop-ins. Restore only the targeted backup after review; do not reset the repository. |

## 13. Final acceptance checklist and handoff report

The agent should mark each row independently:

| Check | Evidence required |
|---|---|
| Correct OS mode | Linux host, or Windows using WSL 2 Ubuntu |
| Correct repository | Expected remote/path and no destructive Git operations |
| Isolated environment | `kfleet` resolves to repository `.venv` |
| Kaggle account | `account list` plus successful `account test` for intended account(s) |
| Local health | `kfleet doctor` succeeds or warnings are explained |
| Dashboard page | Local page HTTP 200 |
| Dashboard API | `/api/status` returns status OK |
| Worker | One worker only; heartbeat/status reports running |
| Telegram (optional) | `notify test` delivery plus private `/status` or `/menu` response |
| systemd (optional) | User service active, intended `ExecStart`, expected logs |
| Tailscale (optional) | Tailnet-only Serve, Host-header API HTTP 200, phone test over a different network |
| Secrets | No credentials/tokens in chat, Git, logs or unit files |

The final report must state:

- repository path and branch (do not switch branches without approval);
- Python and KaggleFleet versions;
- which Kaggle accounts passed authentication, without printing credential material;
- whether the server is foreground or systemd-managed;
- bind address and port;
- worker state and number of active jobs/queued items if available;
- Telegram and Tailscale results, clearly labeling optional tests not performed;
- exact files/configuration changed and backups created;
- test commands and results;
- remaining limitations or steps requiring member action.

Do not commit, push, merge or publish the member's changes unless they explicitly request that separate operation.
