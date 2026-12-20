# KaggleFleet — Setup Guide (Windows and Linux)

**Audience:** KaggleFleet team members cloning this repository for the first time.
**Minimum Python:** Python 3.11.
**Minimum Kaggle CLI:** 2.2.5.
**Repository:** <https://github.com/totiendat5101103024/KaggleFleet>

This guide covers a personal/member installation. It installs KaggleFleet into a project-local virtual environment, configures the member's own Kaggle account, and starts the local Dashboard and background worker.

> **Windows support:** the application uses symlink-based account sandboxes and its package metadata currently targets POSIX Linux/macOS. Do not install it directly into native Windows Python/PowerShell. On Windows, use **WSL 2 + Ubuntu** and follow the Linux instructions inside the WSL terminal. Keep the repository inside the WSL Linux filesystem (for example `~/src/KaggleFleet`), not under `/mnt/c`, to avoid symlink and filesystem-permission problems.

## 1. What you need

- Git access to this repository (for a private repository, the user must already have GitHub access).
- An Internet connection.
- Python 3.11+ and Kaggle CLI 2.2.5+; Ubuntu 24.04's system Python is suitable.
- A Kaggle account that the member is authorized to use.
- A modern browser for Kaggle sign-in, or the CLI's `--no-browser` sign-in flow.

A local NVIDIA GPU is **not required**. Notebook execution happens on Kaggle; this computer hosts the CLI, Dashboard, worker and local state.

## 2. Windows setup (through WSL 2)

### 2.1 Install WSL 2 and Ubuntu

Open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu-24.04
wsl --update
```

Restart Windows if requested. Open **Ubuntu 24.04** from the Start menu and create the Linux username/password when prompted.

All commands from this point are run in the Ubuntu/WSL terminal, not PowerShell.

### 2.2 Install Linux prerequisites

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip python3-dev build-essential xdg-utils ca-certificates
```

Check the versions:

```bash
python3 --version
git --version
```

### 2.3 Clone the repository

```bash
mkdir -p ~/src
cd ~/src
git clone https://github.com/totiendat5101103024/KaggleFleet.git
cd KaggleFleet
```

If GitHub reports that the repository is private or access is denied, first configure the member's GitHub access (SSH key or authenticated HTTPS). Do not ask a member to paste a GitHub token into a chat or into a source file.

### 2.4 Create the virtual environment and install KaggleFleet

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For contributors who will run tests or change code, install development tools as well:

```bash
python -m pip install -e '.[dev]'
```

Verify that the executable belongs to this virtual environment:

```bash
command -v python
command -v kfleet
kfleet --version
kfleet --help
```

The expected `kfleet` path is under the repository's `.venv/bin/` directory.

### 2.5 Create notebook and output folders

```bash
mkdir -p notebooks outputs
```

You can keep notebooks elsewhere and pass an absolute path to `--notebooks-dir` when starting the server.

## 3. Linux setup (Ubuntu/Debian)

### 3.1 Install prerequisites

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip python3-dev build-essential xdg-utils ca-certificates
```

Confirm Python is at least 3.9:

```bash
python3 --version
git --version
```

### 3.2 Clone the repository

```bash
mkdir -p ~/src
cd ~/src
git clone https://github.com/totiendat5101103024/KaggleFleet.git
cd KaggleFleet
```

If your organization uses a fork or a private remote, clone that authorized URL instead.

### 3.3 Create the virtual environment and install KaggleFleet

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development and tests:

```bash
python -m pip install -e '.[dev]'
```

Verify:

```bash
command -v python
command -v kfleet
kfleet --version
kfleet --help
```

The expected executable is `<repository>/.venv/bin/kfleet`.

### 3.4 Create notebook and output folders

```bash
mkdir -p notebooks outputs
```

## 4. Configure the member's Kaggle account

The recommended method is the interactive browser sign-in. Run this **as the account owner in their own terminal session**:

```bash
kfleet account login --active
```

Complete Kaggle sign-in in the browser. KaggleFleet stores the new account in its private state directory and tests the credentials after login.

If a WSL/browser handoff does not open correctly, use:

```bash
kfleet account login --active --no-browser
```

Open the printed sign-in URL in a browser, complete the flow, and return to the WSL terminal to enter the requested code.

Verify the account:

```bash
kfleet account list
kfleet account test
kfleet doctor
```

If the member already has a valid Kaggle CLI credential file in `~/.kaggle/`, they may inspect and use the supported import flow instead:

```bash
kfleet account import
kfleet account list
kfleet account test
```

Do not commit `~/.kaggle/`, `~/.kaggle_fleet/`, credential JSON files, API keys, OAuth refresh tokens or exported account bundles. Prefer browser login over putting an API key on a command line, where shell history or process inspection may expose it.

### Multiple Kaggle accounts

Each account must be added by a person authorized to use it. To add another account, sign out of the first Kaggle browser session or use a private/incognito browser window, then repeat:

```bash
kfleet account login
```

Use `kfleet account list` and `kfleet account test ACCOUNT_OR_USERNAME` to confirm each linked account. Do not copy another member's raw `accounts.json` or credential directory. If an approved migration is necessary, use KaggleFleet's encrypted account bundle export/restore commands and protect the bundle passphrase separately.

## 5. Start KaggleFleet locally

Activate the virtual environment if it is not already active:

```bash
cd ~/src/KaggleFleet
source .venv/bin/activate
```

Start the Dashboard and embedded worker:

```bash
kfleet serve --host 127.0.0.1 --port 8080 \
  --notebooks-dir "$PWD/notebooks" \
  --outputs-dir "$PWD/outputs"
```

Open the Dashboard at:

<http://127.0.0.1:8080>

The server starts the background worker by default. Do **not** start a second `kfleet worker` against the same state directory while `kfleet serve` is running; the embedded worker already handles reconciliation, external discovery and queue dispatch.

Stop the foreground server with `Ctrl+C` when finished.

### Basic checks in a second terminal

Activate the same virtual environment, then run:

```bash
cd ~/src/KaggleFleet
source .venv/bin/activate
kfleet account list
kfleet worker status
curl -sS -o /dev/null -w 'Dashboard HTTP %{http_code}\n' http://127.0.0.1:8080/
curl -sS http://127.0.0.1:8080/api/status
```

The Dashboard page and `/api/status` should respond successfully. An empty `queue.json` or a missing queue file is normal when no runs are queued.

## 6. Optional: Telegram notifications and private control bot

Configure Telegram only if the team has an approved bot and the member has their own private chat with it.

```bash
kfleet notify telegram --chat-id YOUR_PRIVATE_TELEGRAM_CHAT_ID
```

When run interactively without a token argument or token environment variable, KaggleFleet prompts for the bot token with hidden input. Do not add `--bot-token` to a command that may be saved in shell history.

Test delivery:

```bash
kfleet notify test
```

Open the bot's **private chat** and send `/start` or `/menu`. The control receiver only accepts the configured private chat; it ignores groups, channels and other users. Available commands are documented in [`docs/telegram-control.md`](docs/telegram-control.md).

The bot is read-only. It does not push notebooks, stop/delete kernels, change account credentials or change member permissions.

## 7. Optional: run the Dashboard as a Linux user service

For a shared or always-on Linux host, use the dedicated agent/operator procedure in [`docs/AGENT_SERVER_SETUP.md`](docs/AGENT_SERVER_SETUP.md). That guide covers systemd user service creation, safe deployment checks, Tailscale and service verification.

For a simple personal workstation, running `kfleet serve` in a terminal is sufficient. A Windows WSL installation may stop when Windows shuts down or WSL is stopped; use an always-on Linux host for a continuously available team server.

## 8. Optional: remote Dashboard access through Tailscale

To open the Dashboard on a phone or another computer while using a different network, configure Tailscale on the server and client devices, then use **Tailscale Serve** (not Funnel) to proxy HTTPS to `http://127.0.0.1:8080`.

Keep KaggleFleet itself bound to the default `127.0.0.1`; non-loopback binds are refused unless the operator explicitly opts into unauthenticated exposure. Tailscale Serve proxies the loopback service and does not require `--host 0.0.0.0`.

The server must also:

1. pass the exact Tailscale DNS hostname through `kfleet serve --allow-host HOSTNAME`;
2. set `KAGGLE_FLEET_DASHBOARD_URL` to the corresponding HTTPS URL so Telegram can show a Dashboard button;
3. keep the laptop/server powered on, online and running KaggleFleet.

For an additional backend identity check, start KaggleFleet with `--require-tailscale-identity`. This requires the `Tailscale-User-Login` header that Tailscale Serve injects and applies to both the static Dashboard and every API request. To allow only a particular Tailnet login, use repeatable `--tailscale-user LOGIN` arguments instead; this also enables the identity check. The backend must remain bound to loopback. Requests made directly to `127.0.0.1` without the Serve identity header will be denied while this mode is enabled.

Example:

```bash
kfleet serve --host 127.0.0.1 --port 8080 \
  --allow-host HOSTNAME \
  --tailscale-user user@example.com
```

Tailscale Serve injects identity headers for user traffic from the tailnet and removes client-supplied copies before adding its own. Tagged-device traffic does not receive user identity headers. Keep Tailnet access policies restrictive too; requiring an identity header alone permits any Tailnet user who can reach the Serve service unless a `--tailscale-user` allowlist is configured. Do not use Tailscale Funnel or expose port 8080 publicly. `--allow-host` is a Host-header allow-list, **not** user authentication.

Follow the Tailscale-specific commands and systemd drop-in guidance in [`docs/telegram-control.md`](docs/telegram-control.md). When adding either identity option to an existing systemd unit, preserve the full existing `ExecStart` including MCP arguments.

## 9. Where data and configuration are stored

By default KaggleFleet stores runtime state under:

```text
~/.kaggle_fleet/
```

This includes linked-account records, isolated credential sandboxes, job history, queue/pipeline state, notification configuration, worker heartbeat, discovery checkpoint and notification outbox. The application applies restrictive permissions to sensitive state on supported POSIX filesystems.

Do not put this directory inside the Git repository. Do not sync it as plaintext to a public cloud drive or commit it to Git. Back up the state directory securely and use the encrypted account-bundle workflow for approved account migration.

The default notebook and output paths are relative to the working directory (`./notebooks` and `./outputs`, subject to the documented defaults and CLI flags). Keep private datasets and generated outputs out of public commits unless explicitly intended.

## 10. Troubleshooting

| Symptom | Checks |
|---|---|
| `kfleet: command not found` | Activate `.venv`; check `command -v kfleet`; run `.venv/bin/kfleet` explicitly. |
| Kaggle sign-in browser does not open | Retry with `kfleet account login --active --no-browser` and open the printed URL manually. |
| `kfleet doctor` or `kfleet account test` fails | Check Internet access, complete Kaggle sign-in again, then rerun the account test. Never paste credentials into a chat. |
| Dashboard page does not load | Confirm the server is running, port 8080 is unused/available, and test `curl http://127.0.0.1:8080/api/status`. |
| Dashboard page loads but says `Server unreachable` | When using a reverse proxy/Tailscale, pass its exact hostname via `--allow-host`; inspect the API response for `unexpected Host header`. |
| Telegram sends but commands do not respond | Check that the bot is configured for the matching private chat, that no foreign webhook owns the bot, and inspect service logs for polling diagnostics. |
| Remote Dashboard unavailable | Confirm server is on, Tailscale is connected on both devices, Serve is `tailnet only`, and the service is active. |
| Windows filesystem/symlink errors | Ensure the repository and `.venv` are inside the WSL Linux filesystem (for example `~/src/KaggleFleet`), not `/mnt/c`. |

## 11. Related guides

- [Agent/operator setup of a member KaggleFleet server](docs/AGENT_SERVER_SETUP.md)
- [Project handoff and deployment status](docs/KAGGLEFLEET_HANDOFF.md)
- [External-run discovery and offline recovery](docs/external-run-discovery.md)
- [Telegram Control Center and private Dashboard access](docs/telegram-control.md)
- [Kaggle MCP integration](docs/kaggle-mcp-integration.md)
- [REST API](docs/rest-api.md)
- [Windows/WSL installation](docs/INSTALL_WINDOWS.md)
- [KaggleFleet Version Labels](docs/version-labels.md)


## Runtime compatibility

KaggleFleet requires Python 3.11+ and Kaggle CLI 2.2.5+ for reliable exact-version
status, logs, file listings and output downloads. Older Kaggle CLI releases may accept
a version-qualified kernel reference but silently operate on the latest version.
