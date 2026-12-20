# KaggleFleet Feature Roadmap

Prioritized feature plan for **KaggleFleet**, ordered by implementation dependencies, engineering leverage, and immediate user value.

All items respect the core project constraints in [CONTRIBUTING.md](../CONTRIBUTING.md) and [SECURITY.md](../SECURITY.md):
- **Pure Python standard library runtime** (only external runtime dependency remains the `kaggle` CLI).
- **Strict credential isolation** (`0700`/`0600` files; secrets never returned in `--json`, stdout, logs, or `/api/*` responses).
- **`--json` parity** on every CLI command via `emit()` / `fail()` in `src/kaggle_fleet/cli.py`.
- **Cross-process safety** via `StorageEngine.transaction()` (`RLock` + `fcntl`) in `src/kaggle_fleet/storage.py`.
- **Offline testability** using mocked `subprocess.run` or fake `kaggle` scripts.

---

## Priority Overview

| Order | Phase | Feature | Effort | Dependencies |
|---:|---|---|---|---|
| 1 | 1 · Quick Wins | Smart Account Auto-Routing (`--account auto`) | Small | Existing `gpu_usage_by_account()` |
| 2 | 1 · Quick Wins | Pre-Push Preflight Checks & `--strip-outputs` | Small | Existing `NotebookManager`, `KaggleRunner` |
| 3 | 1 · Quick Wins | Telegram Notifications (+ shared notifier hook) | Small | `urllib.request` (stdlib) |
| 4 | 1 · Quick Wins | Team & Quota Usage Reports (`kfleet report usage`) | Small | Existing `jobs.json`, `gpu_usage_by_account()` |
| 5 | 2 · Core Engine | Headless Background Worker (`kfleet worker`) & Restart Recovery | Medium | #3 (optional alerts) |
| 6 | 2 · Core Engine | Persistent GPU Session Scheduler / Job Queue | Medium–High | #1, #2, #3, #5 |
| 7 | 3 · Scaling | Auto-Resume Chaining for >12h Runs (`--max-chains`) | Small–Medium | #6 |
| 8 | 3 · Scaling | Parameterized Runs & Hyperparameter Sweeps (`--param` / `--grid`) | Medium | #1, #6 |
| 9 | 3 · Scaling | Local Dataset Sync & Cross-Account Dataset Output Bridge | Medium | `kaggle datasets` CLI |
| 10 | 3 · Scaling | Declarative Multi-Stage Pipelines (`fleet.yaml` / `fleet.json` DAGs) | High | #1, #6, #9 |
| 11 | 4 · Observability | Experiment / Run Summary Reports (`kfleet report run`) | Medium | #3 (optional delivery) |
| 12 | 4 · Observability | Quota Reset Digest & OAuth Token Expiry Watchdog | Small–Medium | #3, #5 |
| 13 | 4 · Observability | Web Panel Upgrades (Live Logs, Metrics & Artifact Browser) | Medium–High | #5, #6 |
| 14 | 5 · Ecosystem | Account Export & Encrypted Migration Bundles (`kfleet account export`) | Medium | CLI-only, security hardening |
| 15 | 5 · Ecosystem | First-Class MCP Server (`kfleet mcp`) | Medium | Stable #1–#11 schemas |

---

## Phase 1: Quick Wins & Building Blocks

> **Status: implemented** (see `CHANGELOG.md`, *Unreleased*).

Ship these first as small, independent PRs. Each gives immediate value on its own and provides building blocks for unattended scheduling later.

### 1. Smart Account Auto-Routing (`--account auto`)
- **Feasibility:** High (small effort).
- **Why first:** Currently `KaggleRunner.submit_job()` falls back only to the single active account, while [AGENTS.md](../AGENTS.md) asks AI agents to pick the best account manually. Automating this once gives every future command (queue, sweeps, pipelines) smart routing for free.
- **How to build:**
  - Add an account selector helper using `AccountManager.list_accounts()` and `KaggleRunner.gpu_usage_by_account()`:
    - Filter to `status == "valid"` and `usage.active_jobs < 2` (Kaggle's concurrent batch GPU session limit).
    - Sort by lowest `gpu_hours` (or `tpu_hours` for TPU runs), breaking ties by `last_used_at`.
  - Support `kfleet run push <nb> --account auto` and an **"Auto-pick best account"** option in the web panel's launch form (`POST /api/runs` with `"account_id": "auto"`).
  - Return the chosen account clearly in `--json` output and CLI logs.

### 2. Pre-Push Preflight Checks & `--strip-outputs`
- **Feasibility:** High (small effort).
- **Why second:** Automated schedulers and sweeps must not waste Kaggle pushes on broken notebooks or full accounts.
- **How to build:**
  - Before calling `kaggle kernels push`, validate in `NotebookManager` / `KaggleRunner`:
    - Valid `.ipynb` JSON structure and non-empty code cells.
    - Warn or fail fast if the target account already has `active_jobs >= 2` or is near the weekly 30h quota estimate (overrideable with `--force`).
    - Warn when staged notebook size is large because of embedded cell outputs; add `--strip-outputs` (and a web UI toggle) to clear `outputs` and `execution_count` from copied `.ipynb` cells during `prepare_staging()` without modifying the user's source file.

### 3. Telegram Notifications (+ Shared Notifier Hook)
- **Feasibility:** Very High (small effort, 100% stdlib).
- **Why third:** Provides the notification bus used by the worker, scheduler, watchdog, and reports.
- **How to build:**
  - Use Python's built-in `urllib.request` to call Telegram's Bot API (`sendMessage` and optionally `sendDocument` for logs/reports)—no `python-telegram-bot` dependency needed.
  - Design a tiny `Notifier` abstraction (`src/kaggle_fleet/notifications.py`) so Telegram, generic HTTP webhooks (Slack/Discord), and local shell hooks (`--on-complete`, `--on-error`) share one event format (`COMPLETE`, `DOWNLOADED`, `ERROR`, `CANCELLED`, `QUEUE_EMPTY`, `TOKEN_INVALID`).
  - Store bot token and chat ID in `~/.kaggle_fleet/notifications.json` (`0600`) or environment variables (`KAGGLE_FLEET_TELEGRAM_BOT_TOKEN`, `KAGGLE_FLEET_TELEGRAM_CHAT_ID`).
  - **Security & caveats:** Never expose tokens in `/api/*` or `--json`; redact credentials before sending error snippets; notifications only fire while a watcher process (`--watch`, `kfleet serve`, or `kfleet worker`) is running.

### 4. Team & Quota Usage Reports (`kfleet report usage`)
- **Feasibility:** High (small effort, 100% stdlib).
- **Why fourth:** Requires no daemon or new state format; turns existing `jobs.json` and `gpu_usage_by_account()` data into shareable summaries.
- **How to build:**
  - Add `kfleet report usage [--since ...] [--format md|html|csv|json] [-o FILE]`.
  - Include per-account GPU/TPU hours used vs remaining weekly estimate, job counts by status (`COMPLETE`/`DOWNLOADED`/`ERROR`/`CANCELLED`), average queue-to-start wait vs actual `runtime_seconds`, and downloaded output sizes.

---

## Phase 2: Core Automation Engine

> **Status: implemented** (see `CHANGELOG.md`, *Unreleased*).

These two items turn KaggleFleet from a single-run launcher into an unattended execution manager.

### 5. Headless Background Worker (`kfleet worker`) & Restart Recovery
- **Feasibility:** High (medium effort).
- **Why before the scheduler:** Today, `run_job_async()` spawns daemon threads inside `kfleet serve`, and `--watch` runs only inside the foreground CLI process; if either exits, polling and auto-downloads stop.
- **How to build:**
  - Add a persistent monitor/reconciler loop (shared by `kfleet worker` and `KaggleFleetServer` startup):
    - On startup, inspect all `QUEUED` and `RUNNING` jobs in `jobs.json` and resume polling them with `check_status()`.
    - On completion, automatically backfill `runtime_seconds`, run `download_outputs()` if enabled, and dispatch notifications (#3).
  - Add `kfleet worker` (foreground daemon friendly to `tmux`, `systemd --user`, or `launchd`) plus optional PID/heartbeat status in `kfleet doctor` and `GET /api/status`.

### 6. Persistent GPU Session Scheduler / Job Queue
- **Feasibility:** High (medium–high effort).
- **Why here:** Directly builds on #1 (`--account auto`), #2 (preflight), #3 (notifications), and #5 (`kfleet worker`).
- **How to build:**
  - Introduce a persistent queue (either `JobStatus.PENDING` in `jobs.json` or a dedicated `queue.json` guarded by `StorageEngine.transaction()`):
    - Support `depends_on` (job B waits until job A reaches `COMPLETE` or `DOWNLOADED`), `on_failure` (`stop` vs `continue`), `priority`, and `account_id` (`"auto"` or explicit).
    - Proposed CLI: `kfleet queue add <notebook> [--after JOB_ID] ...`, `kfleet queue list`, `kfleet queue cancel <id>`, `kfleet queue clear`.
    - Proposed REST API: `GET/POST /api/queue`, `DELETE /api/queue/:id`.
  - **Dispatch & Kaggle safety rules:**
    - Enforce max 2 concurrent `QUEUED`/`RUNNING` GPU jobs per account before dispatching.
    - Keep the existing `kaggle_runner.py` guard against false `ERROR` states on transient network failures so live runs are never double-pushed.
    - If Kaggle rejects a push due to transient session/quota limits, transition back to `PENDING` with exponential backoff or pause rather than retrying in a tight loop.
  - **Cross-account chaining caveat:** Because `NotebookManager.generate_kernel_metadata()` marks kernels `"is_private": "true"`, automatic `--kernel-source <prev_user>/<prev_slug>` injection works directly only when consecutive jobs run on the **same** account (see #9 for cross-account bridging).

---

## Phase 3: Multi-Run & Multi-Account Scaling

> **Status: basic chaining is implemented; manifest-gated Long-Run implementation and offline tests are complete.** Chaining, sweeps and
> the output bridge are queue features, so they need a running `kfleet worker` or `kfleet serve`. An approved live Kaggle Spike remains required before Long-Run production use.

### 7. Manifest-Gated Long-Run for Training Sessions (`--long-run`)
- **Feasibility:** Medium; the queue already supports chained versions, but reliable resume needs an
  explicit notebook checkpoint contract and live Kaggle validation.
- **Existing behavior:** `--max-chains N` creates sequential jobs on the same account/slug and attaches
  the previous notebook as a kernel source. This mechanism alone does not understand training state,
  cannot detect arbitrary checkpoint variables, and does not guarantee a notebook has resumed correctly.
- **Long-Run implementation:** Opt-in `kfleet queue add <notebook> --max-chains N --long-run` pins one
  immutable local notebook snapshot for the chain. Each successor waits for the previous job's complete
  output, validates `kagglefleet_longrun_manifest.json` and the SHA-256-verified
  `kagglefleet_checkpoint.zip`, and proceeds only for a `yielded/running` experiment. A
  `completed/completed` manifest ends the remaining chain. Missing, stale, or mismatched output fails
  closed.
- **Notebook contract:** The E10 CSDB CIFAR-10 notebook is the first reference template. It retains its
  training structure and research outputs while adding a Long-Run bootstrap, parent checkpoint restore,
  cooperative yield, and manifest/bundle finalization. Arbitrary notebooks are not auto-detected; they
  must implement the protocol. E7.3 and E7-M7 are future ports after E10 passes its live Spike.
- **Runtime policy:** initial cooperative budget is 11 hours for CPU/GPU and 8 hours for TPU. The TPU
  budget and 20-minute finalization reserve are provisional. Do not pass `--max-runtime` with
  `--long-run`, because it maps to Kaggle's hard session timeout and can kill finalization.
- **Current limitations:** Long-Run requires auto-downloaded outputs and a CLI-backed account. MCP selected-file output retrieval cannot assemble, extract, or validate the complete parent checkpoint bundle, so MCP-backed accounts are rejected for this mode.
- **Required before production:** an approved CPU Spike must verify same-slug self-reference, mounted
  version and path, parent manifest discovery, checkpoint restore, and output retention. Offline tests
  do not establish those Kaggle platform behaviors. See [`LONG_RUN.md`](LONG_RUN.md).

### 8. Parameterized Runs & Hyperparameter Sweeps (`--param` / `--grid`)
- **Feasibility:** High (medium effort, 100% stdlib).
- **Why here:** Once the scheduler and auto-routing exist, sweeps let a team fan out multiple hyperparameter runs across co-author accounts effortlessly.
- **How to build:**
  - Support `--param KEY=VAL` on `run push` / `queue add` and `kfleet run sweep <nb> --grid lr=1e-4,3e-4 --grid seed=1,2 --account auto`.
  - In `NotebookManager.prepare_staging()`, inject parameters into the staged copy (either prepending a Python assignment cell or writing `fleet_params.json` into the staging directory / setting unique `--slug` suffixes per combination so runs do not overwrite one another on Kaggle).

### 9. Local Dataset Sync & Cross-Account Dataset Output Bridge
- **Feasibility:** High (medium effort).
- **Why before full pipelines:** `KaggleRunner` currently wraps only `kaggle kernels ...`, not `kaggle datasets ...`. Adding dataset management unlocks both local data uploads and cross-account pipeline staging.
- **How to build:**
  - Add `kfleet dataset sync <local_dir> --slug <owner/dataset>` (wrapping `kaggle datasets init/create/version`) and `--local-data <dir>` on `run push`.
  - **Cross-Account Output Bridge:** When queued Job B depends on Job A (`--after`) and runs on a **different** Kaggle account, optionally download Job A's outputs locally, upload/update them as a Kaggle Dataset accessible to Job B's account (or shared collaborator dataset), and attach it via `dataset_sources`.

### 10. Declarative Multi-Stage Pipelines (`fleet.yaml` / `fleet.json` DAGs)
- **Feasibility:** High (high effort).
- **Why here:** Composes #1, #6, and #9 into a single reproducible workflow definition—matching multi-stage research workflows like the ones in [tests/fixtures/notebooks/](../tests/fixtures/notebooks/) (`00_data_prep` → `01_extract_features` → `02_train` / `03_train` → `04_evaluate` → `05_results_report`).
- **How to build:**
  - Use JSON natively (or a tiny strict YAML-subset/TOML parser on Python 3.11+ `tomllib` / JSON to stay stdlib-only on Python 3.9+) for pipeline definitions (`fleet.json` / `fleet.toml`).
  - CLI: `kfleet pipeline validate <file>`, `kfleet pipeline run <file>`, `kfleet pipeline status <id>`.
  - Automatically wire dependencies, accelerator choices, `--kernel-source` (same-account), dataset bridges (cross-account), and final pipeline summary notifications.

---

## Phase 4: Deep Observability & Proactive Ops

> **Status: implemented** (see `CHANGELOG.md`, *Unreleased*). The watchdog, digest and `RUN_REPORT`
> notifications run inside `kfleet worker` / `kfleet serve`. Reports are attached as text summaries;
> Telegram `sendDocument` uploads of the HTML file are not implemented.

### 11. Experiment / Run Summary Reports (`kfleet report run`)
- **Feasibility:** High (medium effort, 100% stdlib).
- **Why here:** Complements #4 (usage reports) and #10 (pipelines) by turning downloaded run artifacts into readable experiment summaries.
- **How to build:**
  - Scan `./outputs/<slug>/` for structured metrics (`metrics.json`, `*.csv`), plots (`*.png`, `*.svg`), and log tails.
  - Render a clean Markdown or self-contained HTML report (embedding images as base64 data URIs so it opens anywhere offline), plus optional comparison across multiple `job_id`s (`kfleet report compare <id1> <id2>`).
  - Optionally post the generated Markdown summary or attach the HTML/PNG report via Telegram (#3) when a run or pipeline finishes.

### 12. Quota Reset Digest & OAuth Token Expiry Watchdog
- **Feasibility:** High (small–medium effort).
- **Why here:** Leverages `kfleet worker` (#5), `AccountManager.test_account()`, `quota_info()`, and Telegram (#3).
- **How to build:**
  - Periodically verify account auth health (`test_account()`) and alert immediately if a co-author's OAuth token becomes `invalid` (before a queued job fails).
  - Send a configurable digest (e.g., 24h before `quota_reset_at`) listing unused weekly GPU hours per account so team quota does not go unused.

### 13. Web Panel Upgrades (Live Log Streaming, Metric Parsing & Artifact Browser)
- **Feasibility:** High (medium–high effort).
- **Why after core engine stabilizes:** Waiting until queue/pipeline models settle avoids reworking the vanilla JS frontend in `src/kaggle_fleet/server/static/` twice.
- **How to build:**
  - **Queue & Pipeline tab** in [index.html](../src/kaggle_fleet/server/static/index.html): view pending DAGs, reorder/cancel locally `PENDING` jobs, and monitor worker status. *(Note: the `kaggle` CLI has no `kernels cancel` command, so UI cancel applies to locally queued jobs, while live Kaggle runs link directly to kaggle.com.)*
  - **Live log streaming:** Add SSE (`text/event-stream`) or incremental polling endpoint `/api/runs/:id/logs/stream` in `http_server.py`.
  - **Metric parsing:** Extract structured/epoch progress lines (e.g., `epoch 3/10 loss=0.41`) from logs into a progress indicator.
  - **Artifact browser:** Safely serve file listings and previews (text, CSV tables, PNG plots) scoped strictly inside `runner.outputs_dir` (preventing path traversal).

---

## Phase 5: Portability & Agent Ecosystem

> **Status: implemented** (see `CHANGELOG.md`, *Unreleased*). `openssl enc` cannot use AES-GCM, so bundles
> use AES-256-CBC with PBKDF2 plus an HMAC-SHA256 (encrypt-then-MAC) instead. Also added: `kfleet run stop`,
> which deletes the kernel on Kaggle because Kaggle has no public cancel call.

### 14. Account Export & Encrypted Migration Bundles (`kfleet account export`)
- **Feasibility:** Medium (requires careful security design).
- **Why later:** Mostly needed when migrating an existing team machine to a new host rather than during day-to-day training.
- **Two modes:**
  1. **Safe metadata export (`kfleet account export --format json|csv`):** Exports non-secret inventory (`id`, `username`, `label`, `auth_type`, `status`, `quota_notes`, weekly usage). Safe for `--json` and team audits.
  2. **Encrypted credential migration bundle (`kfleet account export --include-secrets -o fleet-backup.enc` & `kfleet account restore`):**
     - **CLI-only:** Must never be exposed in the web panel or `/api/*` (`_public()` in [api_handlers.py](../src/kaggle_fleet/server/api_handlers.py) and [SECURITY.md](../SECURITY.md)).
     - **Encrypted at rest:** The implemented OpenSSL format uses AES-256-CBC with PBKDF2-derived key material and HMAC-SHA256 (encrypt-then-MAC). Files are written with `0600` permissions; credentials are never printed to stdout.
     - **OAuth caveat:** Because `AccountManager.pull_refreshed_credentials()` updates OAuth refresh tokens as the CLI runs, older backups can become stale if the original machine keeps refreshing tokens.

### 15. First-Class MCP Server (`kfleet mcp`)
- **Feasibility:** High (medium effort, 100% stdlib JSON-RPC over stdio).
- **Why last:** Coding agents already work reliably today via `--json` and [AGENTS.md](../AGENTS.md). Building the MCP wrapper after queue, pipeline, and report schemas settle avoids breaking MCP tool definitions as internal APIs evolve.
- **How to build:**
  - Implement a lightweight stdio JSON-RPC 2.0 MCP server (`kfleet mcp`) wrapping existing internal managers (`list_accounts`, `push_notebook`, `queue_job`, `run_status`, `run_logs`, `download_outputs`, `generate_report`).
  - Keep all credential fields stripped from tool responses and maintain strict stdout hygiene (protocol frames on stdout only; diagnostics on stderr).
