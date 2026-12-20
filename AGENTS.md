# AGENTS.md: using KaggleFleet from an AI agent

This file is written for coding agents (Claude Code, Codex, Cursor, and similar) that run notebooks
on Kaggle GPUs for a human research team. It has two parts:
[**Using the tool**](#part-1-using-kfleet) and [**Working on this repository**](#part-2-working-on-this-repository).

To give an agent in *your* research repo this guidance, add a line like this to that repo's
`AGENTS.md` or `CLAUDE.md`:

> Notebooks run on Kaggle through `kfleet`. Follow https://github.com/totiendat5101103024/KaggleFleet/blob/main/AGENTS.md (Part 1).

---

## Part 1: using `kfleet`

### Rules

1. **Always pass `--json`** and parse stdout. A non-zero exit code means failure, and stdout then holds `{"error": "..."}`.
2. **Every `run push` starts a new run on Kaggle and uses real GPU quota** that belongs to a human
   co-author. Push only when the user asked for a run. Never push again just to "retry" a status check,
   and never push in a loop. `queue add` is the same: each item becomes a push once a worker runs, so
   queue only what the user asked for, and don't re-queue a `FAILED` item without asking.
   `run sweep` (one push per grid combination), `pipeline run` (one per stage) and `--max-chains N`
   (up to N pushes) multiply this. Run `--dry-run` / `pipeline validate` first and tell the user how many
   runs it will start.
3. **Never add, remove or switch accounts unless the user asks.** Account sign-in needs a human in a browser.
4. **Never print, log or commit credentials.** `kfleet` itself never prints secrets. Do not read
   `~/.kaggle_fleet/accounts.json` or anything under `~/.kaggle_fleet/envs/`.
5. `dataset sync`, `run push --local-data` and `queue add --bridge` upload files to a co-author's Kaggle
   account (as private datasets). Do this only for data the user asked you to upload.
6. Don't start `kfleet serve` or `kfleet worker` unless asked, because they are long-running processes
   meant for humans. Check for one with `kfleet worker status --json`. Don't change notification or
   watchdog settings (`kfleet notify ...`, `kfleet watchdog config`) unless asked, and use `--send`
   (`report run --send`, `watchdog digest --send`) only when the user wants a message sent.
7. Each account belongs to a real person. Do not suggest creating extra Kaggle accounts to get more quota.
8. **Stop a run only when the user asks you to stop that run.** `kfleet run stop <job> --yes` deletes the
   kernel on Kaggle (Kaggle has no cancel call), including its earlier versions and their outputs. Never
   stop a run to "retry" it or to free a session for another run without asking.
9. Never run `kfleet account export --include-secrets` or `kfleet account restore`. They handle
   credentials and are for humans. `kfleet account export --json` (no secrets) is fine.

### Workflow

```bash
# 0. Check the setup once per session. Exit code 0 means ready.
kfleet doctor --json

# 1. What can be run, and on which account?
kfleet notebook list --json
kfleet account list --json          # usage.gpu_hours this quota week, plus quota_reset_at

# 2. Push. Returns as soon as Kaggle accepts the kernel.
kfleet run push <notebook.ipynb> --account <username> --json [--accelerator NvidiaTeslaT4]

# 3. Poll status. Wait at least 60 s between polls; runs take minutes to hours.
kfleet run status <job_id> --json

# 4. When status is COMPLETE, fetch the outputs.
kfleet run download <job_id> --json   # returns output_dir and the list of files

# On ERROR, read the logs to diagnose the problem before touching the notebook.
kfleet run logs <job_id> --json

# Only when the user asks to stop a run: deletes the kernel on Kaggle (see rule 8).
kfleet run stop <job_id> --yes --json   # stopped, job (CANCELLED), saved_outputs, cancelled_chunks

# Quota and outcome summary for the team.
kfleet report usage --json

# After a run is downloaded: params, metrics, CSV summaries, plots and log tail.
kfleet report run <job_id> --json
kfleet report compare <job_id> <job_id> ... --json    # e.g. the runs of a sweep
```

If a worker is running (`kfleet worker status --json` shows `"running": true`), it polls runs and
downloads outputs by itself, so a job may already be `DOWNLOADED` when you look. `run status` is still
fine to call; it just refreshes the same record.

`<job_id>` can also be the kernel slug (for example `nb-02-train`); a slug that was pushed more than once
means its newest job. If you leave it out, the most recent job is used. `run status` on a job that has
already finished (or whose slug was pushed again since) returns the stored record without asking Kaggle,
because Kaggle only reports a slug's newest run.

### Choosing an account

When the user doesn't name an account, pass `--account auto`. KaggleFleet then picks a `status == "valid"`
account with `usage.active_jobs < 2` and the most estimated quota left. The result has
`"auto_routed": true`, and `job.username` is the account it chose. Tell the user which account was used.
Kaggle allows only a couple of concurrent GPU sessions per account.
`usage` is an **estimate** from jobs launched through KaggleFleet, counted since the last weekly reset
(`quota_window_start`; the next one is `quota_reset_at`). Kaggle's quota page is authoritative.
GPU and TPU quotas are separate (`usage.gpu_hours`, `usage.tpu_hours`).

### Queueing runs

Use the queue when the user wants runs started later or in order (for example "train after data prep
finishes"). Queuing uses no quota; a running worker (`kfleet worker` or `kfleet serve`) pushes each item.

```bash
kfleet queue add 00_prep.ipynb --account alice --json            # returns item.id (q_...)
kfleet queue add 02_train.ipynb --after <item_or_job_id> --attach-outputs --json
kfleet queue list --json        # items with state, job_id, job_status, last_error; plus worker status
kfleet queue cancel <item_id> --json                              # PENDING items only
```

`queue add` accepts the same flags as `run push` (and runs the notebook preflight checks right away), plus
`--after ID` (repeatable), `--on-failure stop|continue`, `--priority N` and `--attach-outputs` (attach the
dependencies' outputs; runs on the dependencies' account). If `notes` says no worker is running, tell the
user the item won't start until they start one.

| Item state | Meaning |
|---|---|
| `PENDING` | Waiting for dependencies, a free session, quota, or a retry. `last_error` says which. |
| `DISPATCHING` | Being pushed right now |
| `DISPATCHED` | Pushed. Follow `job_id` with `run status`. |
| `FAILED` | Could not be pushed (`last_error`). Ask the user before queueing it again. |
| `SKIPPED` | A dependency failed and `on_failure` was `stop`, or (`chain_stopped: true`) an earlier chunk wrote the stop file |
| `CANCELLED` | Cancelled before it was pushed |

### Parameters, sweeps, long runs and pipelines

```bash
# Set notebook variables in the uploaded copy (JSON values; strings otherwise).
kfleet run push train.ipynb --param lr=3e-4 --param model=resnet50 --json

# One queued run per combination. Check the count with --dry-run first.
kfleet run sweep train.ipynb --grid lr=1e-4,3e-4 --grid seed=1,2 --account auto --dry-run --json
kfleet run sweep train.ipynb --grid lr=1e-4,3e-4 --grid seed=1,2 --account auto --json   # sweep_id, runs

# Longer than 12 h: up to 3 chunks on one account, each resuming from the previous chunk's output.
kfleet queue add train.ipynb --max-chains 3 --max-runtime 39600 --stop-file DONE --json

# Multi-stage pipeline from fleet.json (see examples/fleet.json).
kfleet pipeline validate fleet.json --json
kfleet pipeline run fleet.json --json          # pipeline.id (pl_...)
kfleet pipeline status [<id or name>] --json   # state RUNNING|COMPLETE|FAILED, stages_detail[]
kfleet pipeline cancel <id> --json             # cancels stages that have not started

# Upload a local folder as a private dataset and attach it to the run.
kfleet run push train.ipynb --local-data ./data --json
```

- `--param` names must be Python identifiers. The values are assigned in a cell placed right after the
  notebook's cell tagged `parameters` (or at the top), and also collected in `FLEET_PARAMS`.
- Chained runs get `FLEET_CHAIN_INDEX`, `FLEET_MAX_CHAINS` and `FLEET_RESUME_DIR` (the previous chunk's
  `/kaggle/working`, mounted read-only, or `None` for chunk 1). The notebook should save checkpoints to
  `/kaggle/working`, stop itself before `--max-runtime`, and write the `--stop-file` when training is
  done. A chunk that ends in `ERROR` stops the chain. Queue items show `chain_index` / `max_chains`.
- `--after` on a chained run waits for its last chunk. With `--attach-outputs` the dependent run uses the
  dependency's account; `--bridge` lets it run elsewhere by copying the outputs into a private dataset.

### Reports and the watchdog

- `report run` and `report compare` read local files only (download the outputs first). In the JSON,
  `report.metrics` is a flat map from JSON files named like `metrics.json` / `results.json`,
  `report.tables[]` summarizes CSVs (`numeric.<column>.last|min|max`), `report.progress` is the last
  `epoch X/Y` + `name=value` metrics seen in the logs, and `compare` puts each key's values in run order
  (`params[]`, `metrics[]`, `table_metrics[]`). Use `-f html -o FILE` for a self-contained page for humans.
  `--fetch-logs` makes one read-only Kaggle call.
- The worker checks each account's sign-in every few hours. An account whose credentials Kaggle rejects
  becomes `status: "invalid"`; tell the user to sign in again (`kfleet account login`), which needs a human.
  `kfleet watchdog --json` shows the last check per account. `kfleet watchdog check --json` probes now
  (read-only calls; `result` is `valid`, `invalid` or `unknown`, and `unknown` never changes a status).

### MCP server

If your client supports the Model Context Protocol, `kfleet mcp` serves the same commands as tools over
stdio (`list_accounts`, `list_notebooks`, `push_notebook`, `queue_job`, `list_queue`, `run_status`,
`run_logs`, `download_outputs`, `stop_run`, `run_report`, `compare_runs`, `usage_report`, `worker_status`,
`doctor`, and a few more). Tool results are the `--json` documents described here. The rules above apply
unchanged: `push_notebook` and `queue_job` use quota, and `stop_run` needs `confirm: true` and the user's
go-ahead.

### Job status values

| Status | Meaning | Next step |
|---|---|---|
| `QUEUED` / `RUNNING` | On Kaggle | Keep polling `run status` |
| `COMPLETE` | Finished successfully | `run download` |
| `DOWNLOADED` | Outputs are on disk (`job.output_dir`) | Done |
| `ERROR` | The push was rejected or the kernel failed. See `job.error_message`. | `run logs`, then fix and ask before pushing again |
| `CANCELLED` | Stopped on kaggle.com, or with `run stop` (`job.stopped_at` set) | Ask the user |

**Preflight.** `run push` checks the notebook and account before it pushes anything. If a check fails it
exits 1 with `{"success": false, "error": "...", "preflight": [{"level", "code", "message"}]}` and no
quota is used. Fix the cause. Use `--force` only when the user asks for it. Warnings that did not block
the push are in `job.preflight_warnings`.

A push can fail even when Kaggle accepted the request, for example with
`Maximum batch GPU session count of 2 reached`. That is reported as `"success": false` with the reason.
Use a different account or wait. Don't loop.

### JSON shapes (abridged)

```jsonc
// kfleet run push|status <...> --json
{ "success": true,
  "job": { "id": "job_20261121_101500_nb-02-train_3f2a", "kernel_id": "bob/nb-02-train",
           "kernel_slug": "nb-02-train", "account_id": "acc_bob_1a2b3c", "username": "bob",
           "status": "RUNNING", "accelerator": "NvidiaTeslaT4", "created_at": "...",
           "started_at": "...", "completed_at": null, "output_dir": null,
           "error_message": null, "last_log_snippet": "..." } }

// kfleet account list --json
{ "active_account_id": "acc_alice_9f8e7d", "quota_window_start": "2026-11-21T00:00:00+00:00",
  "quota_reset_at": "2026-11-28T00:00:00+00:00", "quota_resets_in_seconds": 486000,
  "accounts": [ { "id": "acc_alice_9f8e7d", "username": "alice", "label": "Alice",
                  "status": "valid", "active": true, "auth_type": "oauth_token",
                  "usage": { "gpu_hours": 3.2, "tpu_hours": 0.0, "active_jobs": 1 }, "credentials": {} } ] }

// kfleet queue add|cancel <...> --json   (list returns "items": [...], "counts", "worker")
{ "success": true,
  "item": { "id": "q_20261130_101500_nb-02-train_7c1d", "state": "PENDING", "job_id": null,
            "depends_on": ["q_20261130_101200_nb-00-data-p_3f2a"], "on_failure": "stop",
            "priority": 0, "attach_outputs": true, "attempts": 0, "next_attempt_at": null,
            "last_error": "waiting for queued q_20261130_101200_nb-00-data-p_3f2a",
            "notebook": "/home/me/project/notebooks/02_train.ipynb", "account": "auto",
            "job_status": null, "job_username": null },
  "notes": [] }

// any failure (exit code 1)
{ "error": "Job 'nope' not found in local history." }
```

### Notebooks on Kaggle

- Inputs are mounted read-only under `/kaggle/input/<dataset-slug>/`. Attach them with `--dataset owner/slug`,
  `--competition slug`, `--kernel-source owner/kernel-slug` or `--model ...`.
- Anything written to `/kaggle/working/` becomes the kernel's output, which is what `run download` fetches.
- A run is limited to Kaggle's session limit (currently 12 h). `--max-runtime SECONDS` sets a lower cap.
- To chain stages, attach the earlier kernel's output with `--kernel-source <user>/<slug>`.

---

## Part 2: working on this repository

- Layout: `src/kaggle_fleet/` (package), `tests/` (unittest, runs under pytest), `docs/`.
- The runtime is **standard library only**. Do not add runtime dependencies besides `kaggle`.
- Tests must never reach the network or a real Kaggle account. Mock `subprocess.run` or use the fake
  `kaggle` script pattern in `tests/test_link_login.py`. Use `tests/fixtures/notebooks/` for notebooks.
- Before you finish: `pytest` and `ruff check src tests` must pass.
- Security-sensitive areas need extra care and tests:
  - `account_manager.get_env_for_account` / `_ensure_private_home`: per-account isolation
  - `server/http_server.py` `_api_request_allowed`: cross-site and DNS-rebinding protection
  - `server/api_handlers.py` `_public`: secrets must never reach the browser
  - `scheduler.py` dispatch: never push a queue item twice (claim before push; an unknown push outcome is
    `FAILED`, never retried) and never exceed `MAX_ACCELERATOR_SESSIONS` per account
  - `worker.py`: one worker per state dir (`worker.lock`); state files stay `0600`
  - `scheduler.py` chaining and bridge: a chunk's successor is queued (idempotently) only after the chunk
    was pushed, and a bridge upload happens after the claim and before the push, so a failed upload
    retries with nothing pushed
  - `datasets.py`: never write into the user's folder (stage `dataset-metadata.json` plus symlinks),
    upload only as the dataset owner's account, and create datasets private
- Every new CLI command needs a `--json` output path that goes through `emit()` / `fail()` in `cli.py`.
- `run_reports.py` and the artifact browser (`/api/runs/:id/files`, `/report`) handle files written by
  notebooks, which are untrusted: escape all of it, embed images only as `data:` URIs in `<img>`, refuse
  symlinks and paths outside the output folder (`resolve_inside`), and only serve folders inside
  `runner.outputs_dir`. HTML reports go out with a `sandbox` CSP.
- `KaggleRunner.stop_job`: check the status before deleting (never delete a kernel whose run has ended),
  refuse a job whose slug was pushed again since, and leave the job unchanged when the delete fails.
  `save_job` must keep a stopped job stopped against stale copies saved by a concurrent poll.
- `account_bundle.py` / `account restore`: credentials never go to stdout, argv or disk unencrypted; the
  HMAC is verified before decrypting; restored account ids must be plain names (they become directory
  names under `envs/`). Never expose export or restore in the web panel, `/api/*` or the MCP server.
- `mcp_server.py`: stdout carries protocol frames only (`serve_stdio` moves fds 0/1 aside); tools run the
  `--json` CLI and must not include sign-in, account changes, credential export or settings.
- `watchdog.py` must only mark an account `invalid` when Kaggle rejected its credentials, never on a
  network error or rate limit, and must alert once per transition.
