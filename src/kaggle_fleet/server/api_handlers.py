"""
REST API request handlers and endpoint dispatchers for KaggleFleet.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from .. import __version__, config
from ..account_manager import AccountManager
from ..kaggle_runner import KaggleRunner, PreflightError, empty_usage, quota_info
from ..models import JobStatus, RunOptions
from ..monitor import LiveMonitor, MonitorStatusProvider
from ..notebook_manager import NotebookManager, validate_params
from ..output_manager import (
    OutputAdapter, OutputDownloadTaskManager, OutputError, ZipOutputManager,
)
from ..preflight import PreflightChecker
from ..registry import NotebookRegistry, RegistryError
from ..run_controller import (
    ControllerError,
    SaveAndRunAllController,
    SubmissionOutcomeUncertain,
)
from ..source_manager import SourceManager
from ..run_reports import (
    UnsafePathError,
    list_output_files,
    log_text,
    output_root,
    parse_progress,
    preview_file,
    resolve_inside,
)
from ..scheduler import JobQueue
from ..storage import StorageEngine
from ..worker import worker_status

@dataclass
class RawResponse:
    """A non-JSON response (the HTML run report). The HTTP layer sends it as-is."""

    body: bytes
    content_type: str
    headers: dict[str, str] = field(default_factory=dict)


# Generated report pages may only show inline styles and data: images, never run scripts.
REPORT_CSP = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; sandbox"


class ApiDispatcher:
    """Dispatches incoming JSON REST requests to core KaggleFleet managers."""

    def __init__(
        self,
        account_manager: AccountManager | None = None,
        notebook_manager: NotebookManager | None = None,
        runner: KaggleRunner | None = None,
        storage: StorageEngine | None = None,
        allow_command_config: bool = True,
        output_adapter: OutputAdapter | None = None,
        status_provider: MonitorStatusProvider | None = None,
        session_controllers: Mapping[str, Any] | None = None,
    ) -> None:
        # Configuring the shell-command notification channel runs commands on
        # this machine, so it is refused when the panel listens beyond loopback.
        self.allow_command_config = allow_command_config
        self.storage = storage or StorageEngine()
        self.account_manager = account_manager or AccountManager(storage=self.storage)
        self.notebook_manager = notebook_manager or NotebookManager()
        self.runner = runner or KaggleRunner(
            account_manager=self.account_manager,
            notebook_manager=self.notebook_manager,
            storage=self.storage,
        )
        self.registry = NotebookRegistry(storage=self.storage)
        self.source_manager = SourceManager()
        self.preflight = PreflightChecker(
            registry=self.registry,
            source_manager=self.source_manager,
            runner=self.runner,
            account_manager=self.account_manager,
            notebook_manager=self.notebook_manager,
        )
        self.controller = SaveAndRunAllController(
            storage=self.storage,
            runner=self.runner,
            registry=self.registry,
            source_manager=self.source_manager,
            preflight=self.preflight,
        )
        self.output_manager = ZipOutputManager(
            runner=self.runner, storage=self.storage, adapter=output_adapter
        )
        self.output_download_tasks = OutputDownloadTaskManager(self.output_manager)
        self.monitor = LiveMonitor(self.runner, status_provider=status_provider)
        from ..restart_manager import QueuedJobRestarter
        self.restarter = QueuedJobRestarter(
            self.runner, session_controllers=session_controllers
        )

    def dispatch(
        self,
        method: str,
        path: str,
        query_string: str = "",
        body_data: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        """Main dispatcher entrypoint: (HTTP status code, response dict or RawResponse)."""
        method = method.upper()
        clean_path = path.strip("/").split("/")
        # Path format: /api/<resource>/[sub_resource]/...
        if not clean_path or clean_path[0] != "api":
            return 404, {"error": "Not Found"}

        resource = clean_path[1] if len(clean_path) > 1 else ""
        query = parse_qs(query_string)

        try:
            if resource == "status":
                return self._handle_status(method)

            elif resource == "accounts":
                return self._handle_accounts(method, clean_path[2:], query, body_data or {})

            elif resource == "notebooks":
                return self._handle_notebooks(method, clean_path[2:], query, body_data or {})

            elif resource == "registry":
                return self._handle_registry(method, clean_path[2:], query, body_data or {})

            elif resource == "preflight":
                return self._handle_preflight(method, body_data or {})

            elif resource == "confirmations":
                return self._handle_confirmations(method, clean_path[2:], body_data or {})

            elif resource == "runs":
                return self._handle_runs(method, clean_path[2:], query, body_data or {})

            elif resource == "downloads":
                if method != "GET" or len(clean_path) != 3:
                    return 405, {"error": "GET /api/downloads/{task_id} is required"}
                task = self.output_download_tasks.get(clean_path[2])
                if task is None:
                    return 404, {"error": "Download task not found"}
                return 200, {"task": task}

            elif resource == "queue":
                return self._handle_queue(method, clean_path[2:], query, body_data or {})

            elif resource == "sweeps":
                return self._handle_sweeps(method, clean_path[2:], body_data or {})

            elif resource == "pipelines":
                return self._handle_pipelines(method, clean_path[2:], body_data or {})

            elif resource == "reports":
                return self._handle_reports(method, clean_path[2:], query)

            elif resource == "notifications":
                return self._handle_notifications(method, clean_path[2:], body_data or {})

            elif resource == "datasets":
                return self._handle_datasets(method, clean_path[2:], query, body_data or {})

            elif resource == "watchdog":
                return self._handle_watchdog(method, clean_path[2:], body_data or {})

            return 404, {"error": f"Unknown API endpoint: /{'/'.join(clean_path)}"}

        except ValueError as ve:
            return 400, {"error": str(ve)}
        except Exception as ex:
            return 500, {"error": f"Internal Server Error: {str(ex)}"}

    @staticmethod
    def _public(account) -> dict[str, Any]:
        """Account as JSON for the browser: tokens and API keys never leave the server."""
        d = account.to_dict()
        d["credentials"] = {}
        return d

    # -------------------------------------------------------------------------
    # /api/status
    # -------------------------------------------------------------------------
    def _handle_status(self, method: str) -> tuple[int, dict[str, Any]]:
        if method != "GET":
            return 405, {"error": "Method Not Allowed"}

        active_account = self.account_manager.get_active_account()
        accounts = self.account_manager.list_accounts()
        notebooks = self.notebook_manager.list_notebooks()

        # Check kaggle CLI version and path
        kaggle_bin = config.kaggle_bin()
        kaggle_cli_path = shutil.which(kaggle_bin)
        kaggle_version = "Unknown"
        kaggle_ok = False
        if kaggle_cli_path:
            try:
                proc = subprocess.run(
                    [kaggle_bin, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if proc.returncode == 0:
                    kaggle_version = proc.stdout.strip()
                    kaggle_ok = True
                else:
                    kaggle_version = proc.stderr.strip() or "Installed (Error running)"
            except Exception as e:
                kaggle_version = f"Error: {e}"

        return 200, {
            "version": __version__,
            "status": "ok",
            "kaggle_cli": {
                "installed": kaggle_ok,
                "path": kaggle_cli_path,
                "version": kaggle_version,
            },
            "active_account": self._public(active_account) if active_account else None,
            "total_accounts": len(accounts),
            "total_notebooks": len(notebooks),
            "base_hub_dir": str(self.storage.base_dir),
            "staging_dir": str(self.notebook_manager.staging_dir),
            "notebooks_dir": str(self.notebook_manager.notebooks_dir),
            "outputs_dir": str(self.runner.outputs_dir),
            "worker": worker_status(self.storage.base_dir),
        }

    # -------------------------------------------------------------------------
    # /api/accounts
    # -------------------------------------------------------------------------
    def _handle_accounts(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        # GET /api/accounts
        if not sub_path:
            if method == "GET":
                accounts = self.account_manager.list_accounts()
                active_id = self.account_manager.get_active_account_id()
                usage = self.runner.gpu_usage_by_account()
                out = []
                for a in accounts:
                    d = self._public(a)
                    d["usage"] = usage.get(a.id, empty_usage())
                    d["quota_actual"] = self.account_manager.get_actual_quota(a.id)
                    out.append(d)
                return 200, {
                    "accounts": out,
                    "active_account_id": active_id,
                    **quota_info(),
                }
            elif method == "POST":
                # Add account
                username = body.get("username", "").strip()
                if not username:
                    return 400, {"error": "Missing required 'username' field"}

                auth_type = body.get("auth_type", "api_key")
                credentials = body.get("credentials", {})
                if auth_type == "api_key" and not credentials.get("key"):
                    if "api_key" in body:
                        credentials["key"] = body["api_key"]
                    elif "key" in body:
                        credentials["key"] = body["key"]
                    else:
                        return 400, {"error": "Missing 'api_key' or credentials key"}

                label = body.get("label", username)
                make_active = bool(body.get("make_active", False))
                quota_notes = body.get("quota_notes", "30h weekly GPU")
                notes = body.get("notes", "")

                acc = self.account_manager.add_account(
                    label=label,
                    username=username,
                    auth_type=auth_type,
                    credentials=credentials,
                    make_active=make_active,
                    quota_notes=quota_notes,
                    notes=notes,
                )
                return 201, {"success": True, "account": self._public(acc)}
            else:
                return 405, {"error": "Method Not Allowed"}

        # POST /api/accounts/login -- sandboxed browser sign-in (blocks until done)
        if len(sub_path) == 1 and sub_path[0] == "login":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            try:
                acc = self.account_manager.login_oauth(
                    label=(body.get("label") or "").strip() or None,
                    make_active=bool(body.get("make_active", False)),
                    timeout=int(body.get("timeout", 600)),
                )
            except RuntimeError as e:
                return 409, {"error": str(e)}
            valid, msg = self.account_manager.test_account(acc.id)
            acc = self.account_manager.get_account(acc.id) or acc
            return 201, {"success": True, "account": self._public(acc), "valid": valid, "message": msg}

        # POST /api/accounts/login/{start,finish,cancel} -- sign in with a link + code.
        # The link can be opened in any browser profile or private window, so
        # any Kaggle account can be added, not just the one the browser uses.
        if len(sub_path) == 2 and sub_path[0] == "login":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            step = sub_path[1]
            try:
                if step == "start":
                    return 200, self.account_manager.start_link_login(
                        label=(body.get("label") or "").strip() or None,
                        make_active=bool(body.get("make_active", False)),
                    )
                if step == "finish":
                    acc = self.account_manager.finish_link_login(
                        str(body.get("session", "")), str(body.get("code", "")))
                    valid, msg = self.account_manager.test_account(acc.id)
                    acc = self.account_manager.get_account(acc.id) or acc
                    return 201, {"success": True, "account": self._public(acc),
                                 "valid": valid, "message": msg}
                if step == "cancel":
                    return 200, {"success": self.account_manager.cancel_link_login(
                        str(body.get("session", "")))}
            except RuntimeError as e:
                return 409, {"error": str(e)}
            return 404, {"error": f"Unknown login step '{step}'"}

        # Sub-endpoints: /api/accounts/import
        if len(sub_path) == 1 and sub_path[0] == "import":
            if method == "POST":
                imported = self.account_manager.import_existing_credentials()
                return 200, {
                    "success": True,
                    "imported_count": len(imported),
                    "accounts": [self._public(a) for a in imported],
                }
            return 405, {"error": "Method Not Allowed"}

        acc_id = sub_path[0]

        # POST /api/accounts/:id/quota/refresh
        if len(sub_path) == 3 and sub_path[1:] == ["quota", "refresh"]:
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            acc = self.account_manager.get_account(acc_id)
            if not acc:
                return 404, {"error": f"Account '{acc_id}' not found"}
            return 200, {
                "quota_actual": self.account_manager.get_actual_quota(
                    acc.id, force_refresh=True
                )
            }

        # DELETE /api/accounts/:id
        if len(sub_path) == 1 and method == "DELETE":
            ok = self.account_manager.delete_account(acc_id)
            if ok:
                return 200, {"success": True, "deleted_id": acc_id}
            return 404, {"error": f"Account '{acc_id}' not found"}

        # GET /api/accounts/:id
        if len(sub_path) == 1 and method == "GET":
            acc = self.account_manager.get_account(acc_id)
            if not acc:
                return 404, {"error": f"Account '{acc_id}' not found"}
            return 200, {"account": self._public(acc)}

        # Action sub-endpoints: /api/accounts/:id/switch or /api/accounts/:id/test
        if len(sub_path) == 2:
            action = sub_path[1]
            if action == "switch" and method == "POST":
                acc = self.account_manager.set_active_account(acc_id)
                return 200, {"success": True, "active_account_id": acc.id, "account": self._public(acc)}

            elif action == "update" and method == "POST":
                if not self.account_manager.get_account(acc_id):
                    return 404, {"error": f"Account '{acc_id}' not found"}
                fields = {k: str(body[k]).strip() for k in ("label", "quota_notes", "notes")
                          if body.get(k) is not None}
                if "label" in fields and not fields["label"]:
                    return 400, {"error": "label must not be empty"}
                acc = self.account_manager.update_account(acc_id, **fields)
                return 200, {"success": True, "account": self._public(acc)}

            elif action == "test" and method == "POST":
                acc = self.account_manager.get_account(acc_id)
                if not acc:
                    return 404, {"error": f"Account '{acc_id}' not found"}
                valid, msg = self.account_manager.test_account(acc.id)
                return 200, {"valid": valid, "message": msg, "status": "valid" if valid else "invalid"}

        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/notebooks
    # -------------------------------------------------------------------------
    def _handle_notebooks(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        body = body or {}

        # POST /api/notebooks/directory: change and persist the discovery root.
        if sub_path == ["directory"]:
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            raw_path = body.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                return 400, {"error": "Missing or invalid 'path' parameter"}
            try:
                candidate = Path(raw_path.strip()).expanduser().resolve(strict=True)
            except (OSError, RuntimeError, ValueError):
                return 400, {"error": "Notebook directory does not exist or cannot be resolved"}
            if not candidate.is_dir():
                return 400, {"error": "The selected notebook path is not a directory"}
            try:
                self.storage._atomic_write(
                    self.storage.base_dir / "notebooks_dir.json",
                    {"path": str(candidate)},
                    mode=0o600,
                )
            except Exception as exc:
                return 500, {"error": f"Could not save notebook directory ({type(exc).__name__})"}
            self.notebook_manager.set_notebooks_dir(candidate)
            notebooks = self.notebook_manager.list_notebooks()
            return 200, {
                "notebooks": [n.to_dict() for n in notebooks],
                "directory": str(candidate),
                "count": len(notebooks),
            }

        if method != "GET":
            return 405, {"error": "Method Not Allowed"}

        # GET /api/notebooks
        if not sub_path:
            custom_dir = query.get("path", [None])[0]
            target_path = Path(custom_dir) if custom_dir else None
            notebooks = self.notebook_manager.list_notebooks(directory=target_path)
            return 200, {
                "notebooks": [n.to_dict() for n in notebooks],
                "directory": str(target_path or self.notebook_manager.notebooks_dir),
            }

        # GET /api/notebooks/:name
        nb_name = sub_path[0]
        try:
            info, data = self.notebook_manager.inspect_notebook(nb_name)
            cells = data.get("cells", [])
            preview = []
            for cell in cells[:5]:
                ctype = cell.get("cell_type", "")
                src = cell.get("source", [])
                src_str = "".join(src) if isinstance(src, list) else src
                preview.append({
                    "cell_type": ctype,
                    "preview": src_str[:200],
                })
            return 200, {
                "notebook": info.to_dict(),
                "cell_preview": preview,
            }
        except FileNotFoundError:
            return 404, {"error": f"Notebook '{nb_name}' not found"}
        except Exception as e:
            return 400, {"error": f"Failed to parse notebook: {e}"}

    @staticmethod
    def _sources(body: dict[str, Any], key: str) -> list[str]:
        value = body.get(key) or []
        if isinstance(value, str):
            value = value.split(",")
        if not isinstance(value, list):
            raise ValueError(f"'{key}' must be a list of strings")
        return [str(v).strip() for v in value if str(v).strip()]

    def _run_options(self, body: dict[str, Any]) -> tuple[RunOptions, int | None]:
        """RunOptions and the run-time cap (seconds) from a POST /api/runs or /api/queue body."""
        # Kernel run-time cap on Kaggle (`kernels push -t`). Empty -> 12h session limit.
        max_hours = body.get("max_runtime_hours")
        max_runtime = int(float(max_hours) * 3600) if max_hours not in (None, "") else None
        options = RunOptions(
            notebook=body.get("notebook"),
            account_id=body.get("account_id"),
            title=body.get("title"),
            slug=body.get("slug"),
            accelerator=body.get("accelerator", "NvidiaTeslaT4"),
            enable_gpu=bool(body.get("enable_gpu", True)),
            enable_internet=bool(body.get("enable_internet", True)),
            dataset_sources=self._sources(body, "dataset_sources"),
            competition_sources=self._sources(body, "competition_sources"),
            kernel_sources=self._sources(body, "kernel_sources"),
            model_sources=self._sources(body, "model_sources"),
            auto_download=bool(body.get("auto_download", True)),
            strip_outputs=bool(body.get("strip_outputs", False)),
            force=bool(body.get("force", False)),
            params=self._params(body.get("params")),
        )
        return options, max_runtime

    def _sync_local_data(self, options: RunOptions, folders: list[str]
                         ) -> tuple[bool, list[dict[str, Any]]]:
        """
        Upload each folder as a private dataset of the run's account and attach
        it (like `run push --local-data`). Preflight runs first, so nothing is
        uploaded for a push that would be blocked.
        """
        from ..datasets import DatasetManager, slug_for_dir

        for folder in folders:
            if not Path(folder).expanduser().is_dir():
                raise FileNotFoundError(f"Folder '{folder}' not found")
        account, auto = self.runner.resolve_account(options.account_id, options)
        checks = self.runner.preflight_check(options, account)
        if any(c["level"] == "error" for c in checks):
            raise PreflightError(checks)
        options.account_id = account.id
        datasets = DatasetManager(self.runner)
        results = []
        for folder in folders:
            ref = f"{account.username}/{slug_for_dir(folder)}"
            results.append(datasets.sync(str(Path(folder).expanduser()), ref, account,
                                         message="Synced from the KaggleFleet web panel"))
            options.dataset_sources = list(dict.fromkeys([*options.dataset_sources, ref]))
        return auto, results

    @staticmethod
    def _params(value: Any) -> dict[str, Any]:
        """`params` as an object, or as a list of "KEY=VALUE" strings (parsed like `--param`)."""
        if isinstance(value, list):
            from ..notebook_manager import parse_param
            out: dict[str, Any] = {}
            for item in value:
                if str(item).strip():
                    key, val = parse_param(str(item))
                    out[key] = val
            return out
        return validate_params(value)

    @staticmethod
    def _chain_args(body: dict[str, Any]) -> dict[str, Any]:
        return {"max_chains": int(body.get("max_chains", 1) or 1),
                "chain_stop_file": body.get("stop_file") or None}

    # -------------------------------------------------------------------------
    # /api/queue
    # -------------------------------------------------------------------------
    def _handle_queue(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        queue = JobQueue(self.runner)
        if not sub_path:
            if method == "GET":
                include_all = query.get("all", ["false"])[0].lower() in ("true", "1")
                return 200, {
                    "items": [queue.public(i) for i in queue.list(include_finished=include_all)],
                    "counts": queue.counts(),
                    "worker": worker_status(self.storage.base_dir),
                }
            if method == "POST":
                if not body.get("notebook"):
                    return 400, {"error": "Missing 'notebook' parameter"}
                options, max_runtime = self._run_options(body)
                after = body.get("depends_on") or body.get("after") or []
                if isinstance(after, str):
                    after = [after]
                try:
                    item = queue.add(
                        options,
                        depends_on=[str(a) for a in after],
                        on_failure=str(body.get("on_failure", "stop")),
                        priority=int(body.get("priority", 0) or 0),
                        attach_outputs=bool(body.get("attach_outputs") or body.get("bridge_outputs")),
                        bridge_outputs=bool(body.get("bridge_outputs", False)),
                        max_runtime=max_runtime,
                        long_run=bool(body.get("long_run", False)),
                        **self._chain_args(body),
                    )
                except PreflightError as e:
                    return 409, {"error": str(e), "preflight": e.checks}
                except FileNotFoundError as e:
                    return 404, {"error": str(e)}
                except ValueError as e:
                    return 400, {"error": str(e)}
                except OSError as e:
                    return 400, {"error": str(e)}
                return 201, {"success": True, "item": queue.public(item)}
            if method == "DELETE":
                return 200, {"success": True,
                             **queue.clear(pending=query.get("pending", ["false"])[0].lower()
                                           in ("true", "1"))}
            return 405, {"error": "Method Not Allowed"}

        item_id = sub_path[0]
        if len(sub_path) == 1 and method == "GET":
            item = queue.get(item_id)
            if not item:
                return 404, {"error": f"Queue item '{item_id}' not found"}
            return 200, {"item": queue.public(item)}
        if len(sub_path) == 2 and sub_path[1] == "priority":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            try:
                item = queue.set_priority(item_id, int(body.get("priority", 0)))
            except LookupError as e:
                return 404, {"error": str(e)}
            return 200, {"success": True, "item": queue.public(item)}
        if len(sub_path) == 1 and method == "DELETE":
            try:
                item = queue.cancel(item_id)
            except LookupError as e:
                return 404, {"error": str(e)}
            except ValueError as e:
                return 409, {"error": str(e)}
            return 200, {"success": True, "item": queue.public(item)}
        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/sweeps
    # -------------------------------------------------------------------------
    def _handle_sweeps(self, method: str, sub_path: list[str], body: dict[str, Any]
                       ) -> tuple[int, dict[str, Any]]:
        from ..sweeps import DEFAULT_MAX_RUNS, parse_grid, plan_sweep

        queue = JobQueue(self.runner)
        if sub_path:
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            items = queue.group_items(sub_path[0])
            if not items:
                return 404, {"error": f"Sweep '{sub_path[0]}' not found in the queue"}
            return 200, {"sweep_id": sub_path[0], "items": [queue.public(i) for i in items]}
        if method != "POST":
            return 405, {"error": "Method Not Allowed"}
        if not body.get("notebook"):
            return 400, {"error": "Missing 'notebook' parameter"}
        grid = body.get("grid")
        if not isinstance(grid, dict):
            return 400, {"error": "'grid' must be an object of NAME: [values]"}
        options, max_runtime = self._run_options(body)
        try:
            group, items = plan_sweep(
                queue, options, parse_grid(grid),
                max_runs=int(body.get("max_runs", DEFAULT_MAX_RUNS) or DEFAULT_MAX_RUNS),
                priority=int(body.get("priority", 0) or 0), max_runtime=max_runtime,
                **self._chain_args(body))
        except PreflightError as e:
            return 409, {"error": str(e), "preflight": e.checks}
        except FileNotFoundError as e:
            return 404, {"error": str(e)}
        dry_run = bool(body.get("dry_run", False))
        if not dry_run:
            queue.add_many(items)
        return (200 if dry_run else 201), {
            "success": True, "dry_run": dry_run, "sweep_id": group, "count": len(items),
            "runs": [{"item_id": i.id, "slug": i.options["slug"], "params": i.options["params"]}
                     for i in items],
        }

    # -------------------------------------------------------------------------
    # /api/pipelines
    # -------------------------------------------------------------------------
    def _handle_pipelines(self, method: str, sub_path: list[str], body: dict[str, Any]
                          ) -> tuple[int, dict[str, Any]]:
        from ..pipelines import PipelineError, PipelineManager

        pm = PipelineManager(self.runner)
        if not sub_path:
            if method == "GET":
                return 200, {"pipelines": [
                    {k: r.get(k) for k in ("id", "name", "state", "created_at", "finished_at")}
                    for r in pm.list()]}
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            defn = body.get("definition")
            if not isinstance(defn, dict):
                return 400, {"error": "'definition' must be a pipeline object (the contents of fleet.json)"}
            try:
                if body.get("validate_only") or body.get("dry_run"):
                    return 200, {"success": True, **pm.validate(defn)}
                record = pm.run(defn, source="api")
            except PipelineError as e:
                return 400, {"error": str(e), "errors": e.errors}
            return 201, {"success": True, "pipeline": record}

        record = pm.get(sub_path[0])
        if record is None:
            return 404, {"error": f"Pipeline '{sub_path[0]}' not found"}
        if len(sub_path) == 1 and method == "GET":
            return 200, {"pipeline": pm.status(record)}
        if len(sub_path) == 1 and method == "DELETE":
            return 200, {"success": True, **pm.cancel(record)}
        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # Artifact browser and reports
    # -------------------------------------------------------------------------
    def _job_root(self, job_id: str) -> tuple[Any, Path | None, tuple[int, dict[str, Any]] | None]:
        """(job, output folder, error response). Only folders inside `outputs_dir` are served."""
        job = self.runner.get_job(job_id)
        if not job:
            return None, None, (404, {"error": f"Job '{job_id}' not found"})
        root = output_root(job, self.runner.outputs_dir)
        if root is None:
            return job, None, None
        try:
            root.relative_to(self.runner.outputs_dir.resolve())
        except ValueError:
            return job, None, (403, {"error": f"Outputs are in {root}, outside the panel's outputs "
                                              f"folder ({self.runner.outputs_dir}), so they are not "
                                              "served. Use `kfleet report run` on the command line."})
        return job, root, None

    def _files(self, job_id: str, rel: str) -> tuple[int, dict[str, Any]]:
        job, root, err = self._job_root(job_id)
        if err:
            return err
        if root is None:
            return 200, {"job_id": job.id, "output_dir": None, "files": [], "truncated": False}
        if not rel:
            files, truncated = list_output_files(root)
            return 200, {"job_id": job.id, "output_dir": str(root), "files": files,
                         "truncated": truncated}
        try:
            path = resolve_inside(root, rel)
        except UnsafePathError as e:
            return 403, {"error": str(e)}
        if not path.is_file():
            return 404, {"error": f"File '{rel}' not found"}
        return 200, {"job_id": job.id, "path": rel, **preview_file(path)}

    def _run_report(self, job_id: str, fmt: str) -> tuple[int, Any]:
        from ..run_reports import build_run_report, render_run_report

        job, root, err = self._job_root(job_id)
        if err:
            return err
        if fmt not in ("json", "md", "html"):
            return 400, {"error": "format must be json, md or html"}
        data = build_run_report(self.runner, job)
        if fmt == "html":
            return 200, RawResponse(render_run_report(data, "html").encode("utf-8"),
                                    "text/html; charset=utf-8",
                                    {"Content-Security-Policy": REPORT_CSP})
        out: dict[str, Any] = {"report": data}
        if fmt == "md":
            out["rendered"] = render_run_report(data, "md")
        return 200, out

    def _handle_reports(self, method: str, sub_path: list[str], query: dict[str, list[str]]
                        ) -> tuple[int, Any]:
        if method != "GET":
            return 405, {"error": "Method Not Allowed"}
        kind = sub_path[0] if sub_path else ""
        if kind == "usage":
            from ..reports import build_usage_report, render_report
            data = build_usage_report(self.runner, since=query.get("since", ["week"])[0])
            if query.get("format", ["json"])[0] == "html":
                return 200, RawResponse(render_report(data, "html").encode("utf-8"),
                                        "text/html; charset=utf-8",
                                        {"Content-Security-Policy": REPORT_CSP})
            return 200, {"report": data}
        if kind == "compare":
            from ..run_reports import build_compare_report, find_job, render_run_report
            refs = [r.strip() for v in query.get("jobs", []) for r in v.split(",") if r.strip()]
            jobs = []
            for ref in refs:
                job = find_job(self.runner, ref)
                if job is None:
                    return 404, {"error": f"Job '{ref}' not found"}
                if job.id not in [j.id for j in jobs]:
                    jobs.append(job)
            if len(jobs) < 2:
                return 400, {"error": "Pass at least two different jobs: ?jobs=id1,id2"}
            data = build_compare_report(self.runner, jobs)
            if query.get("format", ["json"])[0] == "html":
                return 200, RawResponse(render_run_report(data, "html").encode("utf-8"),
                                        "text/html; charset=utf-8",
                                        {"Content-Security-Policy": REPORT_CSP})
            return 200, {"report": data}
        return 404, {"error": "Unknown report; use /api/reports/usage or /api/reports/compare"}

    # -------------------------------------------------------------------------
    # /api/watchdog
    # -------------------------------------------------------------------------
    def _handle_watchdog(self, method: str, sub_path: list[str], body: dict[str, Any]
                         ) -> tuple[int, dict[str, Any]]:
        from ..watchdog import OpsWatchdog

        wd = OpsWatchdog(self.runner)
        if not sub_path:
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            return 200, wd.status()
        action = sub_path[0]
        if method != "POST":
            return 405, {"error": "Method Not Allowed"}
        if action == "check":
            only = body.get("account_id") or None
            return 200, {"success": True, "results": wd.check_accounts(force=True, only=only)}
        if action == "config":
            def num(key: str) -> float | None:
                v = body.get(key)
                return None if v in (None, "") else float(v)
            settings = wd.configure(auth_check_hours=num("auth_check_hours"),
                                    digest_hours_before_reset=num("digest_hours_before_reset"))
            return 200, {"success": True, "settings": settings}
        if action == "digest":
            if body.get("send"):
                result = wd.send_digest(force=True)
                if not result["sent"]:
                    return 409, {"error": result["reason"]}
                return 200, {"success": True, **result}
            return 200, {"success": True, "sent": False, **wd.build_digest()}
        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/notifications
    # -------------------------------------------------------------------------
    def _notifier(self) -> Any:
        from ..notifications import Notifier

        n = Notifier(self.storage.base_dir / "notifications.json")
        n.load_env()
        return n

    def _notification_config(self, notifier: Any) -> dict[str, Any]:
        """Masked settings only: bot tokens and webhook URLs never reach the browser."""
        return {**notifier.public_config(), "command_allowed": self.allow_command_config}

    def _handle_notifications(self, method: str, sub_path: list[str], body: dict[str, Any]
                              ) -> tuple[int, dict[str, Any]]:
        from ..notifications import CHANNELS, get_notifier

        notifier = self._notifier()
        if not sub_path:
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            return 200, self._notification_config(notifier)
        channel = sub_path[0]
        if len(sub_path) != 1:
            return 404, {"error": "Endpoint Not Found"}
        if method == "DELETE":
            if channel not in CHANNELS:
                return 404, {"error": f"Unknown channel '{channel}'"}
            if channel == "command" and not self.allow_command_config:
                return 403, {"error": "The command channel can only be changed from the CLI or a "
                                      "panel bound to 127.0.0.1."}
            if not notifier.remove_channel(channel):
                return 404, {"error": f"Channel '{channel}' is not configured"}
        elif method != "POST":
            return 405, {"error": "Method Not Allowed"}
        elif channel == "telegram":
            notifier.configure_telegram(str(body.get("bot_token") or ""), str(body.get("chat_id") or ""))
        elif channel == "webhook":
            notifier.configure_webhook(str(body.get("url") or ""))
        elif channel == "command":
            if not self.allow_command_config:
                return 403, {"error": "The command channel can only be changed from the CLI or a "
                                      "panel bound to 127.0.0.1."}
            notifier.configure_command(str(body.get("run") or ""))
        elif channel == "events":
            events = body.get("events")
            if not isinstance(events, list):
                return 400, {"error": "'events' must be a list"}
            notifier.set_events([str(e) for e in events])
        elif channel == "test":
            results = notifier.test()
            return 200, {"success": all(r.get("ok") for r in results), "results": results}
        else:
            return 404, {"error": "Endpoint Not Found"}
        # Use the new settings for runs this server watches (the worker reloads every tick).
        self.runner.notifier = get_notifier(self.storage.base_dir / "notifications.json")
        return 200, {"success": True, **self._notification_config(self._notifier())}

    # -------------------------------------------------------------------------
    # /api/datasets
    # -------------------------------------------------------------------------
    def _dataset_account(self, ref: str | None, account_id: str | None) -> Any:
        from ..datasets import parse_dataset_ref

        mgr = self.account_manager
        if account_id:
            acc = mgr.get_account(account_id)
            if acc is None:
                raise ValueError(f"Account '{account_id}' not found.")
            return acc
        if ref and "/" in ref:
            owner, _ = parse_dataset_ref(ref)
            acc = mgr.get_account(owner)
            if acc is None:
                raise ValueError(f"No account '{owner}' here to upload as; choose an account.")
            return acc
        acc = mgr.get_active_account()
        if acc is None:
            raise ValueError("No active account; choose an account.")
        return acc

    def _handle_datasets(self, method: str, sub_path: list[str], query: dict[str, list[str]],
                         body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        from ..datasets import DatasetManager, slug_for_dir

        action = sub_path[0] if sub_path else ""
        if action == "status" and method == "GET":
            ref = (query.get("ref", [""])[0] or "").strip()
            if not ref:
                return 400, {"error": "Pass ?ref=owner/slug"}
            account = self._dataset_account(ref, query.get("account_id", [None])[0])
            if "/" not in ref:
                ref = f"{account.username}/{ref}"
            state = DatasetManager(self.runner).status(ref, account)
            return 200, {"ref": ref, "exists": state is not None, "status": state,
                         "username": account.username}
        if action == "sync" and method == "POST":
            folder = str(body.get("path") or "").strip()
            if not folder:
                return 400, {"error": "Missing 'path' (a folder on the server's machine)"}
            if not Path(folder).expanduser().is_dir():
                return 404, {"error": f"Folder '{folder}' not found"}
            ref = (body.get("slug") or "").strip() or None
            account = self._dataset_account(ref, body.get("account_id") or None)
            if not ref:
                ref = f"{account.username}/{slug_for_dir(folder)}"
            elif "/" not in ref:
                ref = f"{account.username}/{ref}"
            try:
                result = DatasetManager(self.runner).sync(
                    str(Path(folder).expanduser()), ref, account, title=body.get("title") or None,
                    message=body.get("message") or "Synced from the KaggleFleet web panel",
                    wait=bool(body.get("wait", True)))
            except (RuntimeError, OSError) as e:
                return 502, {"error": f"Dataset sync failed: {e}"}
            return 201, {"success": True, "dataset": result}
        return 404, {"error": "Use GET /api/datasets/status or POST /api/datasets/sync"}

    def _handle_registry(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        if not sub_path:
            if method == "GET":
                entries = self.registry.list(
                    owner_type=query.get("owner_type", [None])[0],
                    source_mode=query.get("source_mode", [None])[0],
                )
                return 200, {"notebooks": [e.to_dict() for e in entries]}
            if method == "POST":
                try:
                    entry = self.registry.register(
                        owner_type=body.get("owner_type", "PERSONAL"),
                        source_mode=body.get("source_mode", "LOCAL_WORKSPACE"),
                        notebook_url=body.get("notebook_url", ""),
                        local_path=body.get("local_path"),
                        account_id=body.get("account_id"),
                        dataset=body.get("dataset", ""),
                        experiment_code=body.get("experiment_code", ""),
                        seed=body.get("seed"),
                        monitoring_enabled=bool(body.get("monitoring_enabled", True)),
                        notes=body.get("notes", ""),
                        notebook_id=body.get("notebook_id"),
                        remote_version=body.get("remote_version"),
                    )
                except RegistryError as e:
                    return 400, {"error": str(e)}
                return 201, {"success": True, "notebook": entry.to_dict()}
            return 405, {"error": "Method Not Allowed"}

        notebook_id = sub_path[0]
        if method == "GET":
            entry = self.registry.get(notebook_id)
            if not entry:
                return 404, {"error": f"Notebook '{notebook_id}' is not registered"}
            return 200, {"notebook": entry.to_dict()}
        if method == "DELETE":
            if not self.registry.remove(notebook_id):
                return 404, {"error": f"Notebook '{notebook_id}' is not registered"}
            return 200, {"success": True, "removed": notebook_id}
        return 405, {"error": "Method Not Allowed"}

    # -------------------------------------------------------------------------
    # /api/preflight and /api/confirmations
    # -------------------------------------------------------------------------
    def _handle_preflight(self, method: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if method != "POST":
            return 405, {"error": "Method Not Allowed"}

        notebook = body.get("notebook")
        if not isinstance(notebook, str) or not notebook.strip():
            return 400, {"error": "Missing or invalid 'notebook' parameter"}

        # This endpoint creates exactly one Save & Run All confirmation.
        # Multi-chain and local dataset upload remain available only through
        # their existing, separate workflows.
        local_data = body.get("local_data")
        if local_data not in (None, "", []):
            return 422, {
                "error": (
                    "local_data upload is not supported by the confirmation flow. "
                    "No dataset was uploaded."
                )
            }

        chains = body.get("max_chains", 1)
        if isinstance(chains, bool) or not isinstance(chains, int) or chains != 1:
            return 422, {
                "error": (
                    "Save & Run All confirmation supports exactly one run. "
                    "Use the Queue workflow for chained runs."
                )
            }

        if body.get("stop_file"):
            return 422, {
                "error": "stop_file is only supported by the Queue/chaining workflow."
            }

        if body.get("force", False) is not False:
            return 422, {
                "error": (
                    "The confirmation flow does not allow force to bypass "
                    "blocking Preflight checks."
                )
            }

        def boolean_field(name: str, default: bool) -> bool:
            value = body.get(name, default)
            if not isinstance(value, bool):
                raise ValueError(f"'{name}' must be a JSON boolean")
            return value

        # Accept either runtime seconds or hours, never both.
        raw_seconds = body.get("max_runtime")
        raw_hours = body.get("max_runtime_hours")
        if raw_seconds not in (None, "") and raw_hours not in (None, ""):
            return 400, {
                "error": "Specify only one of max_runtime or max_runtime_hours."
            }

        max_runtime = None
        try:
            if raw_hours not in (None, ""):
                if isinstance(raw_hours, bool):
                    raise ValueError("max_runtime_hours must be numeric")
                hours = float(raw_hours)
                if not math.isfinite(hours) or hours <= 0:
                    raise ValueError("max_runtime_hours must be a positive finite number")
                max_runtime = int(hours * 3600)
            elif raw_seconds not in (None, ""):
                if isinstance(raw_seconds, bool):
                    raise ValueError("max_runtime must be an integer number of seconds")
                seconds_value = float(raw_seconds)
                if (
                    not math.isfinite(seconds_value)
                    or seconds_value != int(seconds_value)
                ):
                    raise ValueError("max_runtime must be an integer number of seconds")
                max_runtime = int(seconds_value)

            if (
                max_runtime is not None
                and not 1 <= max_runtime <= config.KAGGLE_SESSION_LIMIT_SECONDS
            ):
                raise ValueError(
                    "Runtime must be between 1 second and "
                    f"{config.KAGGLE_SESSION_LIMIT_SECONDS} seconds."
                )

            payload = self.controller.prepare(
                notebook.strip(),
                account_id=body.get("account_id"),
                source_mode=body.get("source_mode"),
                accelerator=body.get("accelerator", "NvidiaTeslaT4"),
                dataset_sources=self._sources(body, "dataset_sources"),
                competition_sources=self._sources(body, "competition_sources"),
                kernel_sources=self._sources(body, "kernel_sources"),
                model_sources=self._sources(body, "model_sources"),
                params=self._params(body.get("params")),
                max_runtime=max_runtime,
                title=body.get("title"),
                slug=body.get("slug"),
                version_label=body.get("version_label"),
                enable_internet=boolean_field("enable_internet", True),
                strip_outputs=boolean_field("strip_outputs", False),
                auto_download=boolean_field("auto_download", False),
            )
        except ControllerError as exc:
            return 422, {"error": str(exc)}
        except (ValueError, TypeError) as exc:
            return 400, {"error": str(exc)}

        return (200 if payload.get("ok") else 422), payload

    def _handle_confirmations(
        self,
        method: str,
        sub_path: list[str],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        if not sub_path:
            if method == "GET":
                records = []
                for record in self.controller.list():
                    safe = dict(record)
                    safe.pop("token", None)
                    records.append(safe)
                return 200, {"confirmations": records}
            return 405, {"error": "Method Not Allowed"}

        if len(sub_path) == 1 and sub_path[0] == "recovery-required":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            return 200, {"confirmations": self.controller.recovery_required()}

        confirmation_id = sub_path[0]
        record = self.controller.get(confirmation_id)
        if not record:
            return 404, {"error": f"Confirmation '{confirmation_id}' not found"}

        if len(sub_path) == 1 and method == "GET":
            safe = dict(record)
            safe.pop("token", None)
            return 200, {"confirmation": safe}

        if len(sub_path) == 2 and sub_path[1] == "confirm" and method == "POST":
            try:
                job = self.controller.confirm(confirmation_id, token=body.get("token"))
            except SubmissionOutcomeUncertain as e:
                return 202, {
                    "success": False,
                    "uncertain": True,
                    "retry_safe": False,
                    "confirmation_id": e.confirmation_id,
                    "job_id": e.job_id,
                    "job": None,
                    "message": str(e),
                }
            except ControllerError as e:
                return 409, {"error": str(e)}
            except Exception as e:
                return 500, {"error": f"Submit failed: {e}"}
            uncertain = bool(job.status_uncertain or job.status == JobStatus.UNKNOWN)
            if uncertain:
                return 202, {
                    "success": False,
                    "uncertain": True,
                    "retry_safe": False,
                    "message": (
                        "Kaggle may have received the push. Inspect Kaggle and refresh "
                        "this job's status; do not submit another run yet."
                    ),
                    "job": job.to_dict(),
                }
            return 201, {"success": job.status != JobStatus.ERROR, "job": job.to_dict()}

        if len(sub_path) == 2 and sub_path[1] == "reconcile" and method == "POST":
            resolution = body.get("resolution")
            try:
                if resolution == "not_submitted":
                    resolved = self.controller.reconcile_not_submitted(
                        confirmation_id,
                        acknowledgement=body.get("acknowledgement", ""),
                        note=body.get("note", ""),
                    )
                    return 200, {
                        "success": True,
                        "confirmation": {
                            key: value for key, value in resolved.items() if key != "token"
                        },
                        "message": (
                            "Reservation released. The old confirmation remains single-use; "
                            "run a new preflight before any future submission."
                        ),
                    }

                if resolution == "acknowledged_status":
                    job = self.controller.reconcile_acknowledged_status(
                        confirmation_id,
                        acknowledgement=body.get("acknowledgement", ""),
                        remote_version_id=body.get("remote_version_id", ""),
                        observed_status=body.get("observed_status", ""),
                        note=body.get("note", ""),
                    )
                    resolved = self.controller.get(confirmation_id) or {}
                    safe = {key: value for key, value in resolved.items() if key != "token"}
                    return 200, {
                        "success": True,
                        "job": job.to_dict(),
                        "confirmation": safe,
                        "message": (
                            f"Observed status {job.status} recorded for already "
                            f"push-acknowledged Kaggle version {job.remote_version_after} "
                            f"on {job.kernel_id}. The push acknowledgement and consumed "
                            "confirmation remain preserved. "
                            + (
                                "Because this is a terminal status, the job no longer counts "
                                "as an active accelerator session."
                                if job.status in (JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED)
                                else "The job continues to reserve an active accelerator session."
                            )
                        ),
                    }

                if resolution == "submitted":
                    job = self.controller.reconcile_submitted(
                        confirmation_id,
                        acknowledgement=body.get("acknowledgement", ""),
                        remote_version_id=body.get("remote_version_id", ""),
                        observed_status=body.get("observed_status", ""),
                        note=body.get("note", ""),
                    )
                    resolved = self.controller.get(confirmation_id) or {}
                    safe = {key: value for key, value in resolved.items() if key != "token"}
                    return 200, {
                        "success": True,
                        "job": job.to_dict(),
                        "confirmation": safe,
                        "message": (
                            f"Kaggle version {job.remote_version_after} was manually attached "
                            f"to {job.kernel_id} as {job.status}. "
                            + (
                                "This terminal status no longer consumes an active accelerator "
                                "session slot. "
                                if job.status in (JobStatus.COMPLETE, JobStatus.ERROR, JobStatus.CANCELLED)
                                else "This non-terminal status continues to reserve an active accelerator session. "
                            )
                            + "Exact-version status refresh, logs and output download remain available "
                            "through the numeric version selector. Stop/delete remains disabled "
                            "because Kaggle deletes the entire kernel, not one version."
                        ),
                    }

                return 400, {
                    "error": "resolution must be 'not_submitted', 'submitted', or 'acknowledged_status'."
                }
            except ControllerError as exc:
                return 409, {"error": str(exc)}

        if len(sub_path) == 2 and sub_path[1] == "cancel" and method == "POST":
            return 200, {"success": self.controller.cancel(confirmation_id),
                         "confirmation_id": confirmation_id}

        return 404, {"error": "Endpoint Not Found"}

    # -------------------------------------------------------------------------
    # /api/runs
    # -------------------------------------------------------------------------
    def _handle_runs(
        self,
        method: str,
        sub_path: list[str],
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        # GET /api/runs
        if not sub_path:
            if method == "GET":
                limit_str = query.get("limit", ["50"])[0]
                try:
                    limit = max(1, min(int(limit_str), 500))
                except (TypeError, ValueError):
                    limit = 50

                offset_str = query.get("offset", ["0"])[0]
                try:
                    offset = max(0, int(offset_str))
                except (TypeError, ValueError):
                    offset = 0

                acc_filter = (query.get("account", [None])[0] or "").strip() or None
                statuses = [
                    status.strip().upper()
                    for value in query.get("status", [])
                    for status in value.split(",")
                    if status.strip()
                ]
                search = query.get("q", [""])[0]

                page = self.runner.query_jobs(
                    account_id=acc_filter,
                    statuses=statuses or None,
                    search=search,
                    offset=offset,
                    limit=limit,
                )

                out = []
                for j in page["jobs"]:
                    d = j.to_dict()
                    # From the stored log snippet only; no Kaggle call.
                    d["progress"] = (parse_progress(j.last_log_snippet)
                                     if j.status in (
                                         JobStatus.SUBMITTED,
                                         JobStatus.QUEUED,
                                         JobStatus.RUNNING,
                                     ) else None)
                    d.update(self.restarter.describe(j))
                    out.append(d)

                return 200, {
                    "jobs": out,
                    "total": page["total"],
                    "offset": offset,
                    "limit": limit,
                    "counts": page["counts"],
                }

            elif method == "POST":
                return 410, {
                    "error": (
                        "Direct submission through POST /api/runs is disabled. "
                        "Use POST /api/preflight, review the report, then POST "
                        "/api/confirmations/{confirmation_id}/confirm with its token."
                    ),
                    "requires_confirmation": True,
                }
            else:
                return 405, {"error": "Method Not Allowed"}

        job_id = sub_path[0]

        # GET /api/runs/:id
        if len(sub_path) == 1 and method == "GET":
            # Refresh status if requested or if job is currently active
            refresh = query.get("refresh", ["false"])[0].lower() in ["true", "1"]
            job = self.runner.get_job(job_id)
            if not job:
                return 404, {"error": f"Job '{job_id}' not found"}

            external_reconciliation = bool(
                job.run_origin == "external"
                and job.external_run_key
                and not getattr(job, "external_run_superseded", False)
                and refresh
            )
            if (
                external_reconciliation
                or (
                    job.status != JobStatus.UNKNOWN
                    and not job.status_uncertain
                    and (refresh or job.status in [
                        JobStatus.SUBMITTED, JobStatus.QUEUED, JobStatus.RUNNING
                    ])
                )
            ):
                try:
                    # Preserve MCP/account routing instead of bypassing it with
                    # a direct Kaggle CLI poll.
                    provider = self.monitor.status_provider
                    job = (
                        provider.check_status(job_id)
                        if provider is not None
                        else self.runner.check_status(job_id)
                    )
                except Exception:
                    pass

            return 200, {"job": job.to_dict()}

        # GET /api/runs/:id/logs
        if len(sub_path) == 2 and sub_path[1] == "logs":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            job = self.runner.get_job(job_id)
            if not job:
                return 404, {"error": f"Job '{job_id}' not found"}

            follow = query.get("follow", ["false"])[0].lower() in ["true", "1"]
            logs = self.runner.get_logs(job_id, follow=follow)
            text = log_text(logs)
            return 200, {
                "job_id": job.id,
                "status": job.status,
                "logs": logs,
                "text": text,
                "progress": parse_progress(text),
            }

        # GET /api/runs/:id/files[?path=rel]  -- artifact browser
        if len(sub_path) == 2 and sub_path[1] == "files":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            return self._files(job_id, query.get("path", [""])[0])

        # GET /api/runs/:id/report[?format=html|md|json]
        if len(sub_path) == 2 and sub_path[1] == "report":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            return self._run_report(job_id, query.get("format", ["json"])[0])

        # POST /api/runs/:id/restart  {"confirm": true}
        if len(sub_path) == 2 and sub_path[1] == "restart":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            if body.get("confirm") is not True:
                return 400, {
                    "error": (
                        "Restart cancels only this exact queued Kaggle version and then "
                        'queues the same notebook/account as the next version. Send "confirm": true.'
                    )
                }
            try:
                result = self.restarter.request(job_id, mode="manual")
            except RuntimeError as exc:
                return 409, {"error": str(exc)}
            except Exception as exc:
                return 502, {"error": str(exc)}
            return 202, result

        # POST /api/runs/:id/stop  {"confirm": true, "save_outputs": true}
        if len(sub_path) == 2 and sub_path[1] == "stop":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            if body.get("confirm") is not True:
                return 400, {"error": "Stopping deletes the kernel on Kaggle (with its earlier "
                                      "versions and their outputs). Send \"confirm\": true."}
            job = self.runner.get_job(job_id)
            if not job:
                return 404, {"error": f"Job '{job_id}' not found"}
            if job.run_origin == "external":
                return 409, {
                    "error": (
                        "KaggleFleet cannot stop an external run because its stop command "
                        "would delete the member's kernel and earlier versions. Stop it "
                        "directly on Kaggle.com instead."
                    )
                }
            from ..scheduler import stop_run
            try:
                result = stop_run(self.runner, job_id,
                                  save_outputs=body.get("save_outputs", True) is not False)
            except RuntimeError as e:
                return 502, {"error": str(e)}
            return 200, {"success": True, **result}

        # GET /api/runs/:id/monitor
        if len(sub_path) == 2 and sub_path[1] == "monitor":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            try:
                snapshot = self.monitor.poll(job_id)
            except Exception as exc:
                return 400, {"error": f"Monitor failed: {exc}"}
            return 200, {"snapshot": snapshot.to_dict()}

        # GET /api/runs/:id/outputs[?version=N]
        if len(sub_path) == 2 and sub_path[1] == "outputs":
            if method != "GET":
                return 405, {"error": "Method Not Allowed"}
            requested_version = query.get("version", [None])[0]
            try:
                listing = self.output_manager.list_outputs(job_id, version=requested_version)
            except OutputError as exc:
                return 409, {"error": str(exc)}
            return 200, listing

        # POST /api/runs/:id/download-zip
        # Accept either the legacy single-file shape {zip: name} or the
        # multi-select shape {zips: [name, ...]}.
        if len(sub_path) == 2 and sub_path[1] == "download-zip":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            destination_value = body.get("destination")
            try:
                destination = str(
                    self.output_manager.resolve_api_destination_dir(
                        job_id, destination_value, create=True
                    )
                )
                if "zips" in body:
                    result = self.output_manager.download_zips(
                        job_id,
                        body.get("zips"),
                        destination,
                        overwrite=bool(body.get("overwrite", False)),
                        version=body.get("version"),
                    )
                    return (200 if result.get("success") else 207), result

                zip_name = (body.get("zip") or "").strip()
                if not zip_name:
                    return 400, {"error": "'zip' or 'zips' is required"}
                result = self.output_manager.download_zip(
                    job_id,
                    zip_name,
                    destination,
                    overwrite=bool(body.get("overwrite", False)),
                    version=body.get("version"),
                )
            except OutputError as exc:
                return 400, {"error": str(exc)}
            return (200 if result.get("success") else 409), result

        # POST /api/runs/:id/download — asynchronous selected-file download.
        if len(sub_path) == 2 and sub_path[1] == "download":
            if method != "POST":
                return 405, {"error": "Method Not Allowed"}
            files = body.get("files")
            if not isinstance(files, list) or not files:
                return 400, {"error": "'files' must be a non-empty array of output file names"}
            destination_value = body.get("destination")
            try:
                destination = str(
                    self.output_manager.resolve_api_destination_dir(
                        job_id, destination_value, create=True
                    )
                )
                task = self.output_download_tasks.start(
                    job_id,
                    files,
                    destination,
                    overwrite=bool(body.get("overwrite", False)),
                    version=body.get("version"),
                )
            except OutputError as exc:
                return 400, {"error": str(exc)}
            return 202, {"task": task}

        return 404, {"error": "Endpoint Not Found"}
