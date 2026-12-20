"""
Model Context Protocol server for KaggleFleet (`kfleet mcp`).

A small JSON-RPC 2.0 server over stdio (one JSON message per line), standard
library only. Each tool runs the matching `kfleet ... --json` command in-process,
so tool results have exactly the documented `--json` shapes (see AGENTS.md) and
go through the same secret stripping as the CLI.

Stdout carries protocol frames only. `serve_stdio()` moves the real stdin and
stdout to private file descriptors and points fd 0 at /dev/null and fd 1 at
stderr, so neither Python code nor a `kaggle` subprocess can write stray text
into the protocol stream or read protocol frames as input.

Not exposed: account sign-in, add/remove/switch, credential export and restore,
notification and watchdog settings, `serve` and `worker`. Those stay with a human.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TextIO

from . import __version__

SUPPORTED_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
# structuredContent in tool results exists from this protocol version on.
_STRUCTURED_SINCE = "2025-06-18"

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700, -32600, -32601, -32602, -32603)

INSTRUCTIONS = """\
KaggleFleet runs local Jupyter notebooks on Kaggle GPUs across a research team's Kaggle accounts.
Each account belongs to a real person, and its GPU quota is theirs.
- push_notebook and queue_job start real runs that use GPU quota. Call them only when the user asked
  for a run. Never push again to "retry" a status check, and never push in a loop.
- With no account named, pass account "auto" and tell the user which account was used.
- Poll run_status no more than once a minute; runs take minutes to hours.
- When a run is ERROR, read run_logs before changing anything, and ask before pushing again.
- stop_run deletes the kernel on Kaggle (Kaggle has no cancel call), including its earlier versions
  and their outputs. Use it only when the user asked to stop that run, with confirm=true.
- Usage figures are estimates from runs started through KaggleFleet; Kaggle's quota page is
  authoritative."""

_SECRET_KEYS = {"credentials", "refresh_token", "access_token", "api_key", "bot_token", "password"}


class ToolInputError(ValueError):
    """Arguments that don't fit the tool's input schema."""


@dataclass
class Tool:
    name: str
    title: str
    description: str
    properties: dict[str, Any]
    build: Callable[[dict[str, Any]], list[str]]
    required: list[str] = field(default_factory=list)
    read_only: bool = True
    destructive: bool = False
    idempotent: bool = False
    open_world: bool = True

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": {"type": "object", "properties": self.properties,
                            "required": self.required, "additionalProperties": False},
            "annotations": {"title": self.title, "readOnlyHint": self.read_only,
                            "destructiveHint": self.destructive,
                            "idempotentHint": self.idempotent, "openWorldHint": self.open_world},
        }


# -- argument helpers -------------------------------------------------------------

def _str(args: dict[str, Any], key: str, required: bool = False) -> str | None:
    value = args.get(key)
    if value is None or value == "":
        if required:
            raise ToolInputError(f"'{key}' is required.")
        return None
    if not isinstance(value, str):
        raise ToolInputError(f"'{key}' must be a string.")
    if "\0" in value or "\n" in value:
        raise ToolInputError(f"'{key}' cannot contain line breaks.")
    return value


def _positional(args: dict[str, Any], key: str, required: bool = True) -> list[str]:
    value = _str(args, key, required)
    if value is None:
        return []
    if value.startswith("-"):
        raise ToolInputError(f"'{key}' cannot start with '-'.")
    return [value]


def _int(args: dict[str, Any], key: str, lo: int | None = None, hi: int | None = None
         ) -> int | None:
    value = args.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolInputError(f"'{key}' must be an integer.")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ToolInputError(f"'{key}' must be between {lo} and {hi}.")
    return value


def _bool(args: dict[str, Any], key: str) -> bool:
    value = args.get(key, False)
    if not isinstance(value, bool):
        raise ToolInputError(f"'{key}' must be true or false.")
    return value


def _list(args: dict[str, Any], key: str) -> list[str]:
    value = args.get(key) or []
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ToolInputError(f"'{key}' must be a list of non-empty strings.")
    return value


def _opt(flag: str, value: Any) -> list[str]:
    # --flag=value can't be mistaken for another option even if value starts with '-'.
    return [] if value is None else [f"{flag}={value}"]


def _run_flags(a: dict[str, Any]) -> list[str]:
    """Flags shared by push_notebook and queue_job (see `_add_run_flags` in cli.py)."""
    argv = _positional(a, "notebook")
    argv += _opt("--account", _str(a, "account"))
    argv += _opt("--title", _str(a, "title"))
    argv += _opt("--slug", _str(a, "slug"))
    accelerator = _str(a, "accelerator")
    if accelerator is not None and accelerator not in ACCELERATORS:
        raise ToolInputError(f"'accelerator' must be one of {', '.join(ACCELERATORS)}.")
    argv += _opt("--accelerator", accelerator)
    argv += _opt("--max-runtime", _int(a, "max_runtime", 60, 12 * 3600))
    for key, flag in (("datasets", "--dataset"), ("competitions", "--competition"),
                      ("kernel_sources", "--kernel-source"), ("models", "--model")):
        for v in _list(a, key):
            argv += _opt(flag, v)
    params = a.get("params") or {}
    if not isinstance(params, dict):
        raise ToolInputError("'params' must be an object of NAME: value.")
    for name, value in params.items():
        argv += _opt("--param", f"{name}={json.dumps(value)}")
    if _bool(a, "no_gpu"):
        argv.append("--no-gpu")
    if _bool(a, "no_internet"):
        argv.append("--no-internet")
    if _bool(a, "strip_outputs"):
        argv.append("--strip-outputs")
    if a.get("auto_download") is False:
        argv.append("--no-download")
    if _bool(a, "force"):
        argv.append("--force")
    return argv


ACCELERATORS = ["NvidiaTeslaT4", "NvidiaTeslaP100", "TpuV5E8", "None"]

_JOB = {"type": "string", "description": "Job id (job_...) or kernel slug"}
_RUN_PROPS: dict[str, Any] = {
    "notebook": {"type": "string", "description": "Notebook filename or path (.ipynb)"},
    "account": {"type": "string",
                "description": "Account username or id, or 'auto' to pick the valid account with "
                               "the most quota left and a free session. Default: the active account"},
    "accelerator": {"type": "string", "enum": ACCELERATORS, "description": "Default NvidiaTeslaT4"},
    "title": {"type": "string", "description": "Kernel title on Kaggle"},
    "slug": {"type": "string", "description": "Kernel slug (lowercase letters, digits, dashes)"},
    "params": {"type": "object",
               "description": "Notebook variables to set in the uploaded copy, e.g. {\"lr\": 0.0003}"},
    "datasets": {"type": "array", "items": {"type": "string"}, "description": "OWNER/SLUG datasets"},
    "competitions": {"type": "array", "items": {"type": "string"}, "description": "Competition slugs"},
    "kernel_sources": {"type": "array", "items": {"type": "string"},
                       "description": "OWNER/SLUG kernels whose output to attach"},
    "models": {"type": "array", "items": {"type": "string"}, "description": "Kaggle models"},
    "max_runtime": {"type": "integer", "minimum": 60, "maximum": 43200,
                    "description": "Kill the kernel after this many seconds (default: Kaggle's 12 h)"},
    "no_gpu": {"type": "boolean", "description": "Run on CPU"},
    "no_internet": {"type": "boolean", "description": "Disable internet in the kernel"},
    "strip_outputs": {"type": "boolean", "description": "Upload a copy without saved cell outputs"},
    "auto_download": {"type": "boolean",
                      "description": "Let a running worker download outputs (default true)"},
    "force": {"type": "boolean",
              "description": "Push even if preflight checks fail. Only when the user asks"},
}


def _tools() -> list[Tool]:
    def queue_args(a: dict[str, Any]) -> list[str]:
        argv = ["queue", "add", *_run_flags(a)]
        for ref in _list(a, "after"):
            argv += _opt("--after", ref)
        on_failure = _str(a, "on_failure")
        if on_failure not in (None, "stop", "continue"):
            raise ToolInputError("'on_failure' must be 'stop' or 'continue'.")
        argv += _opt("--on-failure", on_failure)
        argv += _opt("--priority", _int(a, "priority", -1000, 1000))
        argv += _opt("--max-chains", _int(a, "max_chains", 1, 10))
        argv += _opt("--stop-file", _str(a, "stop_file"))
        if _bool(a, "long_run"):
            argv.append("--long-run")
        if _bool(a, "attach_outputs"):
            argv.append("--attach-outputs")
        return argv

    def stop_args(a: dict[str, Any]) -> list[str]:
        if a.get("confirm") is not True:
            raise ToolInputError("Stopping deletes the kernel on Kaggle with its earlier versions and "
                                 "outputs. Ask the user first, then pass confirm=true.")
        argv = ["run", "stop", *_positional(a, "job"), "--yes"]
        if a.get("save_outputs") is False:
            argv.append("--no-save-outputs")
        return argv

    def compare_args(a: dict[str, Any]) -> list[str]:
        jobs = _list(a, "jobs")
        if len(jobs) < 2:
            raise ToolInputError("'jobs' needs at least two job ids or slugs.")
        if any(j.startswith("-") for j in jobs):
            raise ToolInputError("Job ids cannot start with '-'.")
        return ["report", "compare", *jobs]

    return [
        Tool("list_accounts", "List accounts",
             "Kaggle accounts with status and this quota week's estimated GPU/TPU hours and active "
             "runs, plus when the quota resets. Never includes credentials.",
             {}, lambda a: ["account", "list"], open_world=False, idempotent=True),
        Tool("list_notebooks", "List notebooks", "Notebooks KaggleFleet can find locally.",
             {"path": {"type": "string", "description": "Directory to scan"}},
             lambda a: ["notebook", "list", *_opt("--path", _str(a, "path"))],
             open_world=False, idempotent=True),
        Tool("inspect_notebook", "Inspect a notebook", "Cells, size and kernel slug of one notebook.",
             {"notebook": _RUN_PROPS["notebook"]},
             lambda a: ["notebook", "inspect", *_positional(a, "notebook")], ["notebook"],
             open_world=False, idempotent=True),
        Tool("push_notebook", "Push a notebook to Kaggle",
             "Start a NEW run on Kaggle now. Uses real GPU quota of a team member's account: only "
             "when the user asked for a run. Returns the job (job.id to poll) or, when preflight "
             "checks fail, success=false with the checks and no quota used.",
             _RUN_PROPS, lambda a: ["run", "push", *_run_flags(a)], ["notebook"],
             read_only=False),
        Tool("queue_job", "Queue a run",
             "Queue a run for the worker to push later or in order (e.g. after another run). Each "
             "item becomes a real push once a worker runs; only queue what the user asked for.",
             {**_RUN_PROPS,
              "after": {"type": "array", "items": {"type": "string"},
                        "description": "Queue item ids or job ids that must finish first"},
              "on_failure": {"type": "string", "enum": ["stop", "continue"]},
              "priority": {"type": "integer", "description": "Higher runs first (default 0)"},
              "attach_outputs": {"type": "boolean",
                                 "description": "Attach the 'after' runs' outputs (same account)"},
              "max_chains": {"type": "integer", "minimum": 1, "maximum": 10,
                             "description": "Chunks for runs longer than 12 h (each is a push)"},
              "stop_file": {"type": "string",
                            "description": "With max_chains: stop once a chunk writes this file"},
              "long_run": {"type": "boolean",
                           "description": "Enable manifest-gated checkpoint resume across segments. "
                                          "Requires CLI-backed output downloads; MCP ZIP-only output "
                                          "retrieval is not supported by this MVP."}},
             queue_args, ["notebook"], read_only=False),
        Tool("list_queue", "List the queue",
             "Queue items with state, job id and last error, plus whether a worker is running.",
             {"all": {"type": "boolean", "description": "Include finished items"}},
             lambda a: ["queue", "list", *(["--all"] if _bool(a, "all") else [])],
             open_world=False, idempotent=True),
        Tool("cancel_queue_item", "Cancel a queued item",
             "Cancel a PENDING queue item (nothing was pushed for it yet).",
             {"item": {"type": "string", "description": "Queue item id (q_...)"}},
             lambda a: ["queue", "cancel", *_positional(a, "item")], ["item"],
             read_only=False, idempotent=True, open_world=False),
        Tool("list_runs", "List runs", "Recent jobs from local history, newest first.",
             {"limit": {"type": "integer", "minimum": 1, "maximum": 500}},
             lambda a: ["run", "list", *_opt("--limit", _int(a, "limit", 1, 500))],
             open_world=False, idempotent=True),
        Tool("run_status", "Run status",
             "Refresh one run's status from Kaggle (one read-only call). Poll at most once a minute.",
             {"job": _JOB}, lambda a: ["run", "status", *_positional(a, "job", required=False)],
             idempotent=True),
        Tool("run_logs", "Run logs", "Fetch a run's Kaggle logs (read-only).",
             {"job": _JOB}, lambda a: ["run", "logs", *_positional(a, "job", required=False)],
             idempotent=True),
        Tool("download_outputs", "Download outputs",
             "Download a finished run's /kaggle/working output to the local outputs folder.",
             {"job": _JOB, "path": {"type": "string", "description": "Custom output folder"}},
             lambda a: ["run", "download", *_positional(a, "job", required=False),
                        *_opt("--path", _str(a, "path"))],
             read_only=False, idempotent=True),
        Tool("stop_run", "Stop a run (deletes the kernel)",
             "Stop a QUEUED/RUNNING run. Kaggle has no cancel call, so this DELETES the kernel on "
             "Kaggle, including its earlier versions and their outputs; output Kaggle still has is "
             "downloaded first unless save_outputs=false. Only when the user asked to stop this run.",
             {"job": _JOB,
              "confirm": {"type": "boolean", "description": "Must be true: the user agreed"},
              "save_outputs": {"type": "boolean", "description": "Default true"}},
             stop_args, ["job", "confirm"], read_only=False, destructive=True),
        Tool("run_report", "Run report",
             "Summary of a downloaded run: params, metrics, CSV tables, plots, log progress. Reads "
             "local files; fetch_logs makes one read-only Kaggle call.",
             {"job": _JOB, "fetch_logs": {"type": "boolean"}},
             lambda a: ["report", "run", *_positional(a, "job", required=False),
                        *(["--fetch-logs"] if _bool(a, "fetch_logs") else [])],
             idempotent=True),
        Tool("compare_runs", "Compare runs", "Params and metrics of several runs side by side.",
             {"jobs": {"type": "array", "items": {"type": "string"}, "minItems": 2}},
             compare_args, ["jobs"], open_world=False, idempotent=True),
        Tool("usage_report", "Usage report", "Per-account quota use and job outcomes.",
             {"since": {"type": "string",
                        "description": "'week' (default), 'all', '7d' or an ISO date"}},
             lambda a: ["report", "usage", *_opt("--since", _str(a, "since"))],
             open_world=False, idempotent=True),
        Tool("worker_status", "Worker status",
             "Whether a `kfleet worker` / `kfleet serve` is running to push queued runs.",
             {}, lambda a: ["worker", "status"], open_world=False, idempotent=True),
        Tool("doctor", "Check setup", "Check the Kaggle CLI, state folder, accounts and notebooks.",
             {}, lambda a: ["doctor"], idempotent=True),
    ]


def _scrub(value: Any) -> Any:
    """Defense in depth: the CLI never prints secrets, and this drops any that slip through."""
    if isinstance(value, dict):
        return {k: ({} if k == "credentials" else "[redacted]") if k in _SECRET_KEYS
                else _scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


class McpServer:
    """Protocol handling, independent of where the messages come from."""

    def __init__(self, global_args: list[str] | None = None,
                 runner: Callable[[list[str]], tuple[int, Any]] | None = None) -> None:
        self.global_args = list(global_args or [])
        self.tools = {t.name: t for t in _tools()}
        self.protocol = SUPPORTED_PROTOCOLS[0]
        self._run = runner or self._run_cli
        self._cli_lock = threading.Lock()

    # -- tool execution ----------------------------------------------------------

    def _run_cli(self, argv: list[str]) -> tuple[int, Any]:
        """Run `kfleet <argv> --json` in-process and parse its JSON output."""
        from .cli import main

        out = io.StringIO()
        with self._cli_lock, contextlib.redirect_stdout(out), _no_stdin():
            try:
                code = main([*argv, "--json", *self.global_args])
            except SystemExit as e:            # argparse rejected the arguments
                code = e.code if isinstance(e.code, int) else 2
                return code or 2, {"error": "Invalid arguments for this tool."}
        text = out.getvalue().strip()
        try:
            return code, json.loads(text) if text else {}
        except ValueError:
            return code, {"output": text}

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self.tools[name]
        try:
            argv = tool.build(arguments)
        except ToolInputError as e:
            return self._result({"error": str(e)}, is_error=True)
        try:
            code, data = self._run(argv)
        except Exception as e:                  # never let a tool crash the server
            return self._result({"error": f"{type(e).__name__}: {e}"}, is_error=True)
        data = _scrub(data)
        failed = code != 0 or (isinstance(data, dict) and data.get("success") is False)
        return self._result(data, is_error=failed)

    def _result(self, data: Any, is_error: bool) -> dict[str, Any]:
        result: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(data, indent=2, default=str)}],
            "isError": is_error,
        }
        if isinstance(data, dict) and self.protocol >= _STRUCTURED_SINCE:
            result["structuredContent"] = json.loads(json.dumps(data, default=str))
        return result

    # -- JSON-RPC ------------------------------------------------------------------

    def handle(self, message: Any) -> Any:
        """The response for one parsed message (or batch), or None for notifications."""
        if isinstance(message, list):
            if not message:
                return _error(None, INVALID_REQUEST, "Empty batch")
            replies = [r for r in (self.handle(m) for m in message) if r is not None]
            return replies or None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Not a JSON-RPC 2.0 message")
        method = message.get("method")
        msg_id = message.get("id")
        is_request = "id" in message
        if not isinstance(method, str):
            # A response from the client (we never send requests) or garbage.
            return None if not is_request or "result" in message or "error" in message else \
                _error(msg_id, INVALID_REQUEST, "Missing method")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _error(msg_id, INVALID_PARAMS, "params must be an object") if is_request else None
        try:
            result = self._dispatch(method, params)
        except _RpcError as e:
            return _error(msg_id, e.code, e.message) if is_request else None
        except Exception as e:                  # pragma: no cover - defensive
            return _error(msg_id, INTERNAL_ERROR, f"{type(e).__name__}: {e}") if is_request else None
        if not is_request:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            requested = params.get("protocolVersion")
            self.protocol = requested if requested in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
            return {"protocolVersion": self.protocol,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "kaggle-fleet", "title": "KaggleFleet",
                                   "version": __version__},
                    "instructions": INSTRUCTIONS}
        if method == "ping":
            return {}
        if method.startswith("notifications/"):
            return None
        if method == "tools/list":
            return {"tools": [t.spec() for t in self.tools.values()]}
        if method == "tools/call":
            name = params.get("name")
            if name not in self.tools:
                raise _RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise _RpcError(INVALID_PARAMS, "arguments must be an object")
            unknown = set(arguments) - set(self.tools[name].properties)
            if unknown:
                raise _RpcError(INVALID_PARAMS, f"Unknown arguments: {', '.join(sorted(unknown))}")
            return self.call_tool(name, arguments)
        if method in ("resources/list", "resources/templates/list", "prompts/list"):
            raise _RpcError(METHOD_NOT_FOUND, f"{method} is not supported")
        raise _RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def serve(self, stdin: TextIO, stdout: TextIO) -> None:
        """Read newline-delimited JSON-RPC from stdin until EOF, answer on stdout."""
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                reply: Any = _error(None, PARSE_ERROR, "Parse error")
            else:
                reply = self.handle(message)
            if reply is not None:
                stdout.write(json.dumps(reply, default=str) + "\n")
                stdout.flush()


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


@contextlib.contextmanager
def _no_stdin():
    saved = sys.stdin
    sys.stdin = io.StringIO("")
    try:
        yield
    finally:
        sys.stdin = saved


def serve_stdio(global_args: list[str] | None = None) -> int:
    """
    Run the server on the process's stdin/stdout. Protocol frames get private
    copies of fd 0 and fd 1; fd 0 becomes /dev/null and fd 1 becomes stderr, so
    stray prints and child processes can't corrupt or consume the stream.
    """
    sys.stdout.flush()
    proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8", newline="\n")
    proto_out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdin = io.StringIO("")
    print(f"KaggleFleet MCP server {__version__} ready on stdio", file=sys.stderr, flush=True)
    try:
        McpServer(global_args).serve(proto_in, proto_out)
    except KeyboardInterrupt:
        pass
    finally:
        proto_out.flush()
    return 0
