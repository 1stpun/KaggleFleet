"""
Command line interface for KaggleFleet (`kfleet`).

Every command accepts the global `--json` flag, which prints a single JSON
document on stdout instead of tables -- intended for scripts and AI agents.
Errors are then printed as {"error": "..."} with a non-zero exit code.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import subprocess
from pathlib import Path
from typing import Any

from . import __version__, config
from .account_manager import AccountManager
from .models import JobStatus, RunOptions
from .notebook_manager import NotebookManager
from .kaggle_runner import KaggleRunner, PreflightError, empty_usage, quota_info
from .storage import StorageEngine


# ANSI Color formatting
class Style:
    USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ

    RESET = "\033[0m" if USE_COLOR else ""
    BOLD = "\033[1m" if USE_COLOR else ""
    DIM = "\033[2m" if USE_COLOR else ""
    RED = "\033[31m" if USE_COLOR else ""
    GREEN = "\033[32m" if USE_COLOR else ""
    YELLOW = "\033[33m" if USE_COLOR else ""
    BLUE = "\033[34m" if USE_COLOR else ""
    MAGENTA = "\033[35m" if USE_COLOR else ""
    CYAN = "\033[36m" if USE_COLOR else ""
    WHITE = "\033[37m" if USE_COLOR else ""


def emit(data: Any) -> int:
    """Print a JSON document for --json mode."""
    print(json.dumps(data, indent=2, default=str))
    return 0


def fail(args: argparse.Namespace, prefix: str, err: Any) -> int:
    """Report an error in the active output mode and return exit code 1."""
    if getattr(args, "json", False):
        print(json.dumps({"error": f"{prefix}: {err}" if prefix else str(err)}))
    else:
        print(f"{Style.RED}[!] {prefix}:{Style.RESET} {err}" if prefix else
              f"{Style.RED}[!] {err}{Style.RESET}", file=sys.stderr)
    return 1


def public_account(acc: Any, active_id: str | None = None) -> dict[str, Any]:
    """Account dict without secrets."""
    d = acc.to_dict()
    d["credentials"] = {}
    d["active"] = acc.id == active_id
    return d


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Renders a clean formatted ASCII/Unicode terminal table."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            clean_cell = cell.replace(Style.BOLD, "").replace(Style.GREEN, "").replace(
                Style.RED, "").replace(Style.YELLOW, "").replace(Style.CYAN, "").replace(
                Style.DIM, "").replace(Style.RESET, "").replace(Style.MAGENTA, "")
            if idx < len(col_widths):
                col_widths[idx] = max(col_widths[idx], len(clean_cell))
            else:
                col_widths.append(len(clean_cell))

    # Header
    header_str = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    sep_str = "-+-".join("-" * col_widths[i] for i in range(len(headers)))

    lines = [
        f"{Style.BOLD}{header_str}{Style.RESET}",
        f"{Style.DIM}{sep_str}{Style.RESET}",
    ]

    for row in rows:
        formatted_cells = []
        for i, cell in enumerate(row):
            clean_len = len(
                cell.replace(Style.BOLD, "").replace(Style.GREEN, "").replace(
                    Style.RED, "").replace(Style.YELLOW, "").replace(Style.CYAN, "").replace(
                    Style.DIM, "").replace(Style.RESET, "").replace(Style.MAGENTA, "")
            )
            padding = " " * (col_widths[i] - clean_len)
            formatted_cells.append(cell + padding)
        lines.append(" | ".join(formatted_cells))

    return "\n".join(lines)


# -------------------------------------------------------------------------
# Account Subcommands
# -------------------------------------------------------------------------

def cmd_account_list(args: argparse.Namespace, mgr: AccountManager) -> int:
    accounts = mgr.list_accounts()
    active_id = mgr.get_active_account_id()
    runner = KaggleRunner(account_manager=mgr, storage=mgr.storage)
    if getattr(args, "refresh_usage", False):
        runner.refresh_runtimes()
    usage = runner.gpu_usage_by_account()
    quota = quota_info()

    if args.json:
        out = []
        for a in accounts:
            d = public_account(a, active_id)
            d["usage"] = usage.get(a.id, empty_usage())
            out.append(d)
        return emit({"active_account_id": active_id, **quota, "accounts": out})

    if not accounts:
        print(f"{Style.YELLOW}No Kaggle accounts configured yet.{Style.RESET}")
        print("Run `kfleet account login`, `kfleet account import` or `kfleet account add` to get started.")
        return 0

    headers = [
        "Act", "Account ID", "Label", "Username", "Auth", "Status",
        "GPU h (week)", "Running", "GPU/TPU slots", "Unknown hw", "Last Used",
    ]
    rows = []
    for acc in accounts:
        is_active = (acc.id == active_id)
        act_mark = f"{Style.GREEN}* {Style.RESET}" if is_active else "  "

        status_colored = acc.status
        if acc.status == "valid":
            status_colored = f"{Style.GREEN}valid{Style.RESET}"
        elif acc.status == "invalid":
            status_colored = f"{Style.RED}invalid{Style.RESET}"
        else:
            status_colored = f"{Style.YELLOW}{acc.status}{Style.RESET}"

        last_used = acc.last_used_at[:16].replace("T", " ") if acc.last_used_at else "Never"

        account_usage = usage.get(acc.id, empty_usage())
        rows.append([
            act_mark,
            acc.id,
            acc.label,
            acc.username,
            acc.auth_type,
            status_colored,
            f"{account_usage['gpu_hours']:.1f}",
            str(account_usage["active_jobs"]),
            str(account_usage.get("active_accelerator_jobs", 0)),
            str(account_usage.get("active_unknown_hardware_jobs", 0)),
            last_used,
        ])

    print(f"\n{Style.BOLD}Configured Kaggle Accounts ({len(accounts)}):{Style.RESET}\n")
    print(format_table(headers, rows))
    left = quota["quota_resets_in_seconds"]
    reset = quota["quota_reset_at"][:16].replace("T", " ")
    print(f"\nQuota resets {reset} UTC (in {left // 86400}d {left % 86400 // 3600}h). "
          "GPU hours are an estimate; Kaggle's quota page is authoritative.")
    print()
    return 0


def cmd_account_add(args: argparse.Namespace, mgr: AccountManager) -> int:
    try:
        acc = mgr.add_account(
            label=args.label or args.username,
            username=args.username,
            auth_type="api_key",
            credentials={"key": args.key},
            make_active=args.active,
            quota_notes=args.quota_notes or "30h weekly GPU",
            notes=args.notes or "",
        )
        if args.json:
            return emit({"success": True, "account": public_account(acc, mgr.get_active_account_id())})
        print(f"{Style.GREEN}[+] Added API Key account:{Style.RESET} {acc.username} (ID: {acc.id})")
        if args.active:
            print(f"{Style.CYAN}[*] Switched active account to: {acc.username}{Style.RESET}")
        return 0
    except Exception as e:
        return fail(args, "Failed to add account", e)


def cmd_account_add_oauth(args: argparse.Namespace, mgr: AccountManager) -> int:
    cred_path = Path(args.credentials_file).resolve()
    if not cred_path.is_file():
        return fail(args, "Credentials file not found", cred_path)

    try:
        with open(cred_path, encoding="utf-8") as f:
            cred_data = json.load(f)

        username = cred_data.get("username")
        if not username:
            return fail(args, "", "No 'username' field found in credentials JSON.")

        acc = mgr.add_account(
            label=args.label or f"{username} (OAuth)",
            username=username,
            auth_type="oauth_token",
            credentials=cred_data,
            make_active=args.active,
            quota_notes=args.quota_notes or "30h weekly GPU",
            notes=args.notes or f"Imported from {cred_path.name}",
        )
        if args.json:
            return emit({"success": True, "account": public_account(acc, mgr.get_active_account_id())})
        print(f"{Style.GREEN}[+] Added OAuth account:{Style.RESET} {acc.username} (ID: {acc.id})")
        if args.active:
            print(f"{Style.CYAN}[*] Switched active account to: {acc.username}{Style.RESET}")
        return 0
    except Exception as e:
        return fail(args, "Failed to import OAuth credentials", e)


def cmd_account_login(args: argparse.Namespace, mgr: AccountManager) -> int:
    print("Opening Kaggle sign-in in your browser. Whichever Kaggle account is signed in")
    print("there is the one that gets added; your current ~/.kaggle login is not touched.")
    print("Signing in to an account that is already here but invalid renews its credentials.")
    known = {a.id for a in mgr.list_accounts()}
    try:
        acc = mgr.login_oauth(label=args.label, make_active=args.active, no_browser=args.no_browser)
    except Exception as e:
        print(f"{Style.RED}[!] Login failed:{Style.RESET} {e}", file=sys.stderr)
        return 1
    verb = "Renewed credentials for" if acc.id in known else "Added OAuth account:"
    print(f"{Style.GREEN}[+] {verb}{Style.RESET} {acc.username} (ID: {acc.id})")
    ok, msg = mgr.test_account(acc.id)
    print(f"{Style.GREEN if ok else Style.RED}[{'PASS' if ok else 'FAIL'}] {msg}{Style.RESET}")
    return 0 if ok else 1


def cmd_account_switch(args: argparse.Namespace, mgr: AccountManager) -> int:
    try:
        acc = mgr.set_active_account(args.account)
        if args.json:
            return emit({"success": True, "active_account_id": acc.id, "username": acc.username})
        print(f"{Style.GREEN}[*] Active Kaggle account switched to:{Style.RESET} {acc.username} ({acc.id})")
        print(f"{Style.DIM}Environment symlink updated: {mgr.active_symlink}{Style.RESET}")
        return 0
    except Exception as e:
        return fail(args, "Switch failed", e)


def cmd_account_test(args: argparse.Namespace, mgr: AccountManager) -> int:
    target = args.account
    acc = mgr.get_account(target) if target else mgr.get_active_account()

    if not acc:
        return fail(args, "", "No account to test. Specify an account or activate one.")

    if args.json:
        ok, msg = mgr.test_account(acc.id)
        emit({"account_id": acc.id, "username": acc.username, "valid": ok, "message": msg})
        return 0 if ok else 1

    print(f"Testing authentication for account '{acc.username}' ({acc.id})...")
    ok, msg = mgr.test_account(acc.id)
    if ok:
        print(f"{Style.GREEN}[PASS] {msg}{Style.RESET}")
        return 0
    else:
        print(f"{Style.RED}[FAIL] {msg}{Style.RESET}")
        return 1


def cmd_account_remove(args: argparse.Namespace, mgr: AccountManager) -> int:
    ok = mgr.delete_account(args.account)
    if args.json:
        if not ok:
            return fail(args, "", f"Account '{args.account}' not found.")
        return emit({"success": True, "deleted": args.account})
    if ok:
        print(f"{Style.GREEN}[+] Account '{args.account}' removed successfully.{Style.RESET}")
        return 0
    else:
        print(f"{Style.RED}[!] Account '{args.account}' not found.{Style.RESET}", file=sys.stderr)
        return 1


def cmd_account_import(args: argparse.Namespace, mgr: AccountManager) -> int:
    imported = mgr.import_existing_credentials()
    if args.json:
        active_id = mgr.get_active_account_id()
        return emit({"imported_count": len(imported),
                     "accounts": [public_account(a, active_id) for a in imported]})
    if not imported:
        print(f"{Style.YELLOW}No new Kaggle credentials discovered in ~/.kaggle/{Style.RESET}")
        return 0

    print(f"{Style.GREEN}[+] Successfully imported {len(imported)} account(s):{Style.RESET}")
    for acc in imported:
        print(f"  - {acc.username} ({acc.auth_type}) [ID: {acc.id}]")
    return 0


def _bundle_passphrase(args: argparse.Namespace, confirm: bool) -> str:
    """Passphrase from --passphrase-file, $KAGGLE_FLEET_BUNDLE_PASSPHRASE, or a hidden prompt."""
    import getpass

    from .account_bundle import PASSPHRASE_ENV, BundleError, check_passphrase

    if args.passphrase_file:
        try:
            with open(args.passphrase_file, encoding="utf-8") as f:
                phrase = f.readline().rstrip("\r\n")
        except OSError as e:
            raise BundleError(f"Could not read the passphrase file: {e.strerror or e}") from e
    elif os.environ.get(PASSPHRASE_ENV):
        phrase = os.environ[PASSPHRASE_ENV]
    else:
        if not sys.stdin.isatty():
            raise BundleError(f"No passphrase: use --passphrase-file or ${PASSPHRASE_ENV} "
                              "when there is no terminal.")
        try:
            phrase = getpass.getpass("Bundle passphrase: ")
            if confirm and getpass.getpass("Repeat the passphrase: ") != phrase:
                raise BundleError("The passphrases did not match.")
        except (EOFError, OSError) as e:
            raise BundleError(f"No passphrase: use --passphrase-file or ${PASSPHRASE_ENV} "
                              "when there is no terminal.") from e
    if confirm:
        check_passphrase(phrase)
    return phrase


def cmd_account_export(args: argparse.Namespace, mgr: AccountManager) -> int:
    from .account_bundle import (BundleError, bundle_payload, encrypt_bundle, export_metadata,
                                 metadata_csv, write_bundle)

    if args.include_secrets:
        if args.format:
            return fail(args, "", "--format applies to the metadata export, not to --include-secrets.")
        if not args.output or args.output == "-":
            return fail(args, "", "--include-secrets needs -o FILE; credentials are never printed.")
        try:
            payload = bundle_payload(mgr, args.only)
            blob = encrypt_bundle(payload, _bundle_passphrase(args, confirm=True))
            path = write_bundle(args.output, blob, overwrite=args.overwrite)
        except BundleError as e:
            return fail(args, "Export failed", e)
        usernames = [a["username"] for a in payload["accounts"]]
        del payload, blob
        if args.json:
            return emit({"success": True, "path": str(path), "encrypted": True,
                         "accounts": usernames})
        print(f"{Style.GREEN}[+] Encrypted bundle with {len(usernames)} account(s) written to "
              f"{path}{Style.RESET} (mode 0600)")
        print(f"{Style.DIM}Restore it on the new machine with `kfleet account restore {path.name}`. "
              "OAuth tokens keep refreshing here, so an old bundle can go stale; sign in again "
              f"if a restored account fails `kfleet account test`.{Style.RESET}")
        return 0

    doc = export_metadata(mgr)
    if args.only:
        wanted = {u.lower() for u in args.only}
        doc["accounts"] = [a for a in doc["accounts"]
                           if a["username"].lower() in wanted or a["id"] in args.only]
    fmt = args.format or "json"
    text = metadata_csv(doc) if fmt == "csv" else json.dumps(doc, indent=2) + "\n"
    if args.output and args.output != "-":
        out = Path(args.output).expanduser()
        try:
            out.write_text(text, encoding="utf-8")
        except OSError as e:
            return fail(args, "Export failed", e.strerror or e)
        if args.json:
            return emit({"success": True, "path": str(out.resolve()), "format": fmt,
                         "encrypted": False, "accounts": [a["username"] for a in doc["accounts"]]})
        print(f"{Style.GREEN}[+] Account inventory ({len(doc['accounts'])} account(s), no "
              f"credentials) written to {out}{Style.RESET}")
        return 0
    if args.json and fmt == "json":
        return emit(doc)
    if args.json:
        return emit({"format": fmt, "content": text})
    sys.stdout.write(text)
    return 0


def cmd_account_restore(args: argparse.Namespace, mgr: AccountManager) -> int:
    from .account_bundle import BundleError, decrypt_bundle, read_bundle_file, restore_records

    try:
        blob = read_bundle_file(args.file)
        payload = decrypt_bundle(blob, _bundle_passphrase(args, confirm=False))
        records = restore_records(payload)
        result = mgr.restore_accounts(records, overwrite=args.overwrite,
                                      active_id=payload.get("active_account_id"))
    except BundleError as e:
        return fail(args, "Restore failed", e)
    del payload, records

    tested: dict[str, Any] = {}
    if args.test:
        for name in result["added"] + result["replaced"]:
            ok, msg = mgr.test_account(name)
            tested[name] = {"valid": ok, "message": msg}
    if args.json:
        return emit({"success": True, **result, **({"tested": tested} if args.test else {})})
    for key, label, color in (("added", "Added", Style.GREEN), ("replaced", "Replaced credentials of",
                                                                  Style.GREEN),
                              ("skipped", "Skipped (already here; --overwrite replaces)", Style.YELLOW)):
        if result[key]:
            print(f"{color}[{'+' if key != 'skipped' else '-'}] {label}:{Style.RESET} "
                  f"{', '.join(result[key])}")
    for name, t in tested.items():
        print(f"{Style.GREEN if t['valid'] else Style.RED}[{'PASS' if t['valid'] else 'FAIL'}] "
              f"{name}: {t['message']}{Style.RESET}")
    if (result["added"] or result["replaced"]) and not args.test:
        print(f"{Style.DIM}Restored accounts are 'untested' until checked: run "
              f"`kfleet account test <username>` (or restore with --test).{Style.RESET}")
    return 0


# -------------------------------------------------------------------------
# Notebook Subcommands
# -------------------------------------------------------------------------

def cmd_notebook_list(args: argparse.Namespace, nb_mgr: NotebookManager) -> int:
    target_path = Path(args.path) if args.path else None
    notebooks = nb_mgr.list_notebooks(directory=target_path)

    if args.json:
        return emit({"directory": str((target_path or nb_mgr.notebooks_dir).resolve()),
                     "notebooks": [nb.to_dict() for nb in notebooks]})

    if not notebooks:
        print(f"{Style.YELLOW}No notebooks found in {target_path or nb_mgr.notebooks_dir}{Style.RESET}")
        return 0

    headers = ["Notebook File", "Kaggle Slug", "Cells (Code/MD)", "Size", "Derived Title"]
    rows = []
    for nb in notebooks:
        cells_str = f"{nb.total_cells} ({nb.code_cells}/{nb.markdown_cells})"
        size_kb = f"{nb.file_size_bytes / 1024:.1f} KB"
        rows.append([
            f"{Style.BOLD}{nb.name}{Style.RESET}",
            nb.slug,
            cells_str,
            size_kb,
            nb.title[:35],
        ])

    print(f"\n{Style.BOLD}Discovered Notebooks in {target_path or nb_mgr.notebooks_dir} ({len(notebooks)}):{Style.RESET}\n")
    print(format_table(headers, rows))
    print()
    return 0


def cmd_notebook_inspect(args: argparse.Namespace, nb_mgr: NotebookManager) -> int:
    try:
        info, nb_data = nb_mgr.inspect_notebook(args.notebook)
    except Exception as e:
        return fail(args, "Failed to inspect notebook", e)

    if args.json:
        preview = []
        for cell in nb_data.get("cells", [])[:5]:
            src = cell.get("source", [])
            preview.append({"cell_type": cell.get("cell_type", ""),
                            "preview": ("".join(src) if isinstance(src, list) else src)[:200]})
        return emit({"notebook": info.to_dict(), "cell_preview": preview})

    print(f"\n{Style.BOLD}=== Notebook Inspection: {info.name} ==={Style.RESET}")
    print(f"  {Style.CYAN}Path:{Style.RESET}            {info.path}")
    print(f"  {Style.CYAN}Derived Title:{Style.RESET}   {info.title}")
    print(f"  {Style.CYAN}Kernel Slug:{Style.RESET}     {info.slug}")
    print(f"  {Style.CYAN}Total Cells:{Style.RESET}     {info.total_cells} (Code: {info.code_cells}, Markdown: {info.markdown_cells})")
    print(f"  {Style.CYAN}File Size:{Style.RESET}       {info.file_size_bytes / 1024:.1f} KB")
    print(f"  {Style.CYAN}Last Modified:{Style.RESET}   {info.last_modified}")

    cells = nb_data.get("cells", [])
    print(f"\n{Style.BOLD}Cell Preview (first 3 cells):{Style.RESET}")
    for idx, cell in enumerate(cells[:3]):
        ctype = cell.get("cell_type", "unknown")
        src = cell.get("source", [])
        src_text = "".join(src) if isinstance(src, list) else src
        preview = src_text.strip().splitlines()
        first_line = preview[0][:80] if preview else "(empty cell)"
        print(f"  [{idx+1}] [{ctype.upper()}]: {first_line}")
    print()
    return 0


# -------------------------------------------------------------------------
# Run Subcommands
# -------------------------------------------------------------------------

def _params(args: argparse.Namespace) -> dict[str, Any]:
    from .notebook_manager import parse_param

    params: dict[str, Any] = {}
    for item in getattr(args, "param", None) or []:
        key, value = parse_param(item)
        params[key] = value
    return params


def _run_options(args: argparse.Namespace) -> RunOptions:
    """RunOptions from the flags shared by `run push` and `queue add`. Raises ValueError."""
    return RunOptions(
        notebook=args.notebook,
        account_id=args.account,
        title=args.title,
        slug=args.slug,
        accelerator="None" if args.no_gpu else (args.accelerator or "NvidiaTeslaT4"),
        enable_gpu=not args.no_gpu,
        enable_internet=not args.no_internet,
        dataset_sources=args.dataset or [],
        competition_sources=args.competition or [],
        kernel_sources=args.kernel_source or [],
        model_sources=args.model or [],
        auto_download=args.auto_download,
        watch=getattr(args, "watch", False),
        timeout=getattr(args, "timeout", None) or 12 * 3600,
        strip_outputs=args.strip_outputs,
        force=args.force,
        params=_params(args),
    )


def _check_chain_flags(args: argparse.Namespace) -> None:
    from .scheduler import MAX_CHAINS, validate_stop_file

    chains = getattr(args, "max_chains", 1) or 1
    if not 1 <= chains <= MAX_CHAINS:
        raise ValueError(f"--max-chains must be between 1 and {MAX_CHAINS}.")
    stop = validate_stop_file(getattr(args, "stop_file", None))
    if stop and chains < 2:
        raise ValueError("--stop-file only applies to chained runs (--max-chains 2 or more).")
    if stop and not args.auto_download:
        raise ValueError("--stop-file needs outputs downloaded (drop --no-download).")


def _print_preflight(e: PreflightError) -> None:
    for c in e.checks:
        color = Style.RED if c["level"] == "error" else Style.YELLOW
        print(f"  {color}{c['level']}:{Style.RESET} {c['message']}", file=sys.stderr)


def _sync_local_data(args: argparse.Namespace, runner: KaggleRunner, options: RunOptions,
                     say: Any) -> tuple[bool, list[dict[str, Any]]]:
    """
    Upload each --local-data folder as a private dataset of the run's account
    and attach it. Runs preflight first so nothing is uploaded for a push
    that would be blocked. Returns (auto_routed, sync results).
    """
    from .datasets import DatasetManager, slug_for_dir

    account, auto = runner.resolve_account(options.account_id, options)
    checks = runner.preflight_check(options, account)
    if any(c["level"] == "error" for c in checks):
        raise PreflightError(checks)
    options.account_id = account.id
    datasets = DatasetManager(runner)
    results = []
    for folder in args.local_data:
        ref = f"{account.username}/{slug_for_dir(folder)}"
        say(f"Uploading {folder} as private dataset {ref} (waits until Kaggle has processed it)...")
        res = datasets.sync(folder, ref, account, message="Synced by kfleet run push --local-data")
        results.append(res)
        options.dataset_sources = list(dict.fromkeys(list(options.dataset_sources) + [ref]))
    return auto, results


def cmd_run_push(args: argparse.Namespace, runner: KaggleRunner) -> int:
    try:
        options = _run_options(args)
        _check_chain_flags(args)
    except ValueError as e:
        return fail(args, "", e)
    max_chains = getattr(args, "max_chains", 1) or 1
    if max_chains > 1:
        from .scheduler import chain_params
        options.params = chain_params(options.params, 1, max_chains, None)

    notes: list[str] = []
    if args.on_complete or args.on_error:
        from .notifications import CommandHook, Notifier
        if runner.notifier is None:
            runner.notifier = Notifier(runner.storage.base_dir / "notifications.json")
        if args.on_complete:
            runner.notifier.hooks.append(CommandHook(args.on_complete, ["COMPLETE"]))
        if args.on_error:
            runner.notifier.hooks.append(CommandHook(args.on_error, ["ERROR", "CANCELLED"]))
        if not args.watch:
            notes.append("--on-complete/--on-error run only while this process watches the job; "
                         "add --watch (they still run now if the push itself fails).")

    say = (lambda *a, **k: None) if args.json else print
    synced: list[dict[str, Any]] = []
    try:
        auto_routed = False
        say(f"Preparing staging environment for '{args.notebook}'...")
        try:
            if getattr(args, "local_data", None):
                auto_routed, synced = _sync_local_data(args, runner, options, say)
            job = runner.submit_job(options, chain_index=1 if max_chains > 1 else None)
            if auto_routed:
                job.auto_routed = True
                runner.save_job(job)
        except PreflightError as e:
            if args.json:
                emit({"success": False, "error": str(e), "preflight": e.checks})
                return 1
            print(f"{Style.RED}[!] Preflight checks blocked the push (no Kaggle quota used):{Style.RESET}",
                  file=sys.stderr)
            _print_preflight(e)
            print("Fix the problem, or pass --force to push anyway.", file=sys.stderr)
            return 1

        if job.auto_routed:
            u = runner.gpu_usage_by_account().get(job.account_id, empty_usage())
            say(f"{Style.CYAN}[*] --account auto picked @{job.username}{Style.RESET} "
                f"({u['gpu_hours']:.1f} GPU h / {u['tpu_hours']:.1f} TPU h used this week, "
                f"now {u['active_jobs']} active)")
        for w in job.preflight_warnings:
            say(f"{Style.YELLOW}[warn] {w}{Style.RESET}")
        for n in notes:
            say(f"{Style.YELLOW}[note] {n}{Style.RESET}")
        say(f"{Style.GREEN}[+] Job staged:{Style.RESET} {job.id} (Kernel: {job.kernel_id})")

        say(f"Pushing to Kaggle (Accelerator: {job.accelerator}, GPU: {job.enable_gpu})...")
        job = runner.push_job(job.id, accelerator=job.accelerator,
                              timeout=getattr(args, "max_runtime", None))

        if job.status == JobStatus.ERROR:
            if args.json:
                emit({"success": False, "error": f"Push failed: {job.error_message}",
                      "job": job.to_dict(), "notes": notes})
                return 1
            print(f"{Style.RED}[!] Push failed:{Style.RESET}\n{job.error_message}", file=sys.stderr)
            return 1

        if job.status == JobStatus.UNKNOWN or job.status_uncertain:
            message = job.error_message or (
                "Push outcome is unknown. Inspect Kaggle before retrying."
            )
            if args.json:
                emit({
                    "success": False,
                    "outcome_uncertain": True,
                    "error": message,
                    "job": job.to_dict(),
                    "notes": notes,
                })
            else:
                print(
                    f"{Style.YELLOW}[!] Push outcome is unknown; "
                    f"inspect Kaggle before retrying:{Style.RESET}\n{message}",
                    file=sys.stderr,
                )
            return 1

        extra: dict[str, Any] = {}
        if synced:
            extra["datasets"] = synced
        if max_chains > 1:
            from .scheduler import JobQueue
            nxt = JobQueue(runner).queue_next_chunk(
                job.id, options, job, 2, max_chains, getattr(args, "stop_file", None),
                getattr(args, "max_runtime", None))
            extra["next_chunk"] = nxt.id if nxt else None
            say(f"{Style.CYAN}[*] Chunk 2 of {max_chains} queued as {nxt.id if nxt else '?'}; "
                f"it starts when this run completes.{Style.RESET}")
            wnote = _worker_note(runner)
            if wnote:
                notes.append(wnote)
                say(f"{Style.YELLOW}[note] {wnote}{Style.RESET}")

        if args.json:
            if args.watch:
                job = runner.run_job_sync(job.id, watch=True, auto_download=args.auto_download,
                                          timeout=options.timeout, push=False)
            emit({"success": job.status != JobStatus.ERROR, "job": job.to_dict(), "notes": notes,
                  **extra})
            return 0 if job.status != JobStatus.ERROR else 1

        print(f"{Style.GREEN}[+] Kernel pushed successfully! Status: {job.status}{Style.RESET}")

        if args.watch:
            print(f"Watching job {job.id}... (Ctrl+C to stop watching; execution continues on Kaggle)")
            # Already pushed above: push=False, or Kaggle starts a second run.
            job = runner.run_job_sync(job.id, watch=True, auto_download=args.auto_download,
                                      timeout=options.timeout, push=False)
            print(f"Final status: {job.status}")
            if job.status == JobStatus.COMPLETE and args.auto_download:
                print(f"{Style.GREEN}[+] Outputs downloaded to:{Style.RESET} {job.output_dir}")
        else:
            print(f"Monitor status with: `kfleet run status {job.id}`")

        return 0
    except Exception as e:
        return fail(args, "Push execution failed", e)


def cmd_run_status(args: argparse.Namespace, runner: KaggleRunner) -> int:
    target = args.job
    if not target:
        jobs = runner.list_jobs(limit=1)
        if not jobs:
            if args.json:
                return fail(args, "", "No jobs recorded yet.")
            print(f"{Style.YELLOW}No jobs recorded yet.{Style.RESET}")
            return 0
        job_id = jobs[0].id
    else:
        job = runner.get_job(target)
        if not job:
            # Maybe target is a kernel slug/id
            all_jobs = runner.list_jobs(limit=100)
            for j in all_jobs:
                if j.kernel_slug == target or j.kernel_id == target:
                    job = j
                    break
        if not job:
            return fail(args, "", f"Job '{target}' not found in local history.")
        job_id = job.id

    job = runner.check_status(job_id)
    if args.json:
        return emit({"job": job.to_dict()})
    print(f"\n{Style.BOLD}Job Status for: {job.id}{Style.RESET}")
    print(f"  Kernel:      {job.kernel_id}")
    print(f"  Account:     {job.username} ({job.account_id})")
    status_color = Style.GREEN if job.status in [JobStatus.COMPLETE, JobStatus.DOWNLOADED] else (
        Style.RED if job.status == JobStatus.ERROR else Style.YELLOW
    )
    print(f"  Status:      {status_color}{job.status}{Style.RESET}")
    print(f"  Accelerator: {job.accelerator}")
    print(f"  Created At:  {job.created_at}")
    print(f"  Snippet:     {job.last_log_snippet or '(no log output)'}")
    if job.output_dir:
        print(f"  Outputs:     {job.output_dir}")
    print()
    return 0


def _resolve_job_id(args: argparse.Namespace, runner: KaggleRunner) -> str | None:
    """Job id from args.job (id or kernel slug), or the latest job. None if absent."""
    if not args.job:
        jobs = runner.list_jobs(limit=1)
        return jobs[0].id if jobs else None
    job = runner.get_job(args.job)
    return job.id if job else None


def cmd_run_logs(args: argparse.Namespace, runner: KaggleRunner) -> int:
    job_id = _resolve_job_id(args, runner)
    if not job_id:
        return fail(args, "", f"Job '{args.job}' not found." if args.job else "No jobs found.")

    logs = runner.get_logs(job_id, follow=args.follow)
    if args.json:
        job = runner.get_job(job_id)
        return emit({"job_id": job_id, "status": job.status if job else None, "logs": logs})
    print(logs)
    return 0


def cmd_run_download(args: argparse.Namespace, runner: KaggleRunner) -> int:
    job_id = _resolve_job_id(args, runner)
    if not job_id:
        return fail(args, "", f"Job '{args.job}' not found." if args.job else "No jobs found.")

    try:
        out_dir = runner.download_outputs(job_id, output_dir=args.path)
    except Exception as e:
        return fail(args, "Download failed", e)
    if args.json:
        files = sorted(str(p.relative_to(out_dir)) for p in Path(out_dir).rglob("*") if p.is_file())
        return emit({"success": True, "job_id": job_id, "output_dir": out_dir, "files": files})
    print(f"{Style.GREEN}[+] Artifacts downloaded to:{Style.RESET} {out_dir}")
    return 0


def cmd_run_stop(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import stop_run

    job = runner.get_job(args.job)
    if not job:
        return fail(args, "", f"Job '{args.job}' not found in local history.")
    if not args.yes:
        if args.json or not sys.stdin.isatty():
            return fail(args, "", "Stopping deletes the kernel on Kaggle (with its earlier versions "
                                  "and their outputs). Pass --yes to confirm.")
        print(f"{Style.YELLOW}Kaggle has no cancel command, so this deletes the kernel "
              f"{job.kernel_id} on Kaggle,{Style.RESET}")
        print(f"{Style.YELLOW}including its earlier versions and their outputs.{Style.RESET}")
        try:
            answer = input(f"Type the kernel slug ({job.kernel_slug}) to stop it: ").strip()
        except EOFError:
            answer = ""
        if answer != job.kernel_slug:
            print("Not stopped.")
            return 1
    try:
        result = stop_run(runner, job.id, save_outputs=args.save_outputs, save_dir=args.path)
    except (ValueError, RuntimeError) as e:
        return fail(args, "Stop failed", e)
    if args.json:
        return emit({"success": True, **result})
    if not result["stopped"]:
        print(f"{Style.YELLOW}[*] {result['warnings'][0]}{Style.RESET}")
        return 0
    print(f"{Style.GREEN}[+] Stopped {job.id}:{Style.RESET} kernel {result['kernel_deleted']} "
          "was deleted on Kaggle.")
    saved = result.get("saved_outputs")
    if saved:
        where = f" -> {saved['output_dir']}" if saved.get("output_dir") else ""
        print(f"    {saved['message']}{where}")
    if result["cancelled_chunks"]:
        print(f"    Cancelled later chunks: {', '.join(result['cancelled_chunks'])}")
    for w in result["warnings"]:
        print(f"{Style.YELLOW}[note] {w}{Style.RESET}")
    return 0


def cmd_run_list(args: argparse.Namespace, runner: KaggleRunner) -> int:
    limit = 100_000 if args.all else (args.limit or 20)
    jobs = runner.list_jobs(limit=limit)

    if args.json:
        return emit({"jobs": [j.to_dict() for j in jobs]})

    if not jobs:
        print(f"{Style.YELLOW}No execution jobs recorded yet.{Style.RESET}")
        return 0

    headers = ["Job ID", "Kernel / Title", "Account", "Accelerator", "Status", "Started", "Outputs"]
    rows = []
    for j in jobs:
        st_color = Style.GREEN if j.status in [JobStatus.COMPLETE, JobStatus.DOWNLOADED] else (
            Style.RED if j.status == JobStatus.ERROR else Style.YELLOW
        )
        started_str = j.started_at[:16].replace("T", " ") if j.started_at else "-"
        outputs_str = "Yes" if j.output_dir else "-"
        rows.append([
            j.id,
            j.kernel_slug[:30],
            j.username,
            j.accelerator,
            f"{st_color}{j.status}{Style.RESET}",
            started_str,
            outputs_str,
        ])

    print(f"\n{Style.BOLD}Recent KaggleFleet Jobs ({len(jobs)}):{Style.RESET}\n")
    print(format_table(headers, rows))
    print()
    return 0


# -------------------------------------------------------------------------
# Queue Subcommands
# -------------------------------------------------------------------------

def _worker_note(runner: KaggleRunner) -> str | None:
    from .worker import worker_status

    if worker_status(runner.storage.base_dir)["running"]:
        return None
    return ("No worker is running, so queued runs will not start yet. Start one with "
            "`kfleet worker` (or `kfleet serve`).")


def cmd_queue_add(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import JobQueue

    queue = JobQueue(runner)
    try:
        item = queue.add(_run_options(args), depends_on=args.after or [],
                         on_failure=args.on_failure, priority=args.priority,
                         attach_outputs=args.attach_outputs or args.bridge,
                         bridge_outputs=args.bridge, max_runtime=args.max_runtime,
                         max_chains=args.max_chains, chain_stop_file=args.stop_file,
                         long_run=args.long_run)
    except PreflightError as e:
        if args.json:
            emit({"success": False, "error": str(e), "preflight": e.checks})
            return 1
        print(f"{Style.RED}[!] Preflight checks failed; nothing was queued:{Style.RESET}", file=sys.stderr)
        _print_preflight(e)
        return 1
    except (ValueError, OSError) as e:
        return fail(args, "Could not queue the run", e)

    note = _worker_note(runner)
    if args.json:
        return emit({"success": True, "item": queue.public(item), "notes": [note] if note else []})
    print(f"{Style.GREEN}[+] Queued:{Style.RESET} {item.id} "
          f"({Path(item.options['notebook']).name}, account {item.options.get('account_id') or 'active'})")
    if item.depends_on:
        print(f"    runs after: {', '.join(item.depends_on)} (on failure: {item.on_failure})")
    if note:
        print(f"{Style.YELLOW}[note] {note}{Style.RESET}")
    return 0


def cmd_queue_list(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import JobQueue
    from .worker import worker_status

    queue = JobQueue(runner)
    items = queue.list(include_finished=args.all)
    worker = worker_status(runner.storage.base_dir)
    if args.json:
        return emit({"items": [queue.public(i) for i in items], "counts": queue.counts(),
                     "worker": worker})
    if not items:
        print(f"{Style.YELLOW}The queue is empty.{Style.RESET}" +
              ("" if args.all else " (`--all` shows finished items too)"))
    else:
        headers = ["Item", "Notebook", "Account", "Prio", "State", "Job / Note"]
        rows = []
        for i in items:
            d = queue.public(i)
            color = {"PENDING": Style.YELLOW, "DISPATCHED": Style.GREEN}.get(i.state, Style.RED)
            if i.state == "CANCELLED":
                color = Style.DIM
            note = (f"{i.job_id} ({d['job_status']})" if i.job_id and i.state == "DISPATCHED"
                    else (i.last_error or ("after " + ", ".join(i.depends_on) if i.depends_on else "")))
            notebook_label = ("Long-Run limit guard" if i.long_run_guard
                              else Path(d["notebook"] or "").name[:28])
            rows.append([i.id, notebook_label,
                         d["job_username"] or d["account"] or "active", str(i.priority),
                         f"{color}{i.state}{Style.RESET}", note[:70]])
        print(f"\n{Style.BOLD}KaggleFleet queue ({len(items)}):{Style.RESET}\n")
        print(format_table(headers, rows))
    state = (f"{Style.GREEN}running{Style.RESET} ({worker['owner']}, pid {worker['pid']})"
             if worker["running"] else f"{Style.YELLOW}not running{Style.RESET} (start `kfleet worker`)")
    print(f"\nWorker: {state}\n")
    return 0


def cmd_queue_cancel(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import JobQueue

    queue = JobQueue(runner)
    try:
        item = queue.cancel(args.item)
    except (LookupError, ValueError) as e:
        return fail(args, "", e)
    if args.json:
        return emit({"success": True, "item": queue.public(item)})
    print(f"{Style.GREEN}[+] Cancelled{Style.RESET} {item.id}")
    return 0


def cmd_queue_priority(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import JobQueue

    queue = JobQueue(runner)
    try:
        item = queue.set_priority(args.item, args.priority)
    except (LookupError, ValueError) as e:
        return fail(args, "", e)
    if args.json:
        return emit({"success": True, "item": queue.public(item)})
    print(f"{Style.GREEN}[+] Priority of {item.id} set to {item.priority}{Style.RESET}")
    return 0


def cmd_queue_clear(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import JobQueue

    result = JobQueue(runner).clear(pending=args.pending)
    if args.json:
        return emit({"success": True, **result})
    print(f"{Style.GREEN}[+] Removed {result['removed']} finished item(s)"
          + (f" and cancelled {result['cancelled']} pending item(s)" if args.pending else "")
          + f".{Style.RESET} {result['remaining']} left.")
    return 0


def cmd_run_sweep(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .scheduler import JobQueue
    from .sweeps import parse_grid, plan_sweep

    queue = JobQueue(runner)
    try:
        options = _run_options(args)
        _check_chain_flags(args)
        grid = parse_grid(args.grid)
        group, items = plan_sweep(queue, options, grid, max_runs=args.max_runs,
                                  priority=args.priority, max_runtime=args.max_runtime,
                                  max_chains=args.max_chains, chain_stop_file=args.stop_file)
    except PreflightError as e:
        if args.json:
            emit({"success": False, "error": str(e), "preflight": e.checks})
            return 1
        print(f"{Style.RED}[!] Preflight checks failed; nothing was queued:{Style.RESET}", file=sys.stderr)
        _print_preflight(e)
        return 1
    except (ValueError, OSError) as e:
        return fail(args, "Could not plan the sweep", e)

    if not args.dry_run:
        queue.add_many(items)
    note = None if args.dry_run else _worker_note(runner)
    runs = [{"item_id": i.id, "slug": i.options["slug"], "params": i.options["params"]} for i in items]
    if args.json:
        return emit({"success": True, "dry_run": args.dry_run, "sweep_id": group, "grid": grid,
                     "count": len(items), "runs": runs,
                     "items": [] if args.dry_run else [queue.public(i) for i in items],
                     "notes": [note] if note else []})
    verb = "Would queue" if args.dry_run else "Queued"
    print(f"{Style.GREEN}[+] {verb} {len(items)} run(s){Style.RESET} as sweep {group} "
          f"(account {options.account_id or 'active'}):")
    rows = [[r["slug"], ", ".join(f"{k}={json.dumps(v)}" for k, v in r["params"].items())] for r in runs]
    print(format_table(["Kernel slug", "Parameters"], rows))
    if args.dry_run:
        print(f"{Style.DIM}Dry run: nothing was queued.{Style.RESET}")
    elif note:
        print(f"{Style.YELLOW}[note] {note}{Style.RESET}")
    return 0


# -------------------------------------------------------------------------
# Dataset Subcommands
# -------------------------------------------------------------------------

def cmd_dataset(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .datasets import DatasetManager, parse_dataset_ref, slug_for_dir

    mgr = runner.account_manager
    sub = args.subcommand
    if sub not in ("sync", "status"):
        return fail(args, "", "Use `kfleet dataset sync DIR` or `kfleet dataset status OWNER/SLUG`.")
    try:
        ref = getattr(args, "slug", None) if sub == "sync" else args.ref
        owner = None
        if ref and "/" in ref:
            owner, _ = parse_dataset_ref(ref)
        if args.account:
            account = mgr.get_account(args.account)
            if account is None:
                raise ValueError(f"Account '{args.account}' not found.")
        elif owner:
            account = mgr.get_account(owner)
            if account is None:
                raise ValueError(f"No account '{owner}' here to upload as; pass --account.")
        else:
            account = mgr.get_active_account()
            if account is None:
                raise ValueError("No active account. Pass --account.")
        datasets = DatasetManager(runner)
        if sub == "status":
            if not ref or "/" not in ref:
                ref = f"{account.username}/{ref}"
            state = datasets.status(ref, account)
            if args.json:
                return emit({"ref": ref, "exists": state is not None, "status": state,
                             "username": account.username})
            print(f"{ref}: {state or 'not found (or not visible to ' + account.username + ')'}")
            return 0 if state else 1
        if not ref:
            ref = f"{account.username}/{slug_for_dir(args.dir)}"
        elif "/" not in ref:
            ref = f"{account.username}/{ref}"
        if not args.json:
            print(f"Uploading {args.dir} to {ref} as @{account.username} (private)...")
        result = datasets.sync(args.dir, ref, account, title=args.title, message=args.message,
                               dir_mode=args.dir_mode, wait=not args.no_wait)
    except (ValueError, RuntimeError, OSError) as e:
        return fail(args, "Dataset sync failed" if sub == "sync" else "", e)
    if args.json:
        return emit({"success": True, "dataset": result})
    verb = "Created" if result["created"] else "Added a new version to"
    print(f"{Style.GREEN}[+] {verb}{Style.RESET} {result['ref']} ({result['status']}): {result['url']}")
    print(f"Attach it with `--dataset {result['ref']}`.")
    return 0


# -------------------------------------------------------------------------
# Pipeline Subcommands
# -------------------------------------------------------------------------

def cmd_pipeline(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .pipelines import PipelineError, PipelineManager, load_definition

    pm = PipelineManager(runner)
    sub = args.subcommand or "list"

    if sub in ("validate", "run"):
        try:
            defn = load_definition(args.file)
            base = Path(args.file).expanduser().resolve().parent
            if sub == "validate" or args.dry_run:
                result = pm.validate(defn, base)
            else:
                result = pm.run(defn, base, source=str(Path(args.file).resolve()))
        except PipelineError as e:
            if args.json:
                emit({"success": False, "valid": False, "error": str(e), "errors": e.errors})
                return 1
            print(f"{Style.RED}[!] The pipeline is not valid; nothing was queued:{Style.RESET}",
                  file=sys.stderr)
            for err in e.errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        except (ValueError, OSError) as e:
            return fail(args, "", e)
        if sub == "validate" or args.dry_run:
            if args.json:
                return emit({"success": True, **result})
            print(f"{Style.GREEN}[+] {result['name']} is valid{Style.RESET} ({len(result['stages'])} stages):")
            for st in result["stages"]:
                extra = " + bridge" if st["bridge_outputs"] else (" + outputs" if st["attach_outputs"] else "")
                print(f"  {st['stage']:<16} {Path(st['notebook']).name:<32} account {st['account'] or 'active'}"
                      f"{extra}" + (f", {st['max_chains']} chunks" if st["max_chains"] > 1 else ""))
            for w in result["warnings"]:
                print(f"{Style.YELLOW}[warn] {w}{Style.RESET}")
            return 0
        note = _worker_note(runner)
        if args.json:
            return emit({"success": True, "pipeline": result, "notes": [note] if note else []})
        print(f"{Style.GREEN}[+] Queued pipeline {result['name']}{Style.RESET} as {result['id']} "
              f"({len(result['stages'])} stages). Follow it with `kfleet pipeline status {result['id']}`.")
        for w in result["warnings"]:
            print(f"{Style.YELLOW}[warn] {w}{Style.RESET}")
        if note:
            print(f"{Style.YELLOW}[note] {note}{Style.RESET}")
        return 0

    if sub == "list":
        records = pm.list()
        rows_json = []
        for r in records:
            row = {k: r.get(k) for k in ("id", "name", "created_at", "finished_at", "source")}
            row["state"] = r.get("state") if r.get("finished_at") else pm.status(r)["state"]
            rows_json.append(row)
        if args.json:
            return emit({"pipelines": rows_json})
        if not records:
            print(f"{Style.YELLOW}No pipelines yet.{Style.RESET} Start one with `kfleet pipeline run fleet.json`.")
            return 0
        print(format_table(["Pipeline", "Name", "State", "Created"],
                           [[r["id"], r["name"] or "", r["state"] or "",
                             (r["created_at"] or "")[:16].replace("T", " ")] for r in rows_json]))
        return 0

    record = pm.latest(getattr(args, "pipeline", None))
    if record is None:
        return fail(args, "", f"Pipeline '{args.pipeline}' not found." if getattr(args, "pipeline", None)
                    else "No pipelines yet.")
    if sub == "cancel":
        result = pm.cancel(record)
        if args.json:
            return emit({"success": True, **result})
        print(f"{Style.GREEN}[+] Cancelled {len(result['cancelled'])} pending stage run(s){Style.RESET} of "
              f"{record['id']}. Runs already on Kaggle keep going.")
        return 0

    st = pm.status(record)
    if args.json:
        return emit({"pipeline": st})
    color = {"COMPLETE": Style.GREEN, "FAILED": Style.RED}.get(st["state"], Style.YELLOW)
    print(f"\n{Style.BOLD}{st['name']}{Style.RESET} ({st['id']}): {color}{st['state']}{Style.RESET}\n")
    rows = []
    for r in st["stages_detail"]:
        c = {"done": Style.GREEN, "failed": Style.RED}.get(r["outcome"], Style.YELLOW)
        job = f"{r.get('job_id') or '-'}" + (f" ({r['job_status']})" if r.get("job_status") else "")
        if r.get("max_chains", 1) and r.get("max_chains", 1) > 1:
            job += f" [chunk {r.get('chunks')}/{r['max_chains']}]"
        rows.append([r["stage"], f"{c}{r['state']}{Style.RESET}", r.get("username") or "-", job,
                     (r.get("reason") or "")[:60]])
    print(format_table(["Stage", "Queue state", "Account", "Job", "Note"], rows))
    print()
    return 0


# -------------------------------------------------------------------------
# Worker Subcommand
# -------------------------------------------------------------------------

def cmd_worker(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .worker import FleetWorker, WorkerBusyError, now_ts, worker_status

    if getattr(args, "subcommand", None) == "status":
        st = worker_status(runner.storage.base_dir)
        if args.json:
            return emit(st)
        if st["running"]:
            print(f"{Style.GREEN}Worker running{Style.RESET}: {st['owner']}, pid {st['pid']}, "
                  f"since {st['started_at']}, last heartbeat {st['heartbeat_age_seconds']}s ago"
                  + (f" {Style.RED}(stale){Style.RESET}" if st["stale"] else ""))
        else:
            print(f"{Style.YELLOW}No worker is running.{Style.RESET} Start one with `kfleet worker`.")
        return 0

    log = (lambda msg: None) if args.json else (
        lambda msg: print(f"{Style.DIM}{now_ts()}{Style.RESET} {msg}", flush=True))
    worker = FleetWorker(runner, interval=args.interval, auto_download=args.auto_download,
                         dispatch=not args.no_dispatch, owner="worker", log=log,
                         watchdog=not args.no_watchdog, discover_external_runs=True)
    try:
        worker.start()
    except WorkerBusyError as e:
        return fail(args, "", e)

    if args.once:
        try:
            summary = worker.tick()
        finally:
            worker.release()
        if args.json:
            return emit({"success": not summary["errors"], **summary})
        print(f"Polled {summary['polled']} job(s), {len(summary['finished'])} finished, "
              f"{len(summary['downloaded'])} downloaded, "
              f"{sum(1 for e in summary['dispatch'] if e.get('event') == 'dispatched')} queued run(s) pushed.")
        for err in summary["errors"]:
            print(f"{Style.YELLOW}[warn] {err}{Style.RESET}", file=sys.stderr)
        return 0

    import signal

    def _stop(sig: Any, frame: Any) -> None:
        worker.stop()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    if not args.json:
        print(f"{Style.BOLD}KaggleFleet worker{Style.RESET} (pid {os.getpid()}) polling every "
              f"{worker.interval}s; state dir {runner.storage.base_dir}")
        print(f"Downloads: {'on' if args.auto_download else 'off'} | queue dispatch: "
              f"{'off' if args.no_dispatch else 'on'} | Ctrl+C or SIGTERM to stop.", flush=True)
    worker.run(on_tick=(lambda s: emit(s)) if args.json else None)
    if not args.json:
        print("Worker stopped.")
    return 0


# -------------------------------------------------------------------------
# Notify Subcommands
# -------------------------------------------------------------------------

def cmd_notify(args: argparse.Namespace, storage: StorageEngine) -> int:
    """Configure and test notification channels. Secrets are never printed."""
    from .notifications import NOTIFICATION_EVENTS, Notifier

    notifier = Notifier(storage.base_dir / "notifications.json")
    notifier.load_env()
    sub = args.subcommand or "status"
    try:
        if sub == "telegram":
            token = (args.bot_token or os.environ.get("KAGGLE_FLEET_TELEGRAM_BOT_TOKEN", "")).strip()
            if not token and sys.stdin.isatty() and not args.json:
                import getpass
                token = getpass.getpass("Telegram bot token (input hidden): ").strip()
            chat = (args.chat_id or os.environ.get("KAGGLE_FLEET_TELEGRAM_CHAT_ID", "")).strip()
            if not token or not chat:
                return fail(args, "", "Need a bot token and --chat-id (the token can also come from "
                                      "KAGGLE_FLEET_TELEGRAM_BOT_TOKEN or a hidden prompt).")
            notifier.configure_telegram(token, chat)
        elif sub == "telegram-target":
            notifier.configure_telegram_target(None if args.clear else args.chat_id)
        elif sub == "webhook":
            notifier.configure_webhook(args.url)
        elif sub == "command":
            notifier.configure_command(args.run)
        elif sub == "events":
            notifier.set_events([e for item in args.events for e in item.split(",")])
        elif sub == "remove":
            if not notifier.remove_channel(args.channel):
                return fail(args, "", f"Channel '{args.channel}' is not configured in "
                                      f"{notifier.config_path.name}.")
        elif sub == "test":
            results = notifier.test()
            ok = all(r.get("ok") for r in results)
            if args.json:
                emit({"success": ok, "results": results})
            else:
                for r in results:
                    mark = f"{Style.GREEN}ok{Style.RESET}" if r.get("ok") else f"{Style.RED}FAIL{Style.RESET}"
                    print(f"  [{mark}] {r['channel']}" + (f": {r['error']}" if r.get("error") else ""))
            return 0 if ok else 1
    except ValueError as e:
        return fail(args, "", e)

    cfg = notifier.public_config()
    if args.json:
        return emit({"success": True, **cfg})
    if sub != "status":
        print(f"{Style.GREEN}[+] Notification settings saved{Style.RESET} ({cfg['config_file']}, mode 0600)")
    if not cfg["channels"]:
        print(f"{Style.YELLOW}No notification channels configured.{Style.RESET}")
        print("Set one up with `kfleet notify telegram --chat-id ID`, `kfleet notify webhook URL` "
              "or `kfleet notify command CMD`.")
    for c in cfg["channels"]:
        detail = {
            "telegram": (
                f"notify chat {c.get('notification_chat_id')}; "
                f"private control chat {c.get('control_chat_id') or c.get('chat_id')} "
                f"(token hidden, from {c.get('source')})"
            ),
            "webhook": c.get("url"),
            "command": c.get("run"),
        }[c["type"]]
        print(f"  {Style.BOLD}{c['type']:<9}{Style.RESET} {detail}")
    print(f"  {Style.BOLD}events{Style.RESET}    {', '.join(cfg['events'])} "
          f"{Style.DIM}(available: {', '.join(NOTIFICATION_EVENTS)}){Style.RESET}")
    print(f"{Style.DIM}Notifications are sent by whichever kfleet process sees a job change: "
          f"`kfleet worker`, `kfleet serve`, `run push --watch` or `run status`.{Style.RESET}")
    return 0


# -------------------------------------------------------------------------
# Report Subcommands
# -------------------------------------------------------------------------

def cmd_report_usage(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .reports import build_usage_report, render_report

    try:
        data = build_usage_report(runner, since=args.since)
    except ValueError as e:
        return fail(args, "", e)
    fmt = args.format or ("json" if args.json else "md")
    text = render_report(data, fmt)

    if args.output:
        out = Path(args.output).expanduser().resolve()
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        except OSError as e:
            return fail(args, "Could not write report", e)
        if args.json:
            return emit({"success": True, "output_file": str(out), "format": fmt, "report": data})
        print(f"{Style.GREEN}[+] Usage report written to:{Style.RESET} {out}")
        return 0

    if args.json:
        return emit({"success": True, "format": fmt, "report": data,
                     **({"rendered": text} if fmt != "json" else {})})
    print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _write_or_print(args: argparse.Namespace, text: str, fmt: str, data: dict[str, Any],
                    out: Path | None, what: str) -> int:
    if out is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        except OSError as e:
            return fail(args, "Could not write report", e)
        if args.json:
            return emit({"success": True, "output_file": str(out), "format": fmt, "report": data})
        print(f"{Style.GREEN}[+] {what} written to:{Style.RESET} {out}")
        return 0
    if args.json:
        return emit({"success": True, "format": fmt, "report": data,
                     **({"rendered": text} if fmt != "json" else {})})
    print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _send_report(args: argparse.Namespace, runner: KaggleRunner, message: str,
                 job: Any = None) -> list[dict[str, Any]]:
    from .notifications import NotificationEvent, job_version_context

    if not runner.notifier:
        raise ValueError("No notification channel is configured (see `kfleet notify`).")
    return runner.notifier.send(NotificationEvent(
        event_type="RUN_REPORT", message=message,
        job_id=job.id if job else None, kernel_slug=job.kernel_slug if job else None,
        username=job.username if job else None,
        kernel_url=f"https://www.kaggle.com/code/{job.kernel_id}" if job else None,
        **(job_version_context(job) if job else {})), force=True)


def cmd_report_run(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .run_reports import build_run_report, find_job, render_run_report, summary_text

    job = find_job(runner, args.job)
    if job is None:
        return fail(args, "", f"Job '{args.job}' not found in local history." if args.job
                    else "No jobs recorded yet.")
    logs = None
    if args.fetch_logs:
        try:
            logs = runner.get_logs(job.id)
        except ValueError as e:
            return fail(args, "Could not fetch logs", e)
        job = runner.get_job(job.id) or job
    data = build_run_report(runner, job, logs=logs)
    fmt = args.format or ("json" if args.json else "md")
    out = Path(args.output).expanduser().resolve() if args.output else None
    text = render_run_report(data, fmt, link_base=out.parent if out else None)
    if args.send:
        try:
            data["sent"] = _send_report(args, runner, summary_text(data), job)
        except ValueError as e:
            return fail(args, "", e)
        if not args.json:
            ok = all(r.get("ok") for r in data["sent"])
            print(f"{Style.GREEN if ok else Style.YELLOW}[{'+' if ok else '!'}] Summary sent to "
                  f"{len(data['sent'])} channel(s){Style.RESET}", file=sys.stderr)
    return _write_or_print(args, text, fmt, data, out, "Run report")


def cmd_report_compare(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .run_reports import build_compare_report, find_job, render_run_report

    jobs = []
    for ref in args.jobs:
        job = find_job(runner, ref)
        if job is None:
            return fail(args, "", f"Job '{ref}' not found in local history.")
        if job.id not in [j.id for j in jobs]:
            jobs.append(job)
    if len(jobs) < 2:
        return fail(args, "", "Give at least two different jobs to compare.")
    data = build_compare_report(runner, jobs)
    fmt = args.format or ("json" if args.json else "md")
    out = Path(args.output).expanduser().resolve() if args.output else None
    return _write_or_print(args, render_run_report(data, fmt), fmt, data, out, "Comparison")


# -------------------------------------------------------------------------
# Watchdog Subcommand
# -------------------------------------------------------------------------

def cmd_watchdog(args: argparse.Namespace, runner: KaggleRunner) -> int:
    from .watchdog import OpsWatchdog

    wd = OpsWatchdog(runner)
    sub = getattr(args, "subcommand", None) or "status"
    try:
        if sub == "config":
            if args.auth_every is None and args.digest_before is None:
                return fail(args, "", "Pass --auth-every HOURS and/or --digest-before HOURS (0 = off).")
            wd.configure(auth_check_hours=args.auth_every,
                         digest_hours_before_reset=args.digest_before)
        elif sub == "check":
            results = wd.check_accounts(force=True, only=args.account)
            if args.json:
                return emit({"success": True, "results": results})
            for r in results:
                color = {"valid": Style.GREEN, "invalid": Style.RED}.get(r["result"], Style.YELLOW)
                note = " (alert sent)" if r["alerted"] else ""
                print(f"  @{r['username']:<20} {color}{r['result']:<8}{Style.RESET} {r['message']}{note}")
            return 0
        elif sub == "digest":
            if args.send:
                result = wd.send_digest(force=True)
                if not result["sent"]:
                    return fail(args, "", result["reason"])
            else:
                result = {"sent": False, **wd.build_digest()}
            if args.json:
                return emit({"success": True, **result})
            print(result["message"])
            if args.send:
                print(f"{Style.GREEN}[+] Digest sent{Style.RESET}", file=sys.stderr)
            return 0
    except ValueError as e:
        return fail(args, "", e)

    st = wd.status()
    if args.json:
        return emit({"success": True, **st})
    s = st["settings"]
    every = f"every {s['auth_check_hours']:g} h" if s["auth_check_hours"] else "off"
    digest = (f"{s['digest_hours_before_reset']:g} h before the reset"
              if s["digest_hours_before_reset"] else "off")
    print(f"\n{Style.BOLD}Watchdog{Style.RESET} (runs inside `kfleet worker` / `kfleet serve`)")
    print(f"  Sign-in checks: {every}")
    print(f"  Quota digest:   {digest}; next {st['digest']['next_digest_at'] or '-'}")
    if not st["notifications_configured"]:
        print(f"  {Style.YELLOW}No notification channel configured; alerts go nowhere "
              f"(see `kfleet notify`).{Style.RESET}")
    if st["accounts"]:
        rows = [[f"@{a['username']}", a["status"], a["last_result"] or "-",
                 (a["last_checked_at"] or "-")[:16].replace("T", " "),
                 (a["last_message"] or "")[:60]] for a in st["accounts"]]
        print()
        print(format_table(["Account", "Status", "Last check", "Checked at (UTC)", "Message"], rows))
    print()
    return 0


# -------------------------------------------------------------------------
# Serve Subcommand
# -------------------------------------------------------------------------

def _read_mcp_bearer_token(account_name: str) -> str:
    """Read an account-scoped MCP bearer token from GNOME Keyring."""
    account = str(account_name or "").strip()
    if not account or any(char in account for char in "\r\n"):
        return ""

    try:
        result = subprocess.run(
            [
                "secret-tool", "lookup",
                "service", "kagglefleet",
                "account", account,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""

    if result.returncode != 0:
        return ""

    return result.stdout.strip()


def cmd_serve(args: argparse.Namespace, account_manager=None, runner=None) -> int:
    from .server.http_server import UnsafeDashboardBindError, run_server

    output_adapter = None
    status_provider = None
    skip_auto_download_account_ids: tuple[str, ...] = ()
    session_controllers: dict[str, Any] = {}
    mcp_account_name = getattr(args, "mcp_account", None)

    def warn_external_metadata_gap(account_names: list[str]) -> None:
        names = [str(name).strip() for name in account_names if str(name).strip()]
        if not names:
            return
        print(
            "External-run accelerator metadata unavailable for CLI-only account(s): "
            + ", ".join(f"@{name}" for name in names)
            + "."
        )
        print(
            "Active external runs with Unknown hardware are tracked separately, not counted "
            "as confirmed GPU/TPU slots or quota hours. Preflight warns because Kaggle may "
            "still count them if they use an accelerator; verify these runs in Kaggle or "
            "connect per-account MCP metadata."
        )
        print(
            "To enable per-account metadata, run `kf mcp-login` for these accounts "
            "and start `kfleet serve --mcp-account all`."
        )

    if mcp_account_name:
        if account_manager is None or runner is None:
            return fail(args, "MCP setup unavailable", "The CLI account manager or runner was not initialized.")

        try:
            from .mcp_integration import build_account_routed_backends, build_mcp_readonly_integration

            if str(mcp_account_name).strip().casefold() == "all":
                accounts = list(account_manager.list_accounts())
                if not accounts:
                    return fail(args, "MCP account not found", "No Kaggle accounts are configured.")

                mcp_integrations = {}
                missing_tokens = []
                for account in accounts:
                    # `all` is non-interactive: inspect only per-username entries
                    # already present in GNOME Keyring. Never prompt a service
                    # and never print or persist a bearer token.
                    token = _read_mcp_bearer_token(account.username)
                    if not token:
                        missing_tokens.append(account.username)
                        continue
                    try:
                        integration = build_mcp_readonly_integration(
                            runner, account_id=account.id, bearer_token=token,
                        )
                    except Exception as exc:
                        # A broken account connection must not prevent other
                        # independently credentialed accounts from being served.
                        missing_tokens.append(f"{account.username} ({type(exc).__name__})")
                        continue
                    mcp_integrations[account.id] = integration
                    session_controllers[account.id] = integration.client

                if not mcp_integrations:
                    return fail(
                        args,
                        "MCP credential unavailable",
                        "No per-account Kaggle MCP connection could be initialized. "
                        "Check GNOME Keyring tokens and run `kf mcp-login` for accounts "
                        "that need exact-version restart.",
                    )
                cli_account_ids = [
                    item.id for item in accounts if item.id not in mcp_integrations
                ]
                backends = build_account_routed_backends(
                    runner,
                    mcp_integrations=mcp_integrations,
                    cli_account_ids=cli_account_ids,
                )
                enabled_names = [
                    account.username for account in accounts if account.id in mcp_integrations
                ]
                skip_auto_download_account_ids = tuple(mcp_integrations)
                print(
                    "Kaggle MCP enabled for: "
                    + ", ".join(f"@{name}" for name in enabled_names)
                    + " (version-guarded status/output; session cancellation disabled: "
                    + "no verified kernelSessionId is available)."
                )
                if missing_tokens:
                    print(
                        "MCP restart unavailable for accounts without an initialized connection: "
                        + ", ".join(missing_tokens)
                    )
                    warn_external_metadata_gap(missing_tokens)
            else:
                account = account_manager.get_account(str(mcp_account_name))
                if account is None:
                    return fail(args, "MCP account not found", f"No configured Kaggle account matches '{mcp_account_name}'.")

                bearer_token = _read_mcp_bearer_token(str(mcp_account_name))

                # Preserve interactive use from a terminal, but never prompt a service.
                if not bearer_token and sys.stdin.isatty():
                    try:
                        bearer_token = getpass.getpass(
                            "Kaggle MCP bearer token (input hidden): "
                        ).strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nMCP setup cancelled.", file=sys.stderr)
                        return 130

                if not bearer_token:
                    return fail(
                        args,
                        "MCP credential unavailable",
                        "No MCP token was found in GNOME Keyring. Run `kf mcp-login`.",
                    )

                integration = build_mcp_readonly_integration(
                    runner,
                    account_id=account.id,
                    bearer_token=bearer_token,
                )
                session_controllers[account.id] = integration.client
                cli_account_ids = [
                    item.id for item in account_manager.list_accounts() if item.id != account.id
                ]
                backends = build_account_routed_backends(
                    runner,
                    mcp_integrations={account.id: integration},
                    cli_account_ids=cli_account_ids,
                )
                skip_auto_download_account_ids = (account.id,)
                print(
                    f"Kaggle MCP enabled for @{account.username} "
                    "(version-guarded status/output; session cancellation disabled: "
                    "no verified kernelSessionId is available)."
                )
                print("The token is held in memory only. Choose a ZIP in the Dashboard for this account;")
                print("automatic CLI output downloads are skipped for it. Run submission remains CLI-based.")
                warn_external_metadata_gap([
                    item.username for item in account_manager.list_accounts()
                    if item.id in cli_account_ids
                ])
        except Exception as exc:
            # Avoid printing exception text that could contain credential-bearing URLs.
            return fail(args, "Could not initialize Kaggle MCP", type(exc).__name__)

        output_adapter = backends.output_adapter
        status_provider = backends.status_provider

    elif account_manager is not None:
        # External discovery still operates with CLI-only accounts. Make its
        # conservative Unknown-hardware reservation behavior explicit rather
        # than allowing a CPU/GPU false-positive to appear unexplained.
        try:
            warn_external_metadata_gap([
                item.username for item in account_manager.list_accounts()
            ])
        except Exception:
            pass

    host = args.host or "127.0.0.1"
    port = 8080 if args.port is None else args.port

    print(f"{Style.BOLD}Starting KaggleFleet web panel on http://{host}:{port}{Style.RESET}")
    try:
        return run_server(
            host=host,
            port=port,
            open_browser=args.open,
            notebooks_dir=args.notebooks_dir,
            outputs_dir=args.outputs_dir,
            allowed_hosts=args.allow_host,
            background_worker=not args.no_worker,
            account_manager=account_manager,
            notebook_manager=runner.notebook_manager if runner is not None else None,
            runner=runner,
            storage=runner.storage if runner is not None else None,
            output_adapter=output_adapter,
            status_provider=status_provider,
            skip_auto_download_account_ids=skip_auto_download_account_ids,
            discover_external_runs=True,
            session_controllers=session_controllers,
            allow_unauthenticated_expose=bool(
                getattr(args, "allow_unauthenticated_expose", False)
            ),
            require_tailscale_identity=bool(
                getattr(args, "require_tailscale_identity", False)
            ),
            allowed_tailscale_users=getattr(args, "tailscale_user", None),
        )
    except UnsafeDashboardBindError as exc:
        return fail(args, "Unsafe Dashboard bind rejected", str(exc))
    except OSError as e:
        hint = " Is another server using it? Try --port." if e.errno in (48, 98, 10048) else ""
        return fail(args, f"Could not listen on {host}:{port}", f"{e.strerror or e}.{hint}")


# -------------------------------------------------------------------------
# Doctor Subcommand
# -------------------------------------------------------------------------

def cmd_doctor(args: argparse.Namespace, mgr: AccountManager, nb_mgr: NotebookManager,
               runner: KaggleRunner) -> int:
    """Check the environment: Kaggle CLI, state dir, accounts, notebooks."""
    import shutil
    import subprocess

    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, required: bool = True) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail, "required": required})

    kbin = config.kaggle_bin()
    kpath = shutil.which(kbin)
    if not kpath:
        check("kaggle_cli", False,
              "`kaggle` not found. Install it with `pip install kaggle` or set KAGGLE_FLEET_KAGGLE_BIN.")
    else:
        try:
            proc = subprocess.run([kpath, "--version"], capture_output=True, text=True, timeout=30)
            out = (proc.stdout or proc.stderr).strip()
            if proc.returncode == 0:
                check("kaggle_cli", True, f"{out} ({kpath})")
            else:
                last = out.splitlines()[-1] if out else f"exit code {proc.returncode}"
                check("kaggle_cli", False, f"{kpath} is installed but fails to run: {last}")
        except Exception as e:  # pragma: no cover - depends on host
            check("kaggle_cli", False, f"{kpath} could not be executed: {e}")
    check("state_dir", mgr.base_dir.is_dir(), str(mgr.base_dir))

    accounts = mgr.list_accounts()
    active = mgr.get_active_account()
    check("accounts", bool(accounts), f"{len(accounts)} configured" if accounts else
          "No accounts yet. Run `kfleet account login` or `kfleet account add`.")
    check("active_account", active is not None,
          f"{active.username} ({active.id})" if active else "No active account.")
    notebooks = nb_mgr.list_notebooks()
    check("notebooks", bool(notebooks),
          f"{len(notebooks)} found in {nb_mgr.notebooks_dir}", required=False)
    check("outputs_dir", True, str(runner.outputs_dir), required=False)
    from .worker import worker_status
    ws = worker_status(mgr.base_dir)
    check("worker", ws["running"] and not ws["stale"],
          (f"{ws['owner']} pid {ws['pid']}, heartbeat {ws['heartbeat_age_seconds']}s ago"
           + (" (stale: the loop may be stuck)" if ws["stale"] else "")) if ws["running"] else
          "Not running. Queued runs and unattended downloads need `kfleet worker` or `kfleet serve`.",
          required=False)

    healthy = all(c["ok"] for c in checks if c["required"])
    if args.json:
        emit({"healthy": healthy, "checks": checks})
        return 0 if healthy else 1
    print(f"\n{Style.BOLD}KaggleFleet doctor{Style.RESET}\n")
    for c in checks:
        mark = (f"{Style.GREEN}ok  {Style.RESET}" if c["ok"] else
                f"{Style.RED}FAIL{Style.RESET}" if c["required"] else f"{Style.YELLOW}warn{Style.RESET}")
        print(f"  [{mark}] {c['check']:<15} {c['detail']}")
    print()
    return 0 if healthy else 1


# -------------------------------------------------------------------------
# Main Argument Parser
# -------------------------------------------------------------------------

def _common_options() -> argparse.ArgumentParser:
    """Global options, accepted before or after the subcommand
    (`kfleet --json run list` and `kfleet run list --json` both work)."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="Machine-readable JSON output (for scripts and AI agents)")
    common.add_argument("--notebooks-dir", default=argparse.SUPPRESS, metavar="DIR",
                        help="Where to find notebooks (default: $KAGGLE_FLEET_NOTEBOOKS_DIR, "
                             "./notebooks, or the current directory)")
    common.add_argument("--outputs-dir", default=argparse.SUPPRESS, metavar="DIR",
                        help="Where to download outputs (default: $KAGGLE_FLEET_OUTPUTS_DIR "
                             "or ./outputs)")
    return common


_COMMON = _common_options()


def _add(subparsers: Any, name: str, **kwargs: Any) -> argparse.ArgumentParser:
    """add_parser() that makes every subcommand accept the global options."""
    return subparsers.add_parser(name, parents=[_COMMON], **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kfleet",
        description=f"KaggleFleet v{__version__} - run local notebooks on Kaggle GPUs "
                    "across a team of Kaggle accounts",
        parents=[_COMMON],
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Command category")
    _build_subcommands(subparsers)
    return parser


def _add_run_flags(p: argparse.ArgumentParser) -> None:
    """Flags shared by `run push` and `queue add`."""
    p.add_argument("notebook", help="Notebook filename or path")
    p.add_argument(
        "--account", "-a",
        help="Account ID or username, or 'auto' to pick the valid account with the most "
             "quota left and a free session slot (defaults to the active account)")
    p.add_argument("--title", "-t", help="Kernel title on Kaggle")
    p.add_argument("--slug", "-s", help="Kernel slug")
    p.add_argument(
        "--accelerator",
        choices=["NvidiaTeslaT4", "NvidiaTeslaP100", "TpuV5E8", "None"],
        default="NvidiaTeslaT4",
        help="Hardware accelerator (default: NvidiaTeslaT4)",
    )
    p.add_argument("--no-gpu", action="store_true", help="Run on standard CPU")
    p.add_argument("--no-internet", action="store_true", help="Disable internet access")
    p.add_argument(
        "--max-runtime", type=int, default=None,
        help="Kill the kernel on Kaggle after this many seconds (default: Kaggle's 12h limit)")
    p.add_argument("--dataset", action="append", metavar="OWNER/SLUG",
                   help="Attach a dataset (repeatable)")
    p.add_argument("--competition", action="append", metavar="SLUG",
                   help="Attach a competition's data (repeatable)")
    p.add_argument("--kernel-source", action="append", metavar="OWNER/SLUG",
                   help="Attach another kernel's output (repeatable)")
    p.add_argument("--model", action="append", metavar="OWNER/MODEL/FRAMEWORK/VARIATION/VERSION",
                   help="Attach a Kaggle model (repeatable)")
    p.add_argument("--auto-download", action="store_true", default=True,
                   help="Download outputs when the run completes (default)")
    p.add_argument("--no-download", dest="auto_download", action="store_false",
                   help="Do not download outputs automatically (--watch, kfleet worker, kfleet serve)")
    p.add_argument("--strip-outputs", action="store_true",
                   help="Upload a copy without saved cell outputs (your file is not changed)")
    p.add_argument("--force", action="store_true",
                   help="Push even if preflight checks fail (busy account, quota, empty notebook)")
    p.add_argument("--param", action="append", metavar="KEY=VALUE",
                   help="Set a notebook variable in the uploaded copy (repeatable). VALUE is parsed as "
                        "JSON when it can be (1e-4, true, [1,2]), else kept as a string. Put defaults "
                        "in a cell tagged 'parameters' to override them")
    p.add_argument("--max-chains", type=int, default=1, metavar="N",
                   help="Run in up to N chunks for jobs longer than Kaggle's 12 h limit: each chunk "
                        "runs on the same account and slug with the previous chunk's output under "
                        "/kaggle/input/<slug>/ (needs a worker)")
    p.add_argument("--stop-file", metavar="NAME",
                   help="With --max-chains: skip the remaining chunks once a chunk writes this file "
                        "to /kaggle/working (for example DONE)")


def _build_subcommands(subparsers: Any) -> None:

    # 1. account
    p_acc = _add(subparsers, "account", help="Multi-account credential management")
    acc_sub = p_acc.add_subparsers(dest="subcommand", help="Account action")

    # account list
    p_acc_list = _add(acc_sub, "list", help="List all configured accounts")
    p_acc_list.add_argument(
        "--refresh-usage", action="store_true",
        help="Read run times from Kaggle logs for finished jobs this quota week "
             "(one API call per job that lacks it)",
    )

    # account add
    p_acc_add = _add(acc_sub, "add", help="Add an API key account")
    p_acc_add.add_argument("--username", "-u", required=True, help="Kaggle username")
    p_acc_add.add_argument("--key", "-k", required=True, help="Kaggle API Key")
    p_acc_add.add_argument("--label", "-l", help="Descriptive label (e.g. 'CoAuthor GPU')")
    p_acc_add.add_argument("--active", action="store_true", help="Set as active immediately")
    p_acc_add.add_argument("--quota-notes", help="Quota notes (e.g. '30h weekly GPU')")
    p_acc_add.add_argument("--notes", help="Optional notes")

    # account add-oauth
    p_acc_oauth = _add(acc_sub, "add-oauth", help="Add an account from credentials.json")
    p_acc_oauth.add_argument("--credentials-file", "-f", required=True, help="Path to credentials.json")
    p_acc_oauth.add_argument("--label", "-l", help="Descriptive label")
    p_acc_oauth.add_argument("--active", action="store_true", help="Set as active immediately")
    p_acc_oauth.add_argument("--quota-notes", help="Quota notes")
    p_acc_oauth.add_argument("--notes", help="Optional notes")

    # account switch
    p_acc_login = _add(acc_sub,
        "login", help="Add an account via browser sign-in (sandboxed `kaggle auth login`)")
    p_acc_login.add_argument("--label", "-l", help="Descriptive label")
    p_acc_login.add_argument("--active", action="store_true", help="Set as active immediately")
    p_acc_login.add_argument("--no-browser", action="store_true",
                             help="Print the sign-in URL and paste the code instead")

    p_acc_sw = _add(acc_sub, "switch", help="Switch active Kaggle account")
    p_acc_sw.add_argument("account", help="Account ID or Username to activate")

    # account test
    p_acc_test = _add(acc_sub, "test", help="Test credentials with Kaggle CLI")
    p_acc_test.add_argument("account", nargs="?", help="Account ID or Username (defaults to active)")

    # account remove
    p_acc_rm = _add(acc_sub, "remove", help="Remove an account")
    p_acc_rm.add_argument("account", help="Account ID or Username to remove")

    # account import
    _add(acc_sub, "import", help="Auto-import ~/.kaggle/kaggle.json or credentials.json")

    # account export
    p_acc_exp = _add(acc_sub, "export",
                     help="Export the account inventory (no secrets), or with --include-secrets an "
                          "encrypted bundle for moving accounts to another machine")
    p_acc_exp.add_argument("--format", "-f", choices=["json", "csv"],
                           help="Inventory format (default json)")
    p_acc_exp.add_argument("--output", "-o", metavar="FILE", help="Write to FILE instead of stdout")
    p_acc_exp.add_argument("--only", action="append", metavar="ACCOUNT",
                           help="Only this account (username or id, repeatable)")
    p_acc_exp.add_argument("--include-secrets", action="store_true",
                           help="Write an encrypted bundle WITH credentials to -o FILE (openssl "
                                "AES-256-CBC + HMAC-SHA256, passphrase prompted)")
    p_acc_exp.add_argument("--passphrase-file", metavar="FILE",
                           help="Read the bundle passphrase from FILE's first line (else "
                                "$KAGGLE_FLEET_BUNDLE_PASSPHRASE, else a hidden prompt)")
    p_acc_exp.add_argument("--overwrite", action="store_true", help="Replace an existing bundle file")

    # account restore
    p_acc_rst = _add(acc_sub, "restore", help="Add the accounts from an encrypted bundle")
    p_acc_rst.add_argument("file", help="Bundle written by `kfleet account export --include-secrets`")
    p_acc_rst.add_argument("--overwrite", action="store_true",
                           help="Replace the credentials of accounts that are already here")
    p_acc_rst.add_argument("--test", action="store_true",
                           help="Test each restored account's sign-in afterwards")
    p_acc_rst.add_argument("--passphrase-file", metavar="FILE",
                           help="Read the passphrase from FILE's first line")

    # 2. notebook
    p_nb = _add(subparsers, "notebook", help="Local notebook discovery & inspection")
    nb_sub = p_nb.add_subparsers(dest="subcommand", help="Notebook action")

    # notebook list
    p_nb_list = _add(nb_sub, "list", help="List discovered notebooks")
    p_nb_list.add_argument("--path", "-p", help="Directory to scan (defaults to --notebooks-dir)")

    # notebook inspect
    p_nb_insp = _add(nb_sub, "inspect", help="Inspect notebook structure & metadata")
    p_nb_insp.add_argument("notebook", help="Notebook filename or path")

    # 3. run
    p_run = _add(subparsers, "run", help="Execution, push, status, logs & downloads")
    run_sub = p_run.add_subparsers(dest="subcommand", help="Run action")

    # run push
    p_run_push = _add(run_sub, "push", help="Push notebook to Kaggle for execution")
    _add_run_flags(p_run_push)
    p_run_push.add_argument(
        "--timeout", type=int, default=12 * 3600,
        help="How long --watch keeps polling, in seconds (the kernel is unaffected)")
    p_run_push.add_argument("--watch", "-w", action="store_true", help="Stream logs until completion")
    p_run_push.add_argument("--on-complete", metavar="CMD",
                            help="Shell command to run when the job completes (with --watch). "
                                 "Event JSON on stdin, KFLEET_* environment variables")
    p_run_push.add_argument("--on-error", metavar="CMD",
                            help="Shell command to run if the job fails or is cancelled")
    p_run_push.add_argument("--local-data", action="append", metavar="DIR",
                            help="Upload this folder as a private dataset of the run's account "
                                 "(new version if it exists) and attach it (repeatable)")

    # run sweep
    p_run_sw = _add(run_sub, "sweep", help="Queue one run per combination of --grid values")
    _add_run_flags(p_run_sw)
    p_run_sw.add_argument("--grid", action="append", required=True, metavar="KEY=V1,V2",
                          help="Values to sweep for one parameter (repeatable; JSON list allowed)")
    p_run_sw.add_argument("--max-runs", type=int, default=16,
                          help="Refuse grids with more combinations than this (default 16)")
    p_run_sw.add_argument("--priority", type=int, default=0, help="Queue priority (default 0)")
    p_run_sw.add_argument("--dry-run", action="store_true", help="Show the runs without queueing them")

    # run status
    p_run_st = _add(run_sub, "status", help="Check status of a job")
    p_run_st.add_argument("job", nargs="?", help="Job ID or Kernel Slug (defaults to latest)")

    # run logs
    p_run_lg = _add(run_sub, "logs", help="Fetch or stream logs for a job")
    p_run_lg.add_argument("job", nargs="?", help="Job ID (defaults to latest)")
    p_run_lg.add_argument("--follow", "-f", action="store_true", help="Follow logs")

    # run download
    p_run_dl = _add(run_sub, "download", help="Download output artifacts")
    p_run_dl.add_argument("job", nargs="?", help="Job ID (defaults to latest)")
    p_run_dl.add_argument("--path", "-p", help="Custom output directory")

    # run stop
    p_run_stop = _add(run_sub, "stop",
                      help="Stop a running job by deleting its kernel on Kaggle (asks to confirm)")
    p_run_stop.add_argument("job", help="Job ID or kernel slug (required: there is no default)")
    p_run_stop.add_argument("--yes", "-y", action="store_true",
                            help="Confirm: the kernel and its earlier versions and outputs are "
                                 "deleted on Kaggle")
    p_run_stop.add_argument("--no-save-outputs", dest="save_outputs", action="store_false",
                            default=True,
                            help="Do not download the output Kaggle still has for the kernel first")
    p_run_stop.add_argument("--path", "-p",
                            help="Where to save those outputs (default: <outputs>/<slug>/before-stop-<job>)")

    # run list
    p_run_ls = _add(run_sub, "list", help="List past execution jobs")
    p_run_ls.add_argument("--all", action="store_true", help="Show all jobs")
    p_run_ls.add_argument("--limit", "-n", type=int, default=20, help="Max jobs to show")

    # 3b. queue
    p_q = _add(subparsers, "queue", help="Queue runs for `kfleet worker` to push when their turn comes")
    q_sub = p_q.add_subparsers(dest="subcommand", help="Queue action")
    p_q_add = _add(q_sub, "add", help="Queue a notebook run (nothing is pushed until a worker runs)")
    _add_run_flags(p_q_add)
    p_q_add.add_argument("--after", action="append", metavar="ID",
                         help="Start only after this queue item or job (id or kernel slug) has "
                              "COMPLETE or DOWNLOADED status (repeatable)")
    p_q_add.add_argument("--on-failure", choices=["stop", "continue"], default="stop",
                         help="If a dependency fails: skip this run (stop, default) or run anyway")
    p_q_add.add_argument("--priority", type=int, default=0, help="Higher runs first (default 0)")
    p_q_add.add_argument("--attach-outputs", action="store_true",
                         help="Attach the --after runs' outputs as kernel sources; the run then "
                              "uses the same account as its dependencies")
    p_q_add.add_argument("--bridge", action="store_true",
                         help="Like --attach-outputs, but the run may use another account: outputs "
                              "from other accounts are uploaded as a private dataset of that account")
    p_q_add.add_argument("--long-run", action="store_true",
                         help="Enable checkpoint-manifest-gated Long-Run segments. Requires "
                              "--max-chains >= 2, automatic output downloads, and no --max-runtime.")
    p_q_ls = _add(q_sub, "list", help="Show pending items (--all for finished ones too)")
    p_q_ls.add_argument("--all", action="store_true", help="Include dispatched, failed and cancelled items")
    p_q_cancel = _add(q_sub, "cancel", help="Cancel a pending item")
    p_q_cancel.add_argument("item", help="Queue item id")
    p_q_prio = _add(q_sub, "priority", help="Change a pending item's priority (higher runs first)")
    p_q_prio.add_argument("item", help="Queue item id")
    p_q_prio.add_argument("priority", type=int, help="New priority")
    p_q_clear = _add(q_sub, "clear", help="Remove finished items from the queue")
    p_q_clear.add_argument("--pending", action="store_true", help="Also cancel and remove pending items")

    # 3d. dataset
    p_ds = _add(subparsers, "dataset", help="Upload local folders as private Kaggle datasets")
    ds_sub = p_ds.add_subparsers(dest="subcommand", help="Dataset action")
    p_ds_sync = _add(ds_sub, "sync", help="Create a dataset from a folder, or add a new version")
    p_ds_sync.add_argument("dir", help="Local folder to upload (it is not modified)")
    p_ds_sync.add_argument("--slug", metavar="[OWNER/]SLUG",
                           help="Dataset id (default: <account>/kfleet-<folder name>)")
    p_ds_sync.add_argument("--account", "-a", help="Account to upload as (default: the owner in --slug, "
                                                     "else the active account)")
    p_ds_sync.add_argument("--title", help="Dataset title for a new dataset")
    p_ds_sync.add_argument("--message", "-m", help="Version notes")
    p_ds_sync.add_argument("--dir-mode", choices=["zip", "tar", "skip"], default="zip",
                           help="How to upload sub-folders (default zip)")
    p_ds_sync.add_argument("--no-wait", action="store_true",
                           help="Return after the upload instead of waiting until Kaggle has processed it")
    p_ds_st = _add(ds_sub, "status", help="Is a dataset ready?")
    p_ds_st.add_argument("ref", help="OWNER/SLUG (or SLUG for the account's own)")
    p_ds_st.add_argument("--account", "-a", help="Account to ask as")

    # 3e. pipeline
    p_pl = _add(subparsers, "pipeline", help="Multi-stage pipelines from fleet.json / fleet.toml")
    pl_sub = p_pl.add_subparsers(dest="subcommand", help="Pipeline action")
    p_pl_val = _add(pl_sub, "validate", help="Check a pipeline file without queueing anything")
    p_pl_val.add_argument("file", help="fleet.json (or fleet.toml on Python 3.11+)")
    p_pl_run = _add(pl_sub, "run", help="Queue every stage of a pipeline")
    p_pl_run.add_argument("file", help="fleet.json (or fleet.toml on Python 3.11+)")
    p_pl_run.add_argument("--dry-run", action="store_true", help="Validate and show the plan only")
    p_pl_st = _add(pl_sub, "status", help="Stage-by-stage state of a pipeline run")
    p_pl_st.add_argument("pipeline", nargs="?", help="Pipeline run id or name (default: latest)")
    _add(pl_sub, "list", help="List pipeline runs")
    p_pl_cancel = _add(pl_sub, "cancel", help="Cancel the stages of a run that have not started")
    p_pl_cancel.add_argument("pipeline", help="Pipeline run id or name")

    # 3c. worker
    p_wk = _add(subparsers, "worker",
                help="Background worker: poll runs, download outputs, push queued runs")
    p_wk.add_argument("--interval", type=int, default=60,
                      help="Seconds between polls (default 60, minimum 10)")
    p_wk.add_argument("--once", action="store_true", help="Run a single pass and exit (for cron)")
    p_wk.add_argument("--no-download", dest="auto_download", action="store_false", default=True,
                      help="Do not download outputs of finished runs")
    p_wk.add_argument("--no-dispatch", action="store_true", help="Do not push queued runs")
    p_wk.add_argument("--no-watchdog", action="store_true",
                      help="Do not run the sign-in watchdog or send the quota digest")
    wk_sub = p_wk.add_subparsers(dest="subcommand", help="Worker action")
    _add(wk_sub, "status", help="Is a worker running for this state directory?")

    # 4. serve
    p_srv = _add(subparsers, "serve", help="Launch Modern Web UI Dashboard")
    p_srv.add_argument(
        "--mcp-account", metavar="ACCOUNT",
        help="Enable Kaggle MCP metadata/status/output for this account, or use all to discover per-account tokens in GNOME Keyring",
    )
    p_srv.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    p_srv.add_argument("--open", action="store_true", help="Open browser on start")
    p_srv.add_argument("--allow-host", action="append", metavar="HOST",
                       help="Extra hostname accepted by API Host checks (repeatable). "
                            "This is not authentication.")
    p_srv.add_argument(
        "--allow-unauthenticated-expose", action="store_true",
        help="Explicitly allow a non-loopback bind even though the Dashboard has no "
             "built-in authentication; use only behind independent private-network "
             "access controls (not for public exposure).",
    )
    p_srv.add_argument(
        "--require-tailscale-identity", action="store_true",
        help="Require Tailscale Serve's Tailscale-User-Login header for all Dashboard "
             "and API requests; requires a loopback bind.",
    )
    p_srv.add_argument(
        "--tailscale-user", action="append", metavar="LOGIN",
        help="Allow only this Tailscale login (repeatable); automatically enables "
             "--require-tailscale-identity. Example: user@example.com.",
    )
    p_srv.add_argument("--no-worker", action="store_true",
                       help="Do not run the background worker inside the server")

    # 5. doctor
    _add(subparsers, "doctor", help="Check Kaggle CLI, state dir, accounts and notebooks")

    # 6. notify
    p_ntf = _add(subparsers, "notify", help="Notifications: Telegram, webhooks, shell commands")
    ntf_sub = p_ntf.add_subparsers(dest="subcommand", help="Notify action")
    _add(ntf_sub, "status", help="Show notification settings (secrets hidden)")
    p_ntf_tg = _add(ntf_sub, "telegram", help="Send notifications to a Telegram chat")
    p_ntf_tg.add_argument("--chat-id", help="Chat id (or $KAGGLE_FLEET_TELEGRAM_CHAT_ID)")
    p_ntf_tg.add_argument("--bot-token", help="Bot token; prefer $KAGGLE_FLEET_TELEGRAM_BOT_TOKEN or "
                                              "the hidden prompt so it stays out of shell history")
    p_ntf_tgt = _add(
        ntf_sub, "telegram-target",
        help="Set the Telegram notification destination; private control chat stays unchanged",
    )
    tg_target_group = p_ntf_tgt.add_mutually_exclusive_group(required=True)
    tg_target_group.add_argument("--chat-id", help="Group or channel chat id for outgoing notifications")
    tg_target_group.add_argument("--clear", action="store_true",
                                 help="Send notifications to the existing private chat again")
    p_ntf_wh = _add(ntf_sub, "webhook", help="POST events as JSON (works with Slack and Discord)")
    p_ntf_wh.add_argument("url", help="Webhook URL")
    p_ntf_cmd = _add(ntf_sub, "command", help="Run a local shell command for each event")
    p_ntf_cmd.add_argument("run", metavar="CMD",
                           help="Command; gets event JSON on stdin and KFLEET_* environment variables")
    p_ntf_ev = _add(ntf_sub, "events", help="Choose which events notify")
    p_ntf_ev.add_argument("events", nargs="+", metavar="EVENT",
                          help="QUEUE_ADDED PUSHED SUBMISSION_UNKNOWN KAGGLE_QUEUED RUNNING COMPLETE DOWNLOADED "
                               "ERROR CANCELLED QUEUE_EMPTY TOKEN_INVALID PIPELINE_DONE QUOTA_DIGEST RUN_REPORT")
    p_ntf_rm = _add(ntf_sub, "remove", help="Remove a channel")
    p_ntf_rm.add_argument("channel", choices=["telegram", "webhook", "command"])
    _add(ntf_sub, "test", help="Send a test notification to every channel")

    # 7. report
    p_rep = _add(subparsers, "report", help="Usage, run and comparison reports")
    rep_sub = p_rep.add_subparsers(dest="subcommand", help="Report type")
    p_rep_use = _add(rep_sub, "usage", help="Per-account quota use and job outcomes")
    p_rep_use.add_argument("--since", default="week",
                           help="Period for job counts: 'week' (current quota week, default), "
                                "'all', '7d', or an ISO date")
    p_rep_use.add_argument("--format", "-f", choices=["md", "html", "csv", "json"],
                           help="Output format (default: md, or json with --json)")
    p_rep_use.add_argument("--output", "-o", metavar="FILE", help="Write the report to FILE")
    p_rep_run = _add(rep_sub, "run", help="Summary of one run: params, metrics, plots, files, logs")
    p_rep_run.add_argument("job", nargs="?", help="Job id or kernel slug (default: latest job)")
    p_rep_run.add_argument("--format", "-f", choices=["md", "html", "json"],
                           help="Output format (default: md, or json with --json). HTML is one "
                                "self-contained file with plots embedded")
    p_rep_run.add_argument("--output", "-o", metavar="FILE", help="Write the report to FILE")
    p_rep_run.add_argument("--fetch-logs", action="store_true",
                           help="Fetch the full log from Kaggle (one read-only API call) instead of "
                                "using the last stored snippet")
    p_rep_run.add_argument("--send", action="store_true",
                           help="Also send a short text summary to the notification channels")
    p_rep_cmp = _add(rep_sub, "compare", help="Compare parameters and metrics of several runs")
    p_rep_cmp.add_argument("jobs", nargs="+", metavar="JOB", help="Job ids or kernel slugs (2 or more)")
    p_rep_cmp.add_argument("--format", "-f", choices=["md", "html", "json"],
                           help="Output format (default: md, or json with --json)")
    p_rep_cmp.add_argument("--output", "-o", metavar="FILE", help="Write the report to FILE")

    # 9. mcp
    _add(subparsers, "mcp",
         help="Model Context Protocol server on stdio, for AI agents (see AGENTS.md)")

    # 8. watchdog
    p_wd = _add(subparsers, "watchdog",
                help="Sign-in watchdog and weekly quota digest (run by the worker)")
    wd_sub = p_wd.add_subparsers(dest="subcommand", help="Watchdog action")
    _add(wd_sub, "status", help="Settings, last sign-in checks and the next digest")
    p_wd_cfg = _add(wd_sub, "config", help="Change how often checks run")
    p_wd_cfg.add_argument("--auth-every", type=float, metavar="HOURS",
                          help="Hours between sign-in checks per account (default 6, 0 = off)")
    p_wd_cfg.add_argument("--digest-before", type=float, metavar="HOURS",
                          help="Send the quota digest this many hours before the weekly reset "
                               "(default 24, 0 = off)")
    p_wd_chk = _add(wd_sub, "check", help="Check every account's sign-in now (read-only Kaggle calls)")
    p_wd_chk.add_argument("--account", help="Only this account (id or username)")
    p_wd_dg = _add(wd_sub, "digest", help="Show the quota digest (--send to send it now)")
    p_wd_dg.add_argument("--send", action="store_true", help="Send it to the notification channels")


def _load_saved_notebooks_dir(storage: StorageEngine) -> Path | None:
    """Load the last Dashboard-selected notebook directory, if it still exists."""
    settings_path = storage.base_dir / "notebooks_dir.json"
    try:
        import json
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        raw_path = saved.get("path") if isinstance(saved, dict) else None
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        candidate = Path(raw_path).expanduser()
        return candidate.resolve() if candidate.is_dir() else None
    except (OSError, ValueError, TypeError, RuntimeError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    for name, default in (("json", False), ("notebooks_dir", None), ("outputs_dir", None)):
        if not hasattr(args, name):
            setattr(args, name, default)

    if not args.command:
        parser.print_help()
        return 0

    storage = StorageEngine()
    acc_mgr = AccountManager(storage=storage)
    notebooks_root = (
        Path(args.notebooks_dir).expanduser() if args.notebooks_dir
        else _load_saved_notebooks_dir(storage)
    )
    nb_mgr = NotebookManager(notebooks_dir=notebooks_root)
    from .notifications import get_notifier
    runner = KaggleRunner(account_manager=acc_mgr, notebook_manager=nb_mgr, storage=storage,
                          outputs_dir=args.outputs_dir,
                          notifier=get_notifier(storage.base_dir / "notifications.json"))

    if args.command == "account":
        if not args.subcommand or args.subcommand == "list":
            return cmd_account_list(args, acc_mgr)
        elif args.subcommand == "add":
            return cmd_account_add(args, acc_mgr)
        elif args.subcommand == "add-oauth":
            return cmd_account_add_oauth(args, acc_mgr)
        elif args.subcommand == "login":
            return cmd_account_login(args, acc_mgr)
        elif args.subcommand == "switch":
            return cmd_account_switch(args, acc_mgr)
        elif args.subcommand == "test":
            return cmd_account_test(args, acc_mgr)
        elif args.subcommand == "remove":
            return cmd_account_remove(args, acc_mgr)
        elif args.subcommand == "import":
            return cmd_account_import(args, acc_mgr)
        elif args.subcommand == "export":
            return cmd_account_export(args, acc_mgr)
        elif args.subcommand == "restore":
            return cmd_account_restore(args, acc_mgr)
        else:
            print(f"Unknown account subcommand: {args.subcommand}", file=sys.stderr)
            return 1

    elif args.command == "notebook":
        if not args.subcommand or args.subcommand == "list":
            return cmd_notebook_list(args, nb_mgr)
        elif args.subcommand == "inspect":
            return cmd_notebook_inspect(args, nb_mgr)
        else:
            print(f"Unknown notebook subcommand: {args.subcommand}", file=sys.stderr)
            return 1

    elif args.command == "run":
        if not args.subcommand or args.subcommand == "list":
            return cmd_run_list(args, runner)
        elif args.subcommand == "push":
            return cmd_run_push(args, runner)
        elif args.subcommand == "status":
            return cmd_run_status(args, runner)
        elif args.subcommand == "logs":
            return cmd_run_logs(args, runner)
        elif args.subcommand == "download":
            return cmd_run_download(args, runner)
        elif args.subcommand == "sweep":
            return cmd_run_sweep(args, runner)
        elif args.subcommand == "stop":
            return cmd_run_stop(args, runner)
        else:
            print(f"Unknown run subcommand: {args.subcommand}", file=sys.stderr)
            return 1

    elif args.command == "queue":
        handlers = {None: cmd_queue_list, "list": cmd_queue_list, "add": cmd_queue_add,
                    "cancel": cmd_queue_cancel, "clear": cmd_queue_clear,
                    "priority": cmd_queue_priority}
        if args.subcommand is None:
            args.all = False
        return handlers[args.subcommand](args, runner)

    elif args.command == "dataset":
        if not getattr(args, "subcommand", None):
            build_parser().parse_args(["dataset", "--help"])
        return cmd_dataset(args, runner)

    elif args.command == "pipeline":
        return cmd_pipeline(args, runner)

    elif args.command == "worker":
        if not hasattr(args, "subcommand"):
            args.subcommand = None
        return cmd_worker(args, runner)

    elif args.command == "serve":
        return cmd_serve(args, account_manager=acc_mgr, runner=runner)

    elif args.command == "doctor":
        return cmd_doctor(args, acc_mgr, nb_mgr, runner)

    elif args.command == "notify":
        return cmd_notify(args, storage)

    elif args.command == "report":
        if not args.subcommand or args.subcommand == "usage":
            if not args.subcommand:   # `kfleet report` alone: usage report with defaults
                args.since, args.format, args.output = "week", None, None
            return cmd_report_usage(args, runner)
        if args.subcommand == "run":
            return cmd_report_run(args, runner)
        if args.subcommand == "compare":
            return cmd_report_compare(args, runner)
        print(f"Unknown report subcommand: {args.subcommand}", file=sys.stderr)
        return 1

    elif args.command == "mcp":
        from .mcp_server import serve_stdio
        global_args = [f"--{name.replace('_', '-')}={getattr(args, name)}"
                       for name in ("notebooks_dir", "outputs_dir") if getattr(args, name)]
        return serve_stdio(global_args)

    elif args.command == "watchdog":
        if not hasattr(args, "subcommand"):
            args.subcommand = None
        return cmd_watchdog(args, runner)

    return 0
