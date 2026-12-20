"""
Team and quota usage reports (`kfleet report usage`).

Turns `jobs.json` and `KaggleRunner.gpu_usage_by_account()` into a summary
rendered as JSON, Markdown, CSV or a self-contained HTML page. Standard
library only. Reports hold usernames and job statistics, never credentials.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
from datetime import datetime, timedelta, UTC
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .kaggle_runner import empty_usage, quota_hours, quota_info
from .models import JobStatus

if TYPE_CHECKING:
    from .kaggle_runner import KaggleRunner

REPORT_FORMATS = ("md", "html", "csv", "json")

_STATUS_KEYS = {
    JobStatus.COMPLETE: "complete",
    JobStatus.DOWNLOADED: "downloaded",
    JobStatus.ERROR: "error",
    JobStatus.CANCELLED: "cancelled",
    JobStatus.SUBMITTED: "submitted",
    JobStatus.RUNNING: "running",
    JobStatus.QUEUED: "queued",
}

_CSV_COLUMNS = [
    "username", "label", "gpu_hours", "gpu_quota_hours", "gpu_hours_left", "tpu_hours",
    "active_jobs", "jobs", "complete", "downloaded", "error", "cancelled", "running", "queued",
    "avg_runtime_seconds", "avg_wall_seconds", "avg_overhead_seconds", "output_bytes",
]


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def parse_since(since: str | None, now: datetime) -> datetime | None:
    """
    Report period start. `None`/"week" = current quota week, "all" = no
    cutoff, "<N>d" = the last N days, otherwise an ISO date or datetime (UTC
    when no offset is given).
    """
    value = (since or "week").strip().lower()
    if value == "week":
        return _parse_ts(quota_info(now)["quota_window_start"])
    if value == "all":
        return None
    m = re.fullmatch(r"(\d+)d", value)
    if m:
        return now - timedelta(days=int(m.group(1)))
    dt = _parse_ts(since.strip() if since else None)
    if dt is None:
        raise ValueError(f"Invalid --since '{since}'. Use 'week', 'all', '7d' or an ISO date.")
    return dt


def _dir_size(path: str | None) -> int:
    if not path:
        return 0
    root = Path(path)
    if not root.is_dir():
        return 0
    total = 0
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def build_usage_report(runner: KaggleRunner, since: str | None = None,
                       now: datetime | None = None) -> dict[str, Any]:
    """
    Usage data for every account. Quota columns (`gpu_hours`, `tpu_hours`,
    `active_jobs`) always cover the current quota week, because that is what
    Kaggle meters; job counts and averages cover the `since` period.

    `avg_wall_seconds` is push -> observed completion and `avg_runtime_seconds`
    is execution time from Kaggle's logs; their difference
    (`avg_overhead_seconds`) is time spent queued on Kaggle plus polling delay.
    """
    now = now or datetime.now(UTC)
    since_dt = parse_since(since, now)
    quota = quota_info(now)
    usage = runner.gpu_usage_by_account(now)

    jobs = runner.list_jobs(limit=1_000_000)
    if since_dt is not None:
        jobs = [j for j in jobs if (_parse_ts(j.created_at) or now) >= since_dt]

    rows: dict[str, dict[str, Any]] = {}
    samples: dict[str, dict[str, list[float]]] = {}

    def row_for(account_id: str, username: str, label: str, account: Any = None) -> dict[str, Any]:
        if account_id not in rows:
            u = usage.get(account_id, empty_usage())
            gq = quota_hours(account, "gpu") if account else None
            rows[account_id] = {
                "account_id": account_id, "username": username, "label": label,
                "deleted": account is None,
                "gpu_hours": u["gpu_hours"], "gpu_quota_hours": gq,
                "gpu_hours_left": round(max(0.0, gq - u["gpu_hours"]), 2) if gq is not None else None,
                "tpu_hours": u["tpu_hours"], "active_jobs": u["active_jobs"],
                "jobs": 0, **{k: 0 for k in _STATUS_KEYS.values()},
                "avg_runtime_seconds": None, "avg_wall_seconds": None,
                "avg_overhead_seconds": None, "output_bytes": 0,
            }
            samples[account_id] = {"runtime": [], "wall": [], "overhead": []}
        return rows[account_id]

    for acc in runner.account_manager.list_accounts():
        row_for(acc.id, acc.username, acc.label, acc)

    for j in jobs:
        row = row_for(j.account_id, j.username, j.username)
        row["jobs"] += 1
        key = _STATUS_KEYS.get(j.status)
        if key:
            row[key] += 1
        s = samples[j.account_id]
        if j.runtime_seconds and j.runtime_seconds > 0:
            s["runtime"].append(float(j.runtime_seconds))
        start, end = _parse_ts(j.started_at), _parse_ts(j.completed_at)
        if start and end and end > start:
            wall = (end - start).total_seconds()
            s["wall"].append(wall)
            if j.runtime_seconds:
                s["overhead"].append(max(0.0, wall - float(j.runtime_seconds)))
        row["output_bytes"] += _dir_size(j.output_dir)

    for account_id, row in rows.items():
        s = samples[account_id]
        row["avg_runtime_seconds"] = _avg(s["runtime"])
        row["avg_wall_seconds"] = _avg(s["wall"])
        row["avg_overhead_seconds"] = _avg(s["overhead"])

    accounts = sorted(rows.values(), key=lambda r: (r["deleted"], r["username"].lower()))
    totals = {k: sum(r[k] for r in accounts) for k in
              ("jobs", "active_jobs", "output_bytes", *_STATUS_KEYS.values())}
    totals["gpu_hours"] = round(sum(r["gpu_hours"] for r in accounts), 2)
    totals["tpu_hours"] = round(sum(r["tpu_hours"] for r in accounts), 2)
    totals["gpu_hours_left"] = round(sum(r["gpu_hours_left"] or 0 for r in accounts), 2)

    return {
        "generated_at": now.isoformat(),
        "since": since_dt.isoformat() if since_dt else None,
        **quota,
        "estimate_note": "Hours are estimated from runs launched through KaggleFleet; "
                         "Kaggle's quota page is authoritative.",
        "totals": totals,
        "accounts": accounts,
    }


def render_report(data: dict[str, Any], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(data, indent=2, default=str)
    if fmt == "md":
        return _render_markdown(data)
    if fmt == "csv":
        return _render_csv(data)
    if fmt == "html":
        return _render_html(data)
    raise ValueError(f"Unknown report format '{fmt}'. Choose from {', '.join(REPORT_FORMATS)}.")


# -- renderers -----------------------------------------------------------------

def _dur(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def _size(n: int) -> str:
    if not n:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return "-"


def _hours_cell(r: dict[str, Any]) -> str:
    if r["gpu_quota_hours"] is None:
        return f"{r['gpu_hours']:.1f}"
    return f"{r['gpu_hours']:.1f} / {r['gpu_quota_hours']:.0f}"


def _table_rows(data: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    headers = ["Account", "GPU h used", "GPU h left", "TPU h", "Active", "Jobs", "Done",
               "Error", "Cancelled", "Avg runtime", "Avg wait+overhead", "Outputs"]
    rows = []
    for r in data["accounts"]:
        name = r["username"] + (" (removed)" if r["deleted"] else "")
        rows.append([
            name, _hours_cell(r),
            "-" if r["gpu_hours_left"] is None else f"{r['gpu_hours_left']:.1f}",
            f"{r['tpu_hours']:.1f}", str(r["active_jobs"]), str(r["jobs"]),
            str(r["complete"] + r["downloaded"]), str(r["error"]), str(r["cancelled"]),
            _dur(r["avg_runtime_seconds"]), _dur(r["avg_overhead_seconds"]), _size(r["output_bytes"]),
        ])
    t = data["totals"]
    rows.append(["Total", f"{t['gpu_hours']:.1f}", f"{t['gpu_hours_left']:.1f}", f"{t['tpu_hours']:.1f}",
                 str(t["active_jobs"]), str(t["jobs"]), str(t["complete"] + t["downloaded"]),
                 str(t["error"]), str(t["cancelled"]), "", "", _size(t["output_bytes"])])
    return headers, rows


def _period(data: dict[str, Any]) -> str:
    return f"since {data['since'][:16].replace('T', ' ')} UTC" if data["since"] else "all time"


def _render_markdown(data: dict[str, Any]) -> str:
    left = data["quota_resets_in_seconds"]
    headers, rows = _table_rows(data)
    esc = lambda s: s.replace("|", "\\|")  # noqa: E731
    lines = [
        "# KaggleFleet usage report",
        "",
        f"- Generated: {data['generated_at'][:16].replace('T', ' ')} UTC",
        f"- Quota week: {data['quota_window_start'][:16].replace('T', ' ')} to "
        f"{data['quota_reset_at'][:16].replace('T', ' ')} UTC (resets in {left // 86400}d {left % 86400 // 3600}h)",
        f"- Job counts: {_period(data)}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    for i, row in enumerate(rows):
        cells = [esc(c) for c in row]
        if i == len(rows) - 1:
            cells = [f"**{c}**" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"_{data['estimate_note']}_", ""]
    return "\n".join(lines)


def _render_csv(data: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for r in data["accounts"]:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in _CSV_COLUMNS})
    return buf.getvalue()


def _render_html(data: dict[str, Any]) -> str:
    e = html.escape
    headers, rows = _table_rows(data)
    head = "".join(f"<th>{e(h)}</th>" for h in headers)
    body = "".join(
        ('<tr class="total">' if i == len(rows) - 1 else "<tr>") +
        "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>"
        for i, row in enumerate(rows))
    left = data["quota_resets_in_seconds"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KaggleFleet usage report</title>
<style>
:root {{ --bg:#fff; --fg:#1d2330; --muted:#5d6675; --line:#dde1e8; --head:#f4f6f9; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14171c; --fg:#e6e9ef; --muted:#9aa3b2; --line:#2b313b; --head:#1c2027; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif; max-width:1100px; margin:2rem auto; padding:0 16px; }}
p, .note {{ color:var(--muted); }}
.wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }}
th, td {{ border-bottom:1px solid var(--line); padding:6px 10px; text-align:right; white-space:nowrap; }}
th {{ background:var(--head); font-weight:600; }}
th:first-child, td:first-child {{ text-align:left; }}
tr.total td {{ font-weight:600; border-top:2px solid var(--line); }}
</style></head><body>
<h1>KaggleFleet usage report</h1>
<p>Generated {e(data['generated_at'][:16].replace('T', ' '))} UTC<br>
Quota week {e(data['quota_window_start'][:16].replace('T', ' '))} to {e(data['quota_reset_at'][:16].replace('T', ' '))} UTC
(resets in {left // 86400}d {left % 86400 // 3600}h)<br>
Job counts: {e(_period(data))}</p>
<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>
<p class="note">{e(data['estimate_note'])}</p>
</body></html>
"""
