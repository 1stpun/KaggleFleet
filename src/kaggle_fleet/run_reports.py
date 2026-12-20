"""
Experiment / run summary reports (`kfleet report run`, `kfleet report compare`),
plus helpers the web panel shares: log progress parsing and safe access to a
job's downloaded outputs.

Standard library only. Output files come from code that ran on Kaggle, so
they are treated as untrusted data: everything is HTML-escaped, images are
embedded only as `data:` URIs inside `<img>` (where SVG scripts never run),
symlinks are ignored, and every path is checked to stay inside the job's
output folder.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
import os
import re
from datetime import datetime, UTC
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .models import JobRecord, utc_now_iso

if TYPE_CHECKING:
    from .kaggle_runner import KaggleRunner

RUN_REPORT_FORMATS = ("md", "html", "json")

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".gif": "image/gif", ".webp": "image/webp", ".svg": "image/svg+xml"}
TEXT_SUFFIXES = {".txt", ".log", ".md", ".json", ".csv", ".tsv", ".py", ".yaml", ".yml",
                 ".toml", ".cfg", ".ini", ".out", ".err", ".jsonl", ".html", ".xml"}
_METRIC_NAME = re.compile(r"(metric|result|score|eval|summary|history|stats)", re.I)

MAX_FILES_LISTED = 500
MAX_JSON_BYTES = 1_000_000
MAX_CSV_BYTES = 20_000_000
MAX_METRIC_KEYS = 200
MAX_CSV_FILES = 10
MAX_IMAGES = 24
MAX_IMAGE_BYTES = 3_000_000          # per image embedded in an HTML report
MAX_EMBED_TOTAL = 15_000_000         # all images in one HTML report
LOG_TAIL_LINES = 40


# -- log progress parsing (shared with the web panel) --------------------------

_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
_EPOCH = re.compile(r"\bepoch\b\s*[:=#]?\s*(\d+)\s*(?:/|of)\s*(\d+)", re.I)
_STEP = re.compile(r"\b(?:step|iter(?:ation)?|batch)\b\s*[:=#]?\s*(\d+)\s*(?:/|of)\s*(\d+)", re.I)
_TQDM = re.compile(r"(\d{1,3})%\|[^|\n]*\|\s*(\d+)/(\d+)")
_PERCENT = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s?%(?!\w)")
_KV = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_./-]{0,40})\s*[=:]\s*(" + _NUM + r")(?![\w.])")
_KV_SKIP = {"epoch", "epochs", "step", "steps", "iter", "iteration", "batch", "time", "eta",
            "elapsed", "it", "s", "pid", "port", "line", "version", "seed", "id"}


def log_text(raw: str | None) -> str:
    """
    Plain text from `kaggle kernels logs` output. The CLI prints a JSON list
    of {"stream_name", "time", "data"} entries; join their `data` fields.
    Anything that isn't that shape is returned unchanged.
    """
    raw = raw or ""
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            entries = json.loads(stripped)
        except ValueError:
            entries = None
        if isinstance(entries, list) and entries and all(isinstance(e, dict) for e in entries):
            return "".join(str(e.get("data", "")) for e in entries)
    return raw


def parse_progress(text: str | None) -> dict[str, Any] | None:
    """
    Training progress from log text: the latest epoch/step "X/Y" (or tqdm bar
    / percentage) and numeric `name=value` metrics from the latest line that
    has any. None when nothing looks like progress.
    """
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", log_text(text)) if ln.strip()]
    if not lines:
        return None
    lines = lines[-400:]
    out: dict[str, Any] = {}

    for line in reversed(lines):
        m = _EPOCH.search(line)
        if m and 0 < int(m.group(2)) and int(m.group(1)) <= int(m.group(2)) * 10:
            out.update(kind="epoch", current=int(m.group(1)), total=int(m.group(2)))
            break
    for line in reversed(lines):
        m = _STEP.search(line)
        if m and int(m.group(2)) > 0:
            out.setdefault("step", int(m.group(1)))
            out.setdefault("steps", int(m.group(2)))
            break
        t = _TQDM.search(line)
        if t and int(t.group(3)) > 0:
            out.setdefault("step", int(t.group(2)))
            out.setdefault("steps", int(t.group(3)))
            break

    if "current" in out:
        pct = 100.0 * out["current"] / out["total"]
        if out.get("steps") and out["current"] >= 1:
            pct = 100.0 * (out["current"] - 1 + out["step"] / out["steps"]) / out["total"]
        out["percent"] = round(min(100.0, max(0.0, pct)), 1)
    elif out.get("steps"):
        out.update(kind="step", percent=round(min(100.0, 100.0 * out["step"] / out["steps"]), 1))
    else:
        for line in reversed(lines[-20:]):
            m = _PERCENT.search(line)
            if m and float(m.group(1)) <= 100:
                out.update(kind="percent", percent=float(m.group(1)))
                break

    for line in reversed(lines):
        metrics: dict[str, float] = {}
        for name, value in _KV.findall(line):
            if name.lower() in _KV_SKIP:
                continue
            try:
                v = float(value)
            except ValueError:
                continue
            if math.isfinite(v):
                metrics[name] = v
            if len(metrics) >= 12:
                break
        if metrics:
            out["metrics"] = metrics
            out["metrics_line"] = line[:300]
            break

    return out or None


# -- safe access to a job's outputs --------------------------------------------

class UnsafePathError(ValueError):
    """A requested file is outside the job's output folder or is a symlink."""


def output_root(job: JobRecord, outputs_dir: Path | None = None) -> Path | None:
    """
    The folder holding a job's downloaded outputs: `job.output_dir`, else
    `<outputs_dir>/<slug>` when that exists. None when there is nothing local.
    """
    candidates = []
    if job.output_dir:
        candidates.append(Path(job.output_dir))
    if outputs_dir is not None and job.kernel_slug:
        candidates.append(Path(outputs_dir) / job.kernel_slug)
    for c in candidates:
        try:
            if c.is_dir() and not c.is_symlink():
                return c.resolve()
        except OSError:
            continue
    return None


def resolve_inside(root: Path, rel: str) -> Path:
    """`root/rel`, refusing absolute paths, `..`, symlinks and anything outside root."""
    rel = (rel or "").replace("\\", "/").strip()
    if not rel or rel.startswith("/") or "\x00" in rel:
        raise UnsafePathError("Invalid path.")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise UnsafePathError("Invalid path.")
    root = root.resolve()
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise UnsafePathError("Symbolic links are not served.")
    resolved = current.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise UnsafePathError("Path is outside the output folder.") from None
    return resolved


def list_output_files(root: Path, limit: int = MAX_FILES_LISTED) -> tuple[list[dict[str, Any]], bool]:
    """(files under root as {path, size, kind}, truncated). Symlinks are skipped, not followed."""
    files: list[dict[str, Any]] = []
    truncated = False
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
        for name in sorted(filenames):
            p = Path(dirpath) / name
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                size = p.stat().st_size
            except OSError:
                continue
            if len(files) >= limit:
                truncated = True
                break
            files.append({"path": p.relative_to(root).as_posix(), "size": size, "kind": file_kind(p)})
        if truncated:
            break
    return files, truncated


def file_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_TYPES:
        return "image"
    if suffix in (".csv", ".tsv"):
        return "table"
    if suffix in TEXT_SUFFIXES:
        return "text"
    return "binary"


def _read_head(path: Path, limit: int) -> tuple[bytes, bool]:
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    return data[:limit], len(data) > limit


def preview_file(path: Path, max_text: int = 65_536, max_rows: int = 50,
                 max_image: int = 4_000_000) -> dict[str, Any]:
    """JSON-safe preview: text head, first CSV rows, or an image as a data URI."""
    size = path.stat().st_size
    kind = file_kind(path)
    out: dict[str, Any] = {"size": size, "kind": kind}
    if kind == "image":
        if size > max_image:
            return {**out, "kind": "binary", "note": f"Image is larger than {max_image // 1_000_000} MB."}
        out["data_uri"] = (f"data:{IMAGE_TYPES[path.suffix.lower()]};base64,"
                           + base64.b64encode(path.read_bytes()).decode("ascii"))
        return out
    head, truncated = _read_head(path, max_text)
    if b"\x00" in head:
        return {**out, "kind": "binary", "note": "Binary file; no preview."}
    text = head.decode("utf-8", errors="replace")
    if kind == "table":
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        if truncated and rows:
            rows = rows[:-1]           # the last row may be cut mid-line
        out.update(columns=rows[0] if rows else [], rows=rows[1:max_rows + 1],
                   truncated=truncated or len(rows) - 1 > max_rows)
        return out
    out.update(kind="text", text=text, truncated=truncated)
    return out


# -- collecting a run ----------------------------------------------------------

def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _flatten(value: Any, prefix: str, out: dict[str, Any]) -> None:
    if len(out) >= MAX_METRIC_KEYS:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(value, bool) or value is None:
        if prefix:
            out[prefix] = value
    elif isinstance(value, (int, float)):
        if prefix and (not isinstance(value, float) or math.isfinite(value)):
            out[prefix] = value
    elif isinstance(value, str):
        if prefix and len(value) <= 120:
            out[prefix] = value
    elif isinstance(value, list) and value and prefix:
        # A list of numbers is a history (loss per epoch): keep the last value.
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            out[f"{prefix}[-1]"] = value[-1]
            out[f"{prefix}.n"] = len(value)


def _number(s: str) -> float | None:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _csv_summary(path: Path, rel: str) -> dict[str, Any]:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    summary: dict[str, Any] = {"file": rel, "columns": [], "rows": 0, "last": {}, "numeric": {}}
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=delim)
        header = next(reader, None)
        if not header:
            return summary
        header = [h.strip() for h in header][:50]
        summary["columns"] = header
        stats: dict[str, dict[str, float]] = {}
        last: list[str] = []
        for row in reader:
            if not row:
                continue
            summary["rows"] += 1
            last = row
            for i, name in enumerate(header):
                if i >= len(row):
                    break
                v = _number(row[i])
                if v is None:
                    continue
                s = stats.setdefault(name, {"min": v, "max": v})
                s["min"], s["max"] = min(s["min"], v), max(s["max"], v)
        summary["last"] = {h: (last[i] if i < len(last) else "") for i, h in enumerate(header)}
        for name, s in stats.items():
            last_v = _number(summary["last"].get(name, ""))
            summary["numeric"][name] = {"min": s["min"], "max": s["max"], "last": last_v}
    return summary


def _tail(text: str, n: int = LOG_TAIL_LINES) -> str:
    lines = [ln.rstrip() for ln in text.splitlines()]
    return "\n".join(lines[-n:]).strip()


def collect_run(runner: KaggleRunner, job: JobRecord, logs: str | None = None) -> dict[str, Any]:
    """
    Everything a run report shows: job metadata and parameters, metrics from
    JSON files whose names look like metrics/results, CSV summaries, plots,
    the file list and a log tail. Reads local files only; pass `logs` (from
    `runner.get_logs`) to use fresh Kaggle logs instead of the stored snippet.
    """
    root = output_root(job, runner.outputs_dir)
    start, end = _parse_ts(job.started_at), _parse_ts(job.completed_at)
    wall = (end - start).total_seconds() if start and end and end > start else None
    data: dict[str, Any] = {
        "job": {
            "id": job.id, "kernel_id": job.kernel_id, "kernel_slug": job.kernel_slug,
            "title": job.title, "username": job.username, "status": job.status,
            "accelerator": job.accelerator, "created_at": job.created_at,
            "started_at": job.started_at, "completed_at": job.completed_at,
            "runtime_seconds": job.runtime_seconds, "wall_seconds": wall,
            "chain_index": job.chain_index, "queue_item_id": job.queue_item_id,
            "error_message": job.error_message,
            "kernel_url": f"https://www.kaggle.com/code/{job.kernel_id}" if job.kernel_id else None,
            "notebook": Path(job.notebook_path).name if job.notebook_path else None,
        },
        "params": {k: v for k, v in (job.params or {}).items() if not k.startswith("FLEET_")},
        "output_dir": str(root) if root else None,
        "files": [], "files_truncated": False, "total_bytes": 0,
        "metrics": {}, "metric_files": [], "tables": [], "images": [],
        "progress": None, "log_tail": "",
    }

    log_source = logs if logs is not None else (job.last_log_snippet or "")
    text = log_text(log_source)
    data["progress"] = parse_progress(text)
    data["log_tail"] = _tail(text)

    if root is None:
        return data
    files, truncated = list_output_files(root)
    data["files"], data["files_truncated"] = files, truncated
    data["total_bytes"] = sum(f["size"] for f in files)

    for f in files:
        rel, size = f["path"], f["size"]
        path = root / rel
        suffix = path.suffix.lower()
        if suffix == ".json" and size <= MAX_JSON_BYTES and (
                _METRIC_NAME.search(path.stem) or path.name == "metrics.json"):
            try:
                doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                continue
            flat: dict[str, Any] = {}
            _flatten(doc, "", flat)
            if flat:
                data["metric_files"].append(rel)
                for k, v in flat.items():
                    key = k if path.name == "metrics.json" and "/" not in rel else f"{path.stem}.{k}"
                    if len(data["metrics"]) < MAX_METRIC_KEYS:
                        data["metrics"].setdefault(key, v)
        elif f["kind"] == "table" and size <= MAX_CSV_BYTES and len(data["tables"]) < MAX_CSV_FILES:
            try:
                data["tables"].append(_csv_summary(path, rel))
            except (OSError, csv.Error):
                continue
        elif f["kind"] == "image" and len(data["images"]) < MAX_IMAGES:
            data["images"].append({"file": rel, "size": size})
        elif suffix in (".log", ".out", ".err") and not data["log_tail"] and size <= MAX_JSON_BYTES:
            try:
                data["log_tail"] = _tail(path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    return data


def build_run_report(runner: KaggleRunner, job: JobRecord, logs: str | None = None) -> dict[str, Any]:
    return {"generated_at": utc_now_iso(), "kind": "run", **collect_run(runner, job, logs)}


def build_compare_report(runner: KaggleRunner, jobs: list[JobRecord]) -> dict[str, Any]:
    """Side-by-side parameters, metrics and run times of several jobs."""
    runs = [collect_run(runner, j) for j in jobs]
    param_keys = sorted({k for r in runs for k in r["params"]})
    metric_keys: list[str] = []
    for r in runs:
        for k in r["metrics"]:
            if k not in metric_keys:
                metric_keys.append(k)
    # Final values of numeric CSV columns (e.g. history.csv) also compare well.
    table_keys: list[str] = []
    for r in runs:
        for t in r["tables"]:
            for col, s in t["numeric"].items():
                key = f"{t['file']}:{col}"
                if s["last"] is not None and key not in table_keys:
                    table_keys.append(key)

    def table_value(r: dict[str, Any], key: str) -> Any:
        file, col = key.split(":", 1)
        for t in r["tables"]:
            if t["file"] == file and col in t["numeric"]:
                return t["numeric"][col]["last"]
        return None

    rows = {
        "params": [{"key": k, "values": [r["params"].get(k) for r in runs],
                    "differs": len({json.dumps(r["params"].get(k), default=str) for r in runs}) > 1}
                   for k in param_keys],
        "metrics": [{"key": k, "values": [r["metrics"].get(k) for r in runs]}
                    for k in metric_keys[:MAX_METRIC_KEYS]],
        "table_metrics": [{"key": k, "values": [table_value(r, k) for r in runs]}
                          for k in table_keys[:100]],
    }
    for group in ("metrics", "table_metrics"):
        for row in rows[group]:
            nums = [v for v in row["values"] if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(nums) >= 2:
                row["min"], row["max"] = min(nums), max(nums)
    return {
        "generated_at": utc_now_iso(), "kind": "compare",
        "runs": [{**r["job"], "params": r["params"], "output_dir": r["output_dir"],
                  "progress": r["progress"], "images": r["images"]} for r in runs],
        **rows,
    }


# -- rendering -----------------------------------------------------------------

def render_run_report(data: dict[str, Any], fmt: str, link_base: Path | None = None,
                      embed_images: bool = True) -> str:
    """
    Render a run or compare report. `link_base` is the folder a Markdown file
    is written to, so image links can be relative; HTML embeds images.
    """
    if fmt == "json":
        return json.dumps(data, indent=2, default=str)
    if fmt not in ("md", "html"):
        raise ValueError(f"Unknown format '{fmt}'. Choose from {', '.join(RUN_REPORT_FORMATS)}.")
    if data.get("kind") == "compare":
        return _compare_md(data) if fmt == "md" else _compare_html(data)
    return _run_md(data, link_base) if fmt == "md" else _run_html(data, embed_images)


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.4g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, (dict, list)):
        return json.dumps(v, default=str)
    return str(v)


def _dur(seconds: float | None) -> str:
    if not seconds:
        return "-"
    s = int(seconds)
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {s % 3600 // 60:02d}m"


def _size(n: int | None) -> str:
    if not n:
        return "0 B"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"


def _ts(iso: str | None) -> str:
    return iso[:16].replace("T", " ") + " UTC" if iso else "-"


def _md_cell(v: Any) -> str:
    return _fmt(v).replace("|", "\\|").replace("\n", " ")


def _progress_text(p: dict[str, Any] | None) -> str:
    if not p:
        return ""
    bits = []
    if p.get("kind") == "epoch":
        bits.append(f"epoch {p['current']}/{p['total']}")
    if p.get("steps"):
        bits.append(f"step {p['step']}/{p['steps']}")
    if p.get("percent") is not None:
        bits.append(f"{p['percent']:.0f}%")
    if p.get("metrics"):
        bits.append(", ".join(f"{k}={_fmt(v)}" for k, v in list(p["metrics"].items())[:6]))
    return " · ".join(bits)


def summary_text(data: dict[str, Any], limit: int = 3500) -> str:
    """Short plain-text summary of a run report, for Telegram / webhooks."""
    j = data["job"]
    lines = [f"Run report: {j['kernel_id']} ({j['status']})",
             f"Account: {j['username']} · runtime {_dur(j['runtime_seconds'])}"]
    if data["params"]:
        lines.append("Params: " + ", ".join(f"{k}={_fmt(v)}" for k, v in data["params"].items()))
    if data["metrics"]:
        lines.append("Metrics:")
        lines += [f"  {k}: {_fmt(v)}" for k, v in list(data["metrics"].items())[:20]]
    elif data["progress"] and data["progress"].get("metrics"):
        lines.append("Last log: " + _progress_text(data["progress"]))
    for t in data["tables"][:3]:
        nums = ", ".join(f"{c}={_fmt(s['last'])}" for c, s in list(t["numeric"].items())[:6])
        lines.append(f"{t['file']}: {t['rows']} rows" + (f"; last {nums}" if nums else ""))
    if data["output_dir"]:
        lines.append(f"Outputs: {len(data['files'])} files, {_size(data['total_bytes'])}")
    if j.get("error_message"):
        lines.append("Error: " + j["error_message"][:400])
    return "\n".join(lines)[:limit]


def _run_md(data: dict[str, Any], link_base: Path | None) -> str:
    j = data["job"]
    out = [f"# Run report: {j['title'] or j['kernel_slug']}", ""]
    out += [
        "| | |", "|---|---|",
        f"| Kernel | [{_md_cell(j['kernel_id'])}]({j['kernel_url']}) |" if j["kernel_url"] else
        f"| Kernel | {_md_cell(j['kernel_id'])} |",
        f"| Job | `{j['id']}` |",
        f"| Account | {_md_cell(j['username'])} |",
        f"| Status | {_md_cell(j['status'])} |",
        f"| Accelerator | {_md_cell(j['accelerator'])} |",
        f"| Started | {_ts(j['started_at'])} |",
        f"| Finished | {_ts(j['completed_at'])} |",
        f"| Runtime | {_dur(j['runtime_seconds'])} (wall {_dur(j['wall_seconds'])}) |",
    ]
    if j.get("chain_index"):
        out.append(f"| Chunk | {j['chain_index']} |")
    if j.get("error_message"):
        out += ["", "**Error:** " + _md_cell(j["error_message"][:1000])]
    if data["params"]:
        out += ["", "## Parameters", "", "| Name | Value |", "|---|---|"]
        out += [f"| {_md_cell(k)} | {_md_cell(v)} |" for k, v in data["params"].items()]
    if data["metrics"]:
        out += ["", "## Metrics", "", f"_From {', '.join(data['metric_files'])}_", "",
                "| Metric | Value |", "|---|---:|"]
        out += [f"| {_md_cell(k)} | {_md_cell(v)} |" for k, v in data["metrics"].items()]
    if data["progress"]:
        out += ["", "## Last progress in the logs", "", _progress_text(data["progress"]) or "-"]
    for t in data["tables"]:
        out += ["", f"## {t['file']}", "", f"{t['rows']} rows · columns: {', '.join(t['columns'][:20])}"]
        if t["numeric"]:
            out += ["", "| Column | Last | Min | Max |", "|---|---:|---:|---:|"]
            out += [f"| {_md_cell(c)} | {_md_cell(s['last'])} | {_md_cell(s['min'])} | {_md_cell(s['max'])} |"
                    for c, s in list(t["numeric"].items())[:30]]
    if data["images"]:
        out += ["", "## Plots", ""]
        root = Path(data["output_dir"]) if data["output_dir"] else None
        for img in data["images"]:
            target = root / img["file"] if root else Path(img["file"])
            link = os.path.relpath(target, Path(link_base).resolve()) if link_base else str(target)
            out += [f"![{img['file']}]({Path(link).as_posix().replace(' ', '%20')})", ""]
    if data["output_dir"]:
        out += ["", "## Files", "",
                f"{len(data['files'])} files, {_size(data['total_bytes'])} in `{data['output_dir']}`"
                + (" (list truncated)" if data["files_truncated"] else ""), ""]
        out += [f"- `{f['path']}` ({_size(f['size'])})" for f in data["files"][:100]]
        if len(data["files"]) > 100:
            out.append(f"- ... and {len(data['files']) - 100} more")
    else:
        out += ["", "_No outputs downloaded yet. Run `kfleet run download "
                f"{j['id']}` and generate the report again._"]
    if data["log_tail"]:
        out += ["", "## Log tail", "", "```", data["log_tail"].replace("```", "'''"), "```"]
    out += ["", f"_Generated {_ts(data['generated_at'])} by KaggleFleet._", ""]
    return "\n".join(out)


_CSS = """
:root { --bg:#fff; --fg:#1d2330; --muted:#5d6675; --line:#dde1e8; --head:#f4f6f9; --accent:#1677c9; }
@media (prefers-color-scheme: dark) { :root { --bg:#14171c; --fg:#e6e9ef; --muted:#9aa3b2; --line:#2b313b; --head:#1c2027; --accent:#5aa9ff; } }
body { background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif; max-width:1100px; margin:2rem auto; padding:0 16px; }
a { color:var(--accent); }
h2 { margin-top:2rem; border-bottom:1px solid var(--line); padding-bottom:4px; }
.muted { color:var(--muted); }
.wrap { overflow-x:auto; }
table { border-collapse:collapse; font-variant-numeric:tabular-nums; }
th, td { border-bottom:1px solid var(--line); padding:5px 10px; text-align:left; vertical-align:top; }
th { background:var(--head); font-weight:600; }
td.num { text-align:right; }
tr.diff td { font-weight:600; }
.plots { display:grid; grid-template-columns:repeat(auto-fill, minmax(320px, 1fr)); gap:16px; }
figure { margin:0; border:1px solid var(--line); border-radius:8px; padding:8px; background:#fff; }
figure img { width:100%; height:auto; display:block; }
figcaption { color:#5d6675; font-size:13px; margin-top:4px; word-break:break-all; }
pre { background:var(--head); border:1px solid var(--line); border-radius:8px; padding:12px; overflow:auto; max-height:480px; font-size:13px; }
code { font-size:13px; }
.err { color:#c0392b; }
"""


def _page(title: str, body: str) -> str:
    e = html.escape
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            f'img-src data:; style-src \'unsafe-inline\'">\n'
            f"<title>{e(title)}</title>\n<style>{_CSS}</style></head><body>\n{body}\n</body></html>\n")


def _kv_table(rows: list[tuple[str, str]], num: bool = False) -> str:
    e = html.escape
    cls = ' class="num"' if num else ""
    return ('<div class="wrap"><table>' +
            "".join(f"<tr><th>{e(k)}</th><td{cls}>{v}</td></tr>" for k, v in rows) +
            "</table></div>")


def _run_html(data: dict[str, Any], embed_images: bool) -> str:
    e = html.escape
    j = data["job"]
    title = f"Run report: {j['title'] or j['kernel_slug']}"
    kernel = (f'<a href="{e(j["kernel_url"])}" rel="noreferrer">{e(j["kernel_id"])}</a>'
              if j["kernel_url"] else e(j["kernel_id"]))
    meta = [("Kernel", kernel), ("Job", f"<code>{e(j['id'])}</code>"), ("Account", e(j["username"])),
            ("Status", e(j["status"])), ("Accelerator", e(j["accelerator"])),
            ("Started", e(_ts(j["started_at"]))), ("Finished", e(_ts(j["completed_at"]))),
            ("Runtime", e(f"{_dur(j['runtime_seconds'])} (wall {_dur(j['wall_seconds'])})"))]
    if j.get("chain_index"):
        meta.append(("Chunk", e(str(j["chain_index"]))))
    parts = [f"<h1>{e(title)}</h1>", _kv_table(meta)]
    if j.get("error_message"):
        parts.append(f'<p class="err"><strong>Error:</strong> {e(j["error_message"][:2000])}</p>')
    if data["params"]:
        parts += ["<h2>Parameters</h2>",
                  _kv_table([(k, f"<code>{e(_fmt(v))}</code>") for k, v in data["params"].items()])]
    if data["metrics"]:
        parts += ["<h2>Metrics</h2>",
                  f'<p class="muted">From {e(", ".join(data["metric_files"]))}</p>',
                  _kv_table([(k, e(_fmt(v))) for k, v in data["metrics"].items()], num=True)]
    if data["progress"]:
        parts += ["<h2>Last progress in the logs</h2>", f"<p>{e(_progress_text(data['progress']))}</p>"]
    for t in data["tables"]:
        parts.append(f"<h2>{e(t['file'])}</h2><p class=\"muted\">{t['rows']} rows · "
                     f"columns: {e(', '.join(t['columns'][:20]))}</p>")
        if t["numeric"]:
            rows = "".join(f"<tr><th>{e(c)}</th><td class=\"num\">{e(_fmt(s['last']))}</td>"
                           f"<td class=\"num\">{e(_fmt(s['min']))}</td><td class=\"num\">{e(_fmt(s['max']))}</td></tr>"
                           for c, s in list(t["numeric"].items())[:30])
            parts.append('<div class="wrap"><table><tr><th>Column</th><th>Last</th><th>Min</th>'
                         f"<th>Max</th></tr>{rows}</table></div>")
    if data["images"] and data["output_dir"]:
        root = Path(data["output_dir"])
        figs, budget, skipped = [], MAX_EMBED_TOTAL, 0
        for img in data["images"]:
            path = root / img["file"]
            if not embed_images or img["size"] > MAX_IMAGE_BYTES or img["size"] > budget:
                skipped += 1
                continue
            try:
                safe = resolve_inside(root, img["file"])
                b64 = base64.b64encode(safe.read_bytes()).decode("ascii")
            except (OSError, UnsafePathError):
                skipped += 1
                continue
            budget -= img["size"]
            mime = IMAGE_TYPES[path.suffix.lower()]
            figs.append(f'<figure><img alt="{e(img["file"])}" src="data:{mime};base64,{b64}">'
                        f"<figcaption>{e(img['file'])}</figcaption></figure>")
        parts.append("<h2>Plots</h2>")
        if figs:
            parts.append(f'<div class="plots">{"".join(figs)}</div>')
        if skipped:
            parts.append(f'<p class="muted">{skipped} image(s) not embedded (too large).</p>')
    if data["output_dir"]:
        items = "".join(f"<li><code>{e(f['path'])}</code> <span class=\"muted\">{e(_size(f['size']))}</span></li>"
                        for f in data["files"][:200])
        more = len(data["files"]) - 200
        parts += ["<h2>Files</h2>",
                  f'<p class="muted">{len(data["files"])} files, {e(_size(data["total_bytes"]))} in '
                  f'<code>{e(data["output_dir"])}</code></p>',
                  f"<ul>{items}</ul>" + (f'<p class="muted">… and {more} more</p>' if more > 0 else "")]
    else:
        parts.append(f'<p class="muted">No outputs downloaded yet. Run <code>kfleet run download '
                     f'{e(j["id"])}</code> and generate the report again.</p>')
    if data["log_tail"]:
        parts += ["<h2>Log tail</h2>", f"<pre>{e(data['log_tail'])}</pre>"]
    parts.append(f'<p class="muted">Generated {e(_ts(data["generated_at"]))} by KaggleFleet.</p>')
    return _page(title, "\n".join(parts))


def _compare_md(data: dict[str, Any]) -> str:
    runs = data["runs"]
    head = "| | " + " | ".join(_md_cell(r["kernel_slug"]) for r in runs) + " |"
    sep = "|---|" + "---:|" * len(runs)
    out = ["# Run comparison", "", head, sep]
    out.append("| Account | " + " | ".join(_md_cell(r["username"]) for r in runs) + " |")
    out.append("| Status | " + " | ".join(_md_cell(r["status"]) for r in runs) + " |")
    out.append("| Runtime | " + " | ".join(_dur(r["runtime_seconds"]) for r in runs) + " |")
    out.append("| Job | " + " | ".join(f"`{r['id']}`" for r in runs) + " |")
    for title, key in (("Parameters", "params"), ("Metrics", "metrics"), ("Final CSV values", "table_metrics")):
        if not data[key]:
            continue
        out += ["", f"## {title}", "", head, sep]
        for row in data[key]:
            name = f"**{_md_cell(row['key'])}**" if row.get("differs") else _md_cell(row["key"])
            out.append(f"| {name} | " + " | ".join(_md_cell(v) for v in row["values"]) + " |")
    if not data["metrics"] and not data["table_metrics"]:
        out += ["", "_No metrics found. Download the runs' outputs first (`kfleet run download`)._"]
    out += ["", f"_Generated {_ts(data['generated_at'])} by KaggleFleet._", ""]
    return "\n".join(out)


def _compare_html(data: dict[str, Any]) -> str:
    e = html.escape
    runs = data["runs"]
    head = "<tr><th></th>" + "".join(f"<th>{e(r['kernel_slug'])}</th>" for r in runs) + "</tr>"

    def row(label: str, values: list[str], cls: str = "") -> str:
        c = f' class="{cls}"' if cls else ""
        return f"<tr{c}><th>{e(label)}</th>" + "".join(f'<td class="num">{v}</td>' for v in values) + "</tr>"

    base = [row("Account", [e(r["username"]) for r in runs]),
            row("Status", [e(r["status"]) for r in runs]),
            row("Runtime", [e(_dur(r["runtime_seconds"])) for r in runs]),
            row("Job", [f"<code>{e(r['id'])}</code>" for r in runs])]
    parts = ["<h1>Run comparison</h1>", f'<div class="wrap"><table>{head}{"".join(base)}</table></div>']
    for title, key in (("Parameters", "params"), ("Metrics", "metrics"), ("Final CSV values", "table_metrics")):
        if not data[key]:
            continue
        body = "".join(row(r["key"], [e(_fmt(v)) for v in r["values"]], "diff" if r.get("differs") else "")
                       for r in data[key])
        parts += [f"<h2>{e(title)}</h2>", f'<div class="wrap"><table>{head}{body}</table></div>']
    if not data["metrics"] and not data["table_metrics"]:
        parts.append('<p class="muted">No metrics found. Download the runs\' outputs first.</p>')
    parts.append(f'<p class="muted">Generated {e(_ts(data["generated_at"]))} by KaggleFleet.</p>')
    return _page("Run comparison", "\n".join(parts))


def find_job(runner: KaggleRunner, ref: str | None) -> JobRecord | None:
    """A job by id, kernel slug or kernel id (newest match), or the latest job when `ref` is empty."""
    if not ref:
        jobs = runner.list_jobs(limit=1)
        return jobs[0] if jobs else None
    job = runner.get_job(ref)
    if job:
        return job
    for j in runner.list_jobs(limit=100_000):
        if ref in (j.kernel_slug, j.kernel_id):
            return j
    return None
