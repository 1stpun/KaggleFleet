"""
Declarative multi-stage pipelines: `kfleet pipeline validate|run|status|list|cancel`.

A pipeline file (`fleet.json`, or `fleet.toml` on Python 3.11+) lists stages
with dependencies::

    {
      "name": "paper-v1",
      "defaults": {"account": "auto", "accelerator": "NvidiaTeslaT4"},
      "stages": [
        {"id": "prep",  "notebook": "00_data_prep.ipynb", "accelerator": "None"},
        {"id": "train", "notebook": "02_train.ipynb", "after": ["prep"],
         "params": {"epochs": 30}, "max_runtime": 39600, "max_chains": 2}
      ]
    }

`pipeline run` validates every stage first, then puts all of them in the
queue in one transaction (nothing is pushed until a worker runs). A stage
with `after` attaches its dependencies' outputs by default: as kernel
sources on the same account, or through a private dataset when it runs on
another account (`bridge`). The worker sends a PIPELINE_DONE notification
when every stage has finished.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from . import config
from .kaggle_runner import AUTO_ACCOUNT_VALUES, PreflightError
from .models import QueueItem, QueueState, RunOptions, utc_now_iso
from .scheduler import JobQueue

TOP_KEYS = {"name", "description", "defaults", "stages"}
STAGE_KEYS = {
    "id", "notebook", "after", "account", "accelerator", "internet", "datasets", "competitions",
    "kernel_sources", "models", "params", "max_runtime", "max_chains", "stop_file",
    "attach_outputs", "bridge", "on_failure", "priority", "slug", "title", "strip_outputs",
    "auto_download", "force",
}
_PER_STAGE_ONLY = {"id", "notebook", "after", "slug", "title"}
_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class PipelineError(ValueError):
    """The pipeline definition is invalid. `errors` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("Invalid pipeline: " + "; ".join(errors))


def load_definition(path: str | Path) -> dict[str, Any]:
    """Read a pipeline file (.json, or .toml with Python 3.11+)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".toml":
        import tomllib
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path.name}: invalid TOML: {e}") from None
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"{path.name}: invalid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: the top level must be an object.")
    return data


def _list(value: Any, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ValueError(f"'{key}' must be a string or a list of strings")


def _stages(defn: dict[str, Any]) -> list[dict[str, Any]]:
    raw = defn.get("stages")
    if isinstance(raw, dict):            # {"prep": {...}} form (and TOML tables)
        return [{"id": k, **(v if isinstance(v, dict) else {})} for k, v in raw.items()]
    if isinstance(raw, list) and all(isinstance(s, dict) for s in raw):
        return [dict(s) for s in raw]
    raise PipelineError(["'stages' must be a list of stage objects (or an object keyed by id)."])


def topological_order(after: dict[str, list[str]]) -> list[str]:
    """Stage ids so every stage comes after its dependencies. Raises PipelineError on a cycle."""
    order: list[str] = []
    remaining = {k: set(v) for k, v in after.items()}
    while remaining:
        ready = [k for k in remaining if not remaining[k]]   # keeps file order for ties
        if not ready:
            raise PipelineError([f"Dependency cycle between stages: {', '.join(sorted(remaining))}."])
        for k in ready:
            order.append(k)
            del remaining[k]
        for deps in remaining.values():
            deps.difference_update(ready)
    return order


class PipelineManager:
    """Validates pipeline files, queues pipeline runs and tracks them."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.storage = runner.storage
        self.queue = JobQueue(runner)

    # -- definition -> queue items -----------------------------------------------

    def _options(self, stage: dict[str, Any], base_dir: Path | None) -> RunOptions:
        nb = str(stage.get("notebook") or "").strip()
        if not nb:
            raise ValueError("missing 'notebook'")
        if base_dir is not None and not Path(nb).is_absolute() and (base_dir / nb).is_file():
            nb = str(base_dir / nb)
        acc = config.normalize_accelerator(str(stage.get("accelerator") or "NvidiaTeslaT4"))
        if acc not in config.ACCELERATOR_CHOICES:
            raise ValueError(f"unknown accelerator '{stage.get('accelerator')}' "
                             f"(use one of {', '.join(config.ACCELERATOR_CHOICES)})")
        params = stage.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("'params' must be an object")
        return RunOptions(
            notebook=nb,
            account_id=str(stage["account"]) if stage.get("account") else "auto",
            title=stage.get("title"),
            slug=stage.get("slug"),
            accelerator=acc,
            enable_gpu=acc != "None",
            enable_internet=bool(stage.get("internet", True)),
            dataset_sources=_list(stage.get("datasets"), "datasets"),
            competition_sources=_list(stage.get("competitions"), "competitions"),
            kernel_sources=_list(stage.get("kernel_sources"), "kernel_sources"),
            model_sources=_list(stage.get("models"), "models"),
            auto_download=bool(stage.get("auto_download", True)),
            strip_outputs=bool(stage.get("strip_outputs", False)),
            force=bool(stage.get("force", False)),
            params=dict(params),
        )

    def build(self, defn: dict[str, Any], base_dir: str | Path | None = None,
              group: str | None = None) -> tuple[str, list[QueueItem], list[str]]:
        """
        Validate a definition and build its queue items (not saved).
        Returns (pipeline name, items in dependency order, warnings).
        Raises PipelineError listing every problem found.
        """
        if not isinstance(defn, dict):
            raise PipelineError(["The pipeline must be an object with 'stages'."])
        base = Path(base_dir).resolve() if base_dir else None
        errors: list[str] = []
        warnings: list[str] = []
        unknown = set(defn) - TOP_KEYS
        if unknown:
            errors.append(f"Unknown top-level keys: {', '.join(sorted(unknown))}.")
        name = str(defn.get("name") or "pipeline")
        defaults = defn.get("defaults") or {}
        if not isinstance(defaults, dict):
            errors.append("'defaults' must be an object.")
            defaults = {}
        bad = set(defaults) - (STAGE_KEYS - _PER_STAGE_ONLY)
        if bad:
            errors.append(f"Keys not allowed in 'defaults': {', '.join(sorted(bad))}.")

        stages: dict[str, dict[str, Any]] = {}
        for idx, raw in enumerate(_stages(defn)):
            sid = str(raw.get("id") or "")
            where = f"stage '{sid}'" if sid else f"stage #{idx + 1}"
            if not _ID.match(sid):
                errors.append(f"{where}: 'id' must be 1-40 letters, digits, '-' or '_'.")
                continue
            if sid in stages:
                errors.append(f"{where}: duplicate id.")
                continue
            unknown = set(raw) - STAGE_KEYS
            if unknown:
                errors.append(f"{where}: unknown keys {', '.join(sorted(unknown))}.")
            stages[sid] = {**{k: v for k, v in defaults.items() if k not in _PER_STAGE_ONLY}, **raw}
        if not stages and not errors:
            errors.append("The pipeline has no stages.")

        after: dict[str, list[str]] = {}
        for sid, st in stages.items():
            try:
                deps = _list(st.get("after"), "after")
            except ValueError as e:
                errors.append(f"stage '{sid}': {e}.")
                deps = []
            missing = [d for d in deps if d not in stages]
            if missing:
                errors.append(f"stage '{sid}': 'after' names unknown stages {', '.join(missing)}.")
            if sid in deps:
                errors.append(f"stage '{sid}' depends on itself.")
            after[sid] = [d for d in dict.fromkeys(deps) if d in stages and d != sid]
        if errors:
            raise PipelineError(errors)
        order = topological_order(after)

        group = group or "pl_validate"
        built: dict[str, str] = {}
        items: list[QueueItem] = []
        slugs: dict[str, str] = {}
        for sid in order:
            st = stages[sid]
            deps = after[sid]
            try:
                options = self._options(st, base)
                explicit = (options.account_id or "auto").lower() not in AUTO_ACCOUNT_VALUES
                attach = bool(st.get("attach_outputs", bool(deps)))
                bridge = bool(st.get("bridge", explicit)) and attach
                item = self.queue.prepare(
                    options,
                    depends_on=[built[d] for d in deps],
                    resolve_dependencies=False,
                    on_failure=str(st.get("on_failure", "stop")),
                    priority=int(st.get("priority", 0) or 0),
                    attach_outputs=attach and bool(deps),
                    bridge_outputs=bridge and bool(deps),
                    max_runtime=int(st["max_runtime"]) if st.get("max_runtime") else None,
                    max_chains=int(st.get("max_chains", 1) or 1),
                    chain_stop_file=st.get("stop_file"),
                    group=group,
                    stage=sid,
                )
            except PreflightError as e:
                errors.append(f"stage '{sid}': " + " ".join(
                    c["message"] for c in e.checks if c["level"] == "error"))
                continue
            except (ValueError, TypeError, OSError) as e:
                errors.append(f"stage '{sid}': {e}")
                continue
            slug = item.options.get("slug") or self.runner.notebook_manager.derive_slug(
                item.options["notebook"])
            if slug in slugs:
                warnings.append(f"stages '{slugs[slug]}' and '{sid}' use the same kernel slug "
                                f"'{slug}'; on one account the later run replaces the earlier one's "
                                "outputs. Set 'slug' to keep both.")
            slugs.setdefault(slug, sid)
            built[sid] = item.id
            items.append(item)
        if errors:
            raise PipelineError(errors)
        return name, items, warnings

    # -- runs ----------------------------------------------------------------------

    def _load(self) -> list[dict[str, Any]]:
        return list(self.storage.load_pipelines().get("pipelines", []))

    def _save(self, records: list[dict[str, Any]]) -> None:
        self.storage.save_pipelines({"pipelines": records})

    def _put(self, record: dict[str, Any]) -> None:
        with self.storage.transaction():
            records = [r for r in self._load() if r.get("id") != record["id"]]
            records.append(record)
            self._save(records)

    def validate(self, defn: dict[str, Any], base_dir: str | Path | None = None) -> dict[str, Any]:
        name, items, warnings = self.build(defn, base_dir)
        return {"valid": True, "name": name, "warnings": warnings,
                "stages": [self._plan_row(i) for i in items]}

    @staticmethod
    def _plan_row(item: QueueItem) -> dict[str, Any]:
        o = item.options
        return {"stage": item.stage, "notebook": o.get("notebook"), "account": o.get("account_id"),
                "accelerator": o.get("accelerator"), "after": item.depends_on,
                "attach_outputs": item.attach_outputs, "bridge_outputs": item.bridge_outputs,
                "max_chains": item.max_chains, "params": o.get("params") or {}}

    def run(self, defn: dict[str, Any], base_dir: str | Path | None = None,
            source: str | None = None) -> dict[str, Any]:
        """Validate, then queue every stage at once. Returns the pipeline record."""
        name = str((defn or {}).get("name") or "pipeline") if isinstance(defn, dict) else "pipeline"
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:16] or "pipeline"
        pid = f"pl_{time.strftime('%Y%m%d_%H%M%S')}_{slug}_{uuid.uuid4().hex[:4]}"
        name, items, warnings = self.build(defn, base_dir, group=pid)
        record = {
            "id": pid, "name": name, "source": source, "created_at": utc_now_iso(),
            "stages": {i.stage: i.id for i in items}, "warnings": warnings,
            "state": "RUNNING", "finished_at": None, "results": None,
        }
        with self.storage.transaction():
            self.queue.add_many(items)
            self._put(record)
        return record

    def list(self) -> list[dict[str, Any]]:
        return sorted(self._load(), key=lambda r: r.get("created_at") or "", reverse=True)

    def get(self, pid: str) -> dict[str, Any] | None:
        for r in self._load():
            if r.get("id") == pid or (r.get("name") == pid):
                return r
        return None

    def latest(self, ref: str | None) -> dict[str, Any] | None:
        """A record by id or name (newest with that name), or the newest one."""
        records = self.list()
        if not ref:
            return records[0] if records else None
        for r in records:
            if r.get("id") == ref or r.get("name") == ref:
                return r
        return None

    def status(self, record: dict[str, Any]) -> dict[str, Any]:
        """Overall state (RUNNING / COMPLETE / FAILED) and one row per stage."""
        items = {i.id: i for i in self.queue._load()}
        if record.get("finished_at") and record.get("results") and not all(
                iid in items for iid in record["stages"].values()):
            return {**record, "stages_detail": record["results"]}
        rows = []
        for sid, iid in record.get("stages", {}).items():
            item = items.get(iid)
            if item is None:
                rows.append({"stage": sid, "item_id": iid, "state": "MISSING", "outcome": "failed",
                             "reason": "queue item was removed"})
                continue
            outcome, job, reason = self.queue._dep_state(iid, items)
            chunks = [i for i in items.values() if i.group == item.group and i.stage == sid]
            rows.append({
                "stage": sid, "item_id": iid, "state": item.state,
                "outcome": outcome, "reason": reason or item.last_error,
                "job_id": job.id if job else item.job_id,
                "job_status": job.status if job else None,
                "username": job.username if job else None,
                "kernel_id": job.kernel_id if job else None,
                "output_dir": job.output_dir if job else None,
                "chunks": len(chunks) if item.max_chains > 1 else None,
                "max_chains": item.max_chains,
            })
        outcomes = {r["outcome"] for r in rows}
        state = ("RUNNING" if "waiting" in outcomes else
                 "COMPLETE" if outcomes <= {"done"} else "FAILED")
        return {**record, "state": record.get("state") if record.get("finished_at") else state,
                "live_state": state, "stages_detail": rows}

    def cancel(self, record: dict[str, Any]) -> dict[str, Any]:
        """Cancel every PENDING item of the run. Runs already on Kaggle keep going."""
        cancelled = []
        for item in self.queue.list():
            if item.group == record["id"] and item.state == QueueState.PENDING:
                try:
                    self.queue.cancel(item.id)
                    cancelled.append(item.id)
                except (LookupError, ValueError):
                    pass
        return {"pipeline_id": record["id"], "cancelled": cancelled}

    def check_finished(self) -> list[dict[str, Any]]:
        """Mark finished runs and send one PIPELINE_DONE notification each (called by the worker)."""
        done = []
        for record in self._load():
            if record.get("finished_at"):
                continue
            st = self.status(record)
            if st["live_state"] == "RUNNING":
                continue
            record.update(state=st["live_state"], finished_at=utc_now_iso(),
                          results=st["stages_detail"])
            self._put(record)
            done.append(record)
            self._notify(record)
        return done

    def _notify(self, record: dict[str, Any]) -> None:
        notifier = self.runner.notifier
        if not notifier:
            return
        ok = sum(1 for r in record["results"] if r["outcome"] == "done")
        bad = [r["stage"] for r in record["results"] if r["outcome"] != "done"]
        msg = (f"Pipeline {record['name']} ({record['id']}) finished {record['state']}: "
               f"{ok}/{len(record['results'])} stages succeeded"
               + (f"; not completed: {', '.join(bad)}." if bad else "."))
        try:
            from .notifications import NotificationEvent
            notifier.send(NotificationEvent(event_type="PIPELINE_DONE", message=msg))
        except Exception:
            pass
