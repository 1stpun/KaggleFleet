"""
Hyperparameter sweeps: `kfleet run sweep <nb> --grid lr=1e-4,3e-4 --grid seed=1,2`.

A sweep expands its grid into one queue item per combination. Each item gets
the combination as `--param` values (injected into the staged notebook) and
its own kernel slug, so the runs don't overwrite each other on Kaggle. The
items share a `group` id (`sw_...`) and are pushed by the worker like any
queued run, so `--account auto` spreads them over the team's free sessions.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import time
import uuid
from typing import Any

from .models import QueueItem, RunOptions
from .notebook_manager import parse_param_value, validate_param_name

DEFAULT_MAX_RUNS = 16          # refuse bigger grids unless --max-runs says otherwise
MAX_SLUG = 60


def parse_grid(spec: list[str] | dict[str, Any]) -> dict[str, list[Any]]:
    """
    `["lr=1e-4,3e-4", "seed=1,2"]` or `{"lr": [1e-4, 3e-4]}` -> {name: [values]}.
    A value list may also be written as JSON: `layers=[[64,64],[128]]`.
    """
    grid: dict[str, list[Any]] = {}
    items = spec.items() if isinstance(spec, dict) else []
    if isinstance(spec, list):
        parsed = []
        for entry in spec:
            key, sep, raw = str(entry).partition("=")
            if not sep:
                raise ValueError(f"--grid '{entry}' must look like NAME=V1,V2,...")
            raw = raw.strip()
            if raw.startswith("["):
                try:
                    values = json.loads(raw)
                except ValueError as e:
                    raise ValueError(f"--grid '{entry}': invalid JSON list ({e}).") from None
            else:
                values = [parse_param_value(v) for v in raw.split(",") if v.strip()]
            parsed.append((key.strip(), values))
        items = parsed
    for key, values in items:
        validate_param_name(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"--grid {key} needs at least one value.")
        if key in grid:
            raise ValueError(f"--grid {key} is given twice.")
        grid[key] = list(values)
    if not grid:
        raise ValueError("A sweep needs at least one --grid NAME=V1,V2.")
    return grid


def expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(grid[k] for k in keys))]


def _slugify(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def sweep_slugs(base: str, combos: list[dict[str, Any]]) -> list[str]:
    """Readable, unique kernel slugs ('train-lr-0-001-seed-1'), hashed when too long or ambiguous."""
    base = _slugify(base) or "sweep"
    readable = [_slugify(f"{base}-" + "-".join(f"{k}-{json.dumps(v)}" for k, v in c.items()))
                for c in combos]
    if len(set(readable)) == len(readable) and all(len(s) <= MAX_SLUG for s in readable):
        return readable
    out = []
    for i, combo in enumerate(combos):
        digest = hashlib.sha1(json.dumps(combo, sort_keys=True).encode()).hexdigest()[:6]
        out.append(f"{base[:MAX_SLUG - 11].strip('-')}-{i + 1:02d}-{digest}")
    return out


def plan_sweep(
    queue: Any,
    options: RunOptions,
    grid: dict[str, list[Any]],
    max_runs: int = DEFAULT_MAX_RUNS,
    priority: int = 0,
    max_runtime: int | None = None,
    max_chains: int = 1,
    chain_stop_file: str | None = None,
) -> tuple[str, list[QueueItem]]:
    """Validate a sweep and build (group id, queue items) without saving anything."""
    combos = expand_grid(grid)
    if len(combos) > max_runs:
        raise ValueError(f"The grid has {len(combos)} combinations, more than --max-runs {max_runs}. "
                         "Each one is a separate Kaggle run that uses GPU quota; raise --max-runs "
                         "if that is intended.")
    info, _ = queue.runner.notebook_manager.inspect_notebook(options.notebook)
    base = options.slug or info.slug
    group = f"sw_{time.strftime('%Y%m%d_%H%M%S')}_{_slugify(base)[:12]}_{uuid.uuid4().hex[:4]}"
    items = []
    for combo, slug in zip(combos, sweep_slugs(base, combos), strict=True):
        opts = RunOptions.from_dict(options.to_dict())
        opts.params = {**(options.params or {}), **combo}
        opts.slug = slug
        opts.title = slug          # a title that resolves to the slug keeps Kaggle from renaming it
        items.append(queue.prepare(opts, priority=priority, max_runtime=max_runtime, group=group,
                                   max_chains=max_chains, chain_stop_file=chain_stop_file))
    return group, items
