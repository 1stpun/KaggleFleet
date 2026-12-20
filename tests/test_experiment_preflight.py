from __future__ import annotations

import json

import pytest

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import (
    JobRecord,
    JobStatus,
    OwnerType,
    SourceMode,
)
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.preflight import (
    PreflightChecker,
    normalize_dataset_sources,
)
from kaggle_fleet.registry import NotebookRegistry
from kaggle_fleet.source_manager import SourceManager
from kaggle_fleet.storage import StorageEngine


@pytest.fixture
def preflight_env(tmp_path):
    workspace = tmp_path / "current"
    notebook = workspace / "run.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text(
        json.dumps({
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": ["# Preflight test"],
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }),
        encoding="utf-8",
    )

    storage = StorageEngine(base_dir=tmp_path / "hub")
    accounts = AccountManager(storage=storage)
    account = accounts.add_account(
        "Alice",
        "alice",
        credentials={"key": "test-secret"},
        make_active=True,
    )

    notebook_manager = NotebookManager(
        notebooks_dir=workspace,
        staging_dir=tmp_path / "staging",
    )
    runner = KaggleRunner(
        account_manager=accounts,
        notebook_manager=notebook_manager,
        storage=storage,
        outputs_dir=tmp_path / "outputs",
    )
    registry = NotebookRegistry(storage=storage)
    source_manager = SourceManager(snapshot_root=tmp_path / "snapshots")

    preflight = PreflightChecker(
        registry=registry,
        source_manager=source_manager,
        runner=runner,
        account_manager=accounts,
        notebook_manager=notebook_manager,
    )

    entry = registry.register(
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.LOCAL_WORKSPACE,
        local_path=notebook,
        experiment_code="E1",
        seed=43,
    )

    return {
        "tmp": tmp_path,
        "notebook": notebook,
        "storage": storage,
        "accounts": accounts,
        "account": account,
        "notebook_manager": notebook_manager,
        "runner": runner,
        "registry": registry,
        "source_manager": source_manager,
        "preflight": preflight,
        "entry": entry,
    }


def test_preflight_is_read_only_and_reports_source_hash(preflight_env, monkeypatch):
    env = preflight_env

    def forbidden(*args, **kwargs):
        raise AssertionError("Preflight must not invoke subprocess/network operations")

    monkeypatch.setattr("subprocess.run", forbidden)

    result = env["preflight"].run(
        env["entry"].notebook_id,
        accelerator="NvidiaTeslaT4",
    )

    assert result.can_run, result.to_dict()
    assert result.account_id == env["account"].id
    assert result.source_mode == SourceMode.LOCAL_WORKSPACE
    assert result.source is not None
    assert len(result.source.source_hash) == 64

    names = {check.name for check in result.checks}
    assert {"account", "active_run", "quota", "source_hash"} <= names
    assert all(check.status in ("pass", "warn", "fail") for check in result.checks)

    # Preflight computes a hash but must not create a source snapshot.
    assert not env["source_manager"].snapshot_root.exists()

    # NotebookManager creates the staging directory during fixture setup.
    # Preflight must leave it empty and must not create a job.
    staging_dir = env["tmp"] / "staging"
    assert staging_dir.is_dir()
    assert list(staging_dir.iterdir()) == []
    assert env["runner"].list_jobs() == []


def test_unregistered_local_notebook_can_be_preflighted(preflight_env):
    result = preflight_env["preflight"].run("run.ipynb")

    assert result.can_run, result.to_dict()
    assert result.notebook_id.startswith("local:")
    assert result.local_path == str(preflight_env["notebook"].resolve())


def test_invalid_account_blocks_preflight(preflight_env):
    env = preflight_env
    env["accounts"].update_account(env["account"].id, status="invalid")

    result = env["preflight"].run(env["entry"].notebook_id)

    assert not result.can_run
    assert any(
        check.name == "account" and check.status == "fail"
        for check in result.blocking
    )


def test_local_notebooks_with_same_basename_have_distinct_preflight_ids(preflight_env):
    env = preflight_env
    first_nested = env["tmp"] / "current" / "dataset-a" / "train.ipynb"
    second_nested = env["tmp"] / "current" / "dataset-b" / "train.ipynb"
    payload = {
        "cells": [{"cell_type": "code", "metadata": {}, "source": ["print('ok')"]}],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for path in (first_nested, second_nested):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    first_entry, _ = env["preflight"].resolve(str(first_nested))
    second_entry, _ = env["preflight"].resolve(str(second_nested))

    assert first_entry.notebook_id == "local:dataset-a/train.ipynb"
    assert second_entry.notebook_id == "local:dataset-b/train.ipynb"
    assert first_entry.notebook_id != second_entry.notebook_id

    env["runner"].save_job(JobRecord(
        id="job_dataset_a_live",
        account_id=env["account"].id,
        username=env["account"].username,
        kernel_slug="train-dataset-a",
        kernel_id=f"{env['account'].username}/train-dataset-a",
        title="train-dataset-a",
        notebook_path=str(first_nested),
        staging_path="",
        notebook_id=first_entry.notebook_id,
        status=JobStatus.RUNNING,
    ))

    # A distinct title/slug gives the second file its own Kaggle kernel target.
    result = env["preflight"].run(
        str(second_nested),
        slug="train-dataset-b",
    )
    active_check = next(check for check in result.checks if check.name == "active_run")
    assert active_check.status == "pass", result.to_dict()
    assert result.existing_run_id is None


def test_active_run_blocks_duplicate_target(preflight_env):
    env = preflight_env
    env["runner"].save_job(JobRecord(
        id="job_live",
        account_id=env["account"].id,
        username="alice",
        kernel_slug="run-run",
        kernel_id="alice/run-run",
        title="run",
        notebook_path=str(env["notebook"]),
        staging_path="",
        notebook_id=env["entry"].notebook_id,
        status=JobStatus.RUNNING,
    ))

    result = env["preflight"].run(env["entry"].notebook_id)

    assert not result.can_run
    assert result.existing_run_id == "job_live"


def test_active_run_for_another_notebook_does_not_block_preflight(preflight_env):
    env = preflight_env
    second_path = env["tmp"] / "current" / "another.ipynb"
    second_path.write_text(
        json.dumps({
            "cells": [{"cell_type": "code", "metadata": {}, "source": ["print('second')"]}],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }),
        encoding="utf-8",
    )
    second_entry = env["registry"].register(
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.LOCAL_WORKSPACE,
        local_path=second_path,
    )
    env["runner"].save_job(JobRecord(
        id="job_first_notebook_live",
        account_id=env["account"].id,
        username=env["account"].username,
        kernel_slug="first-notebook",
        kernel_id=f"{env['account'].username}/first-notebook",
        title="first-notebook",
        notebook_path=str(env["notebook"]),
        staging_path="",
        notebook_id=env["entry"].notebook_id,
        status=JobStatus.RUNNING,
    ))

    result = env["preflight"].run(second_entry.notebook_id)

    active_check = next(check for check in result.checks if check.name == "active_run")
    assert active_check.status == "pass", result.to_dict()
    assert result.existing_run_id is None
    assert result.can_run, result.to_dict()


def test_unknown_job_blocks_preflight(preflight_env):
    env = preflight_env
    env["runner"].save_job(JobRecord(
        id="job_uncertain",
        account_id=env["account"].id,
        username="alice",
        kernel_slug="run-run",
        kernel_id="alice/run-run",
        title="run",
        notebook_path=str(env["notebook"]),
        staging_path="",
        notebook_id=env["entry"].notebook_id,
        status=JobStatus.UNKNOWN,
        status_uncertain=True,
    ))

    result = env["preflight"].run(env["entry"].notebook_id)

    assert not result.can_run
    active = next(c for c in result.checks if c.name == "active_run")
    assert active.status == "fail"
    assert "uncertain" in active.detail


def test_invalid_dataset_reference_blocks(preflight_env):
    result = preflight_env["preflight"].run(
        preflight_env["entry"].notebook_id,
        dataset_sources=["not-a-reference"],
    )

    assert not result.can_run
    assert any(
        check.name == "dataset_references" and check.status == "fail"
        for check in result.blocking
    )


def test_dataset_sources_are_normalized_and_deduplicated(preflight_env):
    env = preflight_env
    env["registry"].update(
        env["entry"].notebook_id,
        dataset="alice/registered-data",
    )
    entry = env["registry"].get(env["entry"].notebook_id)

    refs = normalize_dataset_sources(
        entry,
        ["alice/extra-data", "alice/extra-data", " bob/other "],
    )

    assert refs == [
        "alice/extra-data",
        "bob/other",
        "alice/registered-data",
    ]


def test_remote_member_is_preflightable_but_unverified(preflight_env):
    env = preflight_env
    member = env["registry"].register(
        owner_type=OwnerType.MEMBER,
        source_mode=SourceMode.KAGGLE_REMOTE,
        notebook_url="https://www.kaggle.com/code/bob/demo/versions/2",
        account_id=env["account"].id,
    )

    result = env["preflight"].run(member.notebook_id)

    assert result.can_run, result.to_dict()
    assert result.source_mode == SourceMode.KAGGLE_REMOTE
    assert result.source is not None
    assert result.source.content_verified is False
    assert any(
        c.name == "remote_schema" and c.status == "warn"
        for c in result.warnings
    )
    assert any(
        c.name == "member_access" and c.status == "warn"
        for c in result.warnings
    )


def test_both_sources_require_explicit_selection(preflight_env):
    env = preflight_env
    entry = env["registry"].register(
        owner_type=OwnerType.PERSONAL,
        source_mode=SourceMode.LOCAL_WORKSPACE,
        local_path=env["notebook"],
        notebook_url="https://www.kaggle.com/code/alice/run-run",
    )

    result = env["preflight"].run(entry.notebook_id)

    assert not result.can_run
    assert any(
        c.name == "source_selection" and c.status == "fail"
        for c in result.blocking
    )


def test_pending_confirmation_blocks_preflight(preflight_env):
    env = preflight_env
    env["storage"].save_pending_runs({
        "confirmations": [{
            "confirmation_id": "cfm_in_flight",
            "status": "submitting",
            "notebook_id": env["entry"].notebook_id,
            "kernel_id": "alice/run-run",
        }]
    })

    result = env["preflight"].run(env["entry"].notebook_id)

    assert not result.can_run
    active = next(c for c in result.checks if c.name == "active_run")
    assert active.status == "fail"
    assert "already submitting" in active.detail


def test_missing_account_blocks_preflight(preflight_env):
    result = preflight_env["preflight"].run(
        preflight_env["entry"].notebook_id,
        account_id="account_does_not_exist",
    )

    assert not result.can_run
    assert any(c.name == "account" for c in result.blocking)


def test_invalid_dataset_sources_type_is_rejected(preflight_env):
    entry = preflight_env["entry"]

    with pytest.raises(ValueError):
        normalize_dataset_sources(entry, "alice/dataset")
