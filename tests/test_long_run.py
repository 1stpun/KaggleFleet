from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from kaggle_fleet.long_run import (
    BUNDLE_FILENAME,
    MANIFEST_FILENAME,
    PROTOCOL_NAME,
    LongRunValidationError,
    validate_long_run_output,
    _safe_member_name,
)
from kaggle_fleet.models import RunOptions
from tests.test_phase3 import Phase3Base


def _write_parent_output(
    output_dir: Path,
    *,
    segment: int,
    queue_item_id: str,
    source_sha256: str,
    segment_status: str = "yielded",
    experiment_status: str = "running",
    experiment_id: str = "experiment-001",
    config_hash: str = "a" * 64,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "last_state.pt": b"fake-pytorch-state-for-contract-test",
        "state_meta.json": json.dumps({"round": 12}).encode(),
    }
    bundle_path = output_dir / BUNDLE_FILENAME
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in payloads.items():
            archive.writestr(name, content)
    file_hashes = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in payloads.items()
    }
    manifest = {
        "protocol": PROTOCOL_NAME,
        "schema_version": 1,
        "experiment_id": experiment_id,
        "config_hash": config_hash,
        "source_sha256": source_sha256,
        "queue_item_id": queue_item_id,
        "segment": segment,
        "segment_status": segment_status,
        "experiment_status": experiment_status,
        "checkpoint_bundle": {
            "filename": BUNDLE_FILENAME,
            "sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
            "files": file_hashes,
            "required_files": ["last_state.pt"],
        },
    }
    (output_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")


def test_validate_long_run_output_accepts_yielded_bundle(tmp_path):
    output = tmp_path / "out"
    source_hash = "b" * 64
    _write_parent_output(
        output, segment=1, queue_item_id="q-parent", source_sha256=source_hash
    )
    checked = validate_long_run_output(
        output,
        expected_segment=1,
        expected_queue_item_id="q-parent",
        expected_source_sha256=source_hash,
        parent_started_at="2026-12-06T00:00:00+00:00",
    )
    assert checked.verdict == "yielded"
    assert checked.experiment_id == "experiment-001"


def test_validate_long_run_output_rejects_changed_checkpoint(tmp_path):
    output = tmp_path / "out"
    source_hash = "b" * 64
    _write_parent_output(
        output, segment=1, queue_item_id="q-parent", source_sha256=source_hash
    )
    with (output / BUNDLE_FILENAME).open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(LongRunValidationError, match="bundle SHA-256 mismatch"):
        validate_long_run_output(
            output,
            expected_segment=1,
            expected_queue_item_id="q-parent",
            expected_source_sha256=source_hash,
            parent_started_at="2026-12-06T00:00:00+00:00",
        )


def test_validate_long_run_output_rejects_source_or_segment_mismatch(tmp_path):
    output = tmp_path / "out"
    _write_parent_output(
        output, segment=1, queue_item_id="q-parent", source_sha256="b" * 64
    )
    with pytest.raises(LongRunValidationError, match="segment mismatch"):
        validate_long_run_output(
            output,
            expected_segment=2,
            expected_queue_item_id="q-parent",
            expected_source_sha256="b" * 64,
            parent_started_at="2026-12-06T00:00:00+00:00",
        )
    with pytest.raises(LongRunValidationError, match="source hash changed"):
        validate_long_run_output(
            output,
            expected_segment=1,
            expected_queue_item_id="q-parent",
            expected_source_sha256="c" * 64,
            parent_started_at="2026-12-06T00:00:00+00:00",
        )


def test_checkpoint_bundle_member_paths_reject_normalized_traversal():
    for name in ("../outside", "a/../outside", "a//b", "./state.pt", "/absolute", "a\\b"):
        with pytest.raises(LongRunValidationError):
            _safe_member_name(name)
    assert _safe_member_name("checkpoints/last_state.pt") == "checkpoints/last_state.pt"


class TestLongRunQueue(Phase3Base):
    def test_long_run_requires_safe_queue_contract(self):
        with pytest.raises(ValueError, match="max-chains"):
            self.queue.add(RunOptions(notebook="train.ipynb"), long_run=True)
        with pytest.raises(ValueError, match="hard Kaggle timeout"):
            self.queue.add(
                RunOptions(notebook="train.ipynb"),
                long_run=True,
                max_chains=2,
                max_runtime=39600,
            )
        with pytest.raises(ValueError, match="automatic output downloads"):
            self.queue.add(
                RunOptions(notebook="train.ipynb", auto_download=False),
                long_run=True,
                max_chains=2,
            )

    def test_long_run_pins_one_source_snapshot_and_injects_budget(self):
        item = self.enqueue(account="alice", max_chains=2, long_run=True)
        original = self.nb_dir / "train.ipynb"
        snapshot = Path(item.options["notebook"])
        self.assertNotEqual(snapshot, original)
        self.assertTrue(snapshot.is_file())
        self.assertEqual(item.expected_source_hash, hashlib.sha256(snapshot.read_bytes()).hexdigest())

        event = self.queue.dispatch_ready()[0]
        self.assertEqual(event["event"], "dispatched")
        job = self.runner.get_job(event["job_id"])
        self.assertEqual(job.source_hash, item.expected_source_hash)
        self.assertTrue(job.params["FLEET_LONG_RUN_ENABLED"])
        self.assertEqual(job.params["FLEET_SEGMENT_BUDGET_SECONDS"], 39600)
        self.assertEqual(job.params["FLEET_SOURCE_SHA256"], item.expected_source_hash)
        self.assertEqual(job.params["FLEET_QUEUE_ITEM_ID"], item.id)
        self.assertNotIn("-t", self.kaggle.pushes()[-1])

        successor = self.item(event["next_chunk"])
        self.assertTrue(successor.long_run)
        self.assertEqual(successor.expected_source_hash, item.expected_source_hash)
        self.assertEqual(successor.options["notebook"], item.options["notebook"])

    def test_long_run_parent_manifest_gates_and_passes_identity(self):
        root = self.enqueue(account="alice", max_chains=3, long_run=True)
        first_event = self.queue.dispatch_ready()[0]
        parent = self.runner.get_job(first_event["job_id"])
        self.finish(parent.id)
        output_dir = Path(self.runner.download_outputs(parent.id))
        _write_parent_output(
            output_dir,
            segment=1,
            queue_item_id=root.id,
            source_sha256=root.expected_source_hash,
        )

        second_event = self.queue.dispatch_ready()[0]
        self.assertEqual(second_event["event"], "dispatched")
        child = self.runner.get_job(second_event["job_id"])
        self.assertEqual(child.params["FLEET_CHAIN_INDEX"], 2)
        self.assertEqual(child.params["FLEET_EXPERIMENT_ID"], "experiment-001")
        self.assertEqual(child.params["FLEET_CONFIG_HASH"], "a" * 64)
        self.assertEqual(child.params["FLEET_PARENT_QUEUE_ITEM_ID"], root.id)
        self.assertEqual(child.params["FLEET_PARENT_JOB_ID"], parent.id)
        self.assertEqual(child.params["FLEET_PARENT_KERNEL_ID"], parent.kernel_id)
        self.assertEqual(child.params["FLEET_PARENT_SEGMENT_INDEX"], 1)
        self.assertTrue(self.item(second_event["next_chunk"]).long_run)

    def test_long_run_completed_manifest_stops_remaining_chain(self):
        root = self.enqueue(account="alice", max_chains=3, long_run=True)
        event = self.queue.dispatch_ready()[0]
        parent = self.runner.get_job(event["job_id"])
        self.finish(parent.id)
        output_dir = Path(self.runner.download_outputs(parent.id))
        _write_parent_output(
            output_dir,
            segment=1,
            queue_item_id=root.id,
            source_sha256=root.expected_source_hash,
            segment_status="completed",
            experiment_status="completed",
        )
        stop = self.queue.dispatch_ready()[0]
        self.assertEqual(stop["event"], "chain_finished")
        successor = self.item(event["next_chunk"])
        self.assertEqual(successor.state, "SKIPPED")
        self.assertTrue(successor.chain_stopped)
        self.assertEqual(len(self.kaggle.pushes()), 1)

    def test_long_run_cli_and_api_opt_in(self):
        code, result = self.run_cli([
            "queue", "add", "tune.ipynb", "--account", "alice",
            "--max-chains", "2", "--long-run", "--json",
        ])
        self.assertEqual(code, 0, result)
        cli_item = result["item"]
        self.assertTrue(cli_item["long_run"])
        self.assertEqual(cli_item["max_chains"], 2)
        self.assertTrue(cli_item["expected_source_hash"])

        from kaggle_fleet.server.api_handlers import ApiDispatcher

        api = ApiDispatcher(
            account_manager=self.mgr,
            notebook_manager=self.runner.notebook_manager,
            runner=self.runner,
            storage=self.storage,
        )
        status, body = api.dispatch("POST", "/api/queue", body_data={
            "notebook": "tune.ipynb",
            "account_id": "alice",
            "max_chains": 2,
            "long_run": True,
        })
        self.assertEqual(status, 201, body)
        self.assertTrue(body["item"]["long_run"])
        self.assertTrue(body["item"]["expected_source_hash"])


def test_long_run_budget_is_accelerator_aware_and_not_a_hard_timeout():
    from kaggle_fleet.scheduler import (
        LONG_RUN_CPU_GPU_BUDGET_SECONDS,
        LONG_RUN_TPU_BUDGET_SECONDS,
        long_run_budget_seconds,
    )

    assert LONG_RUN_CPU_GPU_BUDGET_SECONDS == 11 * 60 * 60
    assert LONG_RUN_TPU_BUDGET_SECONDS == 8 * 60 * 60
    assert long_run_budget_seconds(RunOptions(notebook="train.ipynb")) == 11 * 60 * 60
    assert long_run_budget_seconds(
        RunOptions(notebook="train.ipynb", enable_gpu=False, accelerator="None")
    ) == 11 * 60 * 60
    assert long_run_budget_seconds(
        RunOptions(notebook="train.ipynb", accelerator="TPUVMV3-8")
    ) == 8 * 60 * 60


def test_long_run_manifest_rejects_stale_output_and_failed_experiment(tmp_path):
    output = tmp_path / "stale"
    source_hash = "b" * 64
    _write_parent_output(
        output, segment=1, queue_item_id="q-parent", source_sha256=source_hash
    )
    with pytest.raises(LongRunValidationError, match="older than the current Kaggle run"):
        validate_long_run_output(
            output,
            expected_segment=1,
            expected_queue_item_id="q-parent",
            expected_source_sha256=source_hash,
            parent_started_at="2099-01-01T00:00:00+00:00",
        )

    failed = tmp_path / "failed"
    _write_parent_output(
        failed,
        segment=1,
        queue_item_id="q-parent",
        source_sha256=source_hash,
        segment_status="failed",
        experiment_status="failed",
    )
    with pytest.raises(LongRunValidationError, match="marked the experiment as failed"):
        validate_long_run_output(
            failed,
            expected_segment=1,
            expected_queue_item_id="q-parent",
            expected_source_sha256=source_hash,
            parent_started_at="2026-12-06T00:00:00+00:00",
        )


def test_e10_reference_notebook_contains_long_run_contract_and_valid_python():
    import ast

    template = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "long_run"
        / "E10_CSDB_CIFAR10_LongRun_Template.ipynb"
    )
    notebook = json.loads(template.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    source = "\n".join("".join(cell.get("source", [])) for cell in code_cells)
    assert "_KFLEET_SEGMENT_START_MONOTONIC" in source
    assert "_fleet_restore_parent_checkpoint" in source
    assert "kagglefleet_longrun_manifest.json" in source
    assert "kagglefleet_checkpoint.zip" in source
    assert "_KFLEET_DATA_IDENTITY" in source
    assert '"torch_cuda"' in source
    assert "try_resume()" in source

    for index, cell in enumerate(code_cells):
        cell_source = "".join(cell.get("source", []))
        python_source = "\n".join(
            line for line in cell_source.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        )
        ast.parse(python_source, filename=f"E10 template cell {index}")


class TestLongRunSegmentLimit(Phase3Base):
    def test_final_yielded_segment_fails_closed_instead_of_ending_as_success(self):
        root = self.enqueue(account="alice", max_chains=2, long_run=True)
        first_event = self.queue.dispatch_ready()[0]
        first_job = self.runner.get_job(first_event["job_id"])
        self.finish(first_job.id)
        first_output = Path(self.runner.download_outputs(first_job.id))
        _write_parent_output(
            first_output,
            segment=1,
            queue_item_id=root.id,
            source_sha256=root.expected_source_hash,
        )

        second_event = self.queue.dispatch_ready()[0]
        self.assertEqual(second_event["event"], "dispatched")
        second_item = self.item(second_event["item_id"])
        second_job = self.runner.get_job(second_event["job_id"])
        sentinel_id = second_event["next_chunk"]
        self.assertIsNotNone(sentinel_id)
        sentinel = self.item(sentinel_id)
        self.assertEqual(sentinel.chain_index, 3)
        self.assertEqual(sentinel.max_chains, 2)
        self.assertTrue(sentinel.long_run_guard)
        public_sentinel = self.queue.public(sentinel)
        self.assertEqual(public_sentinel["notebook"], "Long-Run limit guard")
        with self.assertRaisesRegex(ValueError, "cannot be cancelled individually"):
            self.queue.cancel(sentinel.id)
        with self.assertRaisesRegex(ValueError, "cannot be reordered"):
            self.queue.set_priority(sentinel.id, 10)

        self.finish(second_job.id)
        second_output = Path(self.runner.download_outputs(second_job.id))
        _write_parent_output(
            second_output,
            segment=2,
            queue_item_id=second_item.id,
            source_sha256=root.expected_source_hash,
        )
        result = self.queue.dispatch_ready()
        self.assertEqual(result[0]["event"], "failed")
        exhausted = self.item(sentinel_id)
        self.assertEqual(exhausted.state, "FAILED")
        self.assertIn("limit of 2 segments has been reached", exhausted.last_error)
        self.assertEqual(len(self.kaggle.pushes()), 2)

    def test_final_completed_segment_skips_internal_sentinel(self):
        root = self.enqueue(account="alice", max_chains=2, long_run=True)
        first_event = self.queue.dispatch_ready()[0]
        first_job = self.runner.get_job(first_event["job_id"])
        self.finish(first_job.id)
        first_output = Path(self.runner.download_outputs(first_job.id))
        _write_parent_output(
            first_output,
            segment=1,
            queue_item_id=root.id,
            source_sha256=root.expected_source_hash,
        )
        second_event = self.queue.dispatch_ready()[0]
        second_item = self.item(second_event["item_id"])
        second_job = self.runner.get_job(second_event["job_id"])
        sentinel_id = second_event["next_chunk"]

        self.finish(second_job.id)
        second_output = Path(self.runner.download_outputs(second_job.id))
        _write_parent_output(
            second_output,
            segment=2,
            queue_item_id=second_item.id,
            source_sha256=root.expected_source_hash,
            segment_status="completed",
            experiment_status="completed",
        )
        result = self.queue.dispatch_ready()
        self.assertEqual(result[0]["event"], "chain_finished")
        sentinel = self.item(sentinel_id)
        self.assertEqual(sentinel.state, "SKIPPED")
        self.assertTrue(sentinel.chain_stopped)
        self.assertEqual(len(self.kaggle.pushes()), 2)
