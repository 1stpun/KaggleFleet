"""
Roadmap phase 3: parameterized runs and sweeps, auto-resume chaining,
dataset sync with the cross-account output bridge, and declarative
pipelines. `subprocess.run` is replaced by an in-memory fake Kaggle CLI.
"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from kaggle_fleet import cli
from kaggle_fleet.datasets import DatasetManager, default_title, parse_dataset_ref, slug_for_dir
from kaggle_fleet.kaggle_runner import PreflightError
from kaggle_fleet.models import JobStatus, QueueState, RunOptions
from kaggle_fleet.notebook_manager import (
    INJECTED_TAG,
    inject_parameters,
    parse_param,
    validate_params,
)
from kaggle_fleet.pipelines import PipelineError, PipelineManager, load_definition, topological_order
from kaggle_fleet.scheduler import bridge_dataset_slug, chain_params, validate_stop_file
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.sweeps import expand_grid, parse_grid, plan_sweep, sweep_slugs

from tests.test_phase1 import code_cell, notebook
from tests.test_phase2 import FakeKaggle, Phase2Base


class FakeKaggleWithDatasets(FakeKaggle):
    """FakeKaggle plus `kaggle datasets status|create|version`."""

    def __init__(self) -> None:
        super().__init__()
        self.datasets: dict[str, list[dict]] = {}     # ref -> uploads
        self.dataset_fail = False

    def __call__(self, cmd, *a, **kw):
        args = list(cmd[1:])
        if args[:1] != ["datasets"]:
            return super().__call__(cmd, *a, **kw)
        self.calls.append(args)
        if args[1] == "status":
            if args[2] in self.datasets:
                return MagicMock(returncode=0, stdout="ready", stderr="")
            return MagicMock(returncode=1, stdout="", stderr="404 Client Error: Not Found")
        if args[1] in ("create", "version"):
            if self.dataset_fail:
                return MagicMock(returncode=0, stdout="Dataset creation error: boom", stderr="")
            folder = Path(args[args.index("-p") + 1])
            meta = json.loads((folder / "dataset-metadata.json").read_text())
            entries = {p.name: p.is_symlink() for p in folder.iterdir()
                       if p.name != "dataset-metadata.json"}
            self.datasets.setdefault(meta["id"], []).append(
                {"action": args[1], "meta": meta, "entries": entries})
            return MagicMock(returncode=0, stdout="Your private Dataset is being created.", stderr="")
        return MagicMock(returncode=0, stdout="", stderr="")


class Phase3Base(Phase2Base):
    def setUp(self):
        super().setUp()
        fake = FakeKaggleWithDatasets()
        patcher = patch("subprocess.run", side_effect=fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.kaggle = fake
        nb = notebook([code_cell("lr = 0.1"), code_cell("print(lr)")])
        nb["cells"][0]["metadata"]["tags"] = ["parameters"]
        self.write_nb("tune.ipynb", nb)

    def staged_nb(self, job) -> dict:
        path = Path(job.staging_path) / Path(job.notebook_path).name
        return json.loads(path.read_text())

    def finish(self, job_id, status="complete"):
        job = self.runner.get_job(job_id)
        self.kaggle.status[job.kernel_id] = status
        self.runner.check_status(job_id)

    def run_cli(self, argv):
        buf = io.StringIO()
        with patch.object(cli, "StorageEngine", return_value=self.storage), \
                patch.object(cli, "AccountManager", return_value=self.mgr), \
                patch.object(cli, "NotebookManager", return_value=self.runner.notebook_manager), \
                patch.object(cli, "KaggleRunner", return_value=self.runner), \
                redirect_stdout(buf):
            code = cli.main(argv)
        return code, json.loads(buf.getvalue()) if buf.getvalue().strip().startswith("{") else buf.getvalue()


# ---------------------------------------------------------------------------
# #8 parameters and sweeps
# ---------------------------------------------------------------------------

class TestParams(Phase3Base):
    def test_parse_param_values(self):
        self.assertEqual(parse_param("lr=1e-4"), ("lr", 0.0001))
        self.assertEqual(parse_param("name=resnet"), ("name", "resnet"))
        self.assertEqual(parse_param("flag=true"), ("flag", True))
        self.assertEqual(parse_param("dims=[1, 2]"), ("dims", [1, 2]))
        self.assertEqual(parse_param("x=nan"), ("x", "nan"))
        for bad in ("noequals", "1x=2", "class=1", "__x=1", "a b=1"):
            with self.assertRaises(ValueError):
                parse_param(bad)
        with self.assertRaises(ValueError):
            validate_params({"x": float("inf")})

    def test_injected_after_parameters_cell(self):
        nb = json.loads((self.nb_dir / "tune.ipynb").read_text())
        out = inject_parameters(nb, {"lr": 0.001, "name": "a'b"})
        self.assertEqual(len(out["cells"]), 3)
        cell = out["cells"][1]
        self.assertIn(INJECTED_TAG, cell["metadata"]["tags"])
        src = "".join(cell["source"])
        ns: dict = {}
        exec(src, ns)                                      # valid Python with the right values
        self.assertEqual((ns["lr"], ns["name"]), (0.001, "a'b"))
        self.assertEqual(ns["FLEET_PARAMS"], {"lr": 0.001, "name": "a'b"})
        again = inject_parameters(out, {"lr": 0.5})       # re-injecting replaces, not stacks
        self.assertEqual(sum(INJECTED_TAG in c["metadata"].get("tags", []) for c in again["cells"]), 1)
        self.assertEqual(len(nb["cells"]), 2)              # input untouched

    def test_injected_first_without_parameters_cell_and_ids(self):
        nb = notebook([code_cell("print(1)")])
        nb["nbformat_minor"] = 5
        out = inject_parameters(nb, {"a": 1})
        self.assertIn(INJECTED_TAG, out["cells"][0]["metadata"]["tags"])
        self.assertIn("id", out["cells"][0])

    def test_push_stages_params_and_records_them(self):
        job = self.runner.submit_job(RunOptions(notebook="tune.ipynb", params={"lr": 0.01}))
        self.assertEqual(job.params, {"lr": 0.01})
        staged = self.staged_nb(job)
        self.assertIn("lr = 0.01", "".join(staged["cells"][1]["source"]))
        source = json.loads((self.nb_dir / "tune.ipynb").read_text())
        self.assertEqual(len(source["cells"]), 2)          # user's file unchanged

    def test_bad_params_block_preflight_even_with_force(self):
        with self.assertRaises(PreflightError) as ctx:
            self.runner.submit_job(RunOptions(notebook="tune.ipynb", params={"not ok": 1}, force=True))
        self.assertEqual(ctx.exception.checks[0]["code"], "params_invalid")

    def test_cli_param_flag(self):
        code, out = self.run_cli(["run", "push", "tune.ipynb", "--param", "lr=0.2",
                                  "--param", "tag=x", "--json"])
        self.assertEqual(code, 0, out)
        self.assertEqual(out["job"]["params"], {"lr": 0.2, "tag": "x"})
        code, out = self.run_cli(["run", "push", "tune.ipynb", "--param", "bad", "--json"])
        self.assertEqual(code, 1)
        self.assertIn("KEY=VALUE", out["error"])
        self.assertEqual(len(self.kaggle.pushes()), 1)


class TestSweeps(Phase3Base):
    def test_grid_parsing_and_expansion(self):
        grid = parse_grid(["lr=1e-4,3e-4", "seed=1,2", "dims=[[64,64],[128]]"])
        self.assertEqual(grid["lr"], [0.0001, 0.0003])
        self.assertEqual(grid["dims"], [[64, 64], [128]])
        combos = expand_grid(grid)
        self.assertEqual(len(combos), 8)
        self.assertEqual(combos[0], {"lr": 0.0001, "seed": 1, "dims": [64, 64]})
        for bad in ([], ["lr"], ["lr="], ["lr=1", "lr=2"], ["bad name=1"]):
            with self.assertRaises(ValueError):
                parse_grid(bad)

    def test_slugs_unique_readable_or_hashed(self):
        slugs = sweep_slugs("train", [{"lr": 0.001, "seed": 1}, {"lr": 0.001, "seed": 2}])
        self.assertEqual(slugs, ["train-lr-0-001-seed-1", "train-lr-0-001-seed-2"])
        clash = sweep_slugs("t", [{"x": "a b"}, {"x": "a-b"}])        # same readable slug
        self.assertEqual(len(set(clash)), 2)
        self.assertTrue(all(s.startswith("t-0") for s in clash))
        long = sweep_slugs("a" * 60, [{"x": 1}, {"x": 2}])
        self.assertTrue(all(len(s) <= 60 for s in long))
        self.assertEqual(len(set(long)), 2)

    def test_plan_and_dispatch(self):
        group, items = plan_sweep(self.queue, RunOptions(notebook="tune.ipynb", account_id="auto",
                                                         params={"epochs": 3}),
                                  parse_grid(["lr=0.1,0.2"]))
        self.assertEqual(self.queue.list(), [])            # planning saves nothing
        self.queue.add_many(items)
        self.assertEqual({i.group for i in self.queue.list()}, {group})
        events = self.queue.dispatch_ready()
        self.assertEqual([e["event"] for e in events], ["dispatched", "dispatched"])
        jobs = [self.runner.get_job(e["job_id"]) for e in events]
        self.assertEqual(sorted(j.kernel_slug for j in jobs), ["tune-lr-0-1", "tune-lr-0-2"])
        self.assertEqual({j.title for j in jobs}, {j.kernel_slug for j in jobs})
        self.assertEqual(sorted(j.params["lr"] for j in jobs), [0.1, 0.2])
        self.assertTrue(all(j.params["epochs"] == 3 for j in jobs))

    def test_max_runs_guard(self):
        with self.assertRaises(ValueError):
            plan_sweep(self.queue, RunOptions(notebook="tune.ipynb"), parse_grid(["a=1,2,3", "b=1,2"]),
                       max_runs=5)

    def test_cli_sweep(self):
        code, out = self.run_cli(["run", "sweep", "tune.ipynb", "--grid", "lr=0.1,0.2,0.3",
                                  "--account", "auto", "--dry-run", "--json"])
        self.assertEqual(code, 0, out)
        self.assertEqual(out["count"], 3)
        self.assertEqual(self.queue.list(), [])
        code, out = self.run_cli(["run", "sweep", "tune.ipynb", "--grid", "lr=0.1,0.2", "--json"])
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.queue.group_items(out["sweep_id"])), 2)
        self.assertEqual(self.kaggle.pushes(), [])         # queued, not pushed
        code, out = self.run_cli(["run", "sweep", "tune.ipynb", "--grid", "a=1,2,3",
                                  "--max-runs", "2", "--json"])
        self.assertEqual(code, 1)
        self.assertIn("--max-runs", out["error"])


# ---------------------------------------------------------------------------
# #7 chaining
# ---------------------------------------------------------------------------

class TestChaining(Phase3Base):
    def test_helpers(self):
        self.assertEqual(validate_stop_file(" DONE "), "DONE")
        self.assertIsNone(validate_stop_file(""))
        for bad in ("/etc/x", "../x", "a/../../b"):
            with self.assertRaises(ValueError):
                validate_stop_file(bad)
        self.assertEqual(chain_params({"lr": 1}, 1, 1, "s"), {"lr": 1})
        p = chain_params({"lr": 1, "FLEET_CHAIN_INDEX": 9}, 2, 3, "s")
        self.assertEqual(p, {"lr": 1, "FLEET_CHAIN_INDEX": 2, "FLEET_MAX_CHAINS": 3,
                             "FLEET_RESUME_DIR": "/kaggle/input/s"})

    def test_add_validation(self):
        with self.assertRaises(ValueError):
            self.enqueue(max_chains=0)
        with self.assertRaises(ValueError):
            self.enqueue(max_chains=21)
        with self.assertRaises(ValueError):
            self.enqueue(chain_stop_file="DONE")                    # needs max_chains > 1
        with self.assertRaises(ValueError):
            self.queue.add(RunOptions(notebook="train.ipynb", auto_download=False),
                           max_chains=2, chain_stop_file="DONE")
        with self.assertRaises(ValueError):
            self.queue.add(RunOptions(notebook="train.ipynb", params={"FLEET_CHAIN_INDEX": 1}))

    def test_chain_runs_on_same_account_and_slug(self):
        head = self.enqueue(account="auto", max_chains=3, max_runtime=39600)
        ev = self.queue.dispatch_ready()[0]
        self.assertEqual(ev["event"], "dispatched")
        job1 = self.runner.get_job(ev["job_id"])
        self.assertEqual(job1.chain_index, 1)
        self.assertEqual(job1.params["FLEET_CHAIN_INDEX"], 1)
        self.assertIsNone(job1.params["FLEET_RESUME_DIR"])
        self.assertNotIn(job1.kernel_id, job1.kernel_sources)       # chunk 1 has nothing to resume
        second = self.item(ev["next_chunk"])
        self.assertEqual((second.chain_parent, second.chain_index, second.depends_on),
                         (head.id, 2, [head.id]))
        self.assertEqual(second.options["account_id"], job1.account_id)
        self.assertEqual(second.max_runtime, 39600)

        self.assertEqual(self.queue.dispatch_ready(), [])            # chunk 1 still running
        self.assertIn("waiting for", self.item(second.id).last_error)
        self.finish(job1.id)
        ev2 = self.queue.dispatch_ready()[0]
        job2 = self.runner.get_job(ev2["job_id"])
        self.assertEqual((job2.kernel_id, job2.chain_index), (job1.kernel_id, 2))
        self.assertIn(job1.kernel_id, job2.kernel_sources)
        self.assertEqual(job2.params["FLEET_RESUME_DIR"], f"/kaggle/input/{job1.kernel_slug}")
        push = self.kaggle.pushes()[-1]
        self.assertEqual(push[push.index("-t") + 1], "39600")
        third = self.item(ev2["next_chunk"])
        self.finish(job2.id)
        ev3 = self.queue.dispatch_ready()[0]
        self.assertEqual(ev3["event"], "dispatched")
        self.assertNotIn("next_chunk", ev3)                         # last chunk
        self.assertEqual(self.runner.get_job(ev3["job_id"]).chain_index, 3)
        self.assertEqual(self.item(third.id).state, QueueState.DISPATCHED)

    def test_dependency_waits_for_end_of_chain(self):
        head = self.enqueue(account="alice", max_chains=2)
        after = self.enqueue("prepare.ipynb", account="alice", depends_on=[head.id])
        ev = self.queue.dispatch_ready()
        job1 = ev[0]["job_id"]
        self.finish(job1)
        events = self.queue.dispatch_ready()               # chunk 2 goes, the dependent waits
        self.assertEqual([e["item_id"] for e in events if e["event"] == "dispatched"],
                         [ev[0]["next_chunk"]])
        self.assertEqual(self.item(after.id).state, QueueState.PENDING)
        self.finish(events[0]["job_id"])
        events = self.queue.dispatch_ready()
        self.assertEqual([e["item_id"] for e in events], [after.id])

    def test_failed_chunk_skips_rest(self):
        self.enqueue(account="alice", max_chains=3)
        ev = self.queue.dispatch_ready()[0]
        self.finish(ev["job_id"], "error")
        events = self.queue.dispatch_ready()
        self.assertEqual(events[0]["event"], "skipped")
        self.assertEqual(self.item(ev["next_chunk"]).state, QueueState.SKIPPED)

    def test_stop_file_ends_chain_early(self):
        head = self.enqueue(account="alice", max_chains=3, chain_stop_file="DONE")
        after = self.enqueue("prepare.ipynb", account="alice", depends_on=[head.id])
        ev = self.queue.dispatch_ready()[0]
        self.finish(ev["job_id"])
        self.assertEqual(self.queue.dispatch_ready(), [])            # waits for the download
        self.assertIn("download", self.item(ev["next_chunk"]).last_error)
        out = self.runner.download_outputs(ev["job_id"])
        Path(out, "DONE").write_text("")
        events = self.queue.dispatch_ready()
        self.assertEqual(events[0]["event"], "chain_finished")
        nxt = self.item(ev["next_chunk"])
        self.assertEqual((nxt.state, nxt.chain_stopped), (QueueState.SKIPPED, True))
        if len(events) == 1:                              # the dependent goes on the next tick
            events += self.queue.dispatch_ready()
        self.assertEqual((events[1]["item_id"], events[1]["event"]), (after.id, "dispatched"))
        self.assertEqual(self.events("ERROR"), [])                  # an early finish isn't an error

    def test_stop_file_absent_continues(self):
        self.enqueue(account="alice", max_chains=2, chain_stop_file="DONE")
        ev = self.queue.dispatch_ready()[0]
        self.finish(ev["job_id"])
        self.runner.download_outputs(ev["job_id"])
        self.assertEqual(self.queue.dispatch_ready()[0]["event"], "dispatched")

    def test_recover_queues_missing_successor(self):
        head = self.enqueue(account="alice", max_chains=2)
        ev = self.queue.dispatch_ready()[0]
        with self.storage.transaction():                   # simulate a crash before chunk 2 was queued
            doc = self.storage.load_queue()
            doc["items"] = [i for i in doc["items"] if i["id"] != ev["next_chunk"]]
            self.storage.save_queue(doc)
        self.queue.recover()
        succ = [i for i in self.queue.list() if i.chain_parent == head.id]
        self.assertEqual(len(succ), 1)
        self.queue.recover()
        self.assertEqual(len([i for i in self.queue.list() if i.chain_parent == head.id]), 1)

    def test_cli_run_push_max_chains(self):
        code, out = self.run_cli(["run", "push", "train.ipynb", "--account", "bob", "--max-chains", "2",
                                  "--max-runtime", "39600", "--json"])
        self.assertEqual(code, 0, out)
        self.assertEqual(out["job"]["chain_index"], 1)
        nxt = self.item(out["next_chunk"])
        self.assertEqual((nxt.chain_parent, nxt.depends_on), (out["job"]["id"], [out["job"]["id"]]))
        self.assertEqual(nxt.options["account_id"], self.bob.id)
        self.assertTrue(any("worker" in n for n in out["notes"]))
        self.assertEqual(len(self.kaggle.pushes()), 1)
        self.finish(out["job"]["id"])
        ev = self.queue.dispatch_ready()[0]
        self.assertEqual(self.runner.get_job(ev["job_id"]).chain_index, 2)
        code, out = self.run_cli(["run", "push", "train.ipynb", "--stop-file", "DONE", "--json"])
        self.assertEqual(code, 1)

    def test_clear_keeps_items_that_open_items_need(self):
        head = self.enqueue(account="alice", max_chains=2)
        ev = self.queue.dispatch_ready()[0]
        result = self.queue.clear()
        self.assertEqual(result["removed"], 0)
        self.assertIsNotNone(self.item(head.id))
        self.finish(ev["job_id"])
        self.queue.dispatch_ready()
        self.assertEqual(self.queue.clear()["removed"], 2)


# ---------------------------------------------------------------------------
# #9 datasets and the output bridge
# ---------------------------------------------------------------------------

class TestDatasets(Phase3Base):
    def setUp(self):
        super().setUp()
        self.data = self.tmp / "my_data"
        (self.data / "sub").mkdir(parents=True)
        (self.data / "a.csv").write_text("x\n1\n")
        (self.data / "sub" / "b.txt").write_text("b")
        (self.data / ".git").mkdir()
        self.ds = DatasetManager(self.runner, sleep=lambda s: None)

    def test_helpers(self):
        self.assertEqual(parse_dataset_ref("alice/my-data"), ("alice", "my-data"))
        for bad in ("nodash", "alice/", "alice/UP", "alice/a", "a/b/c"):
            with self.assertRaises(ValueError):
                parse_dataset_ref(bad)
        self.assertEqual(slug_for_dir(self.data), "kfleet-my-data")
        self.assertEqual(default_title("ab"), "Ab Dataset")

    def test_create_then_version(self):
        res = self.ds.sync(self.data, "alice/kfleet-my-data", self.alice)
        self.assertTrue(res["created"])
        self.assertEqual(res["status"], "ready")
        up = self.kaggle.datasets["alice/kfleet-my-data"][0]
        self.assertEqual(up["action"], "create")
        self.assertEqual(up["entries"], {"a.csv": True, "sub": True})   # symlinks, no hidden files
        self.assertEqual(up["meta"]["licenses"], [{"name": "unknown"}])
        self.assertFalse((self.data / "dataset-metadata.json").exists())  # user's folder untouched
        res = self.ds.sync(self.data, "alice/kfleet-my-data", self.alice, message="v2")
        self.assertFalse(res["created"])
        self.assertEqual(self.kaggle.datasets["alice/kfleet-my-data"][1]["action"], "version")
        self.assertEqual(list((self.runner.notebook_manager.staging_dir / "datasets").iterdir()), [])
        cmd = [c for c in self.kaggle.calls if c[:2] == ["datasets", "version"]][0]
        self.assertEqual(cmd[cmd.index("-r") + 1], "zip")

    def test_errors(self):
        with self.assertRaises(ValueError):
            self.ds.sync(self.data, "bob/x-data", self.alice)        # owner mismatch
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            self.ds.sync(empty, "alice/empty-data", self.alice)
        self.kaggle.dataset_fail = True
        with self.assertRaises(RuntimeError):
            self.ds.sync(self.data, "alice/my-data", self.alice)

    def test_cli_sync_and_status(self):
        code, out = self.run_cli(["dataset", "sync", str(self.data), "--account", "bob", "--json"])
        self.assertEqual(code, 0, out)
        self.assertEqual(out["dataset"]["ref"], "bob/kfleet-my-data")
        code, out = self.run_cli(["dataset", "status", "bob/kfleet-my-data", "--json"])
        self.assertEqual((code, out["status"]), (0, "ready"))
        code, out = self.run_cli(["dataset", "sync", str(self.data), "--slug", "mallory/x-data", "--json"])
        self.assertEqual(code, 1)

    def test_run_push_local_data(self):
        code, out = self.run_cli(["run", "push", "train.ipynb", "--account", "auto",
                                  "--local-data", str(self.data), "--json"])
        self.assertEqual(code, 0, out)
        job = out["job"]
        ref = f"{job['username']}/kfleet-my-data"
        self.assertIn(ref, job["dataset_sources"])
        self.assertTrue(job["auto_routed"])
        self.assertEqual(out["datasets"][0]["ref"], ref)
        meta = json.loads((Path(job["staging_path"]) / "kernel-metadata.json").read_text())
        self.assertIn(ref, meta["dataset_sources"])

    def test_local_data_not_uploaded_when_preflight_fails(self):
        code, _ = self.run_cli(["run", "push", "empty.ipynb", "--local-data", str(self.data), "--json"])
        self.assertEqual(code, 1)
        self.assertEqual(self.kaggle.datasets, {})


class TestBridge(Phase3Base):
    def _done_dep(self, account="alice"):
        dep = self.enqueue("prepare.ipynb", account=account)
        job_id = self.queue.dispatch_ready()[0]["job_id"]
        self.finish(job_id)
        return dep, self.runner.get_job(job_id)

    def test_without_bridge_cross_account_fails(self):
        dep, _ = self._done_dep()
        item = self.enqueue(account="bob", depends_on=[dep.id], attach_outputs=True)
        self.assertEqual(self.queue.dispatch_ready()[0]["event"], "failed")
        self.assertIn("--bridge", self.item(item.id).last_error)

    def test_bridge_uploads_outputs_as_dataset_of_runner_account(self):
        dep, job = self._done_dep()
        item = self.enqueue(account="bob", depends_on=[dep.id], bridge_outputs=True)
        self.assertTrue(item.attach_outputs)
        ev = self.queue.dispatch_ready()[0]
        self.assertEqual((ev["event"], ev["username"]), ("dispatched", "bob"))
        pushed = self.runner.get_job(ev["job_id"])
        ref = f"bob/{bridge_dataset_slug(job)}"
        self.assertEqual(ref, "bob/kfleet-alice-prepare")
        self.assertIn(ref, pushed.dataset_sources)
        self.assertNotIn(job.kernel_id, pushed.kernel_sources)      # cross-account outputs are bridged as datasets
        self.assertEqual(self.runner.get_job(job.id).status, JobStatus.DOWNLOADED)
        self.assertEqual(self.kaggle.datasets[ref][0]["entries"], {"out.txt": True})

    def test_bridge_with_auto_prefers_dependency_account(self):
        dep, job = self._done_dep()
        self.enqueue(account="auto", depends_on=[dep.id], bridge_outputs=True)
        ev = self.queue.dispatch_ready()[0]
        pushed = self.runner.get_job(ev["job_id"])
        self.assertEqual(pushed.username, "alice")
        self.assertIn(job.kernel_id, pushed.kernel_sources)
        self.assertEqual(self.kaggle.datasets, {})                  # no upload needed

    def test_bridge_with_auto_uses_other_account_when_busy(self):
        dep, job = self._done_dep()
        self.add_job(self.alice, slug="busy1")
        self.add_job(self.alice, slug="busy2")
        self.enqueue(account="auto", depends_on=[dep.id], bridge_outputs=True)
        ev = self.queue.dispatch_ready()[0]
        self.assertEqual(ev["username"], "bob")
        self.assertIn("bob/kfleet-alice-prepare", self.runner.get_job(ev["job_id"]).dataset_sources)

    def test_bridge_failure_retries_without_pushing(self):
        dep, _ = self._done_dep()
        item = self.enqueue(account="bob", depends_on=[dep.id], bridge_outputs=True)
        self.kaggle.dataset_fail = True
        pushes = len(self.kaggle.pushes())
        ev = self.queue.dispatch_ready()[0]
        self.assertEqual(ev["event"], "retry")
        after = self.item(item.id)
        self.assertEqual((after.state, after.attempts), (QueueState.PENDING, 1))
        self.assertIsNotNone(after.next_attempt_at)
        self.assertEqual(len(self.kaggle.pushes()), pushes)

    def test_cli_queue_add_bridge(self):
        dep, _ = self._done_dep()
        code, out = self.run_cli(["queue", "add", "train.ipynb", "--after", dep.id, "--bridge",
                                  "--account", "bob", "--json"])
        self.assertEqual(code, 0, out)
        self.assertTrue(out["item"]["bridge_outputs"])
        self.assertTrue(out["item"]["attach_outputs"])


# ---------------------------------------------------------------------------
# #10 pipelines
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "notebooks"


def research_pipeline() -> dict:
    return {
        "name": "paper-v1",
        "defaults": {"account": "auto"},
        "stages": [
            {"id": "prep", "notebook": "00_data_prep.ipynb", "accelerator": "None"},
            {"id": "features", "notebook": "01_extract_features.ipynb", "after": "prep"},
            {"id": "train_closed", "notebook": "02_train_closed_end.ipynb", "after": ["features"],
             "params": {"epochs": 2}, "max_chains": 2, "max_runtime": 39600},
            {"id": "train_open", "notebook": "03_train_open_end.ipynb", "after": ["features"]},
            {"id": "evaluate", "notebook": "04_evaluate.ipynb",
             "after": ["train_closed", "train_open"]},
            {"id": "report", "notebook": "05_results_report.ipynb", "after": ["evaluate"],
             "accelerator": "None", "attach_outputs": False},
        ],
    }


class TestPipelines(Phase3Base):
    def setUp(self):
        super().setUp()
        self.pm = PipelineManager(self.runner)
        self.file = self.tmp / "fleet.json"
        self.file.write_text(json.dumps(research_pipeline()))
        for nb in FIXTURES.glob("*.ipynb"):           # notebooks next to the pipeline file
            (self.tmp / nb.name).write_bytes(nb.read_bytes())

    def test_topological_order_and_cycles(self):
        self.assertEqual(topological_order({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}),
                         ["a", "b", "c", "d"])
        with self.assertRaises(PipelineError):
            topological_order({"a": ["b"], "b": ["a"]})

    def test_validate_fixture_pipeline(self):
        result = self.pm.validate(load_definition(self.file), self.tmp)
        self.assertEqual([s["stage"] for s in result["stages"]],
                         ["prep", "features", "train_closed", "train_open", "evaluate", "report"])
        rows = {s["stage"]: s for s in result["stages"]}
        self.assertTrue(rows["features"]["attach_outputs"])
        self.assertFalse(rows["features"]["bridge_outputs"])         # auto: follow the deps' account
        self.assertFalse(rows["report"]["attach_outputs"])
        self.assertEqual(rows["prep"]["accelerator"], "None")
        self.assertEqual(rows["train_closed"]["max_chains"], 2)
        self.assertEqual(self.queue.list(), [])

    def test_validation_reports_every_problem(self):
        bad = {"name": "x", "extra": 1, "stages": [
            {"id": "a", "notebook": "00_data_prep.ipynb", "after": ["zzz"], "colour": "red"},
            {"id": "a", "notebook": "00_data_prep.ipynb"},
            {"id": "bad id!", "notebook": "x.ipynb"},
        ]}
        with self.assertRaises(PipelineError) as ctx:
            self.pm.validate(bad, self.tmp)
        text = " ".join(ctx.exception.errors)
        for fragment in ("top-level", "unknown stages zzz", "duplicate", "colour", "'id' must"):
            self.assertIn(fragment, text)
        with self.assertRaises(PipelineError) as ctx:
            self.pm.validate({"stages": [{"id": "a", "notebook": "missing.ipynb"},
                                         {"id": "b", "notebook": "00_data_prep.ipynb",
                                          "accelerator": "H100"}]}, self.tmp)
        self.assertEqual(len(ctx.exception.errors), 2)
        with self.assertRaises(PipelineError):
            self.pm.validate({"stages": [{"id": "a", "notebook": "00_data_prep.ipynb", "after": "b"},
                                         {"id": "b", "notebook": "00_data_prep.ipynb", "after": "a"}]})

    def test_run_wires_dependencies_and_finishes(self):
        record = self.pm.run(load_definition(self.file), self.tmp, source=str(self.file))
        items = {i.stage: i for i in self.queue.group_items(record["id"])}
        self.assertEqual(set(items), set(record["stages"]))
        self.assertEqual(items["evaluate"].depends_on,
                         [items["train_closed"].id, items["train_open"].id])
        self.assertEqual(self.pm.status(record)["state"], "RUNNING")

        for _ in range(12):                               # drive the pipeline to the end
            for ev in self.queue.dispatch_ready():
                if ev.get("job_id") and ev["event"] == "dispatched":
                    self.finish(ev["job_id"])
            self.pm.check_finished()
            if self.pm.get(record["id"]).get("finished_at"):
                break
        done = self.pm.get(record["id"])
        self.assertEqual(done["state"], "COMPLETE")
        chunks = [i for i in self.queue.group_items(record["id"]) if i.stage == "train_closed"]
        self.assertEqual(len(chunks), 2)
        evaluate_job = self.runner.get_job(self.item(items["evaluate"].id).job_id)
        self.assertEqual(len(evaluate_job.kernel_sources), 2)        # both training kernels
        sent = self.events("PIPELINE_DONE")
        self.assertEqual(len(sent), 1)
        self.assertIn("6/6", sent[0].message)
        self.assertEqual(self.pm.check_finished(), [])              # notified once

    def test_failure_and_cancel(self):
        record = self.pm.run(research_pipeline(), self.tmp)
        ev = self.queue.dispatch_ready()[0]
        self.finish(ev["job_id"], "error")
        self.queue.dispatch_ready()
        st = self.pm.status(record)
        self.assertEqual(st["live_state"], "FAILED")
        self.pm.check_finished()
        self.assertIn("not completed", self.events("PIPELINE_DONE")[0].message)

        other = self.pm.run(research_pipeline(), self.tmp)
        result = self.pm.cancel(other)
        self.assertEqual(len(result["cancelled"]), 6)

    def test_cli(self):
        code, out = self.run_cli(["pipeline", "validate", str(self.file), "--json"])
        self.assertEqual(code, 0, out)
        self.assertTrue(out["valid"])
        code, out = self.run_cli(["pipeline", "run", str(self.file), "--json"])
        self.assertEqual(code, 0, out)
        pid = out["pipeline"]["id"]
        self.assertEqual(self.kaggle.pushes(), [])
        code, out = self.run_cli(["pipeline", "status", "--json"])
        self.assertEqual(out["pipeline"]["id"], pid)
        self.assertEqual(len(out["pipeline"]["stages_detail"]), 6)
        code, out = self.run_cli(["pipeline", "list", "--json"])
        self.assertEqual(out["pipelines"][0]["state"], "RUNNING")
        code, out = self.run_cli(["pipeline", "cancel", "paper-v1", "--json"])
        self.assertEqual(len(out["cancelled"]), 6)
        bad = self.tmp / "bad.json"
        bad.write_text(json.dumps({"stages": [{"id": "a"}]}))
        code, out = self.run_cli(["pipeline", "run", str(bad), "--json"])
        self.assertEqual(code, 1)
        self.assertIn("missing 'notebook'", out["errors"][0])

    @unittest.skipIf(sys.version_info < (3, 11), "tomllib needs Python 3.11+")
    def test_toml(self):
        path = self.tmp / "fleet.toml"
        path.write_text('name = "t"\n[stages.prep]\nnotebook = "00_data_prep.ipynb"\n'
                        '[stages.train]\nnotebook = "02_train_closed_end.ipynb"\nafter = ["prep"]\n')
        result = self.pm.validate(load_definition(path), self.tmp)
        self.assertEqual([s["stage"] for s in result["stages"]], ["prep", "train"])

    def test_example_file_is_valid(self):
        example = Path(__file__).parent.parent / "examples" / "fleet.json"
        result = self.pm.validate(load_definition(example), example.parent)
        self.assertEqual(len(result["stages"]), 6)

    def test_state_file_is_private(self):
        self.pm.run(research_pipeline(), self.tmp)
        self.assertEqual(os.stat(self.storage.pipelines_file).st_mode & 0o777, 0o600)


class TestApi(Phase3Base):
    def setUp(self):
        super().setUp()
        self.api = ApiDispatcher(account_manager=self.mgr, notebook_manager=self.runner.notebook_manager,
                                 runner=self.runner, storage=self.storage)

    def test_sweep_endpoint(self):
        code, body = self.api.dispatch("POST", "/api/sweeps", body_data={
            "notebook": "tune.ipynb", "grid": {"lr": [0.1, 0.2]}, "dry_run": True})
        self.assertEqual((code, body["count"]), (200, 2))
        code, body = self.api.dispatch("POST", "/api/sweeps", body_data={
            "notebook": "tune.ipynb", "grid": {"lr": [0.1, 0.2]}, "params": {"epochs": 1}})
        self.assertEqual(code, 201)
        code, got = self.api.dispatch("GET", f"/api/sweeps/{body['sweep_id']}")
        self.assertEqual(len(got["items"]), 2)
        code, _ = self.api.dispatch("POST", "/api/sweeps", body_data={"notebook": "tune.ipynb",
                                                                      "grid": "lr=1"})
        self.assertEqual(code, 400)

    def test_queue_and_runs_accept_params_and_chains(self):
        code, body = self.api.dispatch("POST", "/api/queue", body_data={
            "notebook": "tune.ipynb",
            "params": {"lr": 0.3},
            "max_chains": 2,
        })
        self.assertEqual(code, 201, body)
        self.assertEqual(body["item"]["options"]["params"], {"lr": 0.3})
        self.assertEqual(body["item"]["max_chains"], 2)

        code, body = self.api.dispatch("POST", "/api/queue", body_data={
            "notebook": "tune.ipynb",
            "params": {"bad key": 1},
        })
        self.assertEqual(code, 400)

        # Save & Run All is a single-run confirmation, not a chain.
        code, body = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "tune.ipynb",
            "max_chains": 2,
            "auto_download": False,
        })
        self.assertEqual(code, 422, body)
        self.assertIn("exactly one run", body["error"])

        code, prepared = self.api.dispatch("POST", "/api/preflight", body_data={
            "notebook": "tune.ipynb",
            "max_chains": 1,
            "params": {"lr": 0.3},
            "auto_download": False,
        })
        self.assertEqual(code, 200, prepared)
        self.assertTrue(prepared["ok"], prepared)

        code, submitted = self.api.dispatch(
            "POST",
            f"/api/confirmations/{prepared['confirmation_id']}/confirm",
            body_data={"token": prepared["token"]},
        )
        self.assertEqual(code, 201, submitted)
        self.assertEqual(submitted["job"]["params"], {"lr": 0.3})
        self.assertNotIn("next_chunk", submitted)

    def test_pipeline_endpoints(self):
        defn = {"name": "api", "stages": [{"id": "a", "notebook": "train.ipynb"},
                                          {"id": "b", "notebook": "prepare.ipynb", "after": "a"}]}
        code, body = self.api.dispatch("POST", "/api/pipelines",
                                       body_data={"definition": defn, "validate_only": True})
        self.assertEqual((code, body["valid"]), (200, True))
        code, body = self.api.dispatch("POST", "/api/pipelines", body_data={"definition": defn})
        self.assertEqual(code, 201)
        pid = body["pipeline"]["id"]
        code, body = self.api.dispatch("GET", f"/api/pipelines/{pid}")
        self.assertEqual(len(body["pipeline"]["stages_detail"]), 2)
        code, body = self.api.dispatch("GET", "/api/pipelines")
        self.assertEqual(body["pipelines"][0]["id"], pid)
        code, body = self.api.dispatch("DELETE", f"/api/pipelines/{pid}")
        self.assertEqual(len(body["cancelled"]), 2)
        code, body = self.api.dispatch("POST", "/api/pipelines",
                                       body_data={"definition": {"stages": []}})
        self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
