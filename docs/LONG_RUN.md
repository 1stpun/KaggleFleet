# KaggleFleet Long-Run Protocol (E10 reference)

**Status:** opt-in implementation and offline tests are present; live Kaggle validation is pending.

This document describes the first Long-Run contract implemented around the user's E10 CSDB CIFAR-10
notebook. It is deliberately not a generic checkpoint detector. KaggleFleet does not inspect arbitrary
Python variables or infer how a model should be restored. A notebook must implement the protocol.

## Goals and boundaries

- Keep the existing E10 research pipeline, cell layout, variable names, metrics, and raw research ZIP.
- Reuse `CHECKPOINT_DIR`, `last_state.pt`, `save_state()` and `try_resume()` as the training-level interface.
- Add a separate Fleet manifest and checksummed checkpoint bundle for inter-session transfer.
- Pin one immutable notebook source snapshot at queue creation and reuse it for every segment.
- Require a valid parent manifest and checkpoint before Fleet dispatches a successor.
- Treat a completed experiment differently from a Kaggle session that completed after yielding.

The notebook owns model/optimizer/client-state serialization and restoration. Fleet owns source pinning,
chain orchestration, parent output validation, manifest gating, and terminal queue decisions.

## CLI usage

```bash
kfleet queue add E10_CSDB_cifar10_longrun.ipynb \
  --account alice \
  --max-chains 3 \
  --long-run
```

Requirements:

- `--max-chains` must be 2 or greater (the existing hard maximum remains 20).
- Do not pass `--max-runtime`. It maps to Kaggle's hard session timeout and may interrupt notebook
  finalization. Long-Run uses a cooperative notebook budget instead.
- Keep automatic output downloads enabled; do not pass `--no-download`.
- Do not combine `--stop-file` with `--long-run`; the manifest is the completion/yield contract.
- Use a CLI-backed Kaggle account. The MCP output path retrieves selected regular files and ZIP archives but does not
  assemble, extract, or validate the full checkpoint output directory. Dispatch fails closed for MCP-backed
  accounts; there is no MCP Long-Run parity in this MVP.
- The notebook must include the Long-Run protocol. Ordinary notebooks continue to run as ordinary jobs,
  but are not automatically made resumable.

## Runtime policy

The current cooperative budgets are:

| Accelerator | Per-segment notebook budget | Status |
|---|---:|---|
| CPU | 11 hours | Provisional policy |
| GPU | 11 hours | Provisional policy |
| TPU | 8 hours | Provisional policy |

The notebook starts its monotonic segment timer in its first executable cell, before dependency
installation and data preparation. It uses a provisional 20-minute finalization reserve. The reserve
must be adjusted using measured end-to-end time from a live Spike. Fleet does not pass these values as
Kaggle's hard `-t` timeout.

The budget check runs at safe training boundaries after a round is registered and checkpointed. A
single training round that takes longer than the available remaining time is still a risk; the live Spike
must measure actual round duration and confirm that the finalization reserve is sufficient. Do not infer
that the Kaggle platform limit or account quota has changed.

## Segment protocol

1. **Root segment**: Fleet injects `FLEET_LONG_RUN_ENABLED`, segment index/count, cooperative budget,
   source SHA-256, and queue-item ID. The notebook creates an `experiment_id` and trains.
2. **Safe yield**: after a completed round has been saved, the notebook raises its planned stop signal
   when the remaining budget is insufficient for another round plus finalization. The output contains
   `kagglefleet_checkpoint.zip` and `kagglefleet_longrun_manifest.json`.
3. **Fleet validation**: after Kaggle reports the parent job complete and the complete output has been
   downloaded, Fleet validates manifest freshness, protocol/schema, parent queue identity, segment index,
   immutable source hash, experiment/config hashes, bundle hash, archive membership, CRC, and every
   member hash.
4. **Successor**: only a `segment_status=yielded` and `experiment_status=running` manifest allows the
   next segment to be pushed. Fleet reuses the exact immutable notebook snapshot and passes the previous
   experiment/config identity plus parent identity.
5. **Restore**: the notebook locates the parent manifest under `FLEET_RESUME_DIR`, validates identity
   and checksums, restores the checkpoint bundle into the existing `CHECKPOINT_DIR`, then calls E10's
   existing `try_resume()` to restore global parameters and progress.
6. **Final completion**: `segment_status=completed` and `experiment_status=completed` mark the experiment
   complete. Fleet skips all remaining pending segments.
7. **Failure/uncertainty**: missing or invalid manifests/bundles fail closed. Unknown Kaggle status waits
   for manual reconciliation. A failed segment never authorizes a successor.
8. **Segment cap**: Fleet creates an internal, non-Kaggle final-manifest guard after the last allowed
   segment. It skips itself if the manifest says the experiment completed; if the final segment yielded,
   it fails the chain explicitly and tells the operator to queue an intentional continuation with a larger
   `--max-chains`. The guard is visible as an internal queue item but cannot be individually cancelled or
   reprioritized, and it never consumes a Kaggle session.

## Manifest

Filename: `kagglefleet_longrun_manifest.json`

Protocol identifier: `kagglefleet.longrun.v1`

Schema version: `1`

Important fields:

- `experiment_id`: generated by the first segment and carried forward by Fleet.
- `segment`, `max_segments`: one-based segment index and planned chain maximum.
- `queue_item_id`: identity of the queue item that produced this output.
- `source_sha256`: immutable notebook snapshot hash; must remain identical across all segments.
- `config_hash`: canonical hash of E10's training configuration snapshot.
- `segment_status`: `yielded` or `completed`.
- `experiment_status`: `running` or `completed`.
- `progress`: round-based progress for E10; future adapters may use epoch/step/iteration units.
- `parent`: prior segment's queue item, job, kernel, version and index.
- `checkpoint_bundle`: filename, whole-archive SHA-256 and per-member SHA-256 map.

The manifest is separate from E10's existing `run_manifest.json`, `bundle_index.json` and
`raw_<EXP_ID>.zip` to avoid changing the research output schema.

## Checkpoint bundle

Filename: `kagglefleet_checkpoint.zip`

The E10 reference notebook is [`examples/long_run/E10_CSDB_CIFAR10_LongRun_Template.ipynb`](../examples/long_run/E10_CSDB_CIFAR10_LongRun_Template.ipynb).
The E10 reference bundle includes `last_state.pt`, state metadata, round/client histories, E10's
`client_fit_log.json` when present, retained best checkpoints and the final model when available.

`last_state.pt` is the training restore payload. The current E10 template records global parameters,
round, cumulative elapsed time, config snapshot, Python/NumPy/Torch CPU/Torch CUDA RNG states, and the
initial classifier hash. Its config hash also binds the E10 data audit fingerprints (`source_md5`,
`partition_md5` and per-split `files_md5`) so a changed dataset/split cannot silently resume. Client
training is seeded by round and client identity in the E10 implementation.
Future notebooks must include every additional algorithm-specific state required for faithful resume.
For example, an adaptive FL method may need calibration state or per-client/server optimizer state.

The bundle is validated before extraction. The notebook rejects unsafe member paths, symlinks, duplicate
members, excessive archive size/member count, CRC errors, mismatched member hashes, and an incompatible
parent identity. Missing parent state never triggers a silent cold start.

## E10 adaptation rules

E10 is the reference implementation. The following remain notebook-specific and do not need a shared
name across notebooks:

- Model, optimizer, scheduler, server/client state variable names.
- Training functions and cell organization.
- Epoch/round/iteration logic and research-specific loss functions.

The shared contract is the environment parameters, manifest schema/status semantics, checkpoint bundle
metadata, and behavior of restore/yield/finalize. E7.3 and E7-M7 should be ported only after E10 passes
its live validation. E7-M7 must also carry the calibration state needed by its adaptive method.

## Limitations and required live Spike

The offline test suite proves Fleet's manifest validation, source pinning, queue gating, and fail-closed
behavior under simulated outputs. It does not prove Kaggle platform behavior. Before production use, a
user-approved CPU Spike must validate:

1. Whether a notebook can attach its own prior output as a source for the next version.
2. What exact version and directory tree appear below `/kaggle/input/<slug>`.
3. Whether the child can find the parent's manifest and checkpoint bundle by queue-item identity.
4. Whether checkpoint carry-forward remains available after the successor's run.
5. Whether two segments can complete without manual download/upload, and how Kaggle accounts their
   session/runtime quota.
6. Whether output download preserves both the manifest and large checkpoint bundle.

A two-segment Spike can prove parent-to-child restore once. It cannot prove a third segment can read a
checkpoint that was itself inherited; that remains a limitation until separately tested. Do not launch
this Spike without explicit approval of the exact number of Kaggle runs to consume.

## Current implementation limitations

- CLI-backed output download only; MCP-backed accounts are rejected for Long-Run because the MCP path cannot assemble or validate the complete checkpoint bundle.
- The reference template targets E10's PyTorch/Flower FedAvg pipeline, not arbitrary notebooks.
- Dataset/source version pinning beyond the notebook source is not enforced yet.
- TPU's 8-hour budget and the 20-minute finalization reserve are provisional.
- No separate Experiment entity/dashboard exists; state is represented by queue items and manifests.
- No automatic retry of ambiguous Kaggle pushes or UNKNOWN statuses; manual reconciliation remains
  required.
- The Jobs table includes a validated `Kaggle ↗` action based on the job's `owner/slug` kernel ID.
