# Native get_batch Pipeline Replay Completion

## 1. Assignment and outcome

**Outcome: implemented.** The assigned implementation and required local checks are complete. Final review, acceptance, commits, company admission, and task-record updates remain with Claude.

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.
- Allowed project write paths: `megatron-sim-engine`, `tests`, and `megatron/profiler` under that root.
- Scratch: `/data/ycfeng/tmp/codex-implement/af249479-e446-47ab-ab65-996c1561838e`.
- Target source: the supplied, fixed `core_v0.20.0` / `685fb8b` source at `/data/ycfeng/tmp/megatron-target-685fb8b`, treated as read-only.
- Read the named `requirements.md`, `plan.md`, and `test_report_2026-11-19_target_batch_capture.md` artifacts. No applicable AGENTS.md or CLAUDE.md files were found in the checked ancestors or relevant project trees.
- Preserved native trace order, get_batch dependencies, recorded batch compute, existing vocabulary/interfaces, backend cost prediction, and deadlock detection. No scaling factors, synthetic replacement batch costs, format changes, or deadlock suppression were added.
- No delegation, Git operations, task-record edits, dependency installation/upgrades, GPU operations, or RJob operations were performed.

Gloo initialization succeeds in this environment. No alternate trace-generation fallback was needed.

### Root cause, established before editing the simulator

The supplied reproduction produced successful PP2 and PP8 native CPU fixtures, followed by failing simulations:

```text
PIPELINE_PROBE 2 0
SIMULATION 2 1
PIPELINE_PROBE 8 0
SIMULATION 8 1
```

The scheduler classified every steady-state P2P command as potentially fused, then unconditionally popped the next steady command as its partner. The native first steady receive on a non-first stage is standalone, followed by get_batch. Consequently, the scheduler consumed get_batch as communication instead of executing its compute/dependency completion.

Direct PP2 evidence is in scratch `before/simulation2.log:103` and `before/simulation2.log:108`:

```text
通信操作: p2p_fused 2_recv_forward_0和2_get_batch_0注册并等待.
通信操作: p2p_fused 3_recv_forward_0和3_get_batch_0注册并等待.
```

The resulting deadlock at `before/simulation2.log:185` reproduces the reported pending queues: ranks 2/3 wait at forward_step(0), with get_batch(0) never completed; ranks 0/1 wait at backward_step(0).

PP8 exposes the same defect differently. Several middle-stage receives register get_batch as a fused partner, and when matching reaches that invalid partner it raises `KeyError: 'get_batch'` at `before/simulation8.log:899`. Thus PP8's observed pre-fix failure was a KeyError, not a deadlock exception.

## 2. Changes

These are executor changes relative to the session-start files, not an inventory of all pre-existing uncommitted branch work.

### `megatron-sim-engine/src/core/simu_engine.py::TimelinesManager._add_operation_to_timeline`

In `TimelinesManager._add_operation_to_timeline`, peek at the next queued steady operation before consuming it. Megatron fusion requires a communication operation with one of the actual partner combinations:

- send_forward / recv_backward, in either order;
- send_backward / recv_forward, in either order.

A following get_batch, another compute operation, or an incompatible steady P2P command makes the current operation standalone. The next record remains queued. Actual fused pairs continue through the existing dependency, registration, matching, and timing mechanism.

This hunk directly prevents the demonstrated consumption of get_batch. The Megatron-name guard leaves DeepSpeed handling unchanged. Empty-queue/non-steady terminal handling remains in the existing path, including its last-iteration marker behavior.

### `megatron-sim-engine/src/core/simu_engine.py::TimelinesManager._calculate_comm_duration`

In `_calculate_comm_duration`, classify a matched Megatron P2P list containing two records as standalone P2P, rather than inferring bidirectional fusion merely from `mg_state=steady`.

This is necessary because duration prediction performs classification again, independently of scheduling. Without this hunk, a correctly scheduled standalone steady receive would still send false bidirectional metadata to the backend. Four-record fused matches retain bidirectional metadata. Durations still come from the configured backend; no cost model or scaling factor was substituted.

### New: `megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py:14`

Adds a small native-order 1F1B fixture and two persistent cases at `test_simu_engine_pipeline_batch_compute.py:62`: PP2 for the last-stage pattern and PP3 for a middle-stage pattern, both with four microbatches.

Both contain the critical `recv_forward -> get_batch -> forward_step` order. Assertions cover complete queue drainage, exact timeline record order, batch/F/B/optimizer/loss counts, preservation of positive get_batch compute duration, receive-before-batch and batch-before-forward timing, native neighbor/batch P2P partners, equal peer completion times, and standalone versus fused request direction.

Before the simulator fix, the last-stage case deadlocks and the middle-stage case raises `KeyError: 'get_batch'`. After the fix, both pass.

### `tests/integration/megatron_fidelity/simulate_trace_step.py:64`

The existing per-rank completion guard now also requires `get_batch` count to equal microbatches. This enforces the assigned batch-capture acceptance condition without changing the report schema or CLI.

### Preserved work and scratch tooling

The pre-existing capture changes in `megatron/profiler/core020_capture.py`, including entry.get_batch observation, broadcast classification, and source-rank metadata, were not edited. Existing TP batch/broadcast parsing and integer source_rank handling remain intact. `test_simu_engine_batch_compute.py` matches its session-start copy byte-for-byte. The native pipeline fixture was not edited.

Scratch-only additions include a copied `repro.py`, session-start file snapshots, and `verify_pipeline_replay.py`, plus logs/reports/test outputs. The latter helper replays the original failing traces through the existing simulator and instruments communication matching without changing its result.

No assignment deviation or material interface/authorization decision was required.

## 3. Verification

All commands ran from the working root. The following aliases identify the exact paths used below:

```bash
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
SCRATCH=/data/ycfeng/tmp/codex-implement/af249479-e446-47ab-ab65-996c1561838e
TARGET=/data/ycfeng/tmp/megatron-target-685fb8b
PROBES=tests/integration/megatron_fidelity
```

Observed runtime: Python **3.12.13**, Torch **2.11.0+cu130**. Simulator checks use `SIMULATOR_HARDWARE_TYPE=H800_SXM`. Bytecode suppression, TMPDIR, pytest cache/basetemp, and compiler/cache directories were directed to scratch where applicable. CPU probe runs additionally used an empty CUDA_VISIBLE_DEVICES.

### Reproduction before and after — executed

```bash
"$PY" -I "$SCRATCH/repro.py" "$SCRATCH/before"
"$PY" -I "$SCRATCH/repro.py" "$SCRATCH/after"
"$PY" -I "$SCRATCH/repro.py" "$SCRATCH/final"
```

The script selects H800_SXM and runs the required fixture/simulator invocations, including:

```bash
"$PY" -u "$PROBES/probe_target_pipeline_schedule.py" --target-source "$TARGET" --output-directory "$SCRATCH/final/pipeline2" --pipeline-stages 2
"$PY" -u "$PROBES/simulate_trace_step.py" --trace-directory "$SCRATCH/final/pipeline2" --schedule-directory "$SCRATCH/final/schedule2" --report "$SCRATCH/final/simulation2.json" --world-size 4 --local-size 4 --pp-size 2 --tp-size 1 --exp-size 1 --microbatches 4
"$PY" -u "$PROBES/probe_target_pipeline_schedule.py" --target-source "$TARGET" --output-directory "$SCRATCH/final/pipeline8" --pipeline-stages 8
"$PY" -u "$PROBES/simulate_trace_step.py" --trace-directory "$SCRATCH/final/pipeline8" --schedule-directory "$SCRATCH/final/schedule8" --report "$SCRATCH/final/simulation8.json" --world-size 8 --local-size 8 --pp-size 8 --tp-size 1 --exp-size 1 --microbatches 8
```

Schedule files are generated by the supplied reproduction script from the native records in their existing order. Simulation uses the analytical backend with overlap off.

- **Before: FAIL, expected for reproduction.** Both native fixtures exit 0; both simulations exit 1 with the errors described above.
- **After and final: PASS.** Both fixtures and both simulations exit 0. Final output is `PIPELINE_PROBE 2 0`, `SIMULATION 2 0`, `PIPELINE_PROBE 8 0`, `SIMULATION 8 0`.
- Evidence: `reproduction-final.log:1`, native `final/pipeline2/business.json:1` and `final/pipeline8/business.json:1`, and simulator `final/simulation2.json:1` and `final/simulation8.json:1`, all under SCRATCH.

Every final simulator report has execution_completed=true:

| PP | Rank | get_batch | Forward | Backward | Optimizer | Loss | P2P records |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 4 | 4 | 4 | 1 | 0 | 8 |
| 2 | 1 | 4 | 4 | 4 | 1 | 0 | 8 |
| 2 | 2 | 4 | 4 | 4 | 1 | 4 | 8 |
| 2 | 3 | 4 | 4 | 4 | 1 | 4 | 8 |
| 8 | 0 | 8 | 8 | 8 | 1 | 0 | 16 |
| 8 | 1 | 8 | 8 | 8 | 1 | 0 | 32 |
| 8 | 2 | 8 | 8 | 8 | 1 | 0 | 32 |
| 8 | 3 | 8 | 8 | 8 | 1 | 0 | 32 |
| 8 | 4 | 8 | 8 | 8 | 1 | 0 | 32 |
| 8 | 5 | 8 | 8 | 8 | 1 | 0 | 32 |
| 8 | 6 | 8 | 8 | 8 | 1 | 0 | 32 |
| 8 | 7 | 8 | 8 | 8 | 1 | 8 | 16 |

### Original failing traces and native partners — PASS, executed

```bash
SIMULATOR_HARDWARE_TYPE=H800_SXM "$PY" -B "$SCRATCH/verify_pipeline_replay.py"
```

This replays the unchanged traces in `before/pipeline2` and `before/pipeline8`, not just newly generated post-fix traces. It validates **32 PP2 and 224 PP8 native P2P records**, including matching operation names, batch IDs, shapes/dtypes, actual neighbor ranks, and equal completion times. Trace hashes remain unchanged across replay.

Evidence: `original-traces-verification.json:1`, `original-traces-verification.log:1`, and `original-traces-simulation2.json:1` / `original-traces-simulation8.json:1` under SCRATCH.

### Existing 39 regressions — PASS, executed on final source

Pytest cache and temporary output placement were set through PYTEST_ADDOPTS. The required command itself was:

```bash
SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
```

Expected 39 passes; observed **39 passed in 1.98s**, exit 0. Evidence: `final-regression39.log:1` under SCRATCH.

### New persistent regression — FAIL before / PASS after, executed

```bash
SIMULATOR_HARDWARE_TYPE=H800_SXM "$PY" -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py
```

- Before simulator edits: **2 failed**, reproducing the last-stage deadlock and middle-stage KeyError. Evidence: `regression-before-native.log:1`.
- Final source: **2 passed in 0.23s**, exit 0. Evidence: `final-regression2.log:1`.
- The exact 39-test command with this new file appended was also executed on final source: **41 passed in 2.50s**, exit 0. Evidence: `final-regression41.log:1`.

The initial test-fixture construction lacked MPU ep_size/pep_size fields and failed before reaching scheduling. Those fixture fields were corrected before recording the substantive pre-fix proof; no simulator change addressed that fixture error.

### Other CPU probes — PASS, executed again on final source

```bash
"$PY" -u "$PROBES/probe_target_capture.py" --target-source "$TARGET" --output "$SCRATCH/final-probes/capture.json"
"$PY" -u "$PROBES/probe_target_parallel_metadata.py" --target-source "$TARGET" --output-directory "$SCRATCH/final-probes/parallel-metadata" --report "$SCRATCH/final-probes/parallel-metadata.json"
"$PY" -u "$PROBES/probe_target_qwen_parallel_replay.py" --target-source "$TARGET" --output-directory "$SCRATCH/final-probes/qwen-replay" --report "$SCRATCH/final-probes/qwen-replay.json"
"$PY" -u "$PROBES/probe_target_dense_replay.py" --target-source "$TARGET" --directory "$SCRATCH/final-probes/dense-replay" --output "$SCRATCH/final-probes/dense-replay.json"
```

All exit 0:

- Capture: `TARGET_CAPTURE_CPU_PASS 8`.
- Parallel metadata: `TARGET_PARALLEL_METADATA_PASS 16 88 80`.
- Qwen replay: `TARGET_QWEN_PARALLEL_REPLAY_CPU_PASS 40`.
- Dense replay: `TARGET_DENSE_NATIVE_REPLAY_CPU_PASS 2`.

Corresponding `.log` and `.json` evidence is under SCRATCH/final-probes. Missing optional absl logging, experimental Mimo, and deprecated configuration warnings did not block checks; no dependencies were installed.

## 4. Remaining work and decisions for Claude

No assigned implementation blocker or unavailable prerequisite remains.

- **NOT_RUN:** company CPU admission, GPU/native H800 timing, numerical fidelity acceptance, deployment, commits, and task-record updates. These remain Claude-owned or outside this assignment.
- H800 TP2 broadcast numerical cost prediction remains **unqualified**. Existing synthetic broadcast scheduler checks and CPU Gloo tensor/metadata checks do not establish hardware cost accuracy. No alternate collective cost was substituted.
- The pipeline fixtures execute the pinned native schedule/public P2P methods, but use CPU transport/group fixtures. Their completion does not establish real distributed GPU numerical or timing accuracy.
- Observation: PP8's existing singleton-DP filtering omits its placeholder dp_allreduce from simulated timelines. The scratch whole-record parity helper initially overconstrained this unrelated record and was corrected to account for that existing filter. Simulator filtering was not changed; all get_batch/F/B/optimizer/loss/P2P checks remain enforced.
- DeepSpeed and analytical PP group/cost-model behavior were not redesigned. Native partner verification concerns the actual scheduler-matched communication records; it is not a measured transport-cost qualification.

## 5. Review handoff

Inspect the two simulator hunks, the new native-order regression, and the added get_batch completion guard. Confirm that the existing capture slice remains included in the eventual combined diff and that no trace reordering, dependency removal, or cost shortcut appears.

Before company CPU admission, bind the final source hashes and include `test_simu_engine_pipeline_batch_compute.py` in the regression/source manifest. Rerun the required 39-test command plus the new regression, then run the reproduction with a fresh output directory because its outputs are created exclusively. The supplied scratch reproduction and original-trace verifier remain available for review.

Local acceptance evidence is complete; Claude's review and final acceptance are still pending.
