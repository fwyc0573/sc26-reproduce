All three corrections are implemented. Released CP operands now survive harness edits, replay leaves the receive buffer’s allocator lifetime to Transformer Engine, and timed replay reads only peer payloads. The CPU gates passed, both full suites retained exactly their baseline failure and error identifiers, and both regenerated plans bind the final evidence bytes. No GPU, cloud action, or commit was performed.

Working root `W`: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch `trace-fidelity-cp2-simulator`, HEAD `bfacbacea78adb2d26e0fcf86edfb4cab0b17580`. `H` means `tests/integration/megatron_fidelity`; `T` means `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`. Repository writes were confined to ten existing first-half files in `H` and the authorized evidence file in `T`. No new repository file was introduced by this correction. The uncommitted profiler, capture, constructor, qualification-worker, case-registry and work-audit changes, the four previously untracked CP modules/probes, and the previous implementation report were present on entry. No frozen case, simulator file, earlier receipt, or published trace was changed.

**A. Admission and source drift.** `H/context_operands.py:20` classifies the recording inputs once. Planning, native rank provenance, qualification, and replay use that classification. `binding` checks every required immutable digest before interpreting the configuration and names the path on failure. The certificate retains the original native hashes; live drift is returned separately, so a changed harness cannot make an otherwise identical certificate compare unequal. `H/target_dense_timing_matrix.py:217` extends the existing drift mechanism to accept explicit immutable inputs and publishes CP drift under `harness_source_drift.context_native`.

The **nine gating files** for the CP recording are:

- Frozen case: `H/frozen_cases/dense_te_cp2.json`.
- Pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`: `pretrain_gpt.py`, `megatron/training/training.py`, `megatron/core/extensions/transformer_engine.py`, `megatron/core/pipeline_parallel/schedules.py`.
- Installed `transformer_engine/pytorch/attention/dot_product_attention/`: `context_parallel.py`, `backends.py`, `dot_product_attention.py`.
- Installed Torch: `torch/distributed/distributed_c10d.py`.

The **fifteen reported files** in the CP recording are:

- Under `H`: `context_operands.py`, `context_operand_runtime.py`, `target_timing_cases.py`, `capture_target_native.py`, `target_work_audit.py`, `run_target_overlap_operands.py`, `qualify_target_dense_operands.py`, `target_dense_fake_work.py`, `target_dense_replay.py`, `target_reduction_capture.py`, `dense_reduction_replay.py`, `audit_old_dense_work.py`, `compare_dense_work_audits.py`.
- Under `megatron/profiler`: `core020_capture.py`, `cmd.py`.

These are the CP recording sets. The wider submission still freezes its full source inventory, including `target_dense_timing_matrix.py`, for the duration of its own run.

`STRATEGIES` remains harness code. Its registration **name** stays binding. The inventory already binds endpoints and layouts, but changing which half of a final gradient to compare would leave those digests unchanged. `CausalPair.partial_send` now supplies the rule both to `defined()` and to the manifest: backward `dkv`, round 1, source group index 1, half 0 of each gradient, on axis 1 for `sbhd` or axis 2 for `bshd` of the `[K/V, *K_shape]` view. All other sends compare every lane. `H/submit_target_overlap_operands.py` freezes the registration and `H/run_target_overlap_operands.py` carries it into native business evidence. `H/submit_target_dense_overlap_qualification.py` supplies the qualification plan’s source inventory to `H/qualify_target_dense_operands.py` for accurate `refrozen` reporting. `H/context_operand_runtime.py` exposes drift to direct replay callers, and `H/target_dense_fake_work.py` publishes it in the rank report. Case, window, business digest, rank audits, step inventories, qualified receive-block digests, and the released qualification-report check remain binding.

**Observed:** `H/probe_context_operands.py:424` qualified a scratch copy of the recording sources, then changed bytes in `target_dense_fake_work.py` and `core020_capture.py`. Requalification returned the identical manifest; admission and timed-replay construction succeeded. The former file appeared in `refrozen`, the latter in `unobserved`. Changing each of the nine gated files separately failed with its specific path. Changing the lane-selection rule, the manifest’s lane field, or its protocol name also failed. All **27** prior refusal cases still rejected; the final probe recorded **40** refusals.

**B. Stream ordering and buffer lifetime.** `H/context_operand_runtime.py:38` preserves the underlying `Work.wait()` result and queues the current consumer stream’s `wait_event` on every wait. The completion now holds the device and event, with no destination tensor reference or destination `record_stream`. `ordered_copy` still calls `block.record_stream(producer)`: after replay pops its preloaded source, the caching allocator cannot reuse that storage until work queued on the producer at deallocation, including the copy, has completed. The producer also waits on the preload event before copying.

**Observed:** `H/probe_context_copy.py:13` uses a destination with no `record_stream` method and a distinct source that records its producer. It verified preload dependency → source registration → copy → completion, followed by the original wait and consumer dependency on both waits. Inspection found exactly one runtime `record_stream`, on `block`, and none in installed TE’s `context_parallel.py`. The one-H800 trial and its missing-edge control were unchanged and were not run.

**C. Timed reads and host cost.** `ContextOperands.begin` still validates the entire step inventory and registers both directions. Timed mode skips the local-send payload before `read_block`; strict mode still reads and compares it. The probe counted **11,520 receive reads and zero local-send reads** across 60 timed rank-steps. Altering only a local-send inventory digest still failed before the step ran.

`H/probe_context_operands.py` timed the outer batch wrapper over **7,680 exchanges**: four ranks × ten measured steps × 192 batches. It subtracted the nested decorated transport invocation separately for each exchange. The median remaining host time was **90.791 µs per exchange**. The pre-call median was **62.454 µs** for dispatch, frame snapshot, and endpoint/layout checks; the post-call median was **28.187 µs** for the replay range, CPU copy, and completion wrappers. These are independently computed medians. The fixture payload was 64 bytes; this measures CPU wrapper cost, not H800 copy time or later consumer waits.

The frame snapshot, endpoint/layout checks, and ordered copy are outside the decorator’s transport clock, although they execute within the enclosing attention parent. One cost **is inside**: installed c10d dispatches its two component operations through the extra interceptor’s in-batch pass-through (`distributed_c10d.py:2899–2922`; `core020_capture.py:94`; `cmd.py:688–691`). The probe measured **0.763 µs per pair** against identical unwrapped no-ops. That is about **0.51%** of the published **150 µs** median native host launch for a batch posting a 2 MiB send and receive. The trace did not measure wire completion. For scale only, serializing 2 MiB at 100 decimal GB/s takes 20.97 µs; the pass-through estimate is 3.6% of that illustrative time. No code was moved across the clock to obtain these measurements.

Inspection of `ContextOperands.exchange`, `ordered_copy`, `CopyCompletion.wait`, and `CMD.replay_io_range` found no device-to-host copy or device synchronization in the timed CP exchange path. The CUDA copy is between same-device tensors; event recording and stream waits enqueue dependencies. The fake backend’s `FakeWork.wait` returns directly. The existing training-step synchronization outside this exchange remains; the CPU fixture does not establish GPU overlap.

**Verification.** The executed commands below used Python 3.12.13, Torch 2.11.0+cu130 and TE 2.20.2. The setup file exports `CUDA_VISIBLE_DEVICES=`, `PYTHONDONTWRITEBYTECODE=1`, `MASTER_ADDR=127.0.0.1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, `OMP_NUM_THREADS=1`, `PYTHONPATH=$W/megatron-sim-engine:$W`, and scratch-only cache and temporary paths. Use fresh output names when repeating probes that create files exclusively.

```sh
source /data/ycfeng/tmp/codex-implement/9262a499-b1af-47da-8102-2906daa29b2e/env
cd "$TMPDIR"
M=/data/ycfeng/tmp/megatron-target-685fb8b
Q=$T/target_dense_te_cp2_exchange_cpu_20261125cp2inputs.json
$P -B $H/probe_context_operands.py --directory $S/accepted-gates --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125
PYTHONPATH=$H:$PYTHONPATH $P -B -c 'from probe_context_copy import cpu_order; cpu_order(); print("CP_COPY_WAIT_ORDER_PASS")'
PYTHONPATH=$H:$PYTHONPATH $P -B -c "from context_exchanges import inspect_capture; from target_timing_cases import get_case; from pathlib import Path; r,n=inspect_capture(get_case('dense_te_cp2'), Path('/data/ycfeng/tmp/cp2-gpu-20261125'));print(len(r),n);assert (len(r),n)==(4,{'matched_transfers':768,'sent_bytes':1610612736})"
$P -B $H/probe_target_capture.py --target-source $M --output $S/capture.json
$P -B $H/probe_target_dense_replay.py --target-source $M --directory $S/replay --output $S/replay.json
CUDA_DEVICE_MAX_CONNECTIONS=1 $P -B $H/probe_target_model_constructors.py --target-source $M --ready-report $Q --world-size 4 --temporary-directory $TMPDIR --output $S/constructors.json
$P -B -m pytest $W/tests/unit_tests/profiler/test_context_exchanges.py -q -p no:randomly -p no:cacheprovider --basetemp=$S/trace
$P -B -m pytest $W/tests/unit_tests/profiler/test_context_exchanges.py $W/tests/unit_tests/profiler/test_target_timing_cases.py -k 'dense_te_cp1 or context_exchanges' -q -p no:randomly -p no:cacheprovider --basetemp=$S/controls
$P -B -m pytest $W/megatron-sim-engine/tests -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp=$S/engine-final
$P -B -m pytest $W/tests/unit_tests/profiler -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp=$S/prof-final
$P -B $H/submit_target_overlap_operands.py --case dense_te_cp2 --cpu-qualification $Q --plan-only --pilot-steps 2 >$S/pilot-plan.json
$P -B $H/submit_target_overlap_operands.py --case dense_te_cp2 --cpu-qualification $Q --plan-only >$S/formal-plan.json
PYTHONPATH=$H:$PYTHONPATH $P -B $S/verify_plans.py
```

| Check | Result |
|---|---|
| Complete operand fixture and CPU order | **PASS**. All 60 native, strict, timed and timing-off rank-steps per mode; eight pilot native and eight pilot strict rank-steps; all refusal and ordering checks. An initial probe assertion treated an absent read-counter key differently from an explicit zero. The assertion was corrected and the fixture rerun in a fresh directory. |
| Published structural sample | **PASS**. Four ranks, 768 matched transfers, 1,610,612,736 sent bytes; all 1,536 endpoint rows checked. |
| Capture, Dense replay, constructors | **PASS**. 16 capture cases, two replay cases, and four CPU/meta ranks with 16 TE layers each. |
| Focused tests | **PASS**. 15 exchange tests; combined CP1/exchange selection 20 passed, 191 deselected, no skips. |
| Engine suite | **Baseline comparison PASS; pytest exit 1.** 187 passed, 9 failed, 3 errors. All 12 failure/error identifiers matched `T/cp2_simulator_review2_closure_20261125.json`. |
| Profiler suite | **Baseline comparison PASS; pytest exit 1.** 855 passed, 21 failed, 1 error. All 22 identifiers matched the same baseline. |
| Plans and evidence | **PASS**. Both commands exited zero. Every one of the 1,832 frozen source entries in each final plan was rehashed. Both readiness bindings and plan projections matched. All ten changed Python files parsed; `git diff --check` passed. |

**Artifacts and capacity.** The regenerated [CPU evidence](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_operand_path_cpu_gates_20261125.json) has SHA-256 `aff824fd371c4a3e58bc90feaba0fa74626e0774cdb9577431d8fe7ed1665d74`. It includes the exact suite identifiers, diagnostics, measurements, and input/output hashes. All 16 previously recorded input hashes remain unchanged.

| Final plan | Full output SHA-256 | Estimated native storage | Exact CP payload |
|---|---|---:|---:|
| [Two-step pilot](/data/ycfeng/tmp/codex-implement/9262a499-b1af-47da-8102-2906daa29b2e/pilot-plan.json) | `c7582656051a6fff826e4dae31d8d2041af6057c521efd15d67f56661a3df611` | 202.34 decimal GB | 3,221,225,472 B |
| [Fifteen-step formal](/data/ycfeng/tmp/codex-implement/9262a499-b1af-47da-8102-2906daa29b2e/formal-plan.json) | `1c0a343db5441a27f1b2da91c38cb635e9ad6d80755a47d6b265ac1d4f0d13ec` | 981.59 decimal GB | 24,159,191,040 B |

Both plans still request four H800s and 256 GB host memory, timing off. The storage estimates still exclude roughly 16 MiB of pipeline operands per global step, smaller reductions, metadata and filesystem overhead. The synchronous CP writer still holds one 2 MiB host payload per rank, 8 MiB across four ranks; this excludes filesystem buffering and the much larger reduction writer. Peer preload still occupies 384 MiB per rank-step. **Timed replay’s disk read and hash volume changed** from 768 to 384 MiB per rank-step, saving 24,159,191,040 bytes over all four ranks and fifteen steps. Recording volume and device preload did not change because the discarded local sends were already recorded and were never retained on the replay device. The plan hashes changed because they freeze the corrected sources, explicit registration and regenerated evidence.

**Review handoff.** Inspect `source_paths`, `CausalPair.defined`, `binding`, and the independent drift/manifest comparisons together; then inspect `ContextOperands.begin` and `CopyCompletion.wait` alongside the probe’s read counters and clock boundaries. The complete operand probe and both plan-only commands are the most direct reruns. No CPU blocker or scope decision remains. **NOT RUN:** `$P -B $H/probe_context_copy.py` on one visible H800, the four-H800 pilot, and formal recording. Actual CUDA stream visibility, NCCL handle behavior, live-lane reproducibility, writer throughput and peak memory remain for the lead’s GPU sequence. Final acceptance and commits remain with Claude.
