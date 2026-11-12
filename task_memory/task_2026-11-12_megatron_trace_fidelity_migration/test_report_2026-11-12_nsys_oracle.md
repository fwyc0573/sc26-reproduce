# Nsight Launch Attribution and Higher-Level Trace Controls

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded actual H800 asynchronous attribution, the DDP control regression, and successful affected-suite verification. |

## Environment and Commands

Same pinned company image as `test_report_2026-11-12_runtime_qualification.md`; worker Python3.9.18, Torch2.1.2, CUDA12.1, TE1.3.0+5b90b7f, pytest8.4.1, NSys2024.4.2.133. Personal local RJobBackend, codesign,1 H800, current-worktree NFS source. Jobs `exp-1112-192021-838996` (initial qualification) and `exp-1112-192445-539525` (affected regressions).

After runbook proxy/auth initialization:

```bash
/data/ycfeng/tmp/stepmind-env/bin/python -u tests/integration/megatron_fidelity/submit_baseline_qualification.py \
  --run-tag baseline_oracle_1112a --matrix-size 1024 --launches 16 --sleep-cycles 10000000
```

The retained worker command vectors, including exact profile/export commands, are in `baseline_oracle_1112a.json`. The diagnostic uses3 phases,16 primary-stream GEMMs plus1 auxiliary-stream delay and1 auxiliary GEMM per phase:54 intentional kernels. Delay is an explicit diagnostic input to exercise asynchronous spill; it is not a slowdown model or a model accuracy workload. Outputs must be exact, CMD must clear, and NVTX-only must emit no timed records.

## Observed Oracle Results — PASS for the Diagnostic

Actual export schema includes runtime `globalTid/correlationId`, kernel `globalPid/correlationId/streamId`, and NVTX `globalTid/start/end/text`. The runtime correlation joins all54 intended kernels uniquely. Streams7 and13;6 kernels outlive their enclosing host CMD. No missing runtime correlation or unknown phase in this diagnostic.

| Phase | Legacy clipped compute ms | Complete phase active ms | Absolute error ms | Relative error | Launch-correlated kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| forward_step |0.385458|5.232710|4.847252|92.6337%|18|
| backward_step |0.374856|5.208008|4.833152|92.8023%|18|
| optimizer_step |0.350954|5.207110|4.856156|93.2601%|18|

Complete kernel duration sum15.647828ms; independent complete-step active-compute union15.354136ms. Per-phase unions sum to15.647828ms: phases overlap on the GPU, so summing them would overstate complete-step compute. The complete union is computed independently and each physical kernel is counted once, despite nested parent/phase NVTX ranges.

`analyze_nsys_launches.py` reuses existing label parsing and interval-union code, joins launches by process/correlation, uses launch thread and explicit compute/comm NVTX provenance, and retains full GPU intervals. Ambiguous/missing runtime correlations or unattributed kernels disqualify the result. It does not classify computation solely by kernel name.

Cause of the legacy diagnostic error: `load_kernels_for_ranges` and `summarize_nvtx_ranges` filter/clip using host-range times. A launch inside a range does not guarantee GPU execution inside that range. Preserve the existing parser as the baseline comparison; the new oracle is scoped to this task's accounting. These percentages are **not Megatron model timing errors**.

CPU replay command:

```bash
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/performance/test_nsys_launch_oracle.py
```

Python3.10.6/pytest8.3.5:3 passed in0.07s. Replays selected actual records; verifies54 kernels/two streams/six spills, independent step union, legacy omission, and disqualification after a runtime row is removed. Fixture: `tests/integration/megatron_fidelity/fixtures/async_launch_projection.json` (12,864 bytes), selected source/filter recorded inside it.

Standalone analysis:

```bash
python3 tests/integration/megatron_fidelity/analyze_nsys_launches.py \
  --sqlite /data/ycfeng/tmp/megatron-baseline-oracle-1112a/projection.sqlite \
  --step-prefix fidelity_oracle_probe \
  --output /data/ycfeng/tmp/megatron-baseline-oracle-1112a/launch_analysis.json
```

Observed qualified=true,1 step. Selected results: `nsys_oracle_qualification.json`. Durable raw profile/SQLite/projections/logs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/baseline_oracle_1112a/`. CPU projection database is reconstructed from the exact selected export tables; original raw SQLite stays on the cloud volume.

## Higher-Level Regression — Initial FAIL, Correction PASS

Initial actual-image suite:1 failed,36 passed in6.38s. The failed warmup test reached `torch.distributed.all_reduce` with a test group object. This was a source behavior defect: `Bucket.start_grad_sync` inferred fake execution from current trace arguments; corrected off/inactive CMD controls remove that current CMD. Timing control therefore accidentally changed fake communication behavior.

Correction uses the existing independent `CMD.get_current_profile_sign()` set by the fake training entry before model construction/warmup. Trace eligibility reuses CMD's active timing predicate. No new config schema, timing scale, or communication fallback. Tests cover real trace behavior plus fake all-reduce/reduce-scatter, warmup/off/NVTX-only states. Test flags follow the actual argparse contract (`trace_ddp_grad_overlap` requires `do_trace`).

Affected-suite command and local personal submitter are recorded in `baseline_regressions_1112b_submission.json` and `/data/ycfeng/tmp/megatron-rerun-regressions-1112b.py`:

```bash
/opt/conda/envs/megatron_env/bin/python -m pytest -q \
  tests/unit_tests/profiler/test_cmd_trace_controls.py \
  tests/unit_tests/distributed/test_ddp_overlap_trace.py \
  tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py \
  tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py \
  tests/unit_tests/test_training_optimizer_microphase.py \
  --junitxml=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/baseline_regressions_1112b.xml
```

Actual-image result44 passed,0 failed/errors/skips,6.845s; business JUnit and platform/container evidence retained. `baseline_regressions_1112b_result.json` / `_status.json`; container exit0/restart0 and Succeeded. Later fixture refinement explicitly mirrors reachable argparse flags; the dense fit job reruns the affected scaling module before training.

Initial qualification's exit1 was caused by its regression result, while the independent Nsight workload/export succeeded. Exact-job RCA retained in `baseline_oracle_1112a_rca.json`; both audits timed out40s, other event/log reads succeeded, existing DeepScan empty. Do not reinterpret subsequent critical-task-failed cleanup as initiating preemption/OOM/manual stop.

## Limits and Next Acceptance

The diagnostic qualifies runtime-launch correlation and asynchronous accounting on this image. It does not qualify full-training launch coverage, background NCCL launches, driver-only/graph launches, loss/finalization classification, workload identity, representative-rank equivalence, or profiler perturbation. Unknown actual-model kernels must be investigated before any timing pass. Model compute/step acceptance and target migration remain unfinished.
