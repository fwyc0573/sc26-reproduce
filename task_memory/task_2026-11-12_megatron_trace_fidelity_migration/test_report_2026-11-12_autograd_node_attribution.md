# Autograd Node and Memory Attribution Validation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Archived explicit cross-thread node provenance, complete memory activity coverage, and terminal GPU evidence. |

## Scope and Commands

This qualifies the diagnostic's launch ownership. It does not qualify full-model compute timing or communication attribution. Production backward functions do not yet use the node context.

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-autograd-node-1112b-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-inspect-active-next.py
```

The full GPU command is in `autograd_node_1112b_submission.json`. It explicitly supplies `--node-provenance`, matrix size512 and three measured samples. Worker Python3.9.18/Torch2.1.2/CUDA12.1, one H800/codesign, company image digest `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Job `exp-1112-210017-855427`: creator i-fengyicheng, current-local-worktree NFS, node gpu-h800-0399, Succeeded, exit0/restart0. All three resumed jobs are terminal; their allocations overlapped by at most six GPUs, below the accepted eight.

## Results

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| CPU regression | Unchanged gradients, balanced labels, removed hooks, no hooks when disabled; reject unknown launches | 21/21 PASS, 8.56s; exact command/output in autograd_node_cpu_tests.json | PASS |
| Actual backward thread | Explicit CMD identity and compute phase on the executing thread | Two CPU launch threads; all backward kernels resolve through registered actual-node hooks | PASS for probe |
| Full GPU activity | Every measured kernel/memcpy/memset has explicit ownership | Each sample12 kernels+2 memory operations, unknown0, orphan0 | PASS for probe |
| Probe arithmetic | Gradient exactly2 | All measured samples actual2 | PASS; absolute error0, relative error0% |
| Complete compute union | Include memory activity and kernels that outlive their CMD | 0.061824/0.062334/0.062144ms, including2 memory operations each | Observed; no matched model prediction |
| Negative control | Seven unlabelled backward-thread kernels remain unknown | Retained sequence-only GPU fixture rejects all seven in each sample | PASS |
| Warmup | Do not invent missing labels | sample=-1 has14 unknown activities; whole-file qualified=False; measured_steps_qualified=True | Expected diagnostic boundary |
| Formal5/10/3 and full-model timing | Qualified matched native/fake full steps | Not run | PENDING |

The analyzer resolves NVTX textId through StringIds and launch correlation through the actual CUDA runtime/driver tables. It sums kernel and memory durations separately and merges all attributed GPU intervals for active time. It never attributes cross-thread work using temporal overlap or sequence-number guessing. `kernel_ms` remains available for earlier reports.

`exp-1112-205901-316857` also Succeeded, but its launcher omitted `--node-provenance`. It is an additional unchanged control, never evidence for hooks. The corrected launcher was checked by parsing its actual arguments. Both original and corrected submissions/status snapshots are retained.

Cloud: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/autograd_node_1112b/`. Reusable selected projections: `tests/integration/megatron_fidelity/fixtures/autograd_node_activities.json` and `autograd_sequence_activities.json`. Timing absolute/relative errors are unavailable because there is no corresponding matched native/fake prediction; unavailable is not zero.
