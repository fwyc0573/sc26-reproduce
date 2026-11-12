# Matched Dense Compute Comparison Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Qualified the full native input window and verified the formal comparison calculations. |

## Native input result

`exp-1113-003119-326045` completed at 2026-11-13 01:24:43 HKT on H800 node0566. Personal creator, codesign, company image and local NFS mount were verified. RJob and replica Succeeded; container exit0/restart0; launcher50929 exited0. The native input report qualifies all4 ranks ×15 steps =60 rank-steps and240 collectives. Per-step optimizer norms exactly match the existing native timing reference. The preserved 5-warmup/10-measured protocol is unchanged.

Exact command, image, Python3.9.18/Torch2.1.2+cu121, GPU inventory and per-rank collective counts/bytes/norms are retained in `old_dense_matched_inputs_1113a.json` and its submission. Terminal evidence is in `old_dense_fidelity_continuation_1113a.json:input_terminal`. Durable inputs are `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_matched_inputs_1113a/`. Large tensors were not copied to the local repository.

The existing continuation applied the prepared observation patch after release, ran70 affected CPU checks in2.80s and committed20e4ffe. It created the next4-H800 native job `exp-1113-012518-000384`; last direct inspection found scheduled node0102, ContainerCreating/restart0, correct personal creator/group/NFS. Launcher26650 remains alive. No duplicate job was submitted.

## Comparison behavior

`tests/integration/megatron_fidelity/analyze_old_dense_controls.py` reuses the existing launch analyzer, phase-to-operation mapping and trace parser. It requires the complete strict48-capture matrix and successful exports, then retains every measured sample. It reports raw coarse CMD elapsed totals, same-capture event/active/execution-span diagnostics, separate communication/replay activity, and per-rank native/fake active total/F/B/optimizer comparisons. Each complete-step total precedes the within-run and across-run median; no trimming or phase/rank averaging is used. Unknown activity prevents numerical qualification; a zero actual reference produces an undefined relative difference.

Raw CMD elapsed is explicitly diagnostic: strict reduction replay can execute inside a CMD and include experimental I/O. An elapsed-minus-active difference does not identify capture error or instrumentation overhead on its own. Native/fake active-time thresholds, profiler uncertainty and actual simulator step acceptance remain distinct. This script does not declare overall timing acceptance.

## CPU verification

Environment: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13.

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/performance/test_dense_compute_comparison.py tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/profiler/test_dense_capture_steps.py
```

Expected and observed: **44 PASS in0.31s**. New checks13/13 also passed alone in0.33s. They verify15ms complete-step union despite20ms overlapping phase sum;100ms event versus80ms active remains a20ms diagnostic difference; complete-step medians101/20ms aggregate60.5ms; zero references remain undefined; all48 captures are required; eight missing/duplicate/window/work/export/native-qualification faults are rejected. Python3.9 AST and `git diff --check`: PASS.

An initial combined test command referenced a nonexistent `test_dense_native_timing.py` and exited4 without running tests; inspected the actual test paths and ran the command above. No implementation change was made for that command error.

## Pending GPU validation

The native observer rerun and subsequent formal fake runs have not yet produced qualified matched timing. The comparison CLI will consume their actual reports and SQLite traces after completion. Exact intended command:

```bash
/opt/conda/envs/megatron_env/bin/python tests/integration/megatron_fidelity/analyze_old_dense_controls.py --fake-controls task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_formal_fake_1113a.json --native-controls task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_scoped_1113a.json --native-compute task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_scoped_compute_1113a.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_matched_compute_1113a.json --compute-relative-tolerance 0.05
```

This is a prepared command, not an executed accuracy result. Simulator step, Qwen, overlap, pinned-target migration, B full fake, A and reusable skills remain unfinished.
