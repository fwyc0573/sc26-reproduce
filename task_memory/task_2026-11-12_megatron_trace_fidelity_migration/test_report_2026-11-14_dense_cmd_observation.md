# Matched Dense CMD comparison and native Nsight preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Added complete strict CMD-only comparison support and qualified native CMD-on/Nsight-on commands. |

## Purpose and behavior

The current matching Dense measurements have CMD-on/Nsight-off samples. The existing comparison tool previously required fake activity analysis containing both on/on_nvtx modes, preventing direct use of those complete strict CMD-only captures. It now accepts `--fake-controls` through the same comparator and an explicit `--modes on` coverage requirement. It validates completed strict work, every required rank/repetition, sample identity and coarse-operation completeness. It preserves all elapsed samples and reports GPU-active/pure-compute/formal qualification as unestablished. Existing fake-compute input and its default two-mode requirement remain supported. Completed Nsight export entries are skipped as in the existing capture runner; they are not rank samples.

The native runner now supports `on_nvtx`, retaining CMD timing while enabling the existing Nsight/NVTX observer. Old code at e16fe73 actually rejects that choice with argparse exit2 (`/data/ycfeng/tmp/megatron-native-cmd-nsight-baseline-1114bw.log`). New actual dry-run produces three commands with5warmup/10measured, traceStart6/trainIters15, doTraceTrue and native phase observation. No source timer, launch gap, compute value, operation schema or acceptance tolerance changes.

## Validation

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_cmd_comparison.py tests/unit_tests/profiler/test_dense_capture_steps.py tests/unit_tests/profiler/test_cmd_trace_controls.py
```

Local initial run:2failed/56passed5.35s; the new test fixture omitted the native per-rank execution_completed marker required by the actual existing work verifier. Fixing the fixture gives58passed2.54s. Missing ranks, duplicate runs, missing steps, ordinal changes, strict-work failure and missing requested on_nvtx coverage are rejected. Complete synthetic native/fake elapsed comparisons match exactly without an activity claim. Actual native command preparation keeps CMD/Nsight in the same window.

Company0GPU/8CPU/64GB job `exp-1114-173505-141263`, owner95959 exit0, companyimage/Python3.9.18/Torch2.1.2:58passed2.39s; actual compiled dataset helper imported, real120native samples parsed, three actual on_nvtx commands prepared. Nsight2024.4.2.133 is installed. RJob/replicaSucceeded, containerexit0/restart0; independent personalAPI verifies creator/image/localNFS and379unchangedsourcehashes, releasing the reader. Receipts: `dense_cmd_observation_cpu_submission_1114bw.json`, `dense_cmd_observation_cpu_1114bw.json`, `ended_owner_verification_1114by.json`. Cloud tests/business: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_cmd_observation_cpu_1114bw/`.

After CPU release, the existing raw on_nvtx export-entry shape was checked and its non-rank entries are now excluded from normalization. The additional regression passes locally with the same affected command:59passed3.85s; three changed Python files parse with Python3.9 grammar and the diff is clean. This additional normalization branch was not included in the58companyCPUchecks; it is not imported by the native GPU runner. The native command/capture/core sources qualified on CPU remain unchanged.

Raw logs: `/data/ycfeng/tmp/megatron-cmd-matched-observation-{1114bu,1114bv,1114bz}.log`, `/data/ycfeng/tmp/megatron-dense-cmd-observation-cpu-launch-1114bw.log`. Exact worker/launcher: `/data/ycfeng/tmp/megatron-dense-cmd-observation-cpu-{worker,launch}-1114bw.py`.

## Remaining checks

Actual fake `exp-1114-173019-582059` remains the unique oneH800 strict CMD measurement, node0162,343sources frozen. Complete fake captures, scalar metadata/replay integrity, native/fake phase comparisons and complete-step simulation are pending. Native on_nvtx GPU evidence is prepared for a separate node; any profiler perturbation remains distinct from the unperturbed step reference. CPU command tests cannot establish launch/stream evidence or timing PASS. Formal/default/overlap/migration/B/A remain unfinished.
