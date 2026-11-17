## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded observed status-scalar repair, fixed eight-input arithmetic, regression results and rejected expert layout. |

# Target Qwen status scalar replay

The observed scalar arithmetic is now supported. Full original TP qualification and expert-buffer reconstruction remain pending; no timing pass is claimed.

## Commands and environment

Working directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.
Runtime: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, Torch2.11.0+cu130; no conda changes.

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q tests/unit_tests/profiler/test_target_qwen_operands.py -k native_status --basetemp=/data/ycfeng/tmp/sc26-status-scalars-red-20261117
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q tests/unit_tests/profiler/test_target_qwen_operands.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_target_qwen_operand_submission.py --basetemp=/data/ycfeng/tmp/sc26-reductions-verified-20261117
```

Logs: `/data/ycfeng/tmp/sc26-status-scalars-red-20261117.log` and `/data/ycfeng/tmp/sc26-reductions-verified-20261117.log`. Final affected-suite rerun after restricting the supported group to the observed eight-member case used basetemp `/data/ycfeng/tmp/sc26-reductions-final-20261117` and log with the same prefix:36passed in2.74s.

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Original missing coverage | New regression fails before repair |5failed/3deselected | Reproduced |
| Related capture/qualification/replay suite | Every rank uses current local input; changed originals rejected; one fixed scalar tree; no tolerance widening |36passed in3.38s | PASS |
| Retired native replica prerequisite | Current personal job Succeeded and saved containers exit0 permit CPU submission; saved exit1 refused | Actual-cwd callback/failure-injection regression passes | PASS, mocked platform |
| Eight-input native scalar arithmetic | One common tree across all15calls |275common trees; qualifier publishes one; replay evaluates original operands | PASS, scoped original scalar evidence |
| Source-derived expert layout | Complete native output hash match | Both81999360/82000384-element hashes differ | FAIL, hypothesis rejected |
| Old failure publication identity | Cloud hash equals preserved local failure JSON | Both exact | PASS |

CPU diagnostic command and exact image/source identities are in `target_qwen_reduction_diagnosis_submission_20261117b.json`. Job `exp-1117-204938-433384` completed with saved exit0 and unchanged sources. Its canonical cloud result is `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_reduction_diagnosis_20261117b/diagnosis.json`. Canonical/local identity for that new diagnostic is not independently re-read yet.

Scalar arithmetic deliberately preserves one fixed expression per group across the complete capture. It makes no claim about the unique NCCL algorithm. The first common tree in the original fifteen-call diagnosis was `(((((((0+7)+6)+5)+1)+3)+4)+2)`. Qualification can choose any single expression that passes every captured call; native output tensors are never used as replay values.
