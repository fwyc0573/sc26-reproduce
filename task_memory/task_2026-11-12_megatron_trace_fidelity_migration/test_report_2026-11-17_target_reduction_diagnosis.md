## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded actual zero-GPU reduction diagnosis and source release. |

# Target Qwen reduction diagnosis

P5b diagnosis completed; qualification remains FAILED for both cases.

## Commands and environment

- Launcher: `source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh; "$STEPMIND_PYTHON" -u /data/ycfeng/tmp/sc26-submit-reduction-diagnosis-20261117.py`. Actual owner log `/data/ycfeng/tmp/sc26-reduction-diagnosis-owner-20261117b.log`; first pre-submission replica404 log retained as `...20261117a.log`.
- Actual worker command/image/runtime/source hashes: `target_qwen_reduction_diagnosis_submission_20261117a.json`.
- Diagnostic script: `tests/integration/megatron_fidelity/diagnose_target_qwen_reductions.py --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_1117l --ring-schedule <task>/qwen_window0_qualified_ring_1115i.json --threads 16 --chunk-elements 1048576 --output /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_reduction_diagnosis_20261117a/diagnosis.json --local-report <task>/target_qwen_reduction_diagnosis_20261117a.json`.
- Actual runtime Torch2.11.0+cu130, mounted Python3.12.13;0GPU/16CPU/64GB/codesign. No conda change.

## Expected and actual

| Check | Prediction | Actual | Verdict |
| --- | --- | --- | --- |
| Original failed reader source identities | All preserved hashes exact, owners absent |1675 TP/1676 expert exact; both old PIDs absent; personal job creator/NFS/Stopped verified | PASS, released |
| TP unsupported group | Actual manifests identify new group | Eight members: int32 scalar SUM, FP32 scalar SUM, int32 scalar MAX | Reproduced missing coverage |
| Expert historical ring | Complete output identity comparison reproduces failure | Old SIMPLE16x524288/min1024/cycle0123 does not match first81999360-element FP32 output | Reproduced mismatch |
| Fixed whole-buffer sum trees | A single tree might explain target output | None of15 four-input trees matches the complete output hash | Hypothesis rejected |
| Diagnostic execution | All original selected inputs hash exact; completed report | exp-1117-204349-356346 Succeeded; saved container exit0; launcher exit0; all original hashes unchanged | PASS, reader released |

Results: `target_qwen_reduction_diagnosis_20261117a.json`; release evidence: `target_qwen_failed_operand_release_20261117.json`. Original failed qualification JSONs and launcher receipts remain retained. The partial diagnostic does not qualify all native reductions. Canonical cloud/local equality is still pending independent comparison.

## Next hypothesis and limits

NCCL v2.28.9-1 `src/device/all_reduce.h` runRing uses channel-local contiguous gridOffset/channelCount and tail chunks aligned to16/sizeof(T). `src/enqueue.cc` constructs countLo/countMid/countHi partitions. The historical replayer uses a global interleaved loop and1024-element tail alignment. This source difference motivates a target-layout probe; it does not establish which NCCL algorithm/channels were selected in the actual run.

Primary sources: https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/device/all_reduce.h and https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/enqueue.cc . No timing prediction or accuracy threshold is evaluated in this CPU diagnosis.
