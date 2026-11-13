# Qwen Native Reduced Outputs and Chunk Arithmetic

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded CPU exact-mask verification and the existing queued native capture; actual payload validation is pending. |

## CPU Analysis Verification

The existing `inspect_qwen_reduction_inputs.py` now verifies actual reduced payload sizes, metadata and identities. For each four-member FP32 SUM, it records different-element counts and maximum absolute differences for all fifteen binary addition trees and saves per-element candidate sets as uint16 masks. The comparison retains existing `tensor_identity` equality, including signed-zero normalization. Masks are diagnostic evidence; replay must use a source-derived chunk schedule and local/peer operands, never select arithmetic per element from the native output.

Environment: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6, Torch2.1.0+cu121, NumPy1.24.3, zero GPUs. `TMPDIR=/data/ycfeng/tmp`, `PYTHONDONTWRITEBYTECODE=1`.

Direct CPU command imported `four_member_sums`, formed all fifteen candidates from FP32 vectors containing finite values, signed zeros and cancellation, verified each candidate bit against its own result, and round-tripped every mask through NumPy uint16 `.npy`. Expected fifteen distinct names and exact mask roundtrips; actual **PASS** for all fifteen. Existing signed-zero equality and separate raw fingerprints **PASS**. Python3.9 grammar and script `--help` **PASS**. Exact check command: `TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-reduction-mask-cpu-check-1113ab.py`; no native-output arithmetic result is claimed.

## Native Job and Pending Checks

The existing native job is `exp-1113-222840-328883`, source `d0122b0`, launcher97968. It requests eight H800/64CPU/256GB on codesign with the fixed company image and current local NFS. Consumer `/data/ycfeng/tmp/megatron-consume-native-reduced-outputs-1113z.py` verifies21 frozen files; none changed. At14:40:09Z on November13,2026, the replica had no assigned node, `PodScheduled=False`, reason `Unschedulable`, message containing `coscheduling ... member gap 1`. The queue is `codesign-default`. This is scheduling evidence, not a worker or workload failure. Launcher remains alive; do not submit a duplicate.

After successful native business/platform/owner completion and freeze release, prepared CPU launcher `/data/ycfeng/tmp/megatron-qwen-reduced-output-validation-launch-1113aa.py` validates64 input/output pairs and persists four chunk masks under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_reduction_chunk_masks_1113aa`. Installed NCCL version, actual output identities, DP4 schedule and full fake state remain unverified.

## Verification Limits

This CPU code check does not pass formal compute or step timing, complete optimizer state, migration, B/A or final skills. Preserve the5%/10% criteria and5warmup/10measured/3repetitions.
