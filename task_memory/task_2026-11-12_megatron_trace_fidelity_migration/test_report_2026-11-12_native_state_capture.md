# Native State Capture Prerequisites

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Prepared post-reduction tensor/scalar/state capture and verified CPU snapshot round-trip, moment mutation detection and command configuration. |
| 2026-11-12 | Verified completed four-rank/two-step native execution, correct FP32 norm reductions, full-state metadata and eight snapshot archive structures. |

## Purpose and limits

The saved native model run predates the model-parallel norm correction e22bb82. Its scalar norm cannot qualify the current full-model state. Pipeline activation/gradient replay alone cannot reconstruct remote DP/shared reduction outputs from hashes. This new capture uses the existing Dense B workload on four H800/codesign GPUs for two steps, with trace off and initial loss scale128. It is an explicitly perturbed numerical audit, not the formal timing protocol.

`audit_old_dense_work.py` now optionally saves actual post-DP/shared-reduction gradients before optimizer processing, retains actual model-parallel scalar all-reduce input/output, and fingerprints FP32 main weights, Adam state, model weights and scheduler state before its step. It does not inject or replace any fake gradient. Original native arithmetic is preserved. Large tensor snapshots remain under the personal cloud path; each snapshot is opened exclusively so existing evidence is not overwritten. The native audit report records completion only after training completes. `run_old_dense_state.py` reuses `old_dense_fit.py`'s actual native command and archives full audits in cloud storage with a compact local report.

Expected GPU outputs: four ranks, two steps each,4F/4B per step, finite successful updates, identical full-model norms for all four ranks per step, two post-reduction snapshots per rank (194/194/195/195 parameter records), and actual scalar reductions showing the model-parallel SUM. State equality with fake remains a later comparison, not an assumption.

## CPU verification

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-state-snapshot-check.py
python3 tests/integration/megatron_fidelity/run_old_dense_state.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_state_1112a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_state_1112a.json --dry-run
```

Python3.12.13/Torch2.11.0+cu130 snapshot round-trip, Adam moment mutation detection and overwrite rejection:3/3 PASS. Selected evidence: `native_state_snapshot_cpu_check.json`. Python3.10.6 AST and dry-run command assertions PASS: actual native PP2/DP2, four processes, two steps, trace off, loss scale128 and native reduction/state capture flags. The GPU launcher will explicitly use the qualified company interpreter `/opt/conda/envs/megatron_env/bin/python`3.9.18, not the CPU dry-run interpreter. No dependency install is in the worker path.

## GPU observations

Job `exp-1112-224742-549175`, source `b3531e4`, completed on four H800/codesign GPUs. Platform and replica: **Succeeded**. Container: **Completed**, exit **0**, restart count **0**, finished November 12, 2026 at 23:11:58 HKT (15:11:58 UTC). Launcher62712 exited0 after observing success. Personal creator and local NFS source were verified; exact submission and terminal records are `old_dense_state_1112a_submission.json` and `old_dense_state_1112a_status.json`.

Interpreter: `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18/Torch2.1.2+cu121 in the pinned company image. Four rank audits completed two steps each:4F/4B and one successful finite optimizer update per step, loss scale128, one/two cumulative unscale calls and no nonfinite scaler updates. Each step has194/194/195/195 parameter records with FP32 main weights and FP32 Adam exp_avg/exp_avg_sq fingerprints. Scheduler num_steps before its update is0 then8.

| Step | Actual FP32 model-parallel SUM | Expected norm | Observed norm, all ranks | Absolute / relative error | Result |
| --- | ---: | ---: | ---: | --- | --- |
| 0 | 345831.15625 | 588.0741077874454 | 588.0741077874454 | 0 / 0 | PASS |
| 1 | 345599.40625 | 587.8770332731157 | 587.8770332731157 | 0 / 0 | PASS |

Both actual model-parallel MAX inputs/outputs are0. The SUM is reconstructed from the two captured rank inputs with FP32 rounding; its square root exactly matches every reported native norm. Selected business report: `old_dense_state_1112a.json`. Independent validation: `old_dense_state_1112a_validation.json`.

Eight post-reduction snapshots total54,984,766,824 bytes and remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_state_1112a/native_reductions/`. ZIP storage counts and total tensor bytes match the audit shapes/dtypes for every rank/step. The validation did not read all payloads for CRC and does not prove fake/native state equality or timing accuracy.

Exact independent validation command, reading only personal cloud artifacts through the documented SSH path:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 55s systemd-run --user --scope -p MemoryMax=30G python3 -' < /data/ycfeng/tmp/megatron-validate-native-state.py > /data/ycfeng/tmp/megatron-native-state-validation.json
```

Native state and archive-structure qualification: **PASS**. Strict fake local/reduced operand and full-state comparisons remain in the separately running reduction experiment. Formal5/10/3 timing acceptance remains pending.


## Independent native repeatability

The native stage of `exp-1112-230128-180401` completed two steps on gpu-h800-0566. Comparing its audit with the original completed native audit on gpu-h800-0535 gives **8/8 rank-step comparisons exact** for batch/pipeline tensor fingerprints, pre-DP/post-DP/optimizer-input gradients, FP32 main weights and Adam moments, model weights, scheduler state, optimizer scalars and4F4B work. Norms again equal588.0741077874454/587.8770332731157. This compares already captured evidence; no additional GPU run was submitted. Selected evidence: `native_dense_repeatability.json`.

The comparison reads only the two personal-cloud native_audit/rankN.json sets under a55s/MemoryMax30G SSH scope and compares every named state field and required optimizer scalar. Exact native repeatability across these two nodes supports the numerical reference for this workload. It does not prove fake/native equality, timing stability, full payload CRC, or any additional topology/model.
