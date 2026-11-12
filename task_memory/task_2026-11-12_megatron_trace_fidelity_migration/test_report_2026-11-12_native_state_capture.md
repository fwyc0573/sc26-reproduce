# Native State Capture Prerequisites

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Prepared post-reduction tensor/scalar/state capture and verified CPU snapshot round-trip, moment mutation detection and command configuration. |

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

GPU submission:exp-1112-224742-549175,4H800/codesign, launcher62712. Creator i-fengyicheng/local NFS verified; platform Running on gpu-h800-0535. Four step0 snapshot files exist at the expected cloud paths; full execution/state verification remains pending. No model/norm/state or timing PASS is claimed.
