# Phase M strict owner evidence and release boundary

## Modification History

| Date | Summary of Changes |
| --- | --- |
| 2026-12-07 | Recorded three rank0 strict worker PASS results, platform terminal evidence, and the host-side release verification boundary. |

This report records operational diagnostic evidence for Ticket09/10. It does not establish formal timing fidelity, numerical bounds, all-rank completion, or MG admission.

## Acceptance boundary

The three rank0 strict children each completed the unchanged 5 warmup + 10 measured + 1 repetition protocol. Each worker business report is PASS, execution_completed=true, source_hashes_unchanged=true, and its strict command returned 0. Each RJob is Succeeded with owner exit 0 and restart count 0.

The original host launcher could not complete `release_measurement` because the launcher host cannot read the worker cloud path `.../capture/samples/business.json`; each original receipt therefore retains `freeze_released=false` and its exact `release_error`. The worker-side PASS and platform terminal result remain valid observations. The three attempted 0-GPU supplemental verifiers were stopped after bounded diagnosis: one lacked `EXP_ID` before submission, one mounted the worktree over the runtime environment and exited 127, one used a worker path without `loguru`, and the final stdlib-only attempt used a host `/data/ycfeng/tmp` interpreter path absent in the worker. No GPU was allocated by any supplemental verifier and no original receipt was rewritten.

| Case | Marker | RJob | Worker child | Platform | Source recheck | Host release |
| --- | --- | --- | --- | --- | --- | --- |
| `expert_replicas` | `20261207m1expert2` | `exp-1207-161329-941694` | `[('strict', 'PASS', 0)]` | `Succeeded/exit0/restart[0]` | `True` | `freeze_released=False; Missing prepared CPU/native prerequisite: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/phase_m_allocation_measurement_expert_replicas_20261207m1expert2_rank0_strict/capture/samples/business.json` |
| `tensor_parallel` | `20261207m1tp1` | `exp-1207-161848-832997` | `[('strict', 'PASS', 0)]` | `Succeeded/exit0/restart[0]` | `True` | `freeze_released=False; Missing prepared CPU/native prerequisite: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/phase_m_allocation_measurement_tensor_parallel_20261207m1tp1_rank0_strict/capture/samples/business.json` |
| `expert_replicas_overlap` | `20261207m2qov3` | `exp-1207-162022-977525` | `[('strict', 'PASS', 0)]` | `Succeeded/exit0/restart[0]` | `True` | `freeze_released=False; Missing prepared CPU/native prerequisite: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/phase_m_allocation_measurement_expert_replicas_overlap_20261207m2qov3_rank0_strict/capture/samples/business.json` |

## Evidence files

The full worker business, observation journal, plan and submission receipt remain in the task directory and cloud directory. This report records their local SHA256/size for reproducibility; large raw business files are intentionally not duplicated into Git.

- `expert_replicas`: business `3b91ed6b8a43564d0acbec0a8c32073b1f283376939768c71e1bb49ecb839387` (2410870 bytes); submission `551d508a5801bd46af1d99fb9fdb7fa697cf04c39d627fac9f2001cfbafb0d9d` (515106 bytes); observations `cc9f2b9a99576bf8c0075c6d1600b878db24ed46569fd180ef308431c60c0a33` (6916 bytes).
- `tensor_parallel`: business `814423b2b8f63ea4b57075ed1a708da0e4a32b6d629f6546d2a6f987a57c6f9c` (5521791 bytes); submission `7ae72a71d6a5e62798c5ba6580af1b77a4f84850deb7adac3d7920ca468bb07e` (515050 bytes); observations `8aeab00c760ace5489ee6c4b51771e3e474f205683d2581da48a28069a9e941d` (6882 bytes).
- `expert_replicas_overlap`: business `629f241b7878d7ffb6be8d753c934c1fbfcaf365e9f4055c364448609ffc60b4` (2410467 bytes); submission `4715e57606c119a14d3b3b905c3a9946b3bffbf04b371b051856addabdc297e2` (2712253 bytes); observations `8c692dfc77fb472c9d982a7f96832b26ca2b260afe64ef4513c670972899a9bd` (7062 bytes).

## Limits and next route

The results are operational strict observations only. Complete source release/readback, all ranks, three repetitions, matched native/fake comparison, simulator step comparison and the 5%/10% acceptance rules remain open. Dense native acquisition is now terminal-successful; its fresh-input CPU qualification is the next independent step.
