# Completed native attribution and merged metadata evidence

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Explained all residual activities by source; fixed late loss-scale root labelling and one observer norm read; defined the explained-residual check for the GPU recapture. |
| 2026-11-19 | Corrected sample5 residual counts from the retained raw per-rank report; marked the old GPU status as historical. |
| 2026-11-19 | Archived completed native three-repetition attribution, residual activity diagnosis and consolidated 38-test result. |

Native measurement and CPU attribution completed; complete compute attribution remains FAILED. Actual fake/simulator accuracy remains TODO. Four verified metadata slices are integrated through91c8356, and the merged38-test regression suite passes (2.44s, completed tool session2180).

| Check | Passing condition | Actual | Result |
| --- | --- | --- | --- |
| Native capture protocol | 3 repetitions ×4 ranks ×15 steps, 5 warmup +10 measured | 180 total /120 measured rank-steps | PASS |
| Native source release | All1826 sources unchanged; personal creator/image/local NFS, worker0/restart0/owner0 | Independently verified | PASS |
| CPU attribution completeness | All3 repetitions contain40 measured rank-steps | Exact | PASS |
| Complete attribution | Zero unknown activities | 5100:1260 kernels +3840 memory activities | FAIL |
| Launch provenance | Zero orphan correlations and unclassified compute activities | Both0 | PASS |
| Original observer correction hypothesis | Fewer than historical22080 unknown activities | 5100, reduction76.902173913% | PASS |
| Residual diagnosis | Read exact native SQLite for repetition0/sample5/all4 ranks | Rank0/1 each5 kernels; rank2/3 each16 kernels; each rank32 memcpy | PASS, diagnosis only |
| Independent CPU source releases | Attribution5 sources; residual diagnosis3 sources; exact terminals/container0/owner0 | Verified | PASS |
| Active code consolidation | PP/optimizer/synchronousDP/TP+embedding changes integrated; related38 regressions pass | 75eb850/a16849d/42fae24/91c8356;38 passed2.44s | PASS |

The profiled distributed-step median is607.0576850324869ms, compared with367.8523078560829ms for the retained unprofiled reference on the same four physical GPUs. Absolute difference239.205377176404ms, relative difference65.02755917736142%. The three profiled repetition medians are635.9549202024937/549.197061/607.0576850324869ms. These are Nsight perturbation observations, not a causal estimate of capture overhead or the formal5%/10% comparison.

The remaining kernel names and enclosing aten ranges are diagnostic evidence only. Native schedules allocate one integer total_num_tokens scalar and add four returned microbatch counts; this is consistent with the observed fill +four integer add kernels but does not establish complete call provenance. The32 memcpy call sites remain unproven. No kernel-name classifier, arbitrary factor, event-gap subtraction or output substitution was introduced.

Exact commands and retained artifacts:

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-nvtx-launch-20261119d.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-native-unknown-20261119zzau.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-two-cpu-20261119zzar.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-and-live-20261119zzaz.py
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
```

The original native launch identity isexp-1119-010223-262756; CPU attribution identityexp-1119-135805-733478; residual readerexp-1119-141408-072779. Local launcher Python3.10.6/brainpp2.8.6; worker Python3.12.13/Torch2.11.0+cu130/pytest8.4.1; merged local pytest8.3.5/Python3.10.6. Exact attribution command is retained in the corresponding submission receipt (full raw receipt remains local).

[Native business](target_dense_native_nvtx_business_20261119d.json), [selected attribution](target_dense_native_attribution_20261119zzav.json), [native release](target_dense_native_nvtx_release_20261119zzam.json), [CPU attribution release](target_dense_native_nvtx_compute_release_20261119zzar.json), [residual selected evidence](target_dense_native_unknown_selected_20261119zzbe.json) and [residual reader release](target_dense_native_unknown_release_20261119zzaz.json) bind exact identities and source/report hashes. Large SQLite/Nsight/launches reports remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_nvtx_20261119d`.

Historical snapshot at initial report publication: exp-1119-141407-484522 read1669 frozen active sources and used1/8H800. It has since completed and released its sources; actual Dense four-rank metadata passed. The complete simulator then proved missing get_batch capture. See current plan.md/progress.md and the batch capture report for live work. The formal48-command matrix remains unsubmitted/stale; accepted20 logical ranks/300 strict-state steps are preserved.

## Residual activity explanation and late-root correction (2026-11-19)

Codex request `08815988-244a-4fda-87b2-eea4a9914527` ([report](codex-implement-08815988-244a-4fda-87b2-eea4a9914527/implementation.md)) traced every residual activity of repetition 0/sample 5 to native source, using the retained [residual JSON](target_dense_native_unknown_20261119zzau.json), the pinned target source and CPU execution of the actual native schedule, `train_step` and reporting helpers. This is source and CPU evidence; CUDA confirmation comes from the next GPU capture.

| Group (per rank, per sample) | Ranks 0/1 | Ranks 2/3 | Native source | Native CMD scope | Status |
| --- | ---: | ---: | --- | --- | --- |
| Batch host-to-device copies (5 fields × 4 microbatches) | 20 memcpy | 20 memcpy | `pretrain_gpt.py:147` | get_batch | Covered by the committed get_batch capture (d077820); not present in the historical capture |
| Late loss-scale `MulBackward0` (mul + sum-reduce × 4) | 0 | 8 kernels | `schedules.py:570-571` | backward_step | Fixed now: labels follow the actual autograd entry |
| `total_num_tokens` fill + 4 adds | 5 kernels | 5 kernels | `schedules.py:2357, 2397, 2444` | none | Native schedule bookkeeping |
| End-of-step loss reporting (cat, sum, div) | 0 | 3 kernels | `training.py:3601, 3603` | none | Native reporting |
| Scalar bookkeeping (rerun decision, samples-seen, update-success, grad-norm stat) | 10 memcpy | 10 memcpy | `rerun_state_machine.py:268-270`, `training.py:3287-3294`, `common_utils.py:379-404` | none | Native reporting |
| Observer grad-norm reads | 2 memcpy | 2 memcpy | `core020_capture.py` optimizer wrapper | none (observer) | Reduced to 1 by converting the norm once |

Spot check by Claude from the residual JSON: every rank has 24 `aten::to` copies (20 batch + 4 scalar constructors) and 8 `aten::item` reads; the 4 mul and 4 sum-reduce kernels on ranks 2/3 sit inside `autograd::engine::evaluate_function: MulBackward0`.

Changes: `core020_capture.py` binds backward provenance to the actual graph passed to `torch.autograd.backward` / `schedules.custom_backward` inside the backward_step CMD, after native loss scaling, only when phase labelling is on; `cmd.py` accepts tuple roots; the optimizer wrapper converts the grad norm once. New regression `tests/unit_tests/profiler/test_core020_backward_provenance.py` fails 3/6 against the previous sources (Claude rerun) and passes 6/6 now; probe `tests/integration/megatron_fidelity/probe_target_loss_scale_provenance.py` runs the pinned native `backward_step`/`custom_backward`. Claude reruns: profiler suite 56 passed in 2.32s, 41-test simulator set 41 passed in 2.13s, `TARGET_LATE_ROOT_PROVENANCE_PASS 4`, `TARGET_CAPTURE_CPU_PASS 8`.

Decision (Claude, within the existing scope): the attribution check for the next capture changes from "zero unknown activities" to "zero unexplained activities". Every activity must lie in a CMD scope or in one of the source-identified out-of-CMD native groups above, with exact per-sample counts: ranks 0/1 5 kernels + 11 memcpy, ranks 2/3 8 kernels + 11 memcpy. Their counts and GPU time are reported per rank, never attributed to a neighbouring CMD. Estimated GPU time from the retained sample is about 30-40 µs per rank-step, about 0.01% of the 367.85 ms reference step. Thresholds (compute ≤5%, step ≤10%) and the protocol are unchanged. Adding new CMD names for this bookkeeping would change the trace vocabulary and simulator for no measurable accuracy gain.
