# TP gradient-finalization capture and simulation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Consumed the actual H800 primitive, verified terminal identity and seven hashes, and released its source freeze. |
| 2026-11-13 | Connected the missing fake finalization call and verified compute/communication sequencing. |

Evidence: old_qwen_native_tp0_finalization_provenance_1113n.json shows real flatten/cat, TP all-reduce and D2D copies. Inspection confirms fake training manually finalizes DP and never calls this layernorm finalization function. Its original physical-TP guard would also skip logicalTP2 in physicalTP1.

The shared _allreduce_layernorm_grads now resolves TP through the existing logical/physical mappings function and uses the existing _reduce/reduce_wrapper path. Both native finalize_model_grads and fake training call it. A coarse tp_allreduce CMD records flatten/copy under compute and the existing decorated reduction under communication. Fake rank/stage identities come from fake_current_rank_id/pp_rank; native identities retain simu_rank/simu_stage_id. Singleton TP does not create an operation. Existing fake communication bypass is preserved.

The simulator's existing sub-operation decomposition now includes tp_allreduce through one operation/parallelism table, shared by four existing decisions. Local compute precedes and follows the predicted collective. A command with communication children does not create a duplicate parent communication in simulation. The trace keeps its coarse command identity as a zero-cost container when its children cover its work. Existing forward/backward/DP/EP behavior is covered by regressions; no trace schema, numeric scaling or optimizer semantics changed.

Commands:

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/test_layernorm_gradient_finalization.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-tp-finalization-module-launch-1113p.py
TMPDIR=/data/ycfeng/tmp timeout 60s /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_profile_parser_legacy_free.py megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py tests/unit_tests/test_layernorm_gradient_finalization.py tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/performance/test_active_compute_trace.py
```

Host AST function/caller regressions:6/6PASS1.59s,Python3.10.6/Torch2.1.0+cu121. Tests cover SP/QK selection, exact local copy after a mocked reduction, exclusion of unrelated gradients, singleton behavior, logical rank/stage and the fake caller's DP-to-optimizer ordering.

Company module regression exp-1113-205840-262433:0GPU/8CPU/32GB/codesign, exact company image and current local NFS, personal creator; Succeeded/container0/restart0/owner56833exit0,7 source/input hashes unchanged and released. Python3.9.18/Torch2.1.2. Actual imported finalizer bytecode with the same mocked reduction/CMD operands passes6/6. This verifies production imports and code, not physical GPU work.

Simulator and related regressions:104/104PASS4.07s on Python3.12.13/Torch2.11.0/pytest9.1.1. The new synthetic timeline has2ms compute,3.25ms backend collective,3ms compute: expected and actual8.25ms, absolute error0ms, relative error0. It specifically verifies copy starts at5.25ms after communication and only one collective is predicted. This is a simulator contract check, not a real-training timing comparison.

Initial checks revealed an incorrect test attribute assumption (children are in the Stage operation list), duplicate coarse TP communication, and an incorrect expected initial backend duration. The production duplicate was fixed through the existing composite handling; test assumptions were corrected. No GPU job ran the unverified simulator version.

Actual H800 primitive completed: `exp-1113-210655-002424`, Python3.9.18/Torch2.1.2/CUDA12.1, NVIDIA H800 UUID `GPU-8ac61165-85ce-cf46-965e-301fb007ee42`. Physical world size1, logicalTP2, logical rank7/stage1, two separately allocated1024-element FP32 gradients. Both gradients remain exact. The actual command includes a2048-element flattened input and exactly one nested `reduce_wrapper` TP all-reduce metadata record; a physical `torch.distributed.all_reduce` call would raise. This establishes the local flatten/copy and communication-bypass path. Recorded coarse duration6.52ms includes this first-use primitive and is not a formal model compute sample.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-tp-finalization-gpu-launch-1113q.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-consume-jobs-1113r.py
```

Personal API reinspection confirms creator `i-fengyicheng`, exact approved image digest, local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`, node `gpu-h800-0002`, platform/replica Succeeded, container exit0/restart0. Launcher session26915 exited0; all seven source/input hashes remained unchanged before releasing the freeze. Expected exact gradients, one command, one collective metadata, and correct logical rank/stage all PASS. Receipt: `tp_finalization_gpu_submission_1113q.json`; business result: `tp_finalization_gpu_1113q.json`; durable cloud output: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/tp_finalization_gpu_1113q/tp_finalization.json`.

Next: complete-model TP/DP work/state matching and formal three repetitions at5%compute/10%step. The primitive and synthetic timeline do not establish full-model timing accuracy.
