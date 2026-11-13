# Native Qwen Work-Capture Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Activated the conditional launcher after its dry-run; no native job submitted yet. |
| 2026-11-13 | Prepared the retained eight-rank native audit and verified command construction. |

## Scope and reason

The existing native timing-control runner records coarse operation counts and optimizer outcomes. The existing work auditor also records parameter and optimizer fingerprints, leaf module layouts, MoE input/routes/dispatch layouts and pipeline values. This runner reuses that auditor for the two accepted Qwen cases and saves actual native pipeline activations/output gradients through its existing replay mechanism. Those observations are needed before accepting fake-versus-native timing. No native collectives are replaced and no timing result is inferred from the audit.

## Preflight command

`PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/run_old_qwen_native_work.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_work_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_native_work_1113a.json --cases expert_replicas tensor_parallel --warmup-steps 5 --measured-steps 10 --dry-run`.

Environment: Python3.12.13 on the CPU host; the actual old-worker command will select Python3.9.18/Torch2.1.2/TE1.3through the established absolute interpreter. Expected two serial native commands, each8ranks/8microbatches,5warmup/10measuredsteps,train_iters=lr_decay_iters=15,traceoff/overlapoff,existingpipelineoperandcapture andoptimizerfingerprints. Actual command construction matches all fields: PASS. Python3.9grammar anddiffchecks: PASS.

Expected runtime acceptance: every rank completes15steps, each8F/8B/1finalization/1finite successfuloptimizer and nonemptyoptimizerstate evidence; rawmodule/MoE/parameter/state/pipeline observations stay inpersonalcloud. Native/fake matching and5%/10%timing require subsequent comparison. GPUrun remains pending until the task has eight GPUs available under its total ceiling; this preparation submits no job. No timing values or errors are available.

## Conditional launcher

`bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-work-continuation-1113a.py > /data/ycfeng/tmp/megatron-qwen-native-work-continuation-1113a.log 2>&1` started session40574. The preceding `--dry-run` session19852 exited0 and verified two retained8-rank commands, existing personal-cloud paths, exact worker interpreter, and all three current GPU dependencies. Local SDK environment is Python3.10.6/brainpp2.8.6.

Receipt `old_qwen_native_work_continuation_1113a.json` remains `waiting_for_current_task_gpu_jobs`, no job name. Both corrected Qwen dependencies are now Succeeded; Dense `exp-1113-093713-924416` remains Running. The launcher reads successful terminal receipts and then uses personal Python API to require Succeeded replicas and terminated exit0 containers before requesting8H800/64CPU/256GB/codesign. This keeps the total task allocation within8. Preserve session40574 and the Dense63909/22631 launchers. Native GPU results, matching and timing are still pending.
