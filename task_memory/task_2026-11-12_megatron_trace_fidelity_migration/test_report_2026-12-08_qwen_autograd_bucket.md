# Ticket 10: identifying the bucket trigger during native backward on CPU

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Checked target backward, gradient accumulator hooks and DDP readiness in the selected rank/iteration/microbatch. |

`observe_qwen_bucket_backward.observe_native_backward` binds the original operand evidence to the runtime expert buffer, parameter order, DP group and learned readiness counts. It installs instrumentation at the selected backward and keeps it through the end of that training step. Counts taken at backward return distinguish observations within the backward from later entries. The shared `observe_ready_hooks` still records the parameter active at the actual call into `start_grad_sync`; a null entry alone does not identify which caller entered synchronization.

The run used the pinned target `685fb8b`, its `schedules.backward_step` and `DistributedDataParallel._make_backward_post_hook`, Torch's CPU autograd engine and a real native bucket group. The scalar model, outer step driver, group identity and communication transport are fixtures. The test did not run an eight-rank Qwen step or measure a CUDA stream. This context manager is available to the eventual diagnostic launcher, which is not yet qualified.

| Expectation | Observation |
| --- | --- |
| Ignore the five prefix iterations and the same iteration on another rank | PASS: one window among seven fixture steps. All returned their original result and the wrappers were removed on exit. |
| Observe rank 0, step 5, backward 7/7 on the operand evidence's expert DP group `[0,2]`, bucket 0 | PASS: 8 backward calls in the selected step, 55 named registrations in the final call, one synchronization entry before backward returned. |
| Record which parameter entered synchronization, preserving the gradient values | PASS: `decoder.layers.5.mlp.experts.linear_fc2.weight15` was the last registration and the sync caller in this CPU graph. All 55 accumulated gradients matched their analytical value after 56 backward calls, and seven fixture transports issued and completed. The candidate dependent on EP 321 is in **layer 4**, not the CPU graph's trigger in layer 5. |

Host `kun-workspace-vgen2`, CPU only, Python 3.12.13, Torch 2.11.0+cu130. Run in the overlap worktree with a new output file:

```sh
O=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-overlap-clock
T=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-r0/execution
cd "$O/tests/integration/megatron_fidelity"
env TMPDIR="$S" CUDA_VISIBLE_DEVICES='' PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$PWD" /data/ycfeng/envs/megatron-core020-cu130/bin/python -B probe_qwen_autograd_bucket.py --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --output "$O/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_ep_bucket_20261208_autograd_cpu.json"
```

The complete event order is in `qwen_ep_bucket_20261208_autograd_cpu.json`. No numerical prediction or hardware synchronization order follows. The CUDA consumer of the actual inverse-combine and FC2 grouped wgrad still needs a device witness, and the physical launcher must preserve the original initial state and schedule.

Independent milestone review: AGY `gemini-4-carbon-medium`, read-only plan mode, was asked to inspect the host attribution, window and evidence limits. `timeout 230s /home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print ...` returned 124, stdout empty, stderr `error: interrupted`. No independent verdict; no resubmission or alternative model. Prompt and raw outcome: `$S/qwen-milestone-prompt.txt`, `$S/qwen-review.{md,err,exit}`. The executor independently checked the raw 55 identities, count transitions, the trigger and unchanged accumulated gradients. Phase checkpoint: delivery task `check_progress_2026-12-08_dense_strict_execution.md`.
