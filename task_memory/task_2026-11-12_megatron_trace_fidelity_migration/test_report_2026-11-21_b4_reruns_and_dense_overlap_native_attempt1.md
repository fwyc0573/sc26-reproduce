# Test report 2026-11-21 — B.4 full-profile reruns, Dense overlap native capture attempt 1, milestone 2a review

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-21 | First version: B.4 reruns PASS, Dense overlap native capture attempt 1 FAIL in teardown with root cause, milestone 2a review checks. |

## Environment

- Repository: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`.
  - Attempt 1 and the B.4 reruns ran from `7358300`; the milestone 2a merge and the teardown fix are `4cebcb3`.
- Local CPU checks: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, Python 3.12.13, Torch 2.11.0+cu130, with `CUDA_VISIBLE_DEVICES=` and `PYTHONDONTWRITEBYTECODE=1`.
- GPU worker: image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, target Megatron `core_v0.20.0` @ `685fb8bd970185e9ac3283fe32a5d6667bf4b268` from `/data/ycfeng/tmp/megatron-target-685fb8b`.
- Platform submissions, platform queries and cloud-volume reads ran through `/ds4-exec` (Pi, label `b3m1-gpu-1121a`, prompt `/data/ycfeng/tmp/ds4_runs/prompts/b3m1-gpu-1121a.md`). Logs: `/data/ycfeng/tmp/b3m1-gpu-20261121/`.
- `T` below is `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`.

## 1. B.4 single-H800 full-profile fake reruns — PASS

Purpose: confirm the two committed B.4 gate fixes on real workers. The fixes are that first-batch DDP bucket events are emitted, and that the gradient norm is recorded without being a pass condition under fake process groups (fake collectives move no data, so receive buffers are uninitialized and the norm is Inf or NaN).

Command per case (through the StepMind Python `RJobBackend`, `STEPMIND_BACKEND=rjob`):

```
$STEPMIND_PYTHON -B tests/integration/megatron_fidelity/submit_target_full_profile_fake.py \
  --case {gpt175b,qwen3_a30b} --rank 0 --marker {b4rerun_gpt,b4rerun_qwen} \
  --output-directory $BASE/{rerun_gpt175b_rank0,rerun_qwen3_a30b_rank0} \
  --submission-report $T/target_full_profile_fake_submission_20261121b4rerun_{gpt,qwen}_rank0.json
```

with `BASE=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261121`.

| Field | Expectation | GPT-175B | Qwen3-A30B | Verdict |
| --- | --- | --- | --- | --- |
| Job name | — | `exp-1121-190146-702587` | `exp-1121-190406-296757` | — |
| Terminal phase | Succeeded | Succeeded | Succeeded | PASS |
| Replica exit code / restarts | 0 / 0 | 0 / 0 | 0 / 0 | PASS |
| `owner_exit_code` | 0 | 0 | 0 | PASS |
| `freeze_released` | true | true | true | PASS |
| `source_hashes_unchanged` | true | true | true | PASS |
| `execution_completed`, `passed`, `error` | true, true, null | true, true, null | true, true, null | PASS |
| `step_counts` | all microbatches, one optimizer step | forward 48, backward 48, optimizer 1 | forward 32, backward 32, optimizer 1 | PASS |
| `pipeline_trace_counts` | matches microbatches | send_forward 48, recv_backward 48 | send_forward 32, recv_backward 32 | PASS |
| `gradient_bucket_count` | > 0, every event `completed` | 38, all completed | 4, all completed | PASS |
| Bucket event iteration | all `iter 0` (first batch) | all `iter 0` | all `iter 0` | PASS |
| `gradient_bucket_world_sizes` | plausible for the configuration | `[16]` | `[1, 4]` | PASS |
| `optimizer.update_successful` | true | true | true | PASS |
| `optimizer.grad_norm` recorded, `grad_norm_finite` | recorded, false under fake groups | `Infinity`, false | `NaN`, false | PASS |
| PASS marker in log | present | `TARGET_FULL_PROFILE_FAKE_PASS gpt175b 0 {...}` | `TARGET_FULL_PROFILE_FAKE_PASS qwen3_a30b 0 {...}` | PASS |

Observed GPT-175B memory line: `[Rank 0] (after 1 iterations) memory (MB) | allocated: 49047.54 | max allocated: 49047.54 | reserved: 52982.00 | max reserved: 52982.00`.

Verification limits, stated as observations:

- The receipt fields in the table (`owner_exit_code`, `freeze_released`, `source_hashes_unchanged`, `terminal`) were read directly from the two local receipt JSONs in `$T`.
- The business fields were read by Pi from the worker business JSON under each cloud output directory; the cloud volume is not readable from this host, so those values are Pi-reported rather than independently re-read here.
- The Qwen3-A30B worker log retained 1451 lines and contains no peak-memory line. This repeats the gap seen in the earlier Qwen pilot and is not a new regression. Peak memory for Qwen3-A30B therefore remains unmeasured.
- These runs use fake process groups. They are functional evidence only: no timing, no numerical accuracy, and no communication claim.

**B.4 both full profiles are functionally PASS.**

## 2. Dense overlap native operand capture, attempt 1 (`20261121b3inputs`) — FAIL in teardown

Submission: `submit_target_overlap_operands.py --case dense_overlap --cpu-qualification $T/target_dense_overlap_operand_cpu_20261121b3inputs.json`, 4 H800, 32 CPU, 256 GB, 1796 frozen sources, `gpu_admission.blockers` empty. Job `exp-1121-185703-082865`, created 10:57:03 UTC, node `gpu-h800-0618.host.platform.shaipower.com`, creator `i-fengyicheng`.

### What succeeded

| Item | Expectation | Actual | Verdict |
| --- | --- | --- | --- |
| Rank reports | 4 ranks, `execution_completed` true | 4 ranks, all true | PASS |
| Steps per rank | 15 | 15 (60 rank-steps) | PASS |
| `bucket_layout_source` | `native_grad_data_tensor_identity` | as expected on every rank | PASS |
| `optimizer_norms_finite` | true | true | PASS |
| Operands written | reductions and pipeline operands per rank | 485 GB total, 102 GB of reductions per rank | PASS |
| Training completion | validation loss printed at iteration 15 | printed | PASS |

Observed DDP bucket layout, which is the authority the fake replay binds to:

| Ranks (DP group) | `bucket_layout` rows | Per-step `ddp_bucket_collectives` | Collectives at step 0 / later |
| --- | --- | --- | --- |
| 0 and 1, group `[0,1]` | 65 | 65 for every step 0–14 | 72 / 71 |
| 2 and 3, group `[2,3]` | 1 (single bucket of 3 431 800 832 elements) | 1 for every step | 21 / 20 |

This asymmetry is native Megatron semantics, not a defect: `megatron/core/distributed/distributed_data_parallel.py:176` sets `self.bucket_size = None` when `disable_bucketing or pp_rank > 0`, so only the first pipeline stage buckets its gradients. The explicit `--ddp-bucket-size 10000000` therefore produces 65 buckets of 16.8M–67.1M elements on stage 0 and one whole-stage bucket on stage 1. The simulator will have to reproduce this: on non-first pipeline stages the data-parallel gradient exchange is a single large collective with no bucket-level overlap.

### What failed, and the root cause

All four ranks printed the final `TARGET_NATIVE_CAPTURE .../samples {0,1,2,3}` line at 12:40:59 UTC, after every report and operand had been written. Then, from `/data/ycfeng/tmp/b3m1-gpu-20261121/dense_native.log.copy`:

```
[rank0] 12:40:59 Warning: WARNING: destroy_process_group() was not called before program exit, which can leak resources.
[rank3] 12:50:59 [PG ID 5 ... MODEL_PARALLEL_GROUP] Future for ProcessGroup abort timed out after 600000 ms
[rank0] 12:51:02 [PG ID 2 ... DATA_PARALLEL_GROUP_WITH_CP] Future for ProcessGroup abort timed out after 600000 ms
[rank0] 12:54:21 ProcessGroupNCCL's watchdog got stuck for 480 seconds without making progress ...
[rank0] 13:02:21 Terminating the process after attempting to dump debug info, due to ProcessGroupNCCL watchdog hang.
```

followed by SIGABRT on all four ranks and `torch.distributed.elastic.multiprocessing.errors.ChildFailedError`, container exit 1.

Root cause: Megatron's `pretrain` leaves its NCCL process groups to the caller, and `capture_target_native.py` never released them. The interpreter therefore exited with live groups, and `ProcessGroupNCCL` aborted them during finalization, where the abort future timed out. The overlap case makes this reachable: with 65 buckets per step issued asynchronously, teardown has far more outstanding communicator state and CUDA events than the overlap-off capture, which issues one coalesced reduction per step and exited cleanly.

Consequences, as recorded in the receipt and business JSONs:

| Field | Value |
| --- | --- |
| `terminal.phase` | Failed |
| `owner_exit_code` | 1 |
| `freeze_released` | true (`release_error` null, `source_hashes_unchanged` true) |
| `execution_completed` | false |
| `qualified_native_operands` | false |
| `error` | `Native operand capture failed; inspect native.log` |
| `..._20261121b3inputs_verified.json` | absent (release refused because the owner exit code is non-zero) |
| `TARGET_OVERLAP_NATIVE_OPERANDS_PASS dense_overlap 60` | absent |

The 485 GB of operands remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_inputs_20261121b3inputs`. They are unqualified: the worker's own inspection never ran, so nothing downstream may consume them.

### Fix and re-run

`capture_target_native.py` now calls `shut_down_distributed()` at the end of the capture, which runs `torch.cuda.synchronize()`, `megatron.core.parallel_state.destroy_model_parallel()` and `torch.distributed.destroy_process_group()` while the interpreter is still running. `destroy_model_parallel()` comes first because, per its own comment in the target source, it releases the NCCL expert-parallel context that Transformer Engine would otherwise finalize after the communicators are gone — which matters for the Qwen expert capture that follows. The function returns immediately when distributed is not initialized, so a failure before initialization still reports its own error.

Regression check: `tests/unit_tests/profiler/test_target_timing_cases.py::test_native_capture_shutdown_releases_target_process_groups` asserts the call order and the uninitialized no-op. Expected `["synchronize", "destroy_model_parallel", "destroy_process_group"]` then `[]`; actual as expected; **PASS**.

The re-run uses the new markers `20261121b3inputsb` for both overlap cases, so it binds today's sources. Its result is recorded separately.

## 3. Milestone 2a review checks (local, CPU)

Delegated implementation: Codex `ed3c6ab7-5395-4c94-a500-d399764b4b63`, report `$T/codex-implement-ed3c6ab7-5395-4c94-a500-d399764b4b63/implementation.md`, outcome `partial` (blocked on the native release above). Reviewed as the full diff of 18 modified and 3 new files, then re-verified independently.

| Check | Command | Expected | Actual | Verdict |
| --- | --- | --- | --- | --- |
| Milestone-1 overlap selection | `pytest -q tests/unit_tests/distributed/test_ddp_overlap_trace.py test_ddp_overlap_trace_scaling.py test_ddp_bucketing_scaling_mode.py tests/unit_tests/test_trace_ddp_grad_overlap_args.py test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_ddp_overlap_schema.py test_cmd_subop_sync_mode.py test_cmd_trace_controls.py test_cmd_kernel_ground_truth_nvtx.py test_core020_backward_provenance.py` | all pass | 79 passed | PASS |
| Target/replay/timing selection | `pytest -q tests/unit_tests/profiler/test_target_overlap_operands.py test_target_full_profile_fake.py test_target_timing_cases.py test_target_dense_timing_matrix.py test_dense_reduction_replay.py test_target_qwen_operands.py test_target_qwen_operand_submission.py` | all pass | 322 passed (321 plus the new teardown regression) | PASS |
| Whitespace | `git diff --check` | clean | clean | PASS |
| CPU fake-replay readiness | `prepare_target_dense_overlap_timing_cpu.py --case dense_overlap ...` | passes | blocked locally: gloo cannot bind in this session's network namespace (`gloo/transport/tcp/device.cc:186 ... Operation not permitted`) | not run here; delegated to HOST |

The readiness probe is an environment limit of this session, not a code defect: the same command passed on HOST in Codex's own run, and it is re-verified on HOST in the re-run turn.

Review corrections applied before the merge, each with its reason:

1. `qualify_target_dense_operands.py` applied its new scalar-tree reconstruction to every case. The released overlap-off `dense` qualification was produced with `reduction_identity` for every record, so the new matching is now gated on the overlap case. Reason: do not silently change the semantics under which released evidence was produced.
2. The same file gained a four-member fixed-ring branch with a `--ring-schedule` option. No Dense topology reaches it: `dense` and `dense_overlap` are world 4 as TP1/PP2/DP2, so data-parallel and pipeline groups have two members and the only four-rank collectives are scalars. Confirmed against the released Qwen operand reports, where four-member large buffers appear only for `expert_replicas` (expert gradients over EP2×DP2). The branch and its option are removed; an unexpected four-member buffer now fails loudly in the shared path instead.
3. Two unit tests asserted the marker literal `20261121b3inputs`. They now read `native_marker` and `operand_marker` from the registry, so a marker change needs no test edit.
4. `submit_target_dense_overlap_qualification.py` reached `training_arguments` through an inline `__import__`; it is now a normal import.

Accepted and merged as `4cebcb3`. The scalar schedule is required rather than speculative: the overlap replay path in `target_dense_replay.py::replay_dense_steps` runs with `qualification` set, which needs `scalar_schedule` to reconstruct scalar collectives, and that path is what preserves the asynchronous work handle DDP waits on.

Open item carried forward from Codex's report, unchanged by this review: the released overlap-off `dense` matrix cannot be regenerated from current source, because its admission evidence `target_dense_trace_admission_20261119do.json` pins `core020_capture.py` at `a50a7360…b48f0c8` while MAIN now has a different digest. Its formal Q6 is complete and released, and no released evidence was modified to make it pass.

## 4. Verification limits

- Everything in sections 1 and 2 concerns fake or native functional evidence. No Q6 timing threshold was evaluated.
- The `dense_overlap` fake timing matrix, its native timing reference and the operand qualification have not run: they depend on the native release that attempt 1 failed to produce.
- `expert_replicas_overlap` is not reachable through registry data alone. Per Codex's report, the overlap matrix routes to the Dense GPT replay, operand qualification accepts only `dense` and `dense_overlap`, and the CPU readiness path is Dense-only; Qwen-specific adaptation remains to be built.
