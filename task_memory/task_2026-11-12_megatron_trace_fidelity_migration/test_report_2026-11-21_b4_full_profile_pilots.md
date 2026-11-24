# Test Report — B.4 Full-Profile Fake Pilots (GPT-175B recompute, Qwen3-A30B), 2026-11-21

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-21 | Recorded both one-H800 rank-0 pilots, their shared failure, and the two root causes. |

## Scope

Functional gate B.4: one full training step of each full-size profile on one H800 in fake mode (`--fake-process-group`), rank 0 (pipeline stage 0), overlap on. The configuration is `full_model_target_configuration_20261121recompute.json` (SHA256 `907d4e20d3f541ac8319261b9fe4c2028a4200d39748f017a90990dc01f7f4d4`). The CPU qualification is `target_full_profile_cpu_qualification_20261121recompute.json`.

## Execution

- Source: worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-b4-full-profile`, commit `a5e101c2`, 17 frozen source hashes. Both workers report `source_hashes_unchanged=true`, and both receipts report `freeze_released=true`.
- Route: ds4-exec label `b4-pilots-1121b` (model `deepseek/deepseek-flash`, thinking high). Prompts: `/data/ycfeng/tmp/ds4_runs/prompts/b4-pilots-1121b.md` (turn 1) and `b4-pilots-1121b.2.md` (turn 2). Submission used the StepMind Python `RJobBackend` with `i-fengyicheng` personal auth.
- Submitter: `tests/integration/megatron_fidelity/submit_target_full_profile_fake.py --case <case> --rank 0 --marker <marker> --output-directory <dir> --submission-report <receipt>`, with `--dry-run` first. Environment: `rjob_env.sh` plus `$STEPMIND_PYTHON -B`. Worker interpreter: Python `3.12.13`, Torch `2.11.0+cu130`.
- Dry-runs: both had blockers `[]`, configuration SHA `907d4e20…`, and 1 H800 each.
  - The Qwen dry-run ran after the GPT job had finished, so it excluded no node.
  - Receipts: `target_full_profile_fake_dryrun_20261121recompute_{gpt175b,qwen3_a30b}_rank0.json`.

| Case | Job | Node | Queue / run window (UTC) | Phase / exit | Receipt |
| --- | --- | --- | --- | --- | --- |
| gpt175b (full recompute) | `exp-1121-151033-275125` | `gpu-h800-0326` | Submitted 07:10:33. Pending until 07:44:50 (`Insufficient GPU quota … Queue remaining: H800=0`, `codesign-default`). Container ran 07:45:03–07:47:00. | Failed / 1 | `target_full_profile_fake_submission_20261121b4recompute_gpt_rank0.json` |
| qwen3_a30b | `exp-1121-155059-204792` | `gpu-h800-0141` | Submitted 07:50:59. Container ran 07:55:21–07:56:03. | Failed / 1 | `target_full_profile_fake_submission_20261121b4pilot_qwen_rank0.json` |

- Both jobs: creator `i-fengyicheng`, NFS annotation `100.96.128.195:/data/ycfeng:/data/ycfeng`, restart count 0.
- Cloud outputs:
  - `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261121/recompute_gpt175b_rank0`
  - `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261121/pilot_qwen3_a30b_rank0`
- Local copies of `business.json`: `target_full_profile_fake_business_20261121b4recompute_gpt_rank0.json` and `target_full_profile_fake_business_20261121b4pilot_qwen_rank0.json`.
- Raw logs and `rank0.{json,txt}` copies: `/data/ycfeng/tmp/b4-recompute-20261121/`.

## Results Against Expectations

| Check (runner `run_target_full_profile_fake.py`) | Expected | gpt175b | qwen3_a30b | Result |
| --- | --- | --- | --- | --- |
| Worker return code | 0 | 0 | 0 | PASS |
| Training steps | 1 | 1 | 1 | PASS |
| Forward / backward microbatches | 48/48 (GPT), 32/32 (Qwen) | 48/48 | 32/32 | PASS |
| Optimizer step and `update_successful` | 1, true | 1, true | 1, true | PASS |
| `grad_norm_finite` | true | false (`inf`) | false (`NaN`) | FAIL; this check raised the error |
| Stage-0 pipeline trace counts | `send_forward`=`recv_backward`=microbatches | 48/48 | 32/32 | PASS (counted from `rank0.txt`) |
| Overlap `ddp_grad_comm` bucket events | at least 1, all completed | 0 | 0 | FAIL (not reached by the runner) |
| Peak memory (GPT) | fits in 80 GB | max allocated 49,047.54 MB, reserved 52,980.00 MB | not logged | PASS for GPT. The recompute profile fits; the earlier out-of-memory failure is resolved. |
| Step wall time | recorded | 11,866.6 ms | 16,580.3 ms | Recorded |

Both `business.json` files report `execution_completed=false`, `passed=false`, and `error="Full-profile optimizer gradient norm is not finite"`.

## Root Causes (lead analysis from target source and run artifacts)

1. **The non-finite gradient norm comes from fake mode itself.**
   - Megatron P2P allocates its receive buffers with `torch.empty` (`/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/p2p_communication.py:320-333`).
   - Under `--fake-process-group` (`megatron/training/initialize.py:388-392`, `FakeStore`/fake process group), receives and collectives move no data. The buffers therefore keep whatever memory they happened to hold.
   - GPT stage 0 backpropagates 48 such uninitialized `recv_backward` gradients. The result is `inf`; the log shows `grad norm: inf | loss scale: 1.0` with `bf16` and no loss scaling.
   - Qwen also uses sequence-parallel all-gathers and MoE all-to-all outputs, which are uninitialized in the same way. The result is `NaN`.
   - Fake mode cannot produce meaningful gradient values, so a gate that requires a finite gradient norm can never pass under fake collectives.
2. **The overlap bucket observer misses the first training iteration.**
   - In the target, `register_grad_ready` launches bucket communication from the backward hooks only when `not self.is_first_batch` (`param_and_grad_buffer.py:937-945`).
   - On the first batch, `finish_grad_sync` itself calls `start_grad_sync` (`param_and_grad_buffer.py:873-877`).
   - The observer's `finish_gradient_buckets` wrapper looks up the pending bucket records before it calls the original method (`megatron/profiler/core020_capture.py::CoarseCapture.finish_gradient_buckets`). On the first batch, no records exist yet at that point. The records that `start_grad_sync` creates inside the call are never finished or emitted.
   - A one-step run therefore emits no `ddp_grad_comm` events. Multi-step runs emit none for iteration 1 and leave an unconsumed pending entry.
   - The CPU probe for this observer (`probe_target_gradient_buckets.py`) did not cover the first batch.

## Observations and Inferences

- Observed: under the recompute profile, GPT-175B stage 0 builds its model, runs all 48 forward and 48 backward microbatches, and completes the optimizer step on one H800, with a peak of 49.0 GB allocated.
- Observed: Qwen3-A30B stage 0 completes 32/32 microbatches and the optimizer step.
- Inferred, not measured: Qwen fake-mode MoE routing works on uninitialized activations. Expert token counts in fake mode therefore do not reflect real routing. This matters for later full-model timing accuracy (Stage A) more than for the B.4 functional gate.

## Verdict

B.4 pilots: **FAIL**. The model, schedule and optimizer worked. The failure comes from two capture/gate defects: a gate that fake mode cannot meet, and the observer missing the first-batch bucket launch. Fixes and reruns are tracked in `progress.md`.

## Verification Limits

- The GPT job ran between two 5-minute polls. Its node binding comes from the replica record that the launcher read at the end of the job, not from a status snapshot taken while it ran.
- The platform returned only 17 lines of the Qwen log, so Qwen peak memory is not recorded.
