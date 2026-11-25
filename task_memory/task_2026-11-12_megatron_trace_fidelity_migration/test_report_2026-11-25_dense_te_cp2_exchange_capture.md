# Test report — native capture of context-parallel exchanges, `dense_te_cp2` (marker `20261125cp2inputs`)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First version: acceptance of `exp-1125-180940-019259` against the criteria fixed before submission. |
| 2026-11-25 | Corrected the count of single-member tensor-group reductions per last-stage forward microbatch from two to three, after counting them in the raw rank files. |

## What was being decided

Ticket 02's capture half was accepted on CPU evidence only, because Transformer Engine does not
construct without CUDA. Three things were predictions until a real run: that the ring exchange is
recorded on H800 at all, which form (batched or direct) the real ring takes, and the frozen step
inventory of 256 forward plus 512 backward sends of 2 MiB (768 directed transfers,
1,610,612,736 bytes). This run settles them. It makes no timing claim and records no operands.

Acceptance fixed before submission (assignment
`/data/ycfeng/tmp/ds4_runs/prompts/cp2-exchange-capture-1125.md`): terminal phase `Succeeded`,
`owner_exit_code 0`, `freeze_released true`, `total_rank_steps 60`, `exchanges.matched_transfers 768`,
`exchanges.sent_bytes 1610612736`, verified file with `passed true`.

## Environment and inputs

| Item | Value |
| --- | --- |
| Job | `exp-1125-180940-019259`, uid `55217274-633d-4efc-abfd-0b2d212e791e`, creator `i-fengyicheng` |
| Worktree / commit | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-exchanges`, `192bf0c`, clean tree |
| Case | `dense_te_cp2`: world 4, TP1/PP2/EP1/CP2/DP1, `p2p`, BF16, sequence 256, 32 layers, hidden 4096, 4 microbatches, 15 steps (14 untraced, the last traced) |
| Target source | commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` |
| Image | `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775…9e101e4` |
| Worker | `gpu-h800-0080.host.platform.shaipower.com`, 4 × H800, 32 CPU, 256 GB |
| Runtime | Python 3.12.13, Torch 2.11.0+cu130, Transformer Engine 2.20.2 |
| Frozen sources | 1,807, unchanged at release |
| Cloud output | `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_exchanges_20261125cp2inputs` (2.0 MB: `business.json`, `native.log`, `samples/rank{0..3}.{txt,json}`) |
| Times (UTC) | created 10:09:40, container 10:14:13 to 10:15:25, job finished 10:15:43; no queue wait |
| Submission | Pi `cp2-exchange-capture-1125` through StepMind Python `RJobBackend`; dry run first, admission 2 active + 4 requested = 6 of 8 H800, node of the running `dense_te_cp1` job excluded |
| Host evidence | `/data/ycfeng/tmp/cp2-gpu-20261125/` (launcher log, poll log, platform inspection, worker logs, the eight rank files) |

Submission command (run from the worktree root, after the same command with `--dry-run`):

```sh
STEPMIND_BACKEND=rjob /data/ycfeng/tmp/stepmind-env/bin/python -B \
  tests/integration/megatron_fidelity/submit_target_overlap_operands.py --case dense_te_cp2 \
  --capture-exchanges \
  --cpu-qualification task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_exchange_cpu_20261125cp2inputs.json
```

## Results

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Terminal phase, container exit, restarts | `Succeeded`, `[0]`, `[0]` | `Succeeded`, `[0]`, `[0]` | PASS |
| `owner_exit_code`, `freeze_released`, release error | `0`, `true`, none | `0`, `true`, none | PASS |
| `execution_completed`, `source_hashes_unchanged` | `true`, `true` | `true`, `true` | PASS |
| `total_rank_steps` | 60 | 60 | PASS |
| `exchanges.matched_transfers` | 768 | 768 | PASS |
| `exchanges.sent_bytes` | 1,610,612,736 | 1,610,612,736 | PASS |
| `qualified_native_operands` | `false` (this run does not qualify operands) | `false` | PASS |
| Verified file | `passed true` | `passed true`, business SHA-256 `3bc4774d…de46`, source mount and image verified | PASS |
| Worker marker | `TARGET_CP_EXCHANGES_PASS dense_te_cp2 60` | present, last line of the platform log | PASS |
| Teardown messages (`destroy_process_group() was not called`, `abort timed out`, watchdog kill), `NCCL WARN` | none | none | PASS |
| Lead recheck: `context_exchanges.inspect_capture` on the eight copied rank files (commit `192bf0c`, CPU) | 768 transfers, 1,610,612,736 bytes, digests equal to the business report | identical; `rank0.txt` SHA-256 `b3394781…616b` on both sides | PASS |

Receipts in this task directory: `target_dense_te_cp2_exchanges_20261125cp2inputs_plan.json`,
`target_dense_te_cp2_exchanges_submission_20261125cp2inputs.json`,
`target_dense_te_cp2_exchanges_business_20261125cp2inputs.json`,
`target_dense_te_cp2_exchanges_20261125cp2inputs_verified.json`.

## What the native sample shows (observations)

- **The real ring takes the batched form.** Every context-parallel endpoint record carries
  `primitive=batch_isend_irecv` (384 per rank); the direct form does not occur on H800 at two ranks.
  The direct form stays covered only by the CPU fixture test.
- **Per rank and step:** forward 64 sends and 64 receives, backward 128 and 128, each 2,097,152 bytes
  (`[1048576]` BF16). That is 16 attention invocations per stage and microbatch, one round forward and
  two backward, as the frozen ring table predicted.
- **Resolved attention settings on all four ranks:** `cp_comm_type p2p`, `num_query_groups 32`,
  `kv_channels 128`.
- **Dense gradient reduction** is recorded with two-rank membership: `[0, 1]` on the first stage
  (3,440,181,248 float32 elements) and `[2, 3]` on the last (3,431,800,832).
- **Two more reductions appear that the CPU fixture did not contain:** the shared-embedding reduction
  between the stages (`group=ep`, members `[0, 2]` and `[1, 3]`, `[51200, 4096]` float32) inside
  `dp_allreduce`, and a one-element reduction on the model-parallel group (`group=mp`, same members)
  inside `optimizer_step`. Last-stage forward also records three single-member tensor-group reductions
  per microbatch (one MAX, two SUM). The simulator fixture should be extended to this shape.
- **Host cost of a launch call** (`launch_return_ms − launch_start_ms`): median 0.15 ms, maximum
  0.44 ms. One batched call posts one send and one receive, so a rank makes 192 calls per step:
  28.2 ms of host time on rank 0, inside the parent intervals of the traced step.
- **Parent intervals in the traced step** (inclusive of exchanges and waits, tracing on, so not a
  timing reference): forward about 51 to 56 ms per microbatch, backward about 44 to 46 ms.

## Limits

One traced step of one run. No timing reference, no operand qualification, no comparison with a
prediction: those belong to ticket 03. The injected read-only `tenant` cloud mount comes from the
StepMind defaults, not from the plan; the job wrote only to its own output directory.
