# Test report — Dense overlap native operand capture, attempt 2 (marker `20261121b3inputsb`)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-24 | First version: acceptance of `exp-1121-231253-873972` against the criteria recorded in `progress.md` before submission. |

## What was being decided

Attempt 1 (`20261121b3inputs`) wrote every operand and then failed in NCCL teardown, leaving 485 GB of
unqualified operands. Attempt 2 reran the same capture after the teardown fix, at bumped markers so the
run binds the edited sources. This report checks attempt 2 against the acceptance criteria that were
fixed **before** submission, quoted here from `progress.md`:

> Acceptance: `total_rank_steps 60`, 65/65/1/1 bucket rows, `TARGET_OVERLAP_NATIVE_OPERANDS_PASS
> dense_overlap 60`, `_verified.json` with `passed true`, `owner_exit_code 0`, and a native log free of
> the three teardown messages above.

The run was submitted at 15:12:53 UTC on 2026-11-21 and recorded as `in-progress`; it then sat in the
`codesign-default` queue because H800 capacity was exhausted. It was scheduled and finished while no
session was watching, so this is a retrospective acceptance read, taken on 2026-11-24.

## Environment and inputs

| Item | Value |
| --- | --- |
| Job | `exp-1121-231253-873972`, uid `e7dc096c-9767-405b-befd-e8e4e5969949` |
| Worktree / branch | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, `trace-fidelity-target-reductions` |
| Case | `dense_overlap`, world 4, 15 steps, 4 microbatches, TP1/PP2/DP2 |
| Overlap arguments | one `--overlap-grad-reduce`, `--ddp-bucket-size 10000000` |
| Target source | commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` |
| Image | `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b707277…9e101e4` |
| Worker | `gpu-h800-0415.host.platform.shaipower.com`, 4 × H800, host IP `10.191.4.32` |
| Runtime | Python 3.12.13, Torch 2.11.0+cu130 |
| Cloud output | `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_inputs_20261121b3inputsb` |
| Frozen sources | 1,796 |
| Container window | started 2026-11-21T18:33:52Z, completed 2026-11-21T20:07:35Z (1 h 33 min 43 s) |
| Queue wait | submitted 15:12:53Z, scheduled 18:33:52Z (3 h 20 min 59 s) |

Receipts read for this report, all in the task directory:

- `target_dense_overlap_native_inputs_submission_20261121b3inputsb.json`
- `target_dense_overlap_native_inputs_business_20261121b3inputsb.json`
- `target_dense_overlap_native_inputs_20261121b3inputsb_verified.json`
- worker logs copied by the submitting turn into `/data/ycfeng/tmp/b3m1b-gpu-20261121/`
  (`native.log`, `replica.log`, `launcher_dense.log`)

## Checks

| # | Check | Command / source | Expected | Actual | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | Platform terminal state | `terminal.phase`, `replica_exit_codes`, `restart_counts` in the submission receipt and `release_evidence` in `_verified.json` | `Succeeded`, `[0]`, `[0]` | `Succeeded`, `[0]`, `[0]` | PASS |
| 2 | Launcher owner exit | `owner_exit_code` | `0` | `0` | PASS |
| 3 | Source freeze integrity and release | `source_hashes_unchanged`, `freeze_released`, `source_count` | `true`, `true`, 1796 | `true`, `true`, 1796 | PASS |
| 4 | Provenance | `source_mount_verified`, `image_verified` | `true`, `true` | `true`, `true` | PASS |
| 5 | Independent verification verdict | `_verified.json` `passed` | `true` | `true` | PASS |
| 6 | Complete execution | business `execution_completed`, `qualified_native_operands` | `true`, `true` | `true`, `true` | PASS |
| 7 | Rank-step coverage | business `total_rank_steps` | `60` | `60` | PASS |
| 8 | Per-rank DDP bucket layout | `len(ranks[i].bucket_layout)` for i in 0..3 | `65/65/1/1` | `65/65/1/1` | PASS |
| 9 | Per-step collectives, all 15 steps × 4 ranks | `steps[*].ddp_bucket_collectives` | 65 on ranks 0–1, 1 on ranks 2–3, constant across steps | `{65}` on ranks 0–1, `{1}` on ranks 2–3 | PASS |
| 10 | Pipeline operands | `steps[*].pipeline_operands` | 4 per rank-step | `{4}` on every rank | PASS |
| 11 | Worker acceptance marker | `replica.log` last line | `TARGET_OVERLAP_NATIVE_OPERANDS_PASS dense_overlap 60` | identical | PASS |
| 12 | All four ranks published | `TARGET_NATIVE_CAPTURE` lines in `native.log` | one per rank, ranks 0–3 | ranks 2, 0, 1, 3 present | PASS |
| 13 | Teardown clean | `destroy_process_group() was not called before program exit`, `Future for ProcessGroup abort timed out`, `watchdog` termination in every log | no occurrence | no occurrence; the only `watchdog` match is the argument dump line `inprocess_progress_watchdog_interval ... 1.0` at `native.log:382`, which is a configuration echo, not a failure | PASS |
| 14 | Bucket layout authority | `_verified.json` `bucket_layout_source` | derived from native gradient tensors | `native_grad_data_tensor_identity` | PASS |

Command used for checks 7–10, from the task directory:

```text
python3 -Ic "
import json
d=json.load(open('target_dense_overlap_native_inputs_business_20261121b3inputsb.json'))
for r in d['ranks']:
    st=r['steps']
    print('rank',r['rank'],'bucket_rows',len(r['bucket_layout']),'steps',len(st),
          'ddp_collectives',sorted({s['ddp_bucket_collectives'] for s in st}),
          'reductions',sorted({s['reductions'] for s in st}),
          'pipeline',sorted({s['pipeline_operands'] for s in st}))
"
```

Observed:

```text
rank 0 bucket_rows 65 steps 15 ddp_collectives [65] reductions [71, 72] pipeline [4]
rank 1 bucket_rows 65 steps 15 ddp_collectives [65] reductions [71, 72] pipeline [4]
rank 2 bucket_rows 1 steps 15 ddp_collectives [1] reductions [20, 21] pipeline [4]
rank 3 bucket_rows 1 steps 15 ddp_collectives [1] reductions [20, 21] pipeline [4]
```

Check 13 command:

```text
for f in /data/ycfeng/tmp/b3m1b-gpu-20261121/*.log; do
  /usr/bin/grep -cE "destroy_process_group\(\) was not called|Future for ProcessGroup abort timed out|watchdog" "$f"
done
# dryrun_stdout.log 0, ds4_launch.log 0, launcher_dense.log 0, native.log 1, replica.log 0
/usr/bin/grep -nE "destroy_process_group\(\) was not called|Future for ProcessGroup abort timed out|watchdog" \
  /data/ycfeng/tmp/b3m1b-gpu-20261121/native.log
# 382:  inprocess_progress_watchdog_interval ............ 1.0
```

## Result

Every acceptance criterion fixed before submission is met, so the Dense overlap native operands at
marker `20261121b3inputsb` are **released** and are the authoritative input for the downstream
`dense_overlap` chain. The teardown fix is confirmed by check 13: the three failure messages that ended
attempt 1 do not appear anywhere in attempt 2's logs.

The first-rank asymmetry is native behaviour and is preserved, not averaged: ranks 0–1 reduce 65 buckets
per step, ranks 2–3 reduce a single whole-stage bucket, because
`megatron/core/distributed/distributed_data_parallel.py:176` disables bucketing when `pp_rank > 0`. The
largest single bucket on rank 0 is 67,112,960 elements in `torch.float16` over `group_ranks [0, 1]`.

## Observations distinguished from inferences

- Observed: all 14 checks above, read from the three receipts and the four logs named here.
- Observed: `deterministic_backward` is `false` for this case, as its registry entry specifies.
- Inference, not measured here: nothing in this report says anything about timing accuracy, simulator
  agreement or overlap hiding. The operands are qualified as *inputs*; the Q6 thresholds are decided by
  the later qualification, CPU readiness, native timing and fake matrix stages.

## Limits

- The run was observed only after it ended, so there is no live evidence of the queue-to-running
  transition beyond the platform's recorded condition timestamps.
- Operand *content* is not verified by this report. The 485 GB of operands are checked by the separate
  CPU qualification job, which reconstructs each reduction; that is the next stage.
- The 485 GB of unqualified **attempt-1** operands remain at
  `…/target_dense_overlap_native_inputs_20261121b3inputs`. They are untouched; deleting them is
  destructive and needs explicit user approval.
