# Target Dense Strict Replay of Ranks 1–3

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Verified released inputs and submitted the three remaining target Dense ranks. |

Rank 0 previously completed 15 exact steps on the pinned target. This window checks ranks 1–3 using the same original operands and 15-step schedule. Expected per rank is 15 complete training steps, 255 exact step-field checks, six exact initial fields and 60 consumed pipeline receives. The preserved Dense comparison excludes raw SHA-256 for negative-zero representation and checks the recorded value identities and layouts.

Live Python RJob reads confirmed Succeeded for the native operand job exp-1115-043859-085707 and the CPU qualification exp-1115-063459-437062. The local business hash matches the CPU qualification and covers all four native ranks, 60 rank-steps and 240 pipeline operands. Nine prior readiness hashes matched. The worker checks the hashes of the canonical reports before running the rank. Its worker Python is 3.12.13 with Torch 2.11.0+cu130, Megatron core_v0.20.0 at 685fb8bd970185e9ac3283fe32a5d6667bf4b268 and the pinned H800 image.

The original rank launcher was adapted to accept ranks 1–3. SDK dry-runs for all three used 1 H800, 8 CPU and 128000 MiB per rank. The first launch stopped locally before submitting because it requested the deleted historical pod of exp-1117-224215-604616. The corrected job check reads the historical RJob objects and retains strict current replica checks for the three new jobs.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-launch-target-dense-ranks-20261118aa.py
```

| Logical rank | RJob | Observed phase |
| --- | --- | --- |
| 1 | exp-1118-202407-864636 | Running |
| 2 | exp-1118-202414-603712 | Running |
| 3 | exp-1118-202420-654718 | Running |

Coordinator 75384 records each child owner. The per-rank owner logs are `/data/ycfeng/tmp/sc26-dense-strict-fake-owner-20261118aa_rank{1,2,3}.log`. Current personal API checks confirm the creator, exact local NFS mount and image for each reader. There are 1,663 source hashes frozen per job. See [live receipt](target_qwen_tp_cpu_and_dense_live_20261118aa.json). Pending strict verdicts, canonical business hash checks, terminal containers, coordinator and owner exits, and source releases.
