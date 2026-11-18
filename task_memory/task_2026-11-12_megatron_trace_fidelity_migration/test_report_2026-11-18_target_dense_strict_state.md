# Target Dense complete strict state

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Verified the three remaining logical ranks against canonical native operands and retained the accepted rank0 result. |

All four target Dense logical ranks now pass 15 strict training steps each. The new checks cover ranks1–3; previously accepted rank0 is retained without recollection. This verifies observed work and state, not timing accuracy.

The workload is GPT-6.7B, FP16, TP1/PP2/DP2, sequence256, microbatch1 and global batch8, pinned to Megatron core_v0.20.0 commit685fb8bd970185e9ac3283fe32a5d6667bf4b268. Each fake job uses one physical H800, Python3.12.13 and Torch2.11.0+cu130 in the established company image. The submitter uses personal i-fengyicheng RJob auth on codesign. Original initialized model, optimizer, scheduler, RNG, pipeline inputs and qualified collective operands come from the existing native publication; no new native capture was needed.

| Rank | Job | State steps | Exact initial fields | Exact step fields | Pipeline receives | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | Prior accepted run, retained | 15 | 6 | 255 | 60 | PASS |
| 1 | exp-1118-202407-864636 | 15 | 6 | 255 | 60 | PASS |
| 2 | exp-1118-202414-603712 | 15 | 6 | 255 | 60 | PASS |
| 3 | exp-1118-202420-654718 | 15 | 6 | 255 | 60 | PASS |

The 17 fields per step compare iteration and operation counts, batches, pipeline work, RNG, pre/post-reduction gradients, optimizer inputs and state, updated model weights, scheduler and collective count. The original NaN check setting is restored. Each new job reached Succeeded with worker exit0, zero restarts and owner exit0. Fresh personal API checks verified creator, image, source NFS and all1,663 source hashes per job.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-launch-target-dense-ranks-20261118aa.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-canonical-20261118ak.py
```

The coordinator was session75384, observed exit0. The independent canonical reader was zero-GPU RJob exp-1118-233159-937026, owner99884, observed exit0. It checked cloud/local parent bytes, the hash of each inner business report, all45 new state-steps, all6 initial fields and255 fields per rank, and60 pipeline receives per rank. The same reader also verified the separate native NVTX publication; its timing results are recorded in the existing native timing report.

Canonical cloud results are under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_strict_fake_20261118aa_rank{1,2,3}`. The native source remains `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk`; qualification remains `target_dense_qualification_1115fo/qualification.json` under the same task cloud root. This pass does not cover target coarse compute thresholds, simulator step accuracy, overlap, full-size workflows or Qwen TP state.

[Independent canonical verification](target_dense_verified_20261118ak.json) · [Live identity and source verification](target_completed_readers_identity_20261118ai.json) · [Retained rank0 verification](test_report_2026-11-17_resume_checkpoint.md).
