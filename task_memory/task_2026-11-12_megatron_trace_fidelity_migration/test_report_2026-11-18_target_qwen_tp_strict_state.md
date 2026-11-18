# Target Qwen TP complete strict state

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Verified all eight TP logical ranks against the complete recaptured native inputs and independently released their readers. |

All eight target Qwen TP logical ranks pass 15 exact training steps each. Together with the retained Dense4 and Expert8 results, all 20 smaller target logical ranks now pass 300 strict work/state steps. These results do not establish compute timing or simulator accuracy.

The run reuses the fixed target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` and the existing `target_qwen_tp_native_work_20261118r` publication. That recapture includes the sequence-parallel linear aliases missing from the earlier diagnostic capture. Its CPU prerequisite checked all 107,640 original-input-only collective results and all 881/913 expected ordinals per rank-step. Historical failed TP replay is retained and is superseded only by these new, source-matched results.

| Logical rank | RJob | Exact state steps | Parallel boundaries | Pipeline receives | MoE checks | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | exp-1118-233011-528535 | 15 | 13,215 | 120 | 15 | PASS |
| 1 | exp-1118-233025-596806 | 15 | 13,215 | 120 | 15 | PASS |
| 2 | exp-1118-233039-345424 | 15 | 13,215 | 120 | 15 | PASS |
| 3 | exp-1118-233053-418275 | 15 | 13,215 | 120 | 15 | PASS |
| 4 | exp-1118-233018-756372 | 15 | 13,695 | 120 | 15 | PASS |
| 5 | exp-1118-233032-225004 | 15 | 13,695 | 120 | 15 | PASS |
| 6 | exp-1118-233046-497094 | 15 | 13,695 | 120 | 15 | PASS |
| 7 | exp-1118-233100-365017 | 15 | 13,695 | 120 | 15 | PASS |
| Total | Eight jobs | 120 | 107,640 | 960 | 120 | PASS |

Each rank has six exact initial fields and 17 exact fields per step, including batches, pipeline activity, RNG, pre/post-reduction gradients, optimizer inputs/state, updated model and scheduler. Each job used one physical H800, eight CPU and 128 GB in the pinned company image, Python 3.12.13 and Torch 2.11.0+cu130. All eight owners and workers exited 0 without restarts. Fresh personal API checks confirmed `i-fengyicheng`, exact image/local NFS and all 1,680 frozen source hashes per GPU job before release. The aggregate reservation never exceeded the authorized eight H800s.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-launch-tp-strict-newcapture-20261118.py \
  --suffix newcapture20261118aj --ranks 0 4 1 5 2 6 3 7
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-tp-strict-canonical-20261118ap.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-tp-strict-and-analysis-20261118aq.py tp
```

Direct coordinator session 79833 exited 0. Independent zero-GPU canonical reader `exp-1118-234147-968028`, owner session 25751, exited 0. Its worker `/data/ycfeng/tmp/sc26-tp-strict-canonical-20261118ap.py` verified exact cloud/local parent bytes, every rank business hash and each field verdict rather than relying on process exit. The release command directly exited 0 and also released the completed Dense CPU attribution reader.

Canonical outputs are `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tp_strict_fake_newcapture20261118aj_rank{0..7}/business.json` and each corresponding `rankR/business.json`. Native training uses the recorded 15-step, `--eval-iters 0` configuration. Historical standalone validation NaNs remain a separate observed limitation; this result does not qualify standalone evaluation, overlap, full-size fake execution or timing thresholds.

[Canonical state and operand verdicts](target_qwen_tp_strict_verified_20261118ap.json) · [Live identity, terminal and source release](target_qwen_tp_reader_release_20261118aq.json) · [CPU operand prerequisite](target_qwen_tp_verified_20261118ae.json) · [Dense result](test_report_2026-11-18_target_dense_strict_state.md).
