# Complete Corrected Dense Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded complete six-worker assembly, conservation, original fake completion and independent source release. |

The corrected capture on `exp-1114-191644-597407` completed six independent singleton workers, each executing two prepared commands. The plan remains Dense GPT6.7B, TP1/PP2/DP2, FP16/local transformer, three repetitions, five warmup and ten measured steps per logical rank. The result is strict native-matched work on all four logical ranks; simulator operations remain coarse forward/backward/optimizer operations.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Complete capture matrix | 3repetitions ×4ranks ×10measured steps | 12commands,120measured rank-steps | PASS |
| Strict arithmetic | Every configured native norm and collective replay exact | 180norms,720replays | PASS |
| Sub-operation compute conservation | Child computation sums preserve the parent duration for every observation | 360observations:120optimizer,240loss_func; all conserve | PASS |
| Largest parent/child parsing difference | At most existing parser precision | 9.15527343769984e-7ms; no scaling or time subtraction | PASS |
| Independent devices | Six singleton GPU UUIDs | Six distinct UUIDs, actual indices0–5 | PASS |
| Invalid input refusal | Missing worker, unfinished capture, shared GPU refused | All three refused | PASS |
| Platform and lifecycle | Succeeded/ownerexit0/containerexit0/restart0, exact creator/image/localNFS | All six workers match | PASS |
| Source release | All411declared hashes unchanged before release | Independent verification completed and freeze released | PASS |

Actual worker reports are `dense_subop_formal_partitions_1114da/worker0.json` through `worker5.json`. Prepared input is `dense_subop_formal_prepared_1114dq.json`; assembled controls are `dense_corrected_controls_1114eh.json`; qualification is `dense_corrected_capture_qualification_1114em.json`. Complete raw samples, traces and worker-local replay details remain referenced in those files under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_subop_formal_1114da`. Large artifacts are retained on the personal cloud volume.

The exact assembler command is `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/assemble_dense_capture_partitions.py --prepared-report <task>/dense_subop_formal_prepared_1114dq.json --partition-reports <task>/dense_subop_formal_partitions_1114da/worker0.json <task>/dense_subop_formal_partitions_1114da/worker1.json <task>/dense_subop_formal_partitions_1114da/worker2.json <task>/dense_subop_formal_partitions_1114da/worker3.json <task>/dense_subop_formal_partitions_1114da/worker4.json <task>/dense_subop_formal_partitions_1114da/worker5.json --output /data/ycfeng/tmp/megatron-dense-complete-assembled-1114eo.json`, with `<task>=task_memory/task_2026-11-12_megatron_trace_fidelity_migration` relative to the current worktree. Python3.12.13 printed `DENSE_PARTITIONS_ASSEMBLED 6 12`, exit0. The continuation compared parsed JSON against1114eh and found exact equality. Directly changing copies of the actual reports produced three `ValueError` refusals. `ast.parse(..., feature_version=(3,9))` passed for the retained assembler. No new GPU run was needed for these checks.

Workers used Python3.9.18 and the pinned company image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Submission command: `bash /data/ycfeng/tmp/megatron-personal-python-current.sh /data/ycfeng/tmp/megatron-dense-subop-formal-launch-1114da.py`. The submission receipt is `dense_subop_formal_submission_1114ds.json`. Independent verification command: `bash /data/ycfeng/tmp/megatron-personal-python-current.sh /data/ycfeng/tmp/megatron-dense-complete-terminal-1114ek.py`. Its archived observations are `ended_owner_verification_1114ek.json`; it verified personal creator, exact image, localNFS100.96.128.195:/data/ycfeng:/data/ycfeng, container status and hashes. Owner4904 exit0 was consumed before release.

The original sequential fake run `exp-1114-173019-582059`/owner96221 also completed12commands/120measured rank-steps/180exactnorms/720exactreplays. It is retained separately as `dense_fake_mp_cmd_1114bn.json` with343unchanged input hashes released. Its source paths still identify the original `trace-fidelity-tp-embedding` worktree. It lacks the corrected sub-operation conservation guarantee.

Conservation compares child computation with its own parent clock; it is not an independent native accuracy oracle. Native compute5%, simulated step10%, instrumentation controls, default/overlap, target migration and B/A acceptance remain unverified. The invalid CPU diagnostic `exp-1114-192446-136320` still has no business execution; its443inputs remain frozen pending the separately requested stop authorization.
