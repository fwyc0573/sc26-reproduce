# Qwen TP2 Complete Fake State Execution

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Verified all three complete windows, independent cloud identities/source/container release and redundant local-report cleanup. |
| 2026-11-15 | Recorded input readiness and actual GPU startup. |

PASS for complete current work/state on old Megatron smaller Qwen TP2/PP2/DP2/EP2,8logical ranks and8physicalH800. Three sequential native-matched windows each have15steps with8forward/8backward/oneoptimizer per step. All24initialized rank comparisons,360complete work rank-steps and360optimizer state-steps are exact. This qualifies deterministic-backward functional execution; formal timing/default algorithms/overlap and migrated/full-model acceptance remain pending.

Input readiness for each window:960pipeline tensors,119640parallel comparisons and480optimizer payloads. Three-window totals:358920parallel comparisons and1440optimizer payloads, with all8rank/15step commands published before GPU submission. Native identities and independent input-reader release are in the parallel-window test report.

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-full-fake-launch-1115ag.py
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-tp2-full-identity-1115au.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-full-terminal-1115au.py
```

Exact workload argv: `qwen_tp2_full_fake_submission_1115ag.json`. Worker Python3.9.18/Torch2.1.2; personal launcherPython3.10.6/brainpp2.8.6. Company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. RJob exp-1115-013520-877131 uses8H800/64CPU/256000Mi/codesign, preserving RDMA limits. Current-host NFS100.96.128.195:/data/ycfeng:/data/ycfeng. No worker dependency installation. It begins only after all three CPU inputs and prior expert GPU/container release independently pass.

Expected: every rank initialized/work/state exact for all15steps; all three canonical cloud hashes and aggregate identity match; actual Succeeded/containerexit0/restart0/pinnedimage/personalcreator/localNFS; all291sources unchanged and GPUcontainers ended. Actual: all PASS. Owner49596consumedexit0. `qwen_tp2_full_fake_1115ag.json` retains compact current results. `qwen_tp2_full_identity_1115au.json` independently checks every full-report work/state verdict,47,491,723-byte fullreports and hashes. `ended_owner_verification_1115au.json` independently records source/container release.

Durable aggregate: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_full_fake_1115ag/business.json`. Canonical full reports under that personal task root: `qwen_tp2_window0_fake_1115h/expert_receive_probe.json`, `qwen_tp2_window1_fake_1115l/full_probe.json`, `qwen_tp2_window2_fake_1115r/full_probe.json`. Raw traces/audits remain cloud.

After all consumers ended and canonical window0 SHA matched, removed its redundant local47,491,723-byte full report. `artifact_cleanup_1115ay.json` binds the deleted file's SHA to its retained cloud path. The aggregate's original path remains historical provenance; use the identity report's canonical cloud path for that report. Required formal inputs, qualifiedCUDA13 runtime, target source and recovery scripts remain preserved.

Both Qwen smaller cases together now have720complete exact current fake rank-steps; no passed input/state/native run was repeated. Dense rawforward7.121256% and defaultstep15.589188% failures remain. No predicted/actual timing PASS or migrated/B/A completion is inferred from exact functional state.
