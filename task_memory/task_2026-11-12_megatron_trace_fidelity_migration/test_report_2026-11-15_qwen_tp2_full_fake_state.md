# Qwen TP2 Complete Fake State Execution

## Modification History

| Date | Change |
| --- | --- |
|2026-11-15|Recorded all-input readiness, actual GPU submission/runtime and first-window business progress.|

## Acceptance and current result

Old Megatron smaller Qwen TP2/PP2/DP2/EP2,8logical ranks,8physical H800, three sequential native-matched windows. Each has15steps with8forward/8backward/oneoptimizer per step. PASS requires every rank's initial parameters, complete work and optimizer state exact at all15steps, plus independent full-report identities and actual source/container release. Timing and migrated/full-model acceptance remain separate.

Input readiness is PASS for all three windows, with each960pipeline tensors/119640parallel comparisons/480optimizer payloads and8published commands. Native identities and independent release evidence are in the parallel-window test report. Current GPU work/state is IN PROGRESS; no final state or timing PASS is inferred.

## Exact execution

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-full-fake-launch-1115ag.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115al.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115am.py
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-tp2-progress-1115an.py > /data/ycfeng/tmp/megatron-qwen-tp2-progress-1115an.json
```

The worker uses the CPU-published existing `run_qwen_expert_receive_probe.py` CLI. It verifies frozen sources, all published input hashes and exact equality of current generated commands with the published commands. Exact argv is in `qwen_tp2_full_fake_submission_1115ag.json`. Python3.9 grammar and SDKdryrun previously passed; launcher uses personal Python3.10.6, worker Python3.9.18/Torch2.1.2 from the qualified image. No dependency installation occurs in the worker.

Actual RJob `exp-1115-013520-877131`, live owner49596,8H800/64CPU/256000Mi/codesign, RDMA limits retained. It was submitted only after all three CPU readiness owners exited0 and were independently released, and the prior expert GPU containers/source were independently released. API1115al observesStarting with runtime image unverified; API1115am observesRunning and validates actual pinned image, creator/localNFS/restart0 and291unchanged sources. Independent cloud progress1115an verifies8H800 UUIDs and all first-window ranks through2/15optimizer iterations. B-stage aggregate commitment is8GPUs.

## Evidence, storage and limits

Aggregate cloud result: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_full_fake_1115ag/business.json`. Selected local result is `qwen_tp2_full_fake_1115ag.json` when published. Source receipt/runtime evidence: `qwen_tp2_full_fake_submission_1115ag.json`, `current_readers_1115al.json`, `current_readers_1115am.json`; worker-device/business evidence: `qwen_tp2_full_fake_progress_1115an.json`. Source freeze remains active.

Canonical cloud reports are `qwen_tp2_window0_fake_1115h/expert_receive_probe.json`, `qwen_tp2_window1_fake_1115l/full_probe.json` and `qwen_tp2_window2_fake_1115r/full_probe.json` under the same personal cloud root. Legacy window0 CLI additionally writes `qwen_tp2_window0_fake_1115h.json` under localtask memory; it is an active worker input after capture. Preserve it until worker completion, then verify the canonical cloud identity and remove the redundant local full report under existing task-cleanup approval. All raw audits/traces remaincloud.

This actual runtime/first-window progress verifies execution startup. Every current rank's full work/state, final job/container/source release and5%compute/10%step/default/overlap/migration/full-model/B/A acceptance remain pending. Existing Dense forward7.121256% and default step15.589188% failures remain retained. The malformed CPU job's443-source freeze still requires separate stop approval before editing the affected timing entry sources.
