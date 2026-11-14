# Qwen Complete Expert-Replicas Window0 Fake State

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Submitted the two remaining expert windows after verified GPU release; prepared the three TP2 windows without allocating GPUs. |
| 2026-11-15 | Recorded all-rank fifteen-step current fake work/state PASS and independent cloud/container/source release. |

## Scope and acceptance

Old Megatron on `trace-fidelity-native-mp-analysis`, submitted source commit `f152824`. Qwen smaller expert-replicas case: TP1/PP2/DP4/EP2, eight logical ranks, eight physical H800 used by eight independent singleton fake processes,15 steps with8forward/8backward/oneoptimizer per step. The native deterministic-backward input window is bound by SHA256 `cfa25049e497ef9f8cbcf2634b442fa63ad83c738f7de88223403fe9c8dfe055`.

Pass requires current initialized parameters, all fifteen steps of work and optimizer state to match native exactly for every rank. This includes the first LR0 step and subsequent nonzero-LR updates. CPU input readiness alone is insufficient. Timing accuracy and the full-model functional matrix are separate acceptance requirements.

## Execution and results

Worker `/data/ycfeng/tmp/megatron-qwen-full-window-fake-worker-1115e.py` invokes unchanged `tests/integration/megatron_fidelity/run_qwen_expert_receive_probe.py` with the CPU-prepared native pipeline/expert/reduction inputs and fixed ring schedule. Exact argv and source hashes are in `qwen_full_window_fake_submission_1115e.json`.

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-window-fake-launch-1115e.py
timeout 60s ssh shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-full-fake-identity-1115ae.py > /data/ycfeng/tmp/megatron-qwen-full-fake-identity-1115ae.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-fake-terminal-1115ae.py
```

Owner88885 was consumed with exit0 before independent terminal verification. Both independent commands exit0; the second prints `QWEN_FULL_FAKE_INDEPENDENT_PASS 120state-steps,291hashesreleased`.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Current initialization | All8ranks exact native parameters |8/8 exact | PASS |
| Complete work | Every rank15steps,8F/8B/oneoptimizer and every retained work check exact |8/8 ranks;120 complete rank-steps | PASS |
| Optimizer state | Every state step exact, including later nonzeroLR |120/120 exact | PASS |
| Execution | Every child return0/completed/successful optimizer |8/8 return0; aggregate completed/exact_state/passed true | PASS |
| Full cloud report | All complete recorded work/state checks pass and SHA matches compact report |8ranks/120states checked | PASS |
| Independent platform/source | Succeeded/container0/restart0/image/localNFS/creator and unchanged inputs |291/291 source hashes;allGPUcontainers ended | PASS |

RJob `exp-1115-005209-040803`, creator i-fengyicheng, codesign, node0071. Request8H800/64CPU/256000Mi with existing RDMA limits. Actual pinned image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`; worker Python3.9.18/Torch2.1.2, local personal StepMind PythonRJobBackend/Python3.10.6. Platform NCCL values remain inherited. Replica/container are Succeeded/exit0/restart0, runtime image and localNFS match. Only this291-source reader is released.

## Evidence and limits

Compact result: `qwen_full_window_fake_1115e.json`. Independent full report identity: `qwen_full_fake_identity_1115ae.json`. Terminal/source release: `ended_owner_verification_1115ae.json`.

Full cloud report `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_full_window_fake_1115e/full_probe.json`, SHA256 `fc25c8f39d81be9e24356e4b781e601d86fe2bb9702db0a2a2ff3807b09726ae`, size12198599bytes. Logs, raw audits, replay receipts and trace records remain in the same cloud directory; the full report is not duplicated locally. Required native inputs and qualified runtime/source remain retained.

This passes one complete smaller-Qwen functional/work/state window, not three-repetition timing, default simulator, overlap, GPT175B/Qwen full-model functional coverage, target migration or stageB/A completion. Coarse F/B/optimizer operations, strict equality,5%/10% acceptance and8H800 ceiling remain unchanged. Dense forward7.121256% and default simulator15.589188% failures remain unresolved. Next use the CPU-prepared remaining two expert windows after this independently verified GPU release; TP2window0 inputs are ready while windows1/2 continue CPU qualification.


## Remaining expert windows submission

The prepared two-window launcher now runs as `exp-1115-011334-563867`, live owner26668. Its prerequisite was the already observed full window0 PASS and independent source/GPU container release; no passed native or historical state was rerun. The request is8H800/64CPU/256000Mi, codesign, with the existing RDMA limits.

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-remaining-expert-fake-launch-1115ab.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115af.py
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-remaining-expert-progress-1115ah.py > /data/ycfeng/tmp/megatron-qwen-remaining-expert-progress-1115ah.json
```

Personal Python3.10.6/API inspection passes: actual Running, pinned image, creator, local NFS, restart0 and291 unchanged sources. Independent cloud read confirms eight H800 UUIDs and every window1 rank starting the15-step execution. Submission/runtime readiness is PASS; complete work/state remains PENDING. Selected evidence is `qwen_remaining_expert_fake_submission_1115ab.json`, `current_readers_1115af.json` and `qwen_remaining_expert_progress_1115ah.json`. Aggregate results go to `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_remaining_expert_fake_1115ab/`; full reports remain in the prepared per-window cloud directories.
