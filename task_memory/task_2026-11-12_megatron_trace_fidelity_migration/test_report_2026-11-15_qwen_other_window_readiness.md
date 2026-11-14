# Qwen Expert-Replicas Windows 1 and 2 Input Readiness

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded both complete window qualifications and independent cloud identity, container and source release checks. |

## Scope and acceptance

This P3/P4 result qualifies the remaining two native expert-replicas input windows for exact fake replay. Each window must cover all eight ranks and all fifteen steps. The reduction cycle was fixed from window0 before these windows were inspected; these windows do not select a new cycle. Current fake work/state and formal timing remain separate requirements.

## Execution and environment

The original CPU launcher is `/data/ycfeng/tmp/megatron-qwen-other-windows-launch-1115f.py`, with worker `/data/ycfeng/tmp/megatron-qwen-other-windows-worker-1115f.py`. Every qualifier argv and its cloud log path is retained under `windows[].commands` in `qwen_other_windows_ready_1115f.json`. The worker reused `prepare_qwen_pipeline_replay.py`, `inspect_qwen_expert_exchanges.py` for steps0–14, and `qualify_qwen_reduction_replay.py`; two windows ran concurrently with eight CPU threads each.

RJob `exp-1115-001806-132649`: 0GPU/16CPU/128000Mi, codesign, creator i-fengyicheng, node0040, local NFS. Worker Python3.9.18, company image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Local personal Python3.10.6/StepMind Python RJobBackend. Owner55775 was consumed with exit0.

Independent verification commands:

```bash
timeout 60s ssh shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-other-windows-identities-1115p.py > /data/ycfeng/tmp/megatron-qwen-other-windows-identities-1115p.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-other-windows-terminal-1115p.py
```

The first command reads only selected completed reports on the personal cloud volume; the second independently queries the exact job and checks local submitted sources. Both exit0. Identity evidence is retained in `qwen_other_windows_identity_1115p.json`; terminal/source evidence is `ended_owner_verification_1115p.json`.

## Observations

| Check | Passing condition | Window1 | Window2 | Result |
| --- | --- | ---: | ---: | --- |
| Complete pipeline inputs | 960 qualified tensors per window | 960 | 960 | PASS |
| Expert exchange inputs | All15 steps, 5760 exact boundaries per window | 5760 | 5760 | PASS |
| Gradient reductions | All8 ranks ×15 steps ×4 payloads exact | 480 | 480 | PASS |
| Ready report identity | Every selected report matches its published SHA256 | 18/18 | 18/18 | PASS |
| Fixed arithmetic applicability | Same preselected group cycles, no per-step selection | Both groups [0,1,2,3] | Both groups [0,1,2,3] | PASS |

Native window1 SHA256: `4e9bcd7212c9beb5f8207a24222e6efa90e0575bce0f7035d8b7c9d6a263303e`. Window2: `345f0db22091fb060434fd066ef4de39291d655f9347eca02b876a00031c2e4c`. Independent checks cover120 unique rank-steps per window and require every local-input and output comparison to be exact. SIMPLE,16channels,524288 chunk elements and1024 minimum chunk elements remain unchanged.

Platform and replica are Succeeded, containerexit0, restart0, actual pinned image and local NFS match. All12 submitted source hashes match; only this reader is released. The earlier rejected historical cycle remains preserved.

## Artifact placement and limits

Complete input tensors, pipeline replay files, full qualification reports and logs stay under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_other_windows_ready_1115f/repetition1/` and `repetition2/`. Local artifacts retain only command/results, exact cloud identities and terminal evidence.

All three expert-replicas windows now have CPU input readiness. No physical NCCL algorithm is proven, and no current fifteen-step fake state or5%/10% timing pass is claimed. Native8H800 job92247 still runs its last TP2 window; the last direct log shows step12. TP2 CPU windows0/1 remain active. Prepared fake1115e waits for actual native GPU-container completion and independent355-source release. Dense forward7.121256% and default simulator15.589188% failures remain unchanged.
