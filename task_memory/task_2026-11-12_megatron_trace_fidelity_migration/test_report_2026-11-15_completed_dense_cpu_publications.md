# Completed Dense Default Simulation and Target Input Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded independently verified CPU publications, canonical identities, complete metadata and source release. |

The corrected default analytical backend passes all thirty retained old Dense event-on steps against the unperturbed native reference. The target Dense original-input qualification passes four initial states, sixty rank-steps, 572 unique reductions and 240 pipeline operands. These establish old-workload step fidelity and target input readiness respectively; target fake CUDA arithmetic/state, compute and overlap acceptance remain pending.

| Comparison | Predicted ms | Actual ms | Absolute error ms | Relative error | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Median of repetition medians, old Dense default | 298.31 | 302.4729508906603 | 4.162950890660284 | 1.3763051798192467% | PASS <=10% |
| Worst step, repetition1/sample5 | 333.01 | 309.1206066310406 | 23.889393368959418 | 7.7281788585104785% | PASS <=10% |

Every sample passes independently; a median does not conceal a failed sample. All thirty predictions equal the earlier measured-wrapper reference, while the actual worker command uses `simulate_trace_step.py` and the default analytical backend without `--allreduce-measurements`. Independent cloud inspection verifies 120 original captured rank-steps by rebuilding their batch-ID-only rebasing, 120 simulated rank-steps, 2760 compute records and 1680 communication records. All individual durations and operation/communication metadata remain exact relative to the prior replay. This verification covers the measured Dense payloads/topology; interpolation, other hardware/runtimes and overlap remain unqualified.

The first verification command IU exits1 because it requires the derived compute sum to be bit-identical to the older-runtime sum. The independent IV inspection finds 45 differing sums, maximum absolute difference5.684341886080802e-14ms, and zero changed individual compute durations. IW exits0 after checking exact individual values, metadata and `math.fsum` equality. This is an auxiliary aggregate-check correction; native arithmetic, strict work equality and accepted tolerances were unchanged. The original IU error is retained at `/data/ycfeng/tmp/megatron-verify-completed-cpu-1115iu.log`; the IV inspection is retained at `/data/ycfeng/tmp/megatron-simulation-compute-difference-1115iv.json`.

The CPU qualification completed full model/optimizer/scheduler/RNG input scans and original-send-only reconstruction before GPU submission. Independent metadata inspection reuses that exact immutable qualification instead of repeating large scans: all60 native manifests/814 raw records map to572 unique reductions (360 singleton,197 two-member,15 four-member;360 SUM,182 MAX,30 MIN). Every original peer output and qualification row matches the independently reconstructed members/occurrence order. All240 pipeline records have complete rank/step/microbatch coverage and unchanged size; all four initializer sizes/mtimes match the completed qualifier. Qualifier canonical SHA256: `a03f4db6da88a5817c45a8d4e2c21cec0d7438298b7d2853e28f207f857b8dff`. Native business SHA256: `7a5b35f74f7d5fd016b55cad1af09f6bb35b757638e381b260f58a5cf16cff17`.

Both jobs were submitted from this machine through personal Python RJobBackend, codesign,0GPU/8CPU/32GB, company image digest `b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. Independent API verifies creator i-fengyicheng, Succeeded/container exit0/restart0 and runtime image identity. Owner sessions19972/87935 consumed normal successful terminals and no longer exist; no launcher process remains. All73/1661 source hashes independently remain unchanged. Only these two CPU readers are released. Old Dense4294 remains live with366 frozen sources.

Exact business commands are retained in `dense_profile_simulation_business_1115iq.json` (port) and `target_dense_operand_qualification_business_1115fo.json` (original). The runtime is mounted `/data/ycfeng/envs/megatron-core020-cu130/bin/python`: Python3.12.13, Torch2.11.0+cu130; no conda activation. Independent verification uses local Python3 and bounded authenticated SSH to `/mnt/ws-jfs/ycfeng`, the approved server mapping of `/mnt/codesign-exp/ycfeng`. Commands executed:

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115it.py
python3 /data/ycfeng/tmp/megatron-verify-completed-cpu-1115iu.py
python3 /data/ycfeng/tmp/megatron-simulation-compute-difference-1115iv.py
python3 /data/ycfeng/tmp/megatron-verify-completed-cpu-1115iw.py
python3 /data/ycfeng/tmp/megatron-record-cpu-release-1115ix.py
```

Evidence: `completed_cpu_canonical_verification_1115iw.json`, `completed_cpu_reader_release_1115ix.json`, platformIT and the actual publication JSONs. Cloud outputs stay at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_profile_simulation_1115iq/` and `target_dense_qualification_1115fo/`; no large copies were made locally. IS cleanup previously retained four exact CPU audit JSONs then removed58 regenerable files/592938bytes. Required420480320-byte initializer, runtime, target source, native inputs and original failure evidence remain retained.
