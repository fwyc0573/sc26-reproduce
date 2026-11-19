# Target Native Batch Preparation Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Preserve first CPU parser failure and the corrected local regression; source-bound native schedule admission is pending. |
| 2026-11-19 | Record PP2 replay deadlock (zzcw), the reviewed steady P2P partner fix, and the passing company CPU admission zzdg. |

## Result and acceptance scope

CPU admission PASS (zzdg, 2026-11-19). The actual Dense all-rank simulation first reached a deadlock because the trace omitted native `get_batch`, which the existing forward schedule requires. The correction observes `entry.get_batch` in its actual training step, preserves its return values, and records the actual native TP broadcast tensor metadata. It does not remove a dependency or synthesize batch time. Existing accepted20 logical ranks/300 strict-state steps and original operands are reused.

Required admission: actual target capture seam restores entry methods; pinned native batch helper executes on Gloo2 with exact tensors, participant/root identities and byte counts; actual target PP2/PP8 schedules produce complete batch commands and run through the existing simulator. The synthetic timeline backend only verifies synchronization and surrounding compute preservation. H800 TP2 broadcast numerical prediction, actual CUDA timing and full accuracy remain unqualified.

## Changes and evidence

- `megatron/profiler/core020_capture.py`: observe the native entry's batch call; add broadcast to the existing collective classification and preserve source rank. Native arguments, values, work identity and exception restoration remain covered.
- `megatron-sim-engine/src/core/simu_engine.py`: split actual TP batch sub-operations with the existing path; match broadcast using the existing collective mechanism; normalize broadcast source_rank to integer at the parser boundary.
- Existing capture, parallel metadata and native pipeline fixtures exercise the changed path. `test_simu_engine_batch_compute.py` verifies both ranks wait for completion, local compute survives and forward depends on get_batch.

## Exact local verification

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13. `SIMULATOR_HARDWARE_TYPE=H800_SXM` uses the existing explicit0GPU configuration.

```bash
SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
```

Expected39PASS. Actual **39passed in2.69s**, PASS. Raw log: `/data/ycfeng/tmp/sc26-batch-regression-local-20261119zzcv.log`. Synthetic explicit2.5ms broadcast fixture: rank0 arrival2/wait1ms, rank1 arrival3/wait0ms; common finish5.5ms; after3ms local compute, forward runs8.5–9.5ms. This is a scheduler regression, not a measured cost model.

## First company CPU failure and source release

`exp-1119-152135-385327`,0GPU/4CPU/32GB, cpu-0132, Failed/container1/restart0/owner1. Existing38 regressions PASS; new regression failed because parsed broadcast source_rank was string `'0'` instead of integer0. Correct the parser type at the existing boundary; retain rank-specific arrival and waiting semantics in the fixture.

Launcher: `/data/ycfeng/tmp/sc26-submit-qwen-timing-replay-20261119zzcr.py`. Worker: `/data/ycfeng/tmp/sc26-qwen-timing-cpu-20261119zzcr.py`. Cloud logs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzcr/pytest.log`. Independent [failure and release](target_batch_capture_failure_release_20261119zzcu.json) verifies personal creator, company image, current-machine NFS, terminal container and935 unchanged source hashes. No GPU was allocated.

## Source-bound successor

`exp-1119-153017-957543`,0GPU/4CPU/32GB, owner session23473, submitted at15:30HKT. Launcher: `/data/ycfeng/tmp/sc26-submit-qwen-timing-replay-20261119zzcw.py`; worker: `/data/ycfeng/tmp/sc26-qwen-timing-cpu-20261119zzcw.py`. It also prepares exact TP2 batch broadcast payloads from all accepted native rank audits and verifies peer identities. Result: Failed/container1/restart0 on gpu-h800-0030 (CPU only). 39 regressions and the TP2 batch payload preparation ([target_qwen_batch_broadcast_cases_20261119zzcw.json](target_qwen_batch_broadcast_cases_20261119zzcw.json)) completed first. The PP2 native pipeline fixture then failed in the simulator with `ValueError: Deadlock detected in schedule replay`: LastStage ranks 2/3 waited at `forward_step(batch=0)` with pending `forward_step(0), loss_func(0), backward_step(0), send_backward(0), recv_forward(1), get_batch(1)`; FirstStage ranks waited at `backward_step(0)` behind a fused `send_forward(1)/recv_backward(0)`. [Release](target_batch_capture_failure_release_20261119zzdf.json): 935 source hashes unchanged.

## Root cause and simulator correction

Diagnosed by codex-implement request `af249479-e446-47ab-ab65-996c1561838e` on the host ([report](codex-implement-af249479-e446-47ab-ab65-996c1561838e/implementation.md)); reviewed by Claude. The scheduler labeled every steady Megatron P2P op `p2p_fused` and consumed the next queued op as its partner. On a non-first stage the first steady `recv_forward` is a standalone native call, and its next op is now `get_batch`. PP2 therefore registered `recv_forward(0)` + `get_batch(0)` as one fused pair and deadlocked; PP8 raised `KeyError: 'get_batch'`.

- `simu_engine.py` scheduling step: keep the fused path only when the next steady queued op is the native partner pair (`send_forward/recv_backward`, `send_backward/recv_forward`, either order); otherwise schedule the op as standalone `p2p`.
- `simu_engine.py` `_calculate_comm_duration`: a matched Megatron P2P list with exactly two records (one send, one receive) is costed as standalone `p2p`.
- `simulate_trace_step.py`: the completion check also requires `get_batch` count == microbatches.
- New regression `megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py`: native-order PP2 last stage and PP3 middle stage; 2/2 FAIL before, PASS after.

No trace record reordering, dependency removal, synthetic batch cost, deadlock-check suppression or scaling. DeepSpeed op names are not in `MG_COMM_OPERATION` and keep their behavior. Codex host evidence: reproduction `/data/ycfeng/tmp/sc26-pp-deadlock-repro/repro.py` FAIL before / PASS after; original failing traces keep 32 (PP2) and 224 (PP8) P2P records matched with their native partners; CPU probes capture 8, parallel metadata 16/88/80, Qwen parallel replay 40, Dense replay 2, all PASS. Claude independent rerun of the 39-test set plus the new test: **41 passed in 2.19s**, PASS (Claude's sandbox cannot initialize Gloo, so the fixtures were checked through Codex outputs and the company job below).

## Company CPU admission (PASS)

`exp-1119-162906-586335`, 0 GPU/4 CPU/32 GB, cpu-0125, company image `megatron-h800@sha256:b7072775…`, submitted through ds4-exec label `batch-cpu-admission-1119dh` (the first label `1119dg` stopped before submission because the HOST shell lacked `KUBEBRAIN_WORKSPACE_NAME`; no job was created). Launcher `/data/ycfeng/tmp/sc26-submit-qwen-timing-replay-20261119zzdg.py`; worker `/data/ycfeng/tmp/sc26-qwen-timing-cpu-20261119zzdg.py`; cloud directory `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzdg`.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Terminal state | Succeeded, exit 0, restart 0 | Succeeded, exit 0, restart 0 (08:29:15–08:30:19Z) | PASS |
| Source freeze | 936 hashes unchanged | 936 unchanged | PASS |
| Regressions | 41 passed | 41 passed in 3.16s | PASS |
| PP2 all-rank simulation | ranks 0–3 get_batch/forward/backward 4, optimizer 1, completed | 4/4/4/1 on every rank, completed | PASS |
| PP8 all-rank simulation | ranks 0–7 get_batch/forward/backward 8, optimizer 1, completed | 8/8/8/1 on every rank, completed | PASS |
| Qwen parallel replay / metadata | 40 replay; 88 native calls, 80 captured | 40; 88/80 | PASS |

Evidence: [business report](target_qwen_timing_replay_cpu_20261119zzdg.json), [receipt](target_qwen_timing_replay_submission_20261119zzdg.json). Source freeze released after this hash verification.

## Remaining limits

H800 TP2 broadcast numerical prediction, actual CUDA batch timing, Qwen CUDA metadata/timing and formal accuracy remain unqualified. The CPU simulations use the analytical backend and only show complete, deadlock-free replay of actual native order.
