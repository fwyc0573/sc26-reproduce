# Target Qwen routing gather repair

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded original TP failure, complete CPU routing validation, strict replay checks and prepared GPU successor. |

## Result and scope

The first actual target TP strict fake failed at its first expert all-to-all: `ValueError: Fake all-to-all splits differ from native`. It did not pass state acceptance. Native v0.20 dispatcher gathers routing counts on a distinct four-member TP×EP process group, while the existing capture/replay filters only the two-member TP and EP group objects.

Complete original routing input qualification now passes. Reconstructing peer counts from retained original routing maps, then executing the pinned native `MoEAlltoAllTokenDispatcher.preprocess`, exactly reproduces all5760 expert token vectors across120ranksteps and the entire forward/backward all-to-all split inventory. Explicit CPU allocation/synchronization fixtures are used; no GPU or timing claim follows.

## Commands, environment and expectations

Runtime: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, Torch2.11.0+cu130. Target source `/data/ycfeng/tmp/megatron-target-685fb8b`, commit685fb8bd970185e9ac3283fe32a5d6667bf4b268. Submission uses personal StepMind Python3.10.6/brainpp2.8.6 and the pinned company H800 image from the original receipt.

1. `source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh`, then `$STEPMIND_PYTHON -u -B /data/ycfeng/tmp/sc26-submit-routing-20261117k.py`. Exact worker command and all source hashes: `target_qwen_routing_submission_20261117k.json`. Expected all120ranksteps/5760maps/native token vectors/split inventories exact. Actual PASS, exp-1117-215230-880177 Succeeded/container0/restart0/owner0. Full report cloud path and SHA: `target_qwen_routing_verified_20261117n.json`. Local launcher log `/data/ycfeng/tmp/sc26-routing-owner-20261117k.log`.
2. `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_qwen_routing_replay.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /data/ycfeng/tmp/sc26-routing-replay-20261117l --report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_routing_replay_20261117l.json` (actual invocation uses absolute script/report paths and cwd=/data/ycfeng). Expected missing-gather split mismatch reproduced, then16exact checks; changed local counts rejected, injected failure propagated, hooks restored. Actual all PASS; declared synthetic CPU input/allocation/sync fixtures. Log `/data/ycfeng/tmp/sc26-routing-replay-20261117l.log`.
3. `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q tests/unit_tests/profiler/test_target_qwen_operands.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_target_qwen_operand_submission.py --basetemp=/data/ycfeng/tmp/sc26-routing-regression-20261117n`. Expected all existing related checks pass. Actual36passed in3.07s; log `/data/ycfeng/tmp/sc26-routing-regression-20261117n.log`.
4. Prepared `submit_target_qwen_fake_work.py --dry-run`; exact SDK payload `/data/ycfeng/tmp/sc26-routing-fake-sdk-20261117m.json`. Expected1H800/8CPU/128GB/one replica. Actual PASS; no GPU submitted by this check.

## Failure and arithmetic diagnosis evidence

Strict GPU exp-1117-213604-335163 exited1 at13:41:12Z before the platform Failed status at13:41:14Z; no restart. Application log SHA and original cloud path: `target_qwen_tp_strict_fake_failure_20261117i.json`. Personal API/events/DeepScan read; both all-operation audit queries timed out15s, so an audited stop actor remains UNKNOWN. Selected evidence: `target_qwen_tp_strict_fake_rca_20261117n.json`; original collection `/data/ycfeng/tmp/sc26-rca-exp-1117-213604-335163`. Readers/source identities independently released in `target_qwen_reader_release_20261117j.json`.

Expert CPU job exp-1117-213846-076945 passes diagnostic execution: the source-derived channel-local RING/SIMPLE16-channel layout matches both retained actual NCCL probe buffers exactly (81999360 and82000384 FP32 values). The old global layout mismatches8992203 and23019849 values. Neither layout matches the original native eight-GPU run; original expert operand qualification remains pending. Evidence: `target_qwen_ring_layout_20261117h.json`.

## Remaining acceptance

Run the repaired actual TP rank0 before the other ranks. Expert original-communicator arithmetic, all remaining strict state coverage, formal coarse compute/step thresholds, overlap, full-size fake, B/A and final consolidation remain pending. No tolerance, model setting, backend, native source or timing criterion changed.
