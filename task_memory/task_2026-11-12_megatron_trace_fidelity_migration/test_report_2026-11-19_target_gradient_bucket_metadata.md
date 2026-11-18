# Target Synchronous Gradient Bucket Metadata — 2026-11-19

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified native bucket metadata, replay exclusion and actual-group full timeline; independently released company CPU reader. |

## Result and scope

PASS for synchronous native DP bucket capture and parser/timeline integration. The fixed B matrix uses neither overlap gradient reduction nor distributed optimizer. The observer patches only the pinned native bucket-group start seam, records each actual tensor through existing CMD sub-operations and calls native all-reduce once per bucket. Native gradient scaling, ready-event wait, coalescing, return value and completion remain under target code. Shapes reflect padded transport buffers; unpadded element counts, bucket identifiers, offsets, reduction, async flag and actual group members remain in the existing free-form trace.

The engine now splits a DP finalizer when actual sub-operations are present, including a singleton group whose local compute must survive communication filtering. It uses recorded collective participants for both prediction and matching. It does not add a second coarse collective or duplicate finalization local compute after expansion. Existing traces without DP sub-operations keep their existing path. This adds no config or public interface.

Overlap native semantics are preserved by leaving that path under native code; this slice does not capture or qualify overlap metadata. TP/embedding/token finalization collectives remain separate work and are not mislabeled DP. Distributed reduction numerics, GPU timing, complete finalizer/simulator admission and formal 5%/10% acceptance remain unqualified.

## Environment and exact commands

Pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`, core_v0.20.0 commit685fb8bd970185e9ac3283fe32a5d6667bf4b268. Native bucket methods execute unchanged on CPU; transport, coalescing and CUDA-stream operations are fixtures. Local target probes: Python3.12.13/Torch2.11.0+cu130 at `/data/ycfeng/envs/megatron-core020-cu130/bin/python`. Local semantic regressions: Python3.10.6/pytest8.3.5 at `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`. Company worker uses the portable Python3.12 interpreter and pytest8.4.1. SDK launcher: Python3.10.6/brainpp2.8.6, i-fengyicheng, codesign.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py -k actual_bucket
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_gradient_buckets.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-dp-buckets-20261119zzaf.json
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-dp-coarse-20261119zzag.json
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_optimizer_collectives.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-dp-optimizer-20261119zzah.json
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-target-gradient-20261119zzai.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-target-gradient-20261119zzaj.py
```

## Observations

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Original DP parsing | Demonstrate missing bucket expansion | 2 focused FAIL/6 deselected,0.27s; sub_ops_list missing | FAIL retained |
| Corrected complete timelines | Two buckets, exact actual groups, local compute once | PASS singleton and four-rank scenarios; four-rank requests groups(0,1,2,3)/(0,1)/(2,3),24/40/40 bytes | PASS |
| Target bucket methods | Timing/fake × sync/overlap × SUM/AVG × singleton/two-member groups | 16 cases;2 original calls and1 coalescing wait each; exact scaled gradients and1 unique ready-event wait | PASS |
| Padding | Sizes6/10,unpadded5/9 |24/40-byte FP32 prediction inputs, without substituting unpadded counts | PASS |
| Replay exclusion | Two1-second replay intervals do not enter compute |4.0ms fake CMD compute; parsed local compute sum4.0ms; metadata durations0.0 | PASS |
| Existing coarse and optimizer paths | Preserve all accepted probe cases |8 coarse cases and4 optimizer cases pass locally and in company worker | PASS |
| Related semantic regressions | Existing and new cases pass |37 PASS in2.02s locally;37 PASS in company Python3.12 worker | PASS |
| Company business/terminal/release | Business assertions, exit0/restart0, unchanged sources | exp-1119-024417-357322 Succeeded, owner2414 exit0, container0/restart0,743 sources independently released | PASS |

The first target fixture omitted `torch.distributed.get_rank`, which native bucket code reads even when force_all_reduce is false. It failed before transport; the fixture now supplies rank0. No native or capture behavior changed for this error. The first engine assertion expected list-valued shapes, while the existing sub-operation parser retains a supported string representation. The assertion now checks actual parsed byte counts; the parser representation is unchanged. Original logs and exact source hashes are retained in [local evidence](target_gradient_buckets_local_evidence_20261119zzak.json).

Company0GPU/2CPU/16GB worker ran on cpu-0122 with exact image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, local NFS100.96.128.195:/data/ycfeng:/data/ycfeng, and required personal codesign volume. [Business evidence](target_gradient_buckets_verified_20261119zzai.json) retains all probe outputs and pytest command/output; [independent source release](target_gradient_buckets_release_20261119zzaj.json) verifies creator, UID, image, NFS, terminal/container/owner status and743 source hashes. Worker script `/data/ycfeng/tmp/sc26-target-gradient-worker-20261119zzai.py`; original cloud business `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_gradient_buckets_20261119zzai/business.json`.

## Next actions

Commit this verified slice and stop extending its fixtures. Continue TP/embedding/token finalization metadata and supported target overlap, followed by actual complete trace simulator admission. Preserve the active native four-H800 reader and port isolation; do not refresh/submit the48-command formal matrix until metadata and simulator prerequisites pass. No accepted strict state or operand collection needs repeating.
