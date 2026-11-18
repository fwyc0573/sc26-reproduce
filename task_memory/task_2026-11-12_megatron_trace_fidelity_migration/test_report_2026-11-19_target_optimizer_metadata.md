# Target Optimizer Collective Metadata — 2026-11-19

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified native scalar capture and exact recorded-group prediction/matching, with independent company CPU reader release. |

## Result and remaining acceptance

PASS for the optimizer scalar metadata slice of P5b. The observer reuses CMD's existing sub-operation decorator to retain actual tensor shape/dtype, reduction operator and native group members, while calling native transport exactly once and preserving its return value. The Dense fake timing entry now binds its existing CMD scaling mode so replay communication has zero metadata duration and uses the existing replay-excluded compute clock. Native timing retains measured communication durations. This does not qualify DP/finalization metadata, GPU timing, numerical distributed reduction, full simulator admission or formal accuracy.

The actual target optimizer selects `pg_collection.tp_ep_pp` for expert parameters and `pg_collection.mp` for dense parameters (`megatron/core/optimizer/__init__.py:915`). Both can occur within one optimizer command. Previously the engine always predicted and matched against the rank-level dense `mp_groups`, even when the trace supplied different native members. Three focused cases failed before correction. The engine now retains `group_ranks` and `reduce_op` from existing free-form CMD attributes in existing `Operation.trace_metadata`; prediction requests and matching use the same recorded member list. Existing traces without that attribute retain their topology groups. The small group reader rejects malformed/duplicate members or a group omitting the current rank instead of silently substituting another group. No config or public interface is added.

## Verification

Pinned target `/data/ycfeng/tmp/megatron-target-685fb8b`, commit685fb8bd970185e9ac3283fe32a5d6667bf4b268. Local launcher Python3.10.6/brainpp2.8.6; CPU regression environment `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6/pytest8.3.5. Actual target probes use `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13/Torch2.11.0+cu130. CPU fixtures replace transport/CUDA allocation, while target gradient infinity-norm and zero-count functions execute unchanged; this is not a validation of actual L2 CUDA kernels or distributed numerical reduction.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py -k 'optimizer_mp_allreduce or profile_parser_breaks_optimizer'
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-optimizer-capture-20261119zs.json
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_optimizer_collectives.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-optimizer-collectives-20261119zx.json
```

| Check | Expected | Actual |
| --- | --- | --- |
| Before group correction | Demonstrate recorded-group mismatch | 3 FAIL / 3 PASS /9 deselected,0.26s; original log `/data/ycfeng/tmp/sc26-optimizer-groups-red-20261119zu.log` |
| Observer modes | All8 prior mode/rank cases preserve native calls | PASS8, each measured optimizer has1 scalar record |
| Actual target scalar functions | Norm2.0,zero-count1; MAX/SUM/MAX; dtypeFP32/int64/FP32; 3 original calls/case | PASS4 cases: native/fake × groups[0,2]/[0,1,2,3]; async tensor/work identity preserved |
| Parser → prediction → matching | Retain exact native group and4/8/4-byte scalar payloads | PASS12 scalar records across4 cases; topology's[0,2] does not replace actual[0,1,2,3] |
| Mixed-group complete timelines | Dense MP2 and expert MP4 within one optimizer command | PASS: three collective requests target(0,2),(1,3),(0,1,2,3); all four ranks drain, compute durations preserved |
| Related regressions | Original semantic/finalization/compute-clock cases pass | 35 PASS in2.12s; log `/data/ycfeng/tmp/sc26-optimizer-groups-green-20261119zzc.log` |

The first four-rank timeline fixture omitted ranks2/3 from its PP groups and failed with stage_kind=None (34 PASS/1 FAIL,19zzb). The fixture now supplies both actual PP2 groups[0,2] and[1,3]; no engine change was made for that input error.

The first local parser probe19zw passed the whole trace prefix to a parser expecting just the command; its name assertion failed. The probe now removes the existing rank prefix exactly as the PP parser does;19zx passes. No engine behavior was changed for that fixture error.

Company CPU run exp-1119-022918-601545,0GPU/2CPU/16GB, exact image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, local NFS100.96.128.195:/data/ycfeng:/data/ycfeng and required codesign volume. Exact launch and worker scripts: `/data/ycfeng/tmp/sc26-submit-target-optimizer-20261119zz.py`, `/data/ycfeng/tmp/sc26-target-optimizer-worker-20261119zz.py`. Owner61536/container0/restart0, Succeeded. [Selected source-bound business](target_optimizer_collectives_verified_20261119zz.json); [independent release](target_optimizer_collectives_release_20261119zza.json) binds creator/UID/image/NFS/737 unchanged sources and owner/container exits. Cloud original: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_optimizer_collectives_20261119zz/business.json`.

## Next actions

Stop extending optimizer fixtures after this verified member-list path. Continue actual DP bucket/finalization metadata, including local compute and supported overlap trigger/wait semantics, then complete simulator admission before refreshing/submitting the48-command formal matrix. Keep port code isolated from frozen active native source paths. No accepted300-step state run or original native operand collection needs repeating.

Local mode and red/green regression evidence is retained in [target_optimizer_capture_verified_20261119zzd.json](target_optimizer_capture_verified_20261119zzd.json), including exact original failing assertions and final observed test output.
