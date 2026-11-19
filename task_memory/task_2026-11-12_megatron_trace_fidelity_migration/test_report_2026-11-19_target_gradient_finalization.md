# Target TP and Shared Embedding Finalization — 2026-11-19

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified actual target TP/embedding reductions, copy-back, mixed timeline and company runtime; released744 sources. |

## Result and scope

PASS for the TP and shared-word-embedding gradient finalization metadata slice. The capture wraps the pinned `_allreduce_non_tensor_model_parallel_grads` and `_allreduce_embedding_grad` call scopes, records each actual reduction through existing CMD sub-operations and invokes native transport once. TP SUM/AVG and shared embedding SUM retain the native flattening, reduction and copy-back, exact tensor identity and actual participants. Existing group labels `tp` and `ep` (embedding) retain their established simulator meaning. No public interface, configuration or trace schema changes.

Eight target-method CPU cases pass across native/fake timing, sequence-parallel versus qk-layernorm, and first/last pipeline ranks. A persistent eight-rank mixed DP/TP/embedding timeline verifies actual groups, padded byte requests, queue completion and local compute exactly once. The company worker also passes16 bucket,8 coarse,4 optimizer cases and38 related regression tests.

These are actual native CPU methods with transport fixtures. Distributed numerical reduction, GPU performance, complete actual-trace simulator admission, target overlap and formal5%/10% accuracy remain unqualified. Qwen TP/EP forward/backward metadata still needs actual-trace admission. `calculate_per_token_loss=False` is the target default (transformer_config.py:313); schedule call sites867/2093/2536 pass token counts only when that option is enabled, and current B entry arguments do not enable it. This is source inference for the current matrix, to be checked at actual model startup; no unreachable token-normalization path is added.

## Environment and commands

Target `/data/ycfeng/tmp/megatron-target-685fb8b`, core_v0.20.0 /685fb8bd970185e9ac3283fe32a5d6667bf4b268. Local probe Python3.12.13/Torch2.11.0+cu130; local regression Python3.10.6/pytest8.3.5. Company Python3.12.13/Torch2.11.0+cu130/pytest8.4.1, exact approved image and local NFS recorded in the release. SDK Python3.10.6/brainpp2.8.6, personal i-fengyicheng/codesign.

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_gradient_finalization.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-finalization-20261119zzao.json
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-target-finalization-20261119zzaq.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-two-cpu-20261119zzar.py
```

## Observations

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Native TP and embedding | SUM/AVG/SUM,3 native calls, exact copy-back and tensor identity |8 cases pass; TP groups[0,1]/[4,5], embedding[0,4] | PASS |
| Parser/prediction | True buffers and participants, existing group semantics |8 or16/12/24-byte requests, labels tp/tp/ep | PASS |
| Mixed full timeline | TP2/PP2/DP2, DP/TP/embedding groups, compute once |12 collective requests at24/12/40 bytes, all8 queues drain,4+rank ms local compute | PASS |
| Local regressions | All related semantics |38 passed in2.18s | PASS |
| Company native-method probes |8 finalization/16 bucket/8 capture/4 optimizer |All pass under Python3.12 worker | PASS |
| Company regressions |38 pass |38 passed in1.79s | PASS |
| Terminal/source release |Business PASS, owner/container0, restart0, unchanged hashes |exp-1119-140132-687608 Succeeded;744 hashes independently released | PASS |

The first probe omitted distributed `is_initialized=True`, causing the target's `get_pg_rank` to return None before any reduction. Only the fixture was corrected; the next eight cases pass. Original failure and local evidence hashes are retained in [local evidence](target_gradient_finalization_local_evidence_20261119zzas.json). [Company evidence](target_gradient_finalization_verified_20261119zzaq.json) records all commands, native-method outputs and pytest results; [independent release](target_gradient_finalization_release_20261119zzar.json) records live creator, UID, image, local mount, terminal/container/owner and744 source checks. Cloud business: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_gradient_finalization_20261119zzaq/business.json`.

## Next actions

Stop extending this slice's fixtures. Consolidate verified source and task records into the active branch, then verify actual Dense trace/parser/simulator admission using accepted original operands. Advance Qwen TP/EP forward/backward metadata and target overlap on their actual paths. Refresh formal matrix source/count bindings only after complete admission. Do not repeat the accepted300 strict-state steps.
