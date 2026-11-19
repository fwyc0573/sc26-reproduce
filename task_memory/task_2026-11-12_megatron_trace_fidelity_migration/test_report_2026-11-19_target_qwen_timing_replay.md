# Target Qwen Timing Replay CPU Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified target Qwen timing replay/capture and source-bound submission prerequisites; retained actual Dense scheduling refusal. |

The target Qwen timing entry passes CPU admission using the accepted native inputs. Actual Qwen CUDA timing, complete capture/simulator admission, supported overlap and formal accuracy remain pending. No accepted strict-state or original operand collection was repeated.

## Scope and changes

- Existing target Qwen worker/submitter now accept the same off/on/nvtx/on_nvtx timing modes as Dense; the default strict work/state audit remains unchanged.
- Timing composes the original TP/EP replay, native coarse CMD capture, independent Dense reduction reconstruction and PP replay. All reconstruction, clones and replay writes use existing replay ranges. For all-reduce, TP replay observes the original send before the independent reduction replay restores the reconstructed result; native return/work identity is retained.
- Native capture observes both mappings.py and layers.py cached all-gather/reduce-scatter aliases. Actual expert-TP and joint expert-TP/EP group identities are classified in the existing table; original participant lists remain attached.
- Timing submission binds immutable native target sources, accepted qualification sources and current CPU readiness. Historical observer hashes remain provenance of accepted native captures. GPU freezes bind actual runtime and the readiness artifact, rather than inheriting unrelated CPU probes and simulator files.

## Environment and commands

Target: NVIDIA/Megatron-LM core_v0.20.0 commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, `/data/ycfeng/tmp/megatron-target-685fb8b`.
Company image: `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.
Launcher: personal i-fengyicheng RJobBackend, Python3.10.6/brainpp2.8.6; worker Python3.12.13, Torch2.11.0+cu130, TE2.20.2, pytest8.4.1. Four CPU/32GB/zero GPU; local NFS source plus personal cloud mount. Events/NVTX in seam probes are CPU fixtures; native Gloo collectives are real two-rank calls.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-qwen-timing-replay-20261119zzci.py
```

The worker `/data/ycfeng/tmp/sc26-qwen-timing-cpu-20261119zzci.py` executed:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/probe_target_qwen_parallel_replay.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/parallel_fixture --report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/parallel_replay.json
```
Log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/parallel_replay.log`.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/probe_target_parallel_metadata.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/metadata_fixture --report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/parallel_metadata.json
```
Log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/parallel_metadata.log`.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/probe_target_dense_replay.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/dense_fixture --output /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/dense_replay.json
```
Log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_timing_replay_20261119zzci/dense_replay.log`.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
```

The original successful replay/capture CPU run is exp-1119-150140-469800, container0/restart0/owner0. After removing unrelated CPU files from future GPU source-freeze inheritance, the source-bound successor exp-1119-150824-775760 passed the same affected checks. Both934-source releases are independently checked. See [original CPU evidence](target_qwen_timing_replay_cpu_20261119zzbz.json), [current CPU evidence](target_qwen_timing_replay_cpu_20261119zzci.json), [original release](target_qwen_timing_replay_release_20261119zzcf.json), and [current release](target_qwen_timing_replay_release_20261119zzco.json).

## Expected and observed results

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Timed TP replay | Every native replay boundary retains metadata | 40 boundaries /40 metadata | PASS |
| Native metadata | Exact Gloo values/handles, actual four group identities | 72 native calls /64 classified metadata,8 cases | PASS |
| Cached aliases | Both mappings and layers restored on normal/exception exit | All cached aliases restored | PASS |
| Default Dense replay | Original state/RNG/PP and exact reduction semantics retained | Two stages ×two steps | PASS |
| Qualified Dense replay | TP delegate sees original send, then independent result reconstruction | Two stages ×two steps; original sends/handles exact | PASS |
| Existing regressions | No communication/group/compute accounting regression | 38 passed in1.62s (original1.68s) | PASS |
| SDK dry-run | One H800,8CPU,128GB per representative rank | Both case payloads request exactly those resources | PASS, no submission |

Dry-runs: `/data/ycfeng/tmp/sc26-submit-qwen-expert-timing-20261119zzcl-rank0.py --dry-run` and `/data/ycfeng/tmp/sc26-submit-qwen-tp-timing-20261119zzcl-rank4.py --dry-run`, under the launcher environment. Raw outputs are `/data/ycfeng/tmp/sc26-qwen-{expert,tp}-timing-dryrun-20261119zzcl.json`. No actual GPU timing job was created.

## Retained failures and limits

CPU exp-1119-144951-521813 failed the first timed metadata assertion after default strict replay passed. Source inspection identified three native Linear call sites using separately cached layers aliases. The old assertion did not print its observed count: the predicted7 was a source inference, not a measurement. Both aliases are now observed and the measured timed count is40/40. The original failure/container1/restart0/owner1 and741-source release remain in [failure release](target_qwen_timing_parallel_failure_release_20261119zzbu.json).

Separately, actual Dense CPU consumer exp-1119-150824-720899 starts with explicit `SIMULATOR_HARDWARE_TYPE=H800_SXM`, then refuses the first scheduling pass because `forward_step` depends on `get_batch`, which the current target trace omits. This proves complete capture/simulator admission is unfinished. P4 owns observing the real native get_batch call, preserving its values/order and applicable TP broadcasts. Do not synthesize zero-duration input work or remove the dependency to obtain PASS. Qwen GPU timing waits for this required capture correction; accepted native operands/state remain reusable.

Native attribution still has5100 unknown activities and qualified_compute=False. This report does not qualify active compute, unequal-exchange prediction, full actual GPU schedules, overlap, three-repetition timing, fullsize GPU workflow or formal B/A thresholds.
