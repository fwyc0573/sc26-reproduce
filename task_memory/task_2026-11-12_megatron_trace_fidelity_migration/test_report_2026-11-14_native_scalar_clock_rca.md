# Native optimizer scalar clock RCA

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Archived complete same-capture event activity and the independently verified CPU terminal evidence. |

The observed global scalar wall span includes previously queued optimizer computation. Subtracting its entire approximately 24 ms from the optimizer parent would incorrectly remove approximately 22 ms of computation. CUDA scalar event elapsed and host event wait are separate quantities. This result rejects that deduction; it does not change production timers, coarse operations or acceptance criteria.

## Inputs and exact execution

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis`; source HEAD before this archive: `ddf2b08`.
- Original native global-scalar analysis: `native_cmd_activity_1114ck.json`.
- Native global-parent/event-subop capture: `dense_native_event_1114eq.json`, job `exp-1114-230013-718212`. It preserves three repetitions, five complete warmup steps and ten measured steps, all four ranks, four F/four B/one optimizer per step and exact native norm decisions. Only the `on_nvtx` captures have activity evidence used here.
- CPU analysis job: `exp-1114-232422-600368`; owner session `91912`, consumed exit 0. Company image: `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.
- CPU Python: `/opt/conda/envs/megatron_env/bin/python`, 3.9.18. Exact three subprocess argument arrays and log paths are retained in `native_event_activity_cpu_1114ez.json`. They run the eight scalar attribution tests, the existing native Nsight export/analyzer, and `tests/integration/megatron_fidelity/compare_native_event_activity.py` against the captured event reports.
- Company tests: 8 PASS in 0.15 s. Local resume verification: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_event_activity.py tests/unit_tests/profiler/test_native_cmd_activity.py`: 8 PASS in 0.25 s, Python 3.12.13. Both new source files parse with `ast.parse(..., feature_version=(3,9))`: PASS.
- Durable raw SQLite, launch records and logs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/native_event_activity_1114ez/`; source captures: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_native_event_1114ec/`. No large raw outputs were copied to the local host.

## Expected result and observations

The falsifiable queued-compute hypothesis predicts that the host scalar synchronization waits for compute launched before the collective host phase, while event scalar elapsed tracks the collective activity. Every scalar must have an enclosing optimizer phase and one event synchronization on its actual thread, before the next scalar starts. Missing, duplicated or different-thread synchronization is refused.

All three Nsight exports and 120 measured rank-step observations completed; all 240 optimizer scalar observations have qualified activity. The ranges below are the minimum and maximum of the 12 repetition/rank group medians. They explain the cause and do not replace the retained individual samples.

| Quantity | Global scalar captures (ms) | Event scalar captures (ms) |
| --- | ---: | ---: |
| Reported scalar span, sum of two per step | 23.925–24.340 | 0.335–1.540 |
| Host scalar phase-start to synchronization end | 23.884–24.305 | 23.807–24.225 |
| Previously queued compute active during that wait | 21.853–22.931 | 21.616–22.893 |
| Communication active during that interval | 0.337–1.480 | 0.322–1.533 |
| Coarse optimizer parent elapsed | 89.805–90.290 | 89.660–89.975 |
| Optimizer compute active | 88.073–88.908 | 88.052–88.649 |

**PASS: causal clock attribution.** The host wait remains approximately 24 ms with event timing, while the reported scalar event spans become approximately 0.3–1.5 ms. Approximately 22 ms of compute was launched before the scalar phase. The optimizer parent stays approximately 90 ms and active computation approximately 88 ms. The full global scalar wall span therefore cannot represent removable communication time.

**PASS: independent execution/source qualification.** `ended_owner_verification_1114fc.json` independently checks Succeeded, container exit 0, restart count 0, personal creator, pinned image and local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. All 14 submitted source hashes matched and that source freeze is released. This verification does not release other jobs' source freezes.

## Remaining acceptance failures and limits

`dense_corrected_native_event_cmd_1114fa.json` keeps all 120 corrected fake rank-steps against the complete event native commands. Optimizer maximum group median difference is 0.719673%; forward maximum group median difference is 7.121256%, above the accepted 5%. The raw native backward phase also includes DP/embedding communication. It is not a pure-compute reference. The earlier 2.825942% value applies to the `backward_step` operation, not the full raw backward phase.

The already retained default simulator result still has a 15.589188% sample failure. Its measured-allreduce counterpart retains all 30 samples, maximum error 7.728179%, but does not turn the default backend into a pass. The repetition1/sample5/rank2 forward spike's activity cause is still unresolved. No sample is discarded or replaced.

Event elapsed, GPU-active union and unperturbed whole-step elapsed stay distinct. Global and event groups are separate complete captures; this comparison does not prove an unperturbed timing pass. No scalar deduction, ordinary launch-gap removal, scaling, production timer change or threshold change is introduced. Pure compute, default/overlap, Qwen, fixed-target migration, stage B completion, stage A and final skills remain unfinished.
