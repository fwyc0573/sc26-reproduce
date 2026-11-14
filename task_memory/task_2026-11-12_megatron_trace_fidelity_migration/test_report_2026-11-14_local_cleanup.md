# Local Task Artifact Cleanup

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Archived authorized removal of superseded task runtimes and post-cleanup verification. |

The user authorized removal of task-created large and smoke artifacts and repeated that instruction on November 14, 2026. The completed cleanup removed only `/data/ycfeng/envs/megatron-core020` (failed Torch2.6/cu124 candidate) and `/data/ycfeng/envs/cuda-12.3.2` (superseded compiler). Before deletion, process mappings, current frozen input manifests, and the qualified runtime's symlinks and `.pth` files contained no references to those directories. The original package metadata and build-failure evidence remain in `cleanup_runtime_preflight_1114ei.json` and prior target-runtime reports.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Removed directory identity | Task-created and superseded, with no active consumer | Both candidates qualified before removal | PASS |
| Allocated bytes released | Sum of candidate allocations | 6,820,233,216 bytes (6.351837 GiB) | PASS |
| Filesystem free space | More free space after cleanup | 67,188,764,672 to 74,014,507,008 bytes; delta 6.356968 GiB | PASS |
| Formal sources and working runtime | Preserve active inputs, cu130 runtime, CPython, compatibility libraries and pinned source | Preserved as listed in `cleanup_1114ej.json` | PASS |
| Complete target import probe | Exit0 and five modules resolve inside pinned target | Python3.12.13/Torch2.11.0/TE2.20.2/CUDA13/cuDNN91900; CPU-only `pass=true` | PASS |

The first full post-cleanup probe and the scoped import diagnostic exited124 at their timeout. The scoped diagnostic completed all seven imports before the process failed to terminate within the limit. Their cause is unresolved. Preserve `/data/ycfeng/tmp/megatron-target-after-cleanup-1114ej.log` and `/data/ycfeng/tmp/megatron-cleanup-import-diagnostic-1114el.log`; neither is discarded as a successful run.

The subsequent complete probe used `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, the faulthandler wrapper `/data/ycfeng/tmp/megatron-after-cleanup-runtime-check-1114en.py`, and `tests/integration/megatron_fidelity/target_runtime_probe.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --cpu-only --output <task>/target_runtime_after_cleanup_1114en.json`. It exited0 and printed `TARGET_RUNTIME_PROBE_PASS`. Log: `/data/ycfeng/tmp/megatron-after-cleanup-runtime-check-1114en.log`. Its results are CPU imports, not new CUDA kernel or model-timing acceptance.

Deletion was performed by the prior execution turn; its exact shell invocation was not retained in the handoff. The retained JSON records the exact paths, ownership/consumer checks, byte accounting and successful removal. Current verification commands are `date -Iseconds` and `df -h /data/ycfeng`; the continuation observed 94% usage and66GiB available at22:44HKT. Filesystem values vary with other writers. No behavior change or fallback was introduced to address the timeouts.
