# Unused derived simulation cleanup

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Removed four task-created simulation derivative directories after input/consumer checks. |

The user's cleanup authorization covers unused task artifacts. Removed only four completed CPU simulation derivative directories: `megatron-dense-formal-simulation-i5ovvl15`, `megatron-dense-formal-rebased-1114m`, `megatron-dense-measured-allreduce-1114al`, and `megatron-dense-rank-metadata-1114r`, all under `/data/ycfeng/tmp`.

Exact command: `timeout 60s python3 /data/ycfeng/tmp/megatron-derived-simulation-cleanup-1114fe.py` (local Python 3.10.6). It verifies the three current frozen manifests, checks all accessible local process commands/open descriptors, preserves the complete per-file size/SHA256 manifest and rechecks content before deletion. Complete aggregate reports, the immutable simulation input report, source captures, current prepared inputs and qualified runtime remain present. Original raw capture evidence stays in the personal cloud. Removed files are regenerable derived traces, timelines and packaging files.

Expected: no active consumer/frozen reference; all four directories absent; retained report hashes unchanged. Actual: **PASS**. Allocated file bytes removed: 67,330,048 (64.2109375 MiB); observed free-space increase: 67,375,104 (64.25390625 MiB). Directory allocation and concurrent filesystem activity can affect the free-space delta. Per-file manifests and retained report identities are in `cleanup_derived_simulations_1114fe.json`.

The bounded task-name inventory measured 1,265 local temporary entries totaling approximately 0.607601 GiB before deletion. Approximately 401 MiB is necessary shared initial weights; 84.727 MiB is the pinned target source. No task-owned GB-sized regenerable temporary copy remains. An attempted `systemd-run --user --scope -p MemoryMax=30G` inventory failed before inspection because no user bus was available. The inventory completed with a 60-second timeout and `RLIMIT_AS=30 GiB`; it did not recurse into unrelated temporary directories. The earlier broad recursive filename search was terminated and was not used to authorize deletion.

This cleanup does not establish timing or migration acceptance. It does not stop the malformed CPU RJob or release its source freeze. Qwen's native input-window owner remains active, and the completed first window is undergoing zero-GPU input qualification on a different node.
