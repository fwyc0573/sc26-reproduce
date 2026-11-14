# Completed corrected Dense repetitions

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Prepared inspection of the first two complete repetitions while the third continues. |

This diagnostic consumes existing corrected Dense captures from `exp-1113-233310-179776`. It does not qualify the unfinished three-repetition matrix. Each selected repetition must contain four logical ranks, four modes, five warmup and ten measured steps; all captures and exports must have completed strict work. Compare GPU active time to the corresponding qualified native GPU active time. Report raw CMD elapsed separately, including absolute and relative differences; their different meanings do not establish a timer defect.

The existing inspector is `tests/integration/megatron_fidelity/inspect_dense_completed_repetition.py`. Its accounting is unchanged; the output description now applies to either original or corrected Dense captures. `dense_formal_completed_controls_1114h.json` is an exact snapshot from the original Dense worktree, with60/72commands complete and no completion flag added. Repetitions0/1 each have24completed commands.

CPU preparation: localPython3.10.6; existing inspector import/CLI, three negative repetition checks (-1, incomplete2, out-of-range3), Python3.9grammar and `git diff --check`: PASS. No new test suite. Exact launch dry-run: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-completed-launch-1114h.py --dry-run > /data/ycfeng/tmp/megatron-dense-completed-dry-run-1114h.json`. Actual SDK payload:0GPU/8CPU/32GB/codesign, required nodeAffinity excludesDense0346, pinned company image, current local `/data/ycfeng`NFS source; PASS. Eleven source/input hashes are retained.

Actual command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-completed-launch-1114h.py`. Worker `/data/ycfeng/tmp/megatron-dense-completed-worker-1114h.py` invokes the existing inspector for repetitions0/1 with the snapshot and `old_dense_native_scoped_compute_1113b.json`. Expected output:16captures/8exports,160measured samples and80qualified GPU samples per repetition;32individual rank/mode/phase activity comparisons per repetition. Original formal source and the native/analysis waiters remain unchanged.

Business metrics and terminal/source verification are pending. Cloud destination: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_completed_diagnostic_1114h`.
