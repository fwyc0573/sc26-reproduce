# Criterion2 candidate validation-log cleanup report — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Removed five completed Criterion2 validation logs after ownership, process, `/proc/*/fd`, and `lsof` checks; preserved durable result records and reports. |

## Scope and decision

This report records the requested cleanup of five completed validation-time logs produced by the current Criterion2 investigation. The deletion set was explicitly limited to these regular files:

```text
/data/ycfeng/tmp/cp2-baseline-917e628-native-io-replay-20261205.log
/data/ycfeng/tmp/cp2-cp-primitives-native-io-replay-20261205.log
/data/ycfeng/tmp/criterion2_regime_screen_20261204.log
/data/ycfeng/tmp/criterion2_timing_cases_20261204.log
/data/ycfeng/tmp/criterion2_long_context_20261204.log
```

The test outcomes and their interpretation remain in durable task reports. The two native I/O/replay logs are historical checkout-first evidence; the complete target-first r7 result is recorded separately as `581 passed, 0 failed, 0 errors, 0 skipped, 117 warnings`. No source-bound readiness record, CPU receipt, registered plan/result, provenance record, target runtime, calibration evidence or approval registry was selected.

## Pre-delete checks

The cleanup was run from:

```text
/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
```

The branch was `trace-fidelity-cp2-consolidation` at `dcfda59eee5ee25387f80ab3a01c363e71c2e658` before this report was committed. Each target was confirmed to be a same-owner regular file directly under `/data/ycfeng/tmp`, with no symlink involved. The initial logical sizes were:

| File | Bytes |
| --- | ---: |
| `cp2-baseline-917e628-native-io-replay-20261205.log` | 64,251 |
| `cp2-cp-primitives-native-io-replay-20261205.log` | 64,926 |
| `criterion2_regime_screen_20261204.log` | 257 |
| `criterion2_timing_cases_20261204.log` | 2,868 |
| `criterion2_long_context_20261204.log` | 8,407 |
| **Total logical bytes** | **140,709** |
| **Allocated bytes** | **151,552** |

The guard performed all of the following checks immediately before deletion:

1. The process command-line scan found no active workload containing any target path after excluding the guard process and its ancestor chain.
2. A readable `/proc/<pid>/fd/*` scan found zero descriptors resolving to any target file.
3. `lsof -nP -- <five exact paths>` returned no target rows. Its return code was `1`, which is the no-open-file result; stderr contained only unrelated `virtiofs` and `nsfs` mount warnings.
4. The target parent was exactly `/data/ycfeng/tmp`, all files belonged to the current user, and no target path was a directory or symlink.

The first shell inventory attempt exited `127` because that invocation could not resolve `du`, `tail` and `awk`; it stopped before deletion and removed nothing. The guarded `/usr/bin/python3` implementation then recomputed the sizes and repeated the ownership/process/descriptor/`lsof` checks before unlinking the exact five files.

## Guarded cleanup and result

The guard used `/usr/bin/python3` with exact absolute paths, direct-parent containment, non-symlink checks, same-owner checks, process command-line exclusion for only the guard ancestry, readable `/proc/*/fd` resolution, and an exact-file `lsof` query. It then unlinked only the five listed files and checked that each path was absent and not a symlink.

Observed output:

```text
PRE_DELETE_GUARDS=PASS
process_command_references=0
proc_fd_references=0
lsof_stdout_rows=0
lsof_returncode=1
logical_bytes=140709
allocated_bytes=151552
DELETE=PASS
```

The five paths are absent after deletion. `/data` available bytes changed from `198,644,899,840` to `198,645,051,392`, an observed increase of `151,552` bytes.

## Verification and limits

This was a filesystem-only cleanup. No test suite, GPU/RJob, cloud-volume operation, source behavior, threshold, tolerance, approval registry or formal evidence was changed. The retained Criterion2 results remain historical observations copied into durable reports before cleanup.

The old report `test_report_2026-12-05_criterion2_import_or_harness.md` now identifies both native I/O/replay logs as removed validation-time scratch. The cleanup did not alter the fixed target source, the source-bound records or the current CPU-only Criterion6/9 route.
