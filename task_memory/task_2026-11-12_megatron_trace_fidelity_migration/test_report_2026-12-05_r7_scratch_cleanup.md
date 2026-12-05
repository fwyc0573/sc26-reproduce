# Criterion2 r7 scratch cleanup report — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Removed the completed r7 Criterion2 harness and focused follow-up scratch paths after process, descriptor and `lsof` checks; preserved all durable test evidence and task records. |

## Scope and decision

This report records the requested cleanup of two validation-time scratch paths created by the current task:

- `/data/ycfeng/tmp/cp2-criterion2-harness-20261205-r7`
- `/data/ycfeng/tmp/cp2-criterion2-focused-20261205-r5`

The r7 harness and focused follow-up had already completed. Their test results, command, environment, source identity and acceptance limits are recorded in `test_report_2026-12-05_criterion2_harness_refresh.md`, `progress.md`, `summary.md` and the Criterion2 checkpoints. The paths were reproducible scratch outputs, so they were eligible for removal under the user's cleanup instruction.

No other `/data/ycfeng/tmp` path was selected. In particular, the fixed target runtime, source-bound readiness and CPU receipt JSONs, registered measurement plans and results, OP1128A provenance, calibration evidence and approval registries were preserved.

## Pre-delete checks

The check ran from:

```text
/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
```

The current branch was `trace-fidelity-cp2-consolidation` at `5de3ac74b8e6aa080272681f44e48bc0ba2016cf` before this report was created. The cleanup used `/usr/bin/python3` version `3.10.6` and `lsof` version `4.93.2`.

For each target, the guard verified that the path was an existing, non-symlink directory whose resolved parent was exactly `/data/ycfeng/tmp`. The initial inventory was:

| Path | Logical bytes | Allocated bytes | Files | Directories | Links |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cp2-criterion2-harness-20261205-r7` | 96,284 | 102,400 | 3 | 0 | 0 |
| `cp2-criterion2-focused-20261205-r5` | 99 | 4,096 | 1 | 0 | 0 |
| **Total** | **96,383** | **106,496** | **4** | **0** | **0** |

The following checks were performed before deletion:

1. A `/proc/<pid>/cmdline` scan found no active workload command containing either target path after excluding the inspection process and its ancestors.
2. A readable `/proc/<pid>/fd/*` scan found no descriptor resolving into either target tree.
3. `lsof -nP +D <target>` returned no target file rows for either tree. It emitted only unrelated warnings for `virtiofs` and `nsfs` mounts.
4. The paths were identified as the current task's r7 harness/focused outputs by exact references in the task report and progress record. No other task path was included in the deletion set.

The checks used the following command forms:

```bash
stat -c 'owner=%U:%G mode=%a mtime=%y' <target>
find <target> -maxdepth 2 -type f -printf '%u:%g %m %s %p\n'
python3 -B - <<'PY'  # process command-line and readable /proc/*/fd scan
lsof -nP +D <target>
PY
```

## Guarded cleanup

The cleanup used a Python `shutil.rmtree` guard that checked every target immediately before removal. It required an exact direct parent, rejected symlinks, required directories, excluded the cleanup process and its ancestors from active-process checks, and refused to continue when any command-line, readable file descriptor or `lsof` row referenced a target.

Only the two listed directories were removed. After removal, both paths were absent and were not symlinks.

The observed `/data` availability changed as follows:

| Measurement | Bytes |
| --- | ---: |
| Available before cleanup | 198,077,538,304 |
| Available after cleanup | 198,077,644,800 |
| Observed increase | **106,496** |

The logical footprint removed was **96,383 bytes** and the allocated footprint released was **106,496 bytes**.

## Verification and limits

This was a filesystem-only cleanup. No test suite, GPU/RJob, cloud-volume operation, source edit, approval change or registered evidence mutation was performed. No test rerun was necessary because the deleted files are reproducible logs/JUnit/command scratch and their observed results remain recorded in durable task documents.

The retained r7 result remains `581 passed, 0 failed, 0 errors, 0 skipped, 117 warnings in 240.62s`; the focused follow-up remains `4 tests in 12.16s`. These values are evidence from the completed run, not a result of rerunning after cleanup.
