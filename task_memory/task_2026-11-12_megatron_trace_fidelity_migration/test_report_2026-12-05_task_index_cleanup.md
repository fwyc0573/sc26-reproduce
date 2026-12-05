# Task Index Scratch Cleanup — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Removed two completed task-created index files after process, descriptor, and `lsof` checks; recorded exact footprints and observed filesystem release. |

## Scope and acceptance

This cleanup followed the user's request to remove completed task smoke/history scratch and release local disk space. The target set was limited to two completed, regenerable index files created by this task:

- `/data/ycfeng/tmp/trace_fidelity_tmp_refs_20261205.txt`
- `/data/ycfeng/tmp/trace_fidelity_task_files_20261205.txt`

Acceptance required that both paths be regular files directly under `/data/ycfeng/tmp`, that no task process command line or open descriptor reference either file, that `lsof` report no target rows, that both files be absent after removal, and that durable task evidence remain untouched.

## Commands and environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- Branch: `trace-fidelity-cp2-consolidation`.
- Host versions: Python `3.10.6`, Git `2.34.1`, `lsof 4.93.2`.
- Target discovery and validation used a Python 3.10.6 script. It checked exact direct-parent containment under `/data/ycfeng/tmp`, rejected symlinks and non-regular files, measured logical and allocated bytes with `lstat`, inspected process command lines, inspected readable `/proc/*/fd` links, and assembled the target-scoped `lsof` query.
- The guarded removal unlinked only the two validated regular files, then verified that both paths were absent.
- No test suite was run. This was a filesystem-only cleanup and did not change source or runtime behaviour.

## Results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Target identity and path safety | Two completed task index files, regular files, direct children of the fixed parent | Both paths passed ownership and parent-containment checks; neither was a symlink | PASS |
| Active process references | No matching task process or readable open descriptor | No matching command-line process, no readable `/proc/*/fd` reference, and no target row from `lsof` | PASS |
| Target footprint | Record exact pre-removal sizes | `trace_fidelity_tmp_refs_20261205.txt`: 233,059,628 logical bytes / 233,062,400 allocated bytes; `trace_fidelity_task_files_20261205.txt`: 303,436 logical bytes / 307,200 allocated bytes | PASS |
| Removal | Both files absent afterward | Both target paths were absent after the guarded removal | PASS |
| Filesystem space | Available space increases by the observed allocation | The cleanup run observed a `/data` available-space increase of 233,369,600 bytes, equal to the combined allocated footprint | PASS |
| Durable evidence | Registered inputs, source pins, measurements and task records remain | Formal evidence, readiness/source-pin JSONs, registered plans/results, target runtime and task records were not touched | PASS |

Combined target totals were 233,363,064 logical bytes and 233,369,600 allocated bytes. The immediate filesystem delta is the observed release for this operation; later activity may change the current free-space reading.

## Historical-path correction

The source-bound Criterion2 validation scratch directories `/data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r2` and `r3` were retained through source validation and the r7 harness, then removed during the earlier guarded cleanup after their consumers finished. The durable 12 source-bound records and their reports remain. The current task records now describe those paths as validation-time scratch rather than retained files.

## Preservation boundary

Retained content includes the fixed target runtime, current source-bound readiness and CPU receipt JSONs, registered measurement plans/results, empirical contract records, calibration negative evidence, formal reports, recovery scripts and task history. No bulk `/data/ycfeng/tmp` deletion was performed. No GPU/RJob was submitted or stopped, no approval registry was changed, and `origin/sc26-ae-functional` was not modified.

## Decision state

Ticket05 remains **7/9 verified** for criteria 1, 2, 3, 4, 5, 7 and 8. Criterion6 remains **FAILED/open** because current worker-runtime and output-storage upper bounds are not measured, and Criterion9 remains **TODO/open**. Ticket01 source-bound CPU readiness remains complete, while fresh native inputs/qualification, formal replay and matched comparison remain open. The OP1128A two-step pilot remains historical evidence and is refused for formal replay under the current source tree because 26 source pins drifted. No new GPU or formal input preparation was started by this cleanup.
