# Task Scratch Cleanup Follow-up — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Recorded the guarded removal of two completed task scratch directories, the process/open-file checks, exact footprints, and observed `/data` space release. |

## Scope and acceptance

This cleanup followed the user's 2026-12-05 request to remove completed smoke/history scratch and release disk space. The scope was restricted to two direct children of `/data/ycfeng/tmp` that were already identified as completed scratch for this task:

- `/data/ycfeng/tmp/agy_cp2_next_steps_20261203` — timed-out AGY next-step review scratch.
- `/data/ycfeng/tmp/agy-review-3def12a4` — completed historical review pytest scratch.

Acceptance required that both paths belong to this task, neither path be a symlink or escape the fixed parent, no active process or open file reference either path, both paths be absent after removal, and durable task evidence remain untouched.

## Environment and exact checks

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- Branch: `trace-fidelity-cp2-consolidation`.
- Cleanup host versions: Python `3.10.6`, `lsof 4.93.2`, Git `2.34.1`.
- Target validation and removal used a Python 3.10.6 stdin script. It resolved both paths, checked that each was a real directory, checked that each resolved parent was exactly `/data/ycfeng/tmp`, measured each tree with `lstat`, checked process command lines and readable `/proc/*/fd` links, removed only the validated paths with `shutil.rmtree`, and checked that both paths were absent afterward.
- The open-file check used `timeout 60s lsof -nP -F pfn` with `+D` scopes for both validated target directories. It returned no rows for either target.
- The filesystem measurement used `os.statvfs('/data').f_bavail * f_frsize` immediately before and after the guarded removal.
- No test suite was run. This step was a protected filesystem cleanup with no source or runtime behavior change; the acceptance checks above directly tested its safety and result.

## Results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Target ownership and path safety | Both paths are completed task scratch, real directories, direct children of the fixed parent, and non-symlinks | Both paths passed ownership/path checks; neither was a symlink and both resolved under `/data/ycfeng/tmp` | PASS |
| Active process references | No task process command line or readable `/proc/*/fd` link references either target | No matching process or open descriptor reference | PASS |
| Open files | `lsof` reports no target rows | `lsof 4.93.2` returned no rows for either `+D` target scope | PASS |
| Target footprint | Record the exact pre-removal tree | Both trees were measured before removal; totals are recorded below | PASS |
| Removal | Both targets are absent after the operation | Both paths were absent after `shutil.rmtree` | PASS |
| Durable evidence | Registered inputs, readiness/source-pin JSONs, measurements, calibration evidence, and task records remain | Cleanup touched only the two validated directories under `/data/ycfeng/tmp`; durable evidence was preserved | PASS |

### Per-target footprint

| Target | Direct tree contents | Logical bytes | Allocated bytes |
| --- | --- | ---: | ---: |
| `agy_cp2_next_steps_20261203` | 1 directory, 9 files, 0 links | 11,832 | 36,864 |
| `agy-review-3def12a4` | 261 directories, 1,740 files, 53 links | 1,186,793 | 7,417,856 |
| **Total** | **262 directories, 1,749 files, 53 links** | **1,198,625** | **7,454,720** |

### Filesystem space

The cleanup operation measured the following `/data` available-space values:

- Before removal: `198,026,158,080` bytes.
- After removal: `198,034,030,592` bytes.
- Observed increase: `7,872,512` bytes.

The immediate `statvfs` delta is the measured release for this operation. Later filesystem activity can change the current free-space value.

## Preservation boundary

Retained content includes:

- `/data/ycfeng/tmp/megatron-target-685fb8b` and the active Criterion2 harness/focused evidence.
- Source-bound readiness and CPU receipt JSONs, registered measurement plans/results, empirical contract records, and calibration negative evidence.
- All durable reports, task records, recovery scripts, and the current worktree.
- Unrelated temporary directories and the personal StepMind job state.

No bulk deletion under `/data/ycfeng/tmp` was performed. No GPU/RJob was submitted or stopped, and no approval registry was changed.

## Decision state

Ticket05 remains **7/9 verified**: Criteria 1, 2, 3, 4, 5, 7 and 8 are verified; Criterion6 remains FAILED/open because worker-runtime and output-storage upper bounds are not measured; Criterion9 remains TODO/open. Criterion7's software contract PASS remains separate from the failed/unknown physical clock evidence. Ticket01 source-bound CPU readiness remains complete, while fresh native inputs/qualification, formal replay and matched comparison remain open. `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty. The user's decision against additional Track A capture/control preparation remains in force.
