# Assignment: correct stale source citations in the task records

## Goal

Every `file:line` citation inside the task records of
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` should point at what it claims to point
at in the current working tree, or be rewritten to name the symbol instead of a line number when the line
has moved. A reader following a citation today must land on the code the sentence describes.

The records accumulated over roughly two weeks while `megatron/profiler/core020_capture.py`,
`megatron-sim-engine/src/core/simu_engine.py`, and the harness under
`tests/integration/megatron_fidelity/` were edited repeatedly, so many citations now point at unrelated
lines. Three commits landed today (`d84844c`, `280f340`, `e31d0ab`) that moved a lot of
`core020_capture.py` and `simu_engine.py`, which is what prompted this.

## Approach

Audit, then correct in place. Decide for each stale citation whether a corrected line number or a symbol
reference is the better repair; prefer naming the enclosing function or context manager when the exact
line is incidental to the sentence, because that does not go stale again. Preserve the surrounding prose
and every recorded decision, number, command, and piece of evidence exactly: this is a historical record,
and the only thing being corrected is where a citation points.

Known examples to start from, not an exhaustive list:

- `reduction_phase` in `megatron/profiler/core020_capture.py` is now at line 226, and its install site
  inside the `step()` wrapper is at line 601. Earlier records cite older positions for both.
- `megatron-sim-engine/src/core/simu_engine.py`: `class TimelinesManager` begins at line 415 and
  `class SimulatorEngine` at line 5329; `Operation.__init__` is at line 110 and `SubOperation.__init__`
  at line 233. Several records cite line numbers inside these that moved today.

Also check citations into `tests/integration/megatron_fidelity/*.py`,
`tests/unit_tests/profiler/*.py`, and `megatron/profiler/cmd.py`.

Citations into the pinned target checkout are a separate matter: the target is a read-only checkout at
`/data/ycfeng/tmp/megatron-target-685fb8b` of Megatron-LM commit
`685fb8bd970185e9ac3283fe32a5d6667bf4b268`, and it has not changed, so citations like
`training.py:4844-4847` and `schedules.py:2300` should still resolve. Verify them against that checkout
rather than against anything in this repository, and report any that do not resolve instead of
"correcting" them.

## Scope

Working directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`
(branch `trace-fidelity-target-reductions`, HEAD `84f3115`).

Writable: only `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`.

**Do not modify any `.py` file, anywhere, for any reason.** Every Python source in this worktree is
hash-frozen for a GPU submission that is waiting: a submitter recorded 1,690 digests and the remote
worker re-verifies them, so a single byte changed in any `.py` fails the run. Read them as much as you
like. If you believe a `.py` file is wrong, report it; do not touch it.

Within the task directory, also leave alone:

- every `*.json` receipt, tracked or untracked — they are hash-bound evidence;
- `requirements.md`, which records the user's own words.

So the files you may edit are the Markdown records: `progress.md` (large, roughly 7,200 lines, and the
main target), `plan.md`, `summary.md`, and any other `.md` under that directory except
`requirements.md`. Do not create new subdirectories. Do not run any Git command that changes state; the
lead commits.

I am not editing `progress.md` while you work, so you have it to yourself.

## Expected return

Report, in your result:

- a table of every citation you changed: file, the old citation, the new citation, and why it moved;
- every citation you checked and found already correct, counted rather than listed;
- any citation you could not resolve at all, with the surrounding sentence, left unchanged and flagged;
- any citation into the pinned target that did not resolve;
- anything you noticed in the records that contradicts the current code, as a finding only.

## Acceptance

- Every `file:line` citation in the edited records resolves to code consistent with its sentence, or has
  been rewritten to a symbol reference, or is explicitly flagged as unresolvable.
- `git status --short -- '*.py'` is empty, and `git diff --stat` shows changes only under
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` and only in `.md` files other than
  `requirements.md`.
- No recorded decision, measurement, command, or evidence value differs from its previous text.
