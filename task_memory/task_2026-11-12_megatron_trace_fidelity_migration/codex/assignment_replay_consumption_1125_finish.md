# Assignment: finish verifying and report the replay-consumption slice

## Situation

Your previous assignment in this worktree, `codex/assignment_replay_consumption_1125.md`, was
interrupted. The provider returned 429 twice and the session ended before you wrote a report. **Your
edits survived and they look complete.** Do not reimplement anything. This assignment is to supply the
one missing piece of acceptance evidence and the report.

Read `codex/assignment_replay_consumption_1125.md` first — it is the real assignment and its four
items and seven acceptance criteria still define the work.

## What I verified myself, so you do not need to repeat it

Working tree against HEAD `ff15c82`: four files modified, 309 insertions and 91 deletions, in
`megatron-sim-engine/src/core/simu_engine.py`, two simulator DDP slowdown test files, and
`tests/unit_tests/profiler/test_target_overlap_simulation.py`.

- Acceptance 7 PASS. Nothing modified under `megatron/`, no modified `*.json`.
- Acceptance 6 PASS. `pytest tests/unit_tests/profiler -q -p no:randomly
  --continue-on-collection-errors` gives `23 failed, 804 passed, 1 error`, against the documented
  baseline of `23 failed, 781 passed, 1 error`: the same 23 failures and the same single collection
  error, with 23 new passes added. Also `90 passed` across
  `megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py`,
  `megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py`,
  `megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py` and
  `tests/unit_tests/profiler/test_target_overlap_simulation.py`.
- Acceptance 1 to 4 appear covered by your seven new test functions, which pass. I have read their
  names and the new validation symbols but I have **not** confirmed that each control actually fails
  without its fix.

## What is missing

**1. Acceptance 5, which has no evidence yet.** Complete rank timelines for a hook-triggered metadata
trace and for a clean non-overlap trace must be unchanged by this work. Compare the same inputs
before and after, and report the step times and a digest of each timeline on both sides. "Before"
means HEAD `ff15c82` without your edits; get it from a separate read-only checkout or a temporary
worktree of your own making under `/data/ycfeng/tmp` rather than by reverting anything in this
working tree, and never use `git stash` — the stash stack is shared with other sessions.

A scratch harness that drives eight trace shapes through the real scheduler is at
`/data/ycfeng/tmp/b3m2-span-1124/roundtrip/probe_roundtrip.py`; it takes an output directory
argument. Use or distrust it as you see fit.

**2. For each of the four items, the control that fails without the fix.** Give the exact command and
its output on both sides. This is the part I cannot take on trust: a test that passes after a change
does not establish that it would have failed before it.

**3. The report**, in the form the original assignment's Report section asks for: for each of the four
items, what you changed and why, the control, and PASS or FAIL. State plainly which numbers changed
and which did not. If one of the four items turns out to be wrong — the review could be mistaken —
say so with the code that shows it, and leave that item alone.

## Scope

Working directory `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-fidelity`, branch
`trace-fidelity-replay-fidelity`, HEAD `ff15c82` with your uncommitted edits in place.

Writable: `megatron-sim-engine/`, `tests/`, and
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` for your report.

Change source only if a control reveals a real defect in your own edits; say so clearly in the report
if you do. Do not touch `megatron/`, any `*.json` receipt, or `requirements.md`. Do not run Git
commands that change state in this worktree; I commit.

**Do not touch these sibling worktrees.** `.worktrees/trace-fidelity-target-reductions` has a 4-GPU
native timing job running against 1,710 hash-frozen sources, and
`.worktrees/trace-fidelity-context-parallel` is in use for a different slice.

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`,
`PYTHONDONTWRITEBYTECODE=1`, `MASTER_ADDR=127.0.0.1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and
`TMPDIR` under `/data/ycfeng/tmp` because the host `/tmp` is memory-backed.
