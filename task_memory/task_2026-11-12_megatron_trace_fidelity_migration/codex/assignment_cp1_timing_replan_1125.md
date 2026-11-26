# Task: make the `dense_te_cp1` replay timing matrix submittable again on the faster hashing code (CPU only, no submission)

## Goal

The replay timing matrix of `dense_te_cp1` (ticket 01's control case: world 2, pipeline parallel 2,
context parallel 1) lost its rank 0 job to the platform's idle-GPU policy on 2026-11-25: the strict
state replay that precedes the timed commands took 2 h 15 min with the GPU idle. The cause was the
per-step tensor hashing; commit `5940778` in this worktree (a cherry-pick of `0434e9d`) makes it
several times cheaper with identical identity values. On a real H800 worker the two-step strict
replay of the sibling case `dense_te_cp2` went from 1,288 s to 471 s (rank 3), exact against audits
recorded by the old code.

Deliver, on CPU, everything the lead needs to submit the matrix again for **both ranks** under a
**new marker** without touching released evidence:

1. the identity regression test of the cherry-pick passes in this worktree;
2. a fresh timing plan for `dense_te_cp1` under a new marker (suggest `20261126cp1formal2`; follow
   the project's marker conventions if they say otherwise) prepared by the project's own preparation
   and submitter code with nothing weakened: the released recording `20261125cp1inputs`, the operand
   receipts `target_dense_te_cp1_operands_20261125cp1operands.json`, and the native timing evidence
   of marker `20261125cp1formal` are consumed as they are; harness movement is admitted only where
   the existing rules admit it and is reported as drift;
3. the exact commands the lead (through a GPU executor) runs to dry-run and submit rank 0 and
   rank 1 as two one-H800 jobs, with the expected receipts and cloud directories, and proof that the
   dry-run of each (`--dry-run` or the project's equivalent that submits nothing) succeeds locally
   as far as it can without platform access;
4. a forecast of each rank job's wall time (strict replay of fifteen steps, then the timed
   commands), from the recorded business reports of the interrupted run and the measured speedup,
   stated with its inputs, so that the lead can judge the two-hour idle limit.

## Approach

- Read ticket 01 (`tickets/01-*.md`), the last sections of `progress.md` about the interrupted
  matrix, and the existing files of marker `20261125cp1formal` in the task directory
  (`target_dense_te_cp1_timing_cpu_…`, `…_timing_plan_…`, `…_timing_submission_…_rank0.json`,
  `…_timing_business_…_rank0.json`).
- Find in the harness how a timing plan is prepared and what it binds
  (`prepare_target_dense_overlap_timing_cpu.py`, `submit_target_dense_timing_matrix.py`,
  `target_dense_timing_matrix.py`, `release_target_dense_timing_matrix.py`, readiness evidence for
  this case). If CPU readiness evidence binds the two changed files, regenerate that evidence by
  rerunning its recorded checks, as was done for `dense_te_cp2` (commit `606cfcd` on branch
  `trace-fidelity-cp2-simulator` shows the pattern); keep the previous evidence file of marker
  `20261125cp1formal` intact (new marker, new files).
- The matrix runner creates its rank directory exclusively and cannot resume; the old rank 0 cloud
  directory stays as it is. A new marker gives new directories.
- If any released artifact would be **refused** (not merely reported as drift) after the hashing
  change, stop at that point and report the exact rule (file:line), what would have to be
  regenerated and its cost. Do not change a gate to make it pass.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, branch
  `trace-fidelity-context-parallel`, HEAD `5940778`, clean. No job binds this worktree now.
- Writable: the working root (new plan/evidence files under
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`, and source only if a defect in
  preparation code blocks goal 2; report any such edit prominently). Do not edit `progress.md`,
  tickets, `README.md`. Scratch: `/data/ycfeng/tmp/codex-implement/<request id>/`.
- **CPU only**: no GPU, no platform job, no submission, no cloud-volume access, no `ssh`. Where a
  step needs the platform (GPU admission accounting, cloud directory existence), say what the lead
  must check instead of trying it.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`;
  the pinned target checkout is `/data/ycfeng/tmp/megatron-target-685fb8b`. Identity test:
  `PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$H $P -B -m pytest tests/unit_tests/profiler/test_work_audit_tensor_identity.py --noconftest --import-mode=importlib -q -p no:randomly -p no:cacheprovider --basetemp=<scratch>` (15 passed expected).
- Repository style: formal English, domain names, no filler names, no hardware-dependent literal.

## Expected return

Report language: English. Changed and new paths; the binding analysis (what the new plan binds,
what is reported as drift, with file:line); the checks with expected and actual results; the
submission commands for both ranks; the wall-time forecast; limitations. No commit.
