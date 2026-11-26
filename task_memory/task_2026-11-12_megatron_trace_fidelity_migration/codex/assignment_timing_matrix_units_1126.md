# Assignment: run and release the replay timing matrix by unit (one strict job and three repetition jobs per rank), bound by digest

## Goal

Megatron-Core v0.20.0 trace-fidelity work. The replay timing of a case is a matrix: per logical
rank, an untimed strict state replay followed by twelve timed commands (three repetitions of the
modes `off`, `on`, `nvtx`, `on_nvtx`). Today one one-GPU job per rank runs all of it
(about 4.5 hours for `dense_te_cp1`). The cases are bound by the host and run at about 4% GPU
utilization, and the platform turns a GPU job preemptible after two hours below 13% average
utilization and closes it after three. Three of the last four matrix attempts lost a rank this
way, and the worker cannot resume.

Review `a52ba106` decided how the matrix must be executed and released. Read it in full before
designing anything; it is the specification of this work, and its findings F001 to F004 and its
"Implement in this order" list are acceptance rules, not suggestions:

`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-a52ba106-d44f-4d95-b6df-f9dd24347b9b/review.md`
(sibling checkout, read-only). The request it answered is
`.../codex/review_request_timing_matrix_idle_limit_1126.md` in the same checkout.

Build, and verify on CPU, the unit-based execution path so that a GPU executor can run a fresh
`dense_te_cp1` matrix under a new marker, and the comparison tools consume exactly that released
matrix. You run no GPU job and call no platform client.

## Lead's decisions (following the review)

1. **One execution path.** Per rank: one strict state replay job, then three repetition jobs,
   each running `off`, `on`, `nvtx`, `on_nvtx` in that order as fresh processes on one H800.
   The single-job-per-rank path is replaced, not kept beside the new one. Historical receipts stay
   readable only as far as an existing hash-bound prerequisite chain needs them (for example the
   released native timing `20261125cp1formal`); no second way to run a matrix.
2. **Duration limit as a plan input.** A unit is admitted only if its predicted elapsed time is at
   most the registered limit. The limit (the lead registers 105 minutes) and the estimates per
   case, rank and unit are registered values in one place and frozen into the plan; a missing
   estimate or one above the limit refuses the plan. Estimates come from operational wall times,
   never from timing results. For `dense_te_cp1` the lead supplies, from the stopped run of marker
   `20261126cp1formal2`: strict replay 45.47 minutes from container start to the first timed
   command on rank 0; one timed command 16 to 24 minutes; two repetitions 138.86 minutes. Register
   a conservative per-unit estimate from these (state the value you derive and how). No automatic
   fallback to one job per command; if a unit does not fit, the plan refuses.
3. **Nothing from a stopped job is adopted.** A formal matrix is a fresh marker with every rank
   run anew. Old receipts and directories are preserved untouched.
4. **Placement.** Inside one unit: one node and one physical GPU (UUID), verified by the worker
   and at release. Across the units of a rank a different node or UUID is admissible only inside
   the device and runtime class frozen in the plan (GPU model, driver, image digest, interpreter
   and library versions, CPU allocation); placement is recorded per unit and the spread across
   repetitions is reported, never normalized. Evidence that exact state replay holds across H800
   nodes of this class: the `dense_te_cp2` recording ran on node `gpu-h800-0260` and its four
   strict replays on `gpu-h800-0329` matched in all 15 steps
   (`/data/ycfeng/tmp/cp2-formal-20261126/summary.md`).
5. **Task-wide admission.** One serialized admission step that sees the active job owners recorded
   in every participating checkout of this repository, not only this one, and any outstanding
   reservation; the ceiling is 8 H800 in total and a formal timing job shares its node with no
   other non-terminal task GPU job. The observed miss is the fixture: CP1 rank 0 was admitted onto
   `gpu-h800-0157` while a sibling checkout's `dense_overlap` rank 2 was still measuring there
   (review F002).
6. **Release and consumption by digest.** Unit release, then rank manifest, then one immutable
   matrix manifest per marker; the worker seals the digests of business report, raw trace and
   profile when a command completes; the comparison tools resolve the one release for
   `(case, marker, matrix SHA)` and read the selected attempt paths with expected digests
   (review F003). The strict certificate is bound and verified again by every timed unit
   (review F004).
7. **Replacement of a lost unit.** Attempt 0 is defined before submission; at most one
   replacement per unit, only for a recorded external interruption under the conditions of the
   review's item 4, decided and recorded before any sample value of the lost attempt is exposed.
   Everything else refuses.
8. Registered values (limit, estimates, replacement count, device class) live in the existing
   case registry or the plan, not as literals in code paths.

## Scope

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-timing-units`, branch
  `trace-fidelity-timing-units`, HEAD `92d80f6`. A fresh checkout; nothing running binds it.
- Expected edits under `tests/integration/megatron_fidelity/`: `target_dense_timing_matrix.py`,
  `submit_target_dense_timing_matrix.py`, `run_target_dense_timing_matrix.py`,
  `release_target_dense_timing_matrix.py`, `submit_target_dense_q6_analysis.py`,
  `analyze_target_dense_q6.py` (how it resolves and verifies inputs only),
  `target_timing_cases.py` (registered values), new files there if needed, and the unit tests
  `tests/unit_tests/profiler/test_target_dense_timing_matrix.py`,
  `tests/unit_tests/profiler/test_target_dense_q6_launcher.py`,
  `tests/unit_tests/performance/test_target_dense_q6_pipeline.py`.
- Do not change the arithmetic of `target_dense_q6.py`, the fake workload's measured path
  (`target_dense_fake_work.py`: no audit or hashing may move into measured intervals), the sample
  window (5 warm-up and 10 measured steps), `megatron-sim-engine/`, the pinned Megatron target or
  installed libraries.
- No Git commits, no edits of task records (`requirements.md`, `plan.md`, `progress.md`,
  tickets), no GPU, no platform client call, no cloud volume access, no deletion or move of
  existing receipts. Platform behaviour is exercised through the existing injectable readers and
  fixtures.
- Naming: domain words only. Do not use `arm`, `helper`, `manager`, `data`, `process`, `bounded`,
  `enhanced`, `smart`, `robust`, `advanced` in identifiers or file names.
- Environment: interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`,
  `CUDA_VISIBLE_DEVICES=` empty, temporary files under `/data/ycfeng/tmp`, not `/tmp`.

## Acceptance

- Refusal tests, each refusing before any job or analysis starts: a unit above the registered
  limit and a missing estimate; the two-job node fixture (must reject `gpu-h800-0157`), a pending
  four-GPU job without a node, two concurrent submitters for the last slot; a timed unit without
  its released strict certificate, with a certificate of another rank, matrix or runtime, with a
  changed alias or audit digest, and with a stopped strict owner whose business report is exact;
  a receipt of a foreign matrix under the right file name (the review's reproduction must now
  refuse), two attempts for one cell, an absent `off` row, a substituted same-size profile, a
  changed trace, a missing rank, a rank manifest containing a stopped owner; a replacement after a
  failed command, after a strict mismatch, with an unknown cause, in parallel with the first
  attempt, and a second replacement.
- Acceptance tests: a complete valid fixture (all ranks, strict plus three repetitions, one unit
  replaced after a recorded external stop) is released and produces unchanged comparison
  arithmetic; all twelve logical commands per rank are preserved with their order inside a
  repetition; a unit exactly at the limit is admitted.
- A `dense_te_cp1` plan under a new marker is generated on CPU in a scratch directory (not in the
  task directory) with dry-run output for every unit of both ranks: resources, node exclusions,
  worker command list, source count, GPU aggregate, predicted duration against the limit.
- Unchanged: `tests/unit_tests/performance/test_target_dense_q6.py` (32 passed before your
  change) and the other existing tests of the touched tools pass, adjusted only where the
  single-job path is replaced (state each adjusted test); `git diff --check` clean; only files
  inside the scope changed.
- GPU handoff: the exact command sequence for one fresh `dense_te_cp1` matrix (plan, per unit
  submit, release, rank manifest, matrix manifest, comparison with `--native-marker
  20261125cp1formal`), which units may run concurrently under the 8-GPU ceiling and the node rule,
  expected wall time, and what the operator must record when a unit is lost.
- State plainly what cannot be verified without a GPU or the platform, and what
  `dense_te_cp2` (four ranks, strict replay 52 to 53 minutes per rank, timed command length not
  yet measured) additionally needs before its matrix can be planned.

## Return

Report in your output directory: the unit contract and manifest schema actually implemented,
files with file:line, commands and results (PASS / FAIL / NOT_RUN with numbers), the GPU handoff,
risks, and questions for the lead.
