# Assignment: make the CP2 strict certificate actually prove what the timed commands inherit, and give the duration limit a defensible form

## Goal

Two findings of review `4b948c85` must be closed before `dense_te_cp2` may be registered in the
replay timing matrix. Both are in this checkout.

1. **F001 (P1).** The strict unit's verdict does not check the evidence that makes a CP2 strict
   certificate meaningful, so all twelve timed commands of a rank would inherit a certificate that
   proves less than ticket 03 requires.
2. **F003 (P2).** The duration limit is a single registered scalar with no per-rank, per-unit bound
   and no stated margin, and changing it invalidates existing plans. Give it the form the review
   specifies.

Read `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-4b948c85-08cc-4dd6-af01-1cf250646d1f/review.md`
in full first. It is the governing decision; its findings F001 and F003, and its next actions 1 and
4, define this work. Sections 2 ("What each unit must carry") and 3 carry the file and line
references you need.

**Out of scope, do not start:** any change to how much work a timed command performs, any new hashing
algorithm, device hashing, caching of reference tensors, and the one-job-per-timed-command split.
Those belong to F002 and F004 and are assigned separately. A separate decision already stands: the
repetition unit (one strict job plus three repetition jobs per rank) is retained.

## F001 — what to fix

`target_timing_release.py:45-66` accepts a strict business report when a generic set of 17 non-overlap
step fields compares equal. The reviewer removed `qualification_sha256`, `context_manifest_sha256`
and all fifteen `returned_loss` entries from a genuine rank-0 CP2 strict report in memory and
`strict_verdict` still accepted it. Binding the qualification file elsewhere in the plan does not
check that the strict report claims that same qualification.

Required correction, from the review:

- Share the CP2 producer's `comparison_fields(case)` with the strict verifier instead of a generic
  field list, so the required field set follows the case rather than being restated.
- Require full-window, non-pilot identity; the exact qualification and context-manifest digests; and
  the audit and owner bindings. The sibling checkout shows the pattern at
  `context_budget.py:474-498`.
- Port the CP readiness check and the ordinary-capture exclusions
  (`target_dense_timing_matrix.py:257-271,573-589` in the simulator checkout) and the CP-aware Q6
  reader into the digest-bound unit path, preserving this checkout's release selection.
- Require the **same** qualification in every mode, not only in the `on` sidecar that is eventually
  used to simulate.

Required tests, each of which must fail admission:

- each individually missing required field, including `returned_loss`;
- a foreign but internally valid qualification digest, and the same for the context manifest;
- a missing final backward exchange;
- an incorrect reduction after an otherwise successful strict run;
- diagnostic, pilot and synthetic business reports presented under an ordinary row.

And one positive test: the four genuine CP2 strict reports
(`target_dense_te_cp2_strict_replay_business_20261126_rank{0,1,2,3}.json` in the simulator checkout's
task directory, business digest `64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`,
manifest digest `4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae`, ordinals 0 to 14,
18 true fields, 60 pipeline receives each) must pass the **content** predicate. They must not be
adopted into a new matrix, and no historical strict job or two-step pilot may be promoted into one.
Do not rewrite any existing receipt.

## F003 — what to fix

`target_timing_cases.py:239-253` registers only CP1 durations and one global 105-minute limit.
`target_dense_timing_matrix.py:482-494,551-562` compares a plan's complete policy against the current
registry, so the reviewer's change of the in-memory limit to 116 made a previously valid CP1 plan
fail with `Unit freeze differs from registry`. The handbook
(`/data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md:387-396`) says continuous average
utilization below 13% makes a job preemptible at 120 minutes and closes it at 180; neither time
guarantees survival.

Required form, from the review:

- Freeze a **policy version** carrying the threshold, a positive margin, and an elapsed upper bound
  **per rank and per unit**, together with the evidence for each bound's components.
- Admit exactly when `0 < upper_elapsed <= 120 - margin`. A missing bound refuses; it never falls back
  to a default.
- The bound's window is the allocated job: allocation startup, cold child processes, reads and
  checks, Nsight finalization and worker publication. Queue delay and post-terminal host release stay
  outside it. Do not add overhead twice when a bound comes from an end-to-end measurement.
- Keep the margin at **15 minutes**, which reproduces today's effective 105-minute limit, unless
  independent operational evidence justifies another value **prospectively**. Do not choose a margin
  to make a bound fit, or a bound to fit a margin. The 180-minute closure threshold and the
  one-replacement allowance are not extra budget.
- An existing freeze is never edited in place: an old plan resolves under the policy version it was
  frozen with.

Register CP1's existing bounds under the new form so that its current projections are unchanged: the
strict unit at 55 and each repetition at 104, which leaves one minute to the cap and sixteen to
preemptibility. **Do not register any `dense_te_cp2` bound.** The CP2 figure of about 116 minutes is
an extrapolation, not a measured per-rank, per-mode bound, and obtaining one is the separate F002
work. `get_case('dense_te_cp2')` must keep refusing until a bound exists.

Required tests: a missing bound, an exact-boundary bound, an over-bound case, resolution of the
existing CP1 plan under its frozen version after the policy changes, and unchanged CP1 unit
projections.

## Scope

- Work in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-timing-units`, branch
  `trace-fidelity-timing-units`, HEAD `7def7ca`, clean.
- The sibling `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator` (clean at
  `8e35e33`) is **read-only**; it holds the replay, audit, CP runtime and CP-aware Q6 code the review
  tells you to port from, and the four genuine strict reports.
- Editable: the timing matrix, admission, release, submission, runner and Q6 sources under
  `tests/integration/megatron_fidelity/`, and their tests under `tests/unit_tests/`.
- Make no Git commit and write no task record beyond your own report; the lead commits and archives.
- No GPU job, no platform call, no cloud write. New and modified worker-side source files must be
  world-readable (`umask 022`): the previous assignment left files at mode `0600`, which made
  `verify_readable` refuse a job until an operator fixed the modes.

## Hard constraints

- Do not weaken any existing check to make something pass. Every field the strict predicate stops
  requiring, and every refusal that becomes an acceptance, must be named in your report with its
  reason.
- Keep this checkout's release chain and selection semantics: unit to rank to matrix, attempt paths
  `rank<R>/<unit>/attempt<A>`, read by digest, nothing adopted from a stopped job, task-wide
  serialized admission, and at most one replacement per lost unit for a documented external
  interruption decided before any sample value is exposed.
- Do not read, print or copy any native acceptance timing value: this project keeps them unread until
  the simulator's prices are frozen. Digests, counts, field names and minute bounds are fine.

## Acceptance

- The strict predicate rejects the reviewer's altered rank-0 report and every negative case listed
  above, and accepts the four genuine reports on content alone.
- The duration policy has the stated form, refuses a missing bound, admits exactly at
  `0 < upper_elapsed <= 120 - margin`, resolves the existing CP1 plan under its frozen version, and
  leaves CP1's projections at 55 and 104 minutes with `job_created` false and no blocker.
- `dense_te_cp2` still refuses for want of a registered bound, with a message that says so.
- The existing CPU suite for this area passes; state the count before and after.

## Return

The changes with their reasons, every check you ran with its exact command and observed result, what
you ported from the sibling and what you deliberately did not, and anything in the review's F001 or
F003 correction lists you could not implement, with the reason.
