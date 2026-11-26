# Task: finish the in-progress merge that consolidates the timing-units branch onto the CP2 simulator checkout

## Goal

A merge is already in progress in this working directory and must be completed so that the CP2
simulator checkout carries every branch's work. Nine source files and one task record still contain
conflict markers. Resolve them so that **both sides' genuine features survive**, then leave the merge
staged but uncommitted for the lead to commit.

## Why this merge exists, and why the direction is fixed

Four feature branches grew in parallel: the CP2 simulator line, a budgets line, an elapsed-time
observer line, and this timing-units line. The first three are already merged into the simulator
checkout. This merge brings in the fourth.

The direction cannot be reversed, for a reason that is load-bearing for every later step. The
released CP2 operand manifest pins its 24 gating sources **by absolute path** under the simulator
checkout, and `context_operands.source_paths()` derives those paths from its own module location. A
GPU job that consumes the released operands therefore only admits when it runs from the simulator
checkout; an identical copy at a different path is refused with
`manifest binding: missing or changed recorded source`. That refusal already blocked one GPU pilot.
Consolidating onto the simulator checkout is what resolved it, and it has now been confirmed: the
operand admission probe passes from the merged checkout.

## What has already been decided and done

The four add/add conflicts on `context_budget.py`, `context_exchanges.py`,
`context_operand_runtime.py` and `context_operands.py` are **already resolved and staged** to the
simulator checkout's version. Do not revisit them except for the forward-port in step 1 below. The
reasoning, so you can apply the same judgement to the remaining files:

Those four files were never shared through Git history. The timing-units branch holds working-tree
copies of an older, pre-split state, while the simulator branch refactored the same code into
sibling modules: `context_budget_analysis.py`, `context_budget_diagnostic.py`,
`context_budget_protocol.py`, and the simulator engine's own `src/core/context_attention.py`,
`src/core/context_trace.py` and `src/core/megatron_trace.py`. So symbols that look missing from the
simulator's copy (`budget_windows`, `measured_window`, `lane_verdict`, `interval_clock`, `role_at`,
`budget_source_paths`, `PARENT_BASIS`, `parse_megatron_cmd`, `capture_memberships`) are not lost —
they moved, and the simulator's copy imports them from their new homes. The simulator's copy is also
the one the operand manifest pins. Taking it whole is therefore correct, with one real exception.

## Step 1: forward-port four functions into `context_operands.py`

Four functions exist **only** in the timing-units copy and exist nowhere else on the simulator
branch, yet the timing-units code calls all four. They must be added to the resolved
`context_operands.py`:

- `rank_binding(case, rank, qualified, qualification_path, qualification_sha, native_rank)`
- `report_identity(case, rank, report, binding)`
- `audit_sends(case, rank, ordinal, records)`
- `inspect_te_stage(model, pp_rank, config, case)`

Take their bodies from `git show trace-fidelity-timing-units:tests/integration/megatron_fidelity/context_operands.py`.
Adapt them only as far as the resolved module's own helpers require; do not restructure them.

Two cautions on `inspect_te_stage`. There are **two distinct functions with that name** on the
timing-units branch: this four-argument one in `context_operands.py`, and a different
three-argument one in `probe_target_model_constructors.py`. Both must survive as separate
functions. `target_work_audit.py` imports the context one under the alias `inspect_context_stage`,
which is how it keeps them apart.

Keep the simulator copy's `read_payload` and `check_payload`: `replay_costs.py` and
`tests/unit_tests/profiler/test_replay_costs.py` depend on them and the timing-units copy lacks them.

## Step 2: resolve the nine conflicted source files

```
tests/integration/megatron_fidelity/analyze_target_dense_q6.py            (11 hunks)
tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py      (9 hunks)
tests/integration/megatron_fidelity/simulate_trace_step.py                 (3 hunks)
tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py     (3 hunks)
tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py   (2 hunks)
tests/integration/megatron_fidelity/target_dense_fake_work.py              (6 hunks)
tests/integration/megatron_fidelity/target_dense_timing_matrix.py          (3 hunks)
tests/integration/megatron_fidelity/target_timing_cases.py                 (5 hunks)
tests/integration/megatron_fidelity/target_work_audit.py                   (5 hunks)
```

Here neither side wins by default: both evolved real features and the merged file needs both. Read
each hunk's two sides, work out which feature each one carries, and keep both features. Where the
two sides changed the same construct for different reasons, the merged form must satisfy both
intents rather than pick one.

**Features that must survive from the timing-units side (`theirs`).** These were just reviewed and
accepted; losing one silently re-opens a defect:

- `comparison_fields(case)` in `target_dense_fake_work.py`, and its use as the single source of the
  strict field set. A context-operand case adds `returned_loss`; a case without overlapping gradient
  reduction inserts `pre_dp_grads`.
- `strict_content(case, rank, business, binding=None)` in `target_timing_release.py` deriving its
  field set from `comparison_fields(case)` rather than a hard-coded list, and binding the
  qualification report, exchange manifest, work audit and owner identity in **every** timing mode.
  This is where `report_identity`, `audit_sends` and `rank_binding` are called.
- The `allocation-v1` duration policy in `target_timing_cases.py`: `ACTIVE_POLICY`,
  `ALLOCATION_POLICY` with `preemptible_minutes=120` and `margin_minutes=15`, the `REPLAY_POLICIES`
  mapping, and the per-rank, per-unit bounds registered for `dense_te_cp1` (55 minutes for the
  untimed strict state replay, 104 for each repetition unit). A case with no registered bound must
  keep refusing rather than inheriting another case's number — `dense_te_cp2` currently and
  correctly reports `no registered per-rank/unit elapsed bound`.
- Matrix `schema_version` 3 with 2 still accepted, and the policy-version resolution and bound
  admission in `target_dense_timing_matrix.py`.

**Features that must survive from the simulator side (`ours`).** This is three merged branches of
CP2 work: the context-parallel capture path and simulator engine support, the budget line, the
elapsed-time observer v2 instrument, and the late-peer diagnostic. Two facts about the current state
of that side, so you do not misread it:

- `context_attention_landmarks.py` is the observer **v2** instrument. Its protocol is
  `cp-attention-elapsed-v2`; it drives measurement through `attention_dispatch_sites` and
  `sys.monitoring` instruction dispatch, and it deliberately has no `TE_SOURCE` pin.
- `TE_SOURCE`, `pinned_attention` and `forward_sites` now live in `late_peer_native.py`, which is
  their only remaining caller. They were moved there during the observer merge.

**`progress.md`**: both sides appended dated entries. Resolve by interleaving all entries from both
sides in chronological order, losing none and duplicating none.

## Step 3: three hunks where the two sides contradict each other, already decided

In these three the sides do not merely differ, they assert opposite rules. The lead has decided
each one; apply the decision and do not substitute your own.

**`simulate_trace_step.py`, the CP branch's budget provenance.** The simulator side accepts a
context sample with no frozen budget and falls through to placeholder `compute_costs`; the
timing-units side refuses anything but a frozen `budget_ref` resolved with `formal=True`. Both sides
already refuse inline `budget_cells`, so that part is not in dispute.

Taking the timing-units rule alone would break a verified result: the structural simulator anchor
for `dense_te_cp2` — 411.97 ms, 768 transfers, 1,610,612,736 bytes — was produced through the
placeholder path, and that anchor is the accepted deliverable of the structural work. Taking the
simulator rule alone would let a numerical calibration run on unfrozen prices, which is exactly the
defect the timing-units change closes.

**Decision: keep both paths and select between them on an explicit declaration in the spec, never
by inferring intent from which key happens to be present.** A structural CP simulation keeps
`compute_costs` and claims nothing about timing. A formal numerical CP simulation requires
`budget_ref`, resolves it with `formal=True`, and refuses placeholders. Inline `budget_cells` stays
refused on both. Inferring the mode from key presence is what produced this contradiction, so the
merged code must not do it. The structural and numerical lines are deliberately separate pieces of
work, which is why both must keep working.

**`submit_target_dense_timing_matrix.py`, two designs of the same submitter.** The simulator side
carries the GPU admission audit, the node-exclusion serialization through
`excluded_node_templates`, the serialized-job exclusion check that appends a blocker when an
exclusion or the H800 tag is not actually enforced, and the full dry-run payload. The timing-units
side builds `ResourceConfig` from the plan's own `resources` and `policy["runtime"]["image"]`.

**Decision: keep both.** Resources and the image come from the plan, as the timing-units side does,
because that is what makes the frozen matrix self-describing. Everything about admission and node
exclusion stays, because a review finding rests on the submitter serializing node exclusions rather
than reserving a board, and because dropping the admission gate would let a submission bypass the
aggregate GPU ceiling. The merged submitter reads its resources from the plan and still audits,
excludes, checks and reports.

**`target_dense_timing_matrix.py`, predicates and capture validation.** Take the timing-units
predicates: `case.context_operands` in place of `case.cp > 1`, and `not case.overlap_grad_reduce` in
place of `case.dense_te`. They name the capability actually being tested instead of a proxy for it,
so the next case needs no new branch here. Take the rename to `under_target`, the extraction of
`ordinary_capture` and `context_completion`, and the `binding=` keyword parameter.

Keep the simulator side's per-condition failure messages where they say more than the merged
message does — `where` carries the rank and timing mode, and a reader who hits the refusal needs to
know which condition fired. Merging four conditions into one message loses that.

On `validate_capture`'s `allow_fixture` parameter, which the timing-units side removes: check
whether any caller passes it. Keep the parameter only if a caller needs it, and say in your report
which callers you found.

## Scope and authority

- Work directory and write scope: this worktree,
  `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. It exists solely to
  stage this merge; nobody else is working in it.
- **Leave the merge in progress.** You may `git add` a path you have resolved. Run no other
  mutating Git command: no `commit`, `merge --abort`, `reset`, `checkout` of a branch, `stash`,
  `rebase` or anything that rewrites history. The lead commits.
- Do not touch any other worktree. In particular
  `.worktrees/trace-fidelity-cp2-simulator` has a GPU pilot reading its sources right now, and
  changing a file there would invalidate the running jobs' source digests.
- Edit no file outside this worktree. No package installs, no deletions, no moves, no network
  writes, no GPU work.
- Temporary files belong under `/data/ycfeng/tmp`; `/tmp` on this host is memory-backed.

## Verification

Run the unit test suites and settle every failure. The interpreter is
`/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13). There is no GPU: keep
`CUDA_VISIBLE_DEVICES` empty and set `SIMULATOR_HARDWARE_TYPE=H800_SXM`.

pytest needs isolation flags and, critically, a working directory that is **not** the checkout root:
`python -m` puts the current directory at the front of `sys.path`, ahead of `PYTHONPATH`, which
shadows the pinned Megatron target with the checkout's own `megatron/core`. Run from a scratch
directory and pass absolute test paths. These three recipes are known good; `K` is this worktree:

```bash
# shared
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2 MASTER_ADDR=127.0.0.1
export TMPDIR=<your scratch> XDG_CACHE_HOME=$TMPDIR/cache MPLCONFIGDIR=$TMPDIR/mpl
K=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
M=/data/ycfeng/tmp/megatron-target-685fb8b
cd "$TMPDIR"
PYTEST="-c /dev/null --rootdir=$K --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q"

# flavour "simulator": the CP2/budget/simulator-engine tests
PYTHONPATH=$K/tests/unit_tests/profiler:$K/tests/unit_tests/performance:$M:$K/megatron-sim-engine:$K
# flavour "latepeer": the late-peer and observer tests
PYTHONPATH=$K/tests/integration/megatron_fidelity:$K/megatron-sim-engine:$K
# flavour "units": the timing-matrix tests
PYTHONPATH=$K/megatron-sim-engine:$K
```

Baselines measured before this merge: the timing-units branch passed **499 tests** across
`tests/unit_tests/profiler` under the "units" flavour; the simulator checkout passed **80** and
**58** tests under the "simulator" and "latepeer" flavours respectively. Every test that passed on
its originating branch must pass on the merged tree.

Work out which test files belong to which flavour and **report the exact command and the passed
count for each group**. Two tests cannot run here at all because they start a process group and the
sandbox refuses the loopback bind (`tests/unit_tests/profiler/test_context_exchanges.py`, and
`probe_context_operands.py` which is a probe rather than a test): report them as not run with that
reason rather than trying to make them pass.

If a test fails specifically because a recorded absolute path points at the simulator checkout
rather than this staging worktree, that is the path-identity constraint described above and not a
merge defect. Report it precisely — file, test, and the paths it compared — and move on; the lead
re-runs those after fast-forwarding the simulator checkout.

## Acceptance

- No file in the worktree contains a conflict marker, and `git diff --check` is clean.
- `context_operands.py` defines the four forward-ported functions alongside `read_payload` and
  `check_payload`, and both `inspect_te_stage` functions still exist in their separate modules.
- Every named timing-units feature and every named simulator-side feature is present in the merged
  files, each verified by reading the merged source, not by assuming the merge tool got it right.
- The three suite groups pass at or above their baseline counts, with any not-run test explained.
- The merge is still in progress and uncommitted.

## Report

- Status: implemented / partial / blocked.
- Per conflicted file: what each side's hunks carried and how you merged them. Call out any hunk
  where the two intents genuinely collided and say how the merged form satisfies both.
- The exact test commands, expected and actual counts, and PASS/FAIL per group.
- Anything you could not resolve without a decision, with the evidence and your recommendation.
