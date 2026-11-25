# Task: second round of corrections to the attention-budget path (ticket 03, second half), from the independent review

## Goal

Your corrections A to E were reviewed by the lead, rerun (budget probe exit 0, structural anchor
411.97 ms, 40 focused tests) and committed as `19a3f8f`. In parallel an independent review examined
the earlier snapshot `abd116d`:
`T/codex-review-41d461b8-0300-4cc6-83e0-3abcf2b34acd/review.md` (read it whole; findings F001 to
F011, answers Q1 to Q5). Several of its findings are already closed by `19a3f8f` (F008, F011, the
recording half of F005, the tolerance half of F001). This task closes the rest, so that a budget
measured on real H800 profiles can neither be wrong without notice nor be refused for a reason
unrelated to its quality.

`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`.

For each item: first check the reviewer's scenario against the current tree (`19a3f8f`), because the
review read an older state. If the scenario no longer reproduces, say so with the command and move
on; do not add code for a state that cannot occur.

## Lead decisions on the review

### 1. Launch ownership must be consistent or refused (F002) — gate

A launch whose active phase says one command and whose enclosing parent range says another is
charged today to the parent; a launch at the edge of a parent whose range is missing becomes
`outside_parent` silently. Count conservation cannot see either. Expected: the phase's command
identity and the parent range on the launching thread are reconciled; a conflict, or work inside a
measured step that belongs to neither a parent nor an evidenced non-parent owner, is refused with
its correlation and thread. Legitimate non-attention work between commands stays an exclusion with
its owner. Keep the positional rule (first prefix to invocation 0, gaps to the next invocation, tail
to the last). Controls: the reviewer's three mutations (optimizer phase nested in a forward command;
first `before` launch and last `after` launch outside a shortened parent range) plus a worker-thread
launch that is legitimately owned.

### 2. A budget must contain the evidence that qualifies it (F003) — gate

`transferable` is `all(...)` over the held-out comparisons, and the consumer rebuilds comparisons
from the file's own samples; with no held-out parents both are vacuously true. Expected: one
inventory rule, applied where the pooling is done (so construction and binding share it): per rank
and step the expected parents (both passes, every microbatch), per parent the expected invocations,
per invocation the expected exchanges and landmarks, and one first prefix and one tail per parent.
A missing parent, landmark or the whole held-out half is refused by name.

### 3. Held-out landmarks (F001, answer Q3) — partly gate, partly report

Accepted from the review: the check compares uncensored compute positions, and the set of landmarks
is, per exchange, the position of its **post** and the local readiness before its first use, plus
the forward join of the two lanes. (Parent completion is the existing envelope condition.) The post
matters because it decides when the peer can receive. Each landmark: pooled against observed, and
pooled against the occurrence-priced graph, same observed external releases, limit = protocol
compute limit × that parent's measured active time (the value of `19a3f8f`, one place).

Not adopted as a gate: the reviewer's second, per-segment criterion (signed median segment error
within 5% of the median segment compute). Reason: the acceptance limits of this project are 5% of a
rank's compute and 10% of the step; a per-layer bias that stays inside the parent-scaled prefix
limit cannot violate either, and a gate at the scale of one sub-millisecond segment would refuse
budgets for variation that does not matter — the defect corrected in D. It is **reported**: per
cell and invocation index the signed median error of each adjacent segment, absolute and relative
to that segment's median compute, with a flag naming the cells where it exceeds the limit, so that
the need for a finer key (layer index) can be judged on the first real data.

Controls: the reviewer's case (one backward invocation, 5 ms moved from `after` to `before` in a
17.2 ms parent, compute union unchanged) is rejected, in both directions; a fully hidden and an
exposed release; the existing below/above pair.

### 4. Who measured must agree across ranks; who reads may move (F004, answer Q4) — gate at freeze

Correction A stands: the nine immutable files, the manifest and the qualification gate consumption;
harness and simulator movement is reported. Added from the review: the files that are the measuring
instrument (the diagnostic hooks, the capture and command-range code that writes the landmarks, the
ordered copy and its completion in the operand runtime, the replay entry) form a third class in the
same classification. They must be identical across the four ranks' diagnostic runs — freeze refuses
otherwise, naming the file and the ranks — because one budget must not combine two instruments.
Their later movement relative to the current checkout stays reported, as for other harness files.
Decide the membership from what actually writes or places a landmark, and list it in the report.

Also: the CPU analysis job's submitted source list (`H/submit_target_dense_q6_analysis.py`) must
include the budget reader modules it imports, so that the plan binds what the job runs.

Out of scope here: reproducing a freeze from a checkout at a different absolute path.

### 5. A budget needs the strict replay of every rank (F006) — gate at freeze

A wire qualification plus a completed timed diagnostic can produce a transferable budget today,
although the timed mode does not compare state. Ticket 03 requires the exact replay as well.
Expected: `freeze` takes, per rank, the business report of that rank's full-window strict replay,
checks that it passed for the same case, rank, manifest, qualification and window, and records its
path and digest among the inputs; binding re-checks the digests. Missing, failed, pilot, wrong-rank
or wrong-manifest strict reports are refused by name. The report-only command needs none.

### 6. Ordinary formal readers refuse evidence of another kind (F007, answer Q5)

Where ordinary formal evidence is required (the `nvtx` attribution inputs of the matrix, the
low-intrusion `on` sidecars of a numerical comparison), a business report that is a budget
diagnostic, a pilot, or a synthetic fixture is refused by name. Controls: a full diagnostic offered
as ordinary `nvtx`; a real budget with synthetic `on` sidecars; a pilot report offered as a full
one after its `pilot_steps` field is removed (coverage, not the field, must decide).

### 7. The overlap report must be interpretable on real kernels (F005, answer Q1)

The report-only summary and the summary stored in a budget additionally give, per forward
invocation: the intersection restricted to kernels (memory operations reported separately); whether
lane 1's first launch was issued while lane 0 still had device work outstanding (launch time
against the end of lane 0's work launched before it), since zero intersection without that
opportunity says nothing; launch order of the roles as observed. An invocation with a missing or
empty lane is reported as such and does not abort the report-only command (it still fails a
freeze). The graph's lane composition stays unchanged in this task.

### 8. Two wrong refusals (F009, F010)

- A device activity without launch provenance that ended before the first measured step is reported
  and does not reject the profile; one inside or straddling the measured window still does.
  Controls: outside, inside, straddling.
- `analyze_admission` cannot run a context-parallel case (it calls the simulation without sidecars
  or costs). Smallest correction: refuse that mode for such a case up front with a message naming
  the supported entry. Do not build a second admission path.

## Scope and context

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets`, HEAD = the commit adding this brief on top of `19a3f8f`.
- Writable: `megatron-sim-engine/`, `megatron/profiler/` only if item 1 cannot be solved in the
  reader, `tests/`, and `T/cp2_attention_budget_cpu_gates_20261125.json`. Everything else, Git
  state and commits belong to the lead. Never write in the sibling worktree
  `trace-fidelity-cp2-simulator`.
- Budget file format: bump it once if the stored content changes.
- Environment: your file `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env`.
- No GPU, cloud or external action. Do not paste installed Transformer Engine source.
- Prefer one rule in one place over parallel checks; no guard for an unreachable state; no new
  literal for a protocol value.

## Acceptance

1. `probe_context_budget.py` passes with the controls named in items 1 to 8, each shown in the
   regenerated evidence file with the refusal text or the accepted value.
2. Unchanged: native structural anchor 411.97 ms, 768 transfers priced once, 1,620 of 1,620
   children; fixture 96.97 / 97.97 ms; six synthetic and ten real dense cases identical; the 40
   focused tests; both suites keep exactly the failure and error identifiers of
   `T/cp2_simulator_review2_closure_20261125.json`.
3. The pilot diagnostic admission and the prepared pilot commands of `19a3f8f` still work; the
   timed `off` and `on` commands still run nothing of the diagnostic.
4. `git diff --check` clean.

## Expected return

- Report language: English.
- Per item: reproduced or not on `19a3f8f`, what changed and where, the control results with exact
  commands.
- The membership of the three source classes.
- Anything not done, any contradiction with this brief, remaining limitations. Do not commit.
