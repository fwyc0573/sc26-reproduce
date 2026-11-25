# Assignment: register and CPU-qualify a dense Transformer Engine control case

## Goal

Ticket 01 of the context-parallel plan. Register a new dense case that trains through Transformer
Engine attention instead of the local implementation, at one context-parallel rank, and take it as far
as CPU evidence can go: frozen arguments that the pinned target actually accepts, a model that
actually builds with Transformer Engine attention selected, and the readiness path that a GPU
submission will later require. **No GPU is available to you and none is authorized.** Stop at the
point where a GPU run is the only remaining step, and say clearly what that step is.

Read first, in this order:

- `tickets/01-dense-te-control.md` — the ticket. Its acceptance criteria govern.
- `design_context_parallel.md` — the communication inventory and extension points.
- `codex-review-faf3fdec-f193-437b-9ca1-8e6bc0bf59b7/review.md` — the design review. Sections 2 and 3
  explain why this control exists and what it must not inherit.
- `plan.md`, final section, for scope and the dependency graph.

All four are under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`.

## Why this case exists

Context parallelism is unreachable through the local attention implementation: the pinned target
asserts one context-parallel rank there and says so. So every context-parallel case must be a
Transformer Engine case. The project's two registered Transformer Engine cases both report raw
numerical failures concentrated on the first pipeline stage, diagnosed as multi-rank peer-wait overlap
compressing native active time against an uncoupled single-GPU replay. They are measured, diagnosed
controls — **not** passing baselines, and nothing may inherit their evidence or their pass status.

This case exists so that a later context-parallel failure is attributable to either the Transformer
Engine baseline or the context-parallel addition. If it turns out that dense Transformer Engine at one
tensor-parallel rank reproduces that same first-stage failure mode, that is a valuable result and
changes what the later tickets can claim. Do not try to make it pass.

## Already done, by me, on the branch

Commit `de75244` changed the case registry only:

- A case can name its own evidence stem, so a new case cannot inherit the calibrated dense case's
  published paths. All five existing cases keep their stems; I verified this.
- A case carries a context-parallel size, defaulting to one.
- Frozen arguments are read whenever a case supplies them, instead of only for overlap cases, so a new
  case can freeze its arguments before any native work exists. An absent context-parallel flag reads
  as the target's own default of one.

`355 passed` across the five registry-dependent suites after that change. Build on it; do not redo it.

## What to build

**1. The frozen configuration.** A new configuration for this case in the established frozen-argument
form, carrying the case name, the pinned target commit, the world size, the argument list, and the
provenance of any value you carried over from another case. Dense, BF16, causal, one tensor-parallel
rank, two pipeline stages, one expert-parallel rank, one data-parallel rank, one context-parallel rank
stated explicitly, no sequence parallelism, no distributed optimizer, no gradient overlap, world two,
four microbatches, and the registered fifteen-step window. Keep the sequence length divisible by twice
the largest context-parallel degree the later tickets will use, which is four, so the same shape
carries forward without a second baseline.

Derive the rest from the existing dense overlap configuration where it transfers, and say in your
report which values you carried over and which you chose. Two known differences from that case are
deliberate: Transformer Engine attention rather than local, and BF16 rather than FP16 with its
loss-scale argument. Give the case its own data cache path so it cannot collide with another case's
cache.

**Do not guess arguments.** Establish that the pinned target's own argument parser accepts the set and
that the resulting configuration is the one you intended — in particular that Transformer Engine
attention is actually selected, that sequence parallelism is actually off, and that the
context-parallel size is one. Argument defaults in this version are not all obvious: some arguments
are silently disabled at one tensor-parallel rank. Report the resolved values you read back, not the
ones you passed.

**2. The registry entry.** Register the case with its own name, its own evidence stem and its own
evidence markers. No existing case's configuration, stem, evidence identity, coarse operation counts
or published results may change. Verify that, do not assume it.

**3. Whatever the harness needs for a new non-overlap case with frozen arguments.** This combination
has not existed before: non-overlap cases previously recovered their arguments from accepted native
work. Find what assumes otherwise and fix it. One known example: a model-constructor probe asserts the
local attention implementation outright, so it currently cannot admit this case. There will be others
— the readiness and qualification paths distinguish the dense and Qwen families in roughly twenty
places. Fix what this case actually needs and leave the rest; say in your report what you found and
what you deliberately left.

**4. CPU qualification.** Take the case as far as the CPU allows: the model builds with the intended
attention implementation, the readiness path runs and its receipt passes, and the existing suites stay
at their baselines with your new cases added. If the readiness producer needs a real distributed
rendezvous, note that the lead's network namespace refuses gloo's TCP device while the host executor
permits it — so if it works for you, say so, and report the evidence.

## Scope

Working directory `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, branch
`trace-fidelity-context-parallel`, HEAD `de75244`, clean apart from this brief.

Writable: `tests/`, `megatron/profiler/`, and
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` for your report.

Do not change `megatron-sim-engine/` — the simulator is ticket 02's subject and another slice is
editing it on a different branch. Do not modify any existing `*.json` receipt, `requirements.md`, or
any registered case's configuration. Do not run Git commands that change state; I commit. The pinned
target at `/data/ycfeng/tmp/megatron-target-685fb8b` is read-only evidence — read it, never write it.

**Do not touch these sibling worktrees.** `.worktrees/trace-fidelity-target-reductions` has a four-GPU
native timing job running against 1,710 hash-frozen sources, and
`.worktrees/trace-fidelity-replay-fidelity` is being edited by another slice right now.

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`,
`PYTHONDONTWRITEBYTECODE=1`, `MASTER_ADDR=127.0.0.1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and `TMPDIR`
under `/data/ycfeng/tmp` because the host `/tmp` is memory-backed. Transformer Engine 2.20.2 is
installed but cannot load its NCCL shared library without a GPU, so expect to read its source rather
than import it, and expect the target's Transformer Engine code paths to be unimportable here — work
out what you can establish without them and say what you could not.

## Known-red baseline, not yours to fix

`pytest tests/unit_tests/profiler -q -p no:randomly --continue-on-collection-errors` gives
`23 failed, 781 passed, 1 error` on this HEAD in the lead's namespace: 20 stale residual-policy cases,
2 gloo tests the lead's namespace refuses which pass on the host, 1 order-sensitive process-group test
that passes in isolation, and 1 pre-existing collection error. Do not refresh hashes or skip tests to
change that count. Report what you observe and the differential against your own pre-change run.

## Acceptance

1. The pinned target's argument parser accepts the frozen arguments, and the resolved configuration
   read back from it shows Transformer Engine attention, sequence parallelism off, and one
   context-parallel rank.
2. A model builds for this case with Transformer Engine attention actually in use, demonstrated by
   inspecting the constructed module rather than by the argument value.
3. The case is registered and every existing case's stem, resolved arguments and evidence paths are
   byte-identical to before your change.
4. The readiness path for this case runs and its receipt passes, or you state precisely which step
   needs hardware and why.
5. The suites above are at their baselines with your new cases added to the passing count.
6. `git status --short` shows no change under `megatron-sim-engine/`, no modified existing `*.json`,
   and no change to any registered case's configuration.

## Report

What you changed and why. The exact commands and their output for each acceptance item, with PASS,
FAIL or NOT_RUN and the reason. Which argument values you carried over from another case and which you
chose, each with its justification. What you found in the harness that assumed a non-overlap case has
no frozen arguments, and what you deliberately left alone. State plainly what remains before a GPU
submission is possible. Separate what you verified by execution from what you inferred by reading.
