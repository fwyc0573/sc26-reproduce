# Assignment: an elapsed-time observer for `dense_te_cp2` whose own cost is gated, with a matched marker-free control

## Goal

Ticket `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/03-cp2-operands-qualified-and-compared.md`,
Megatron-Core v0.20.0, case `dense_te_cp2` (four ranks, pipeline parallel 2, context parallel 2,
`p2p`, Transformer Engine 2.20.2, H800, `CUDA_DEVICE_MAX_CONNECTIONS=1`).

The simulator's attention role prices must come from elapsed time between observed boundaries in an
unprofiled, operand-qualified one-GPU replay (review `0cc4bf8d` F001). The first instrument
(commit `6dc97a3`, protocol `cp-attention-elapsed-v1`) was piloted on an H800: its time accounting
closes exactly, but a marked parent is 22% to 60% slower than the marker-free control, so its
timing is refused. Review `fc0d9140` decided what must change. Read it in full before designing
anything; it is the specification of this work and its tables are acceptance rules, not
suggestions:

`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-fc0d9140-55f1-4ee5-b0fb-f4410d1c066a/review.md`
(in the sibling simulator checkout; read-only)

Also read the pilot report
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_dense_te_cp2_elapsed_landmark_pilot.md`,
the first instrument's report
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-05521516-752a-4a67-90fa-bc8b38b0cae0/implementation.md`,
and review `bf6c98bb` (same task directory, `codex-review-bf6c98bb-…/review.md`, lines 36 to 53 and
113 to 116: the raw boundaries every candidate late-peer mechanism needs).

Pilot evidence (read-only): `/data/ycfeng/tmp/cp2-elapsed-20261126/`. Earlier profiled diagnostic
of the same two ranks (launch ledgers, read-only): `/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank{0,3}/`.

Build, and verify on CPU as far as possible, the next version of the observer, the matched control
and the reader, so that a GPU executor can run one short pilot and a reader returns
`admitted`, `refused` or `inconclusive` for the instrument. You run no GPU job.

## Approach (lead's decisions, following the review)

1. **Method A only.** Sparse observations placed where the review's "Minimal boundary contract
   for A" says, on the clock it names: the issuing thread's monotonic host clock for when the
   program prepared, submitted or returned; the device timeline of the named stream for readiness,
   passing a dependency and completion. No rescaling of role shares to a marker-free total and no
   subtraction of a cost per mark, anywhere, including in the reader.
2. **Cheap by construction.** No CUDA event, stream lookup, thread-id call or row dictionary per
   mark where a cached identity and a compact row suffice; reuse the existing command and I/O
   events; resolve rows after the existing end-of-step completion. Replay bookkeeping (validation,
   restoration, I/O) is bracketed with the fewest endpoints as excluded intervals.
3. **Device start is distinguished from marker submission (F002).** For each non-empty role keep
   the first attributable device start and the last attributable completion, or bounds with a
   reported width, and independently the host interval "post return to first `partial.0` issue".
   The raw rows must support both the *held from the post* and the *host issue held at the drain*
   projections offline; an ambiguous bracket is rejected by the reader, not guessed. Never subtract
   a host timestamp from a device offset.
4. **Replay-only handle work cannot become a compute price (F003).** The native run has one Work
   per batched exchange; the replay returns two handles sharing one copy completion. Either return
   the native handle count or isolate the extra handling so that a delay placed only in it does not
   change any local role price, while a really delayed copy still moves the first dependent use
   exactly once. Strict state replay and operand qualification must keep their present results.
5. **Matched control and predeclared gate (F004).** A provenance-bound marker-free control for the
   same window as the marked run (two-step pilot and full window), matched by rank, phase, step and
   microbatch. The gate is written into a plan file before the run and read from it: per rank and
   phase, median of the absolute paired relative differences at most 2%, every pair at most 5%;
   run order counterbalanced within each rank; control against control repeats; if the controls
   themselves do not clear the noise budget the verdict is `inconclusive`. The numbers are plan
   inputs registered in one place, not literals in code paths. Native command times never enter
   this gate.
6. **Locating the cost.** The pilot must be able to run, as matched variants, the bare control,
   installed hooks that record nothing, host-only observations, and the final selective device
   observations, so that the remaining intrusion can be attributed (review F001). Record event-pool
   high-water marks.
7. **Placement check without a marker-free role clock.** Sparse matched repeats that each time one
   boundary or role pair independently (review, check 3), compared in absolute position within
   their parent, with signed discrepancies disclosed. If this cannot be completed in this
   assignment, deliver the design and the reader's refusal path and say so plainly.
8. The first protocol version is superseded: replace it, do not keep a second path or a
   compatibility reader. Its pilot files remain recorded evidence only.

## Scope

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-observer`, branch
  `trace-fidelity-cp2-observer`, HEAD `9c3eab7`. A fresh checkout for this assignment; nothing
  running binds it.
- Expected edits under `tests/integration/megatron_fidelity/`: `context_attention_landmarks.py`,
  `report_attention_landmarks.py`, `run_attention_landmark_pilot.sh`, `context_operand_runtime.py`,
  `context_budget_protocol.py`, `target_dense_fake_work.py`, `target_dense_timing_matrix.py` (only
  for admission of the new purposes), new files there, and
  `tests/unit_tests/profiler/test_context_attention_landmarks.py`. List every edited existing file
  with the reason and with its effect on already released operand evidence (as the first report did).
- Do not edit: `megatron-sim-engine/`, `context_budget.py`, `context_budget_analysis.py`
  (read and reuse its launch ownership rules), `simulate_trace_step.py`, `probe_context_budget*.py`,
  `tests/unit_tests/profiler/test_context_attention_simulation.py`,
  `tests/unit_tests/performance/test_nsys_launch_oracle.py`. Two other assignments change those
  files and the native late-peer diagnostic in sibling checkouts.
- Do not edit the pinned Megatron target or installed libraries. No Git commits, no task-record
  edits, no GPU, no platform client, no cloud volume access.
- Naming: domain words only. Do not use `arm`, `helper`, `manager`, `data`, `process`, `bounded`,
  `enhanced`, `smart`, `robust`, `advanced` in identifiers or file names.
- No literals that depend on the case or hardware in code paths; a missing registered value is an
  error with a clear message.
- Environment: copy the pattern of
  `/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1/run-env` with `W` set to
  this checkout (interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`),
  `CUDA_VISIBLE_DEVICES=` empty, temporary files under `/data/ycfeng/tmp`, not `/tmp`.

## Acceptance

- CPU controls, with numbers: an idle-host delay, a delay hidden behind a busy device, and a
  delayed release each move exactly the boundaries they should; a change restricted to device start
  is distinguishable from a change restricted to host submission; the review's perturbation
  (0.250 ms inserted in the second fake drain after the copy is ready) leaves every local role
  price unchanged; a really delayed copy moves the first use once; conservation still closes.
- The reader returns `admitted`, `refused` and `inconclusive` on constructed pairs for the
  corresponding cases, checks every rank, phase, measured step and microbatch of the plan, and
  refuses mismatched operands, configuration, run identity, a missing control, an order that is not
  counterbalanced, and a plan changed after the run.
- The full-window marker-free control is admitted by the protocol and stays excluded from formal
  timing evidence.
- Unchanged: existing focused tests pass (63 before your change, adjusted only where the first
  protocol version is replaced; state each adjusted test); `probe_context_budget.py` exit 0 and the
  structural anchor `411.97` (`native_replay.py`) as in the earlier reports; `git diff --check`
  clean; only files inside the scope changed.
- GPU handoff: exact commands for one short pilot on one H800 per rank (plan generation, worker
  script, reader), the fresh cloud output directory under
  `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`, number of runs, expected
  wall time. Ranks 0 and 3 first; state what the later four-rank full-window qualification needs.
- State plainly what cannot be verified without a GPU, in particular the remaining cost per
  observation and whether device start bounds are narrow enough.

## Return

Report in your output directory: the boundary table actually implemented (boundary, clock, source
site, cost class), files with file:line, commands and results (PASS / FAIL / NOT_RUN with numbers),
sidecar and plan schema, the GPU handoff, risks, and questions for the lead.
