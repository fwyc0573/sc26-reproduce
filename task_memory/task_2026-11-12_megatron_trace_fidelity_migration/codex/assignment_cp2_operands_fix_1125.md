# Task: three corrections to the context-parallel operand path (ticket 03, first half)

## Goal

The first half of ticket 03 (`dense_te_cp2` operand recording, wire qualification, stream-ordered
replay, admission, pilot) was implemented by request `205436b5` and is uncommitted in this tree.
The lead review accepts its structure and found three defects that must be corrected before any GPU
time is spent, because the first one would invalidate a 0.98 TB recording after the next harness
edit. Correct them, rerun the CPU gates, and regenerate the evidence file and both plans.

No GPU, cloud or external action. No commit.

Read first (`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, `H` =
`tests/integration/megatron_fidelity`):

- `T/codex-implement-205436b5-111e-45e4-81db-df1479e9afb9/implementation.md` — what exists and the
  commands that verified it.
- `T/codex/assignment_cp2_operands_1125.md` — the original brief; its decisions stay in force.
- `H/target_dense_timing_matrix.py`, `target_source_drift` and its callers in `prerequisites` — the
  established rule for which source movement blocks a released artifact.

## Defects and expected behaviour

### A. Admission blocks on harness files that are expected to keep changing

Observed: `H/context_operands.py`, `binding()` requires
`all(sources.get(str(p)) == timing.sha256(p) for p in paths)` over every entry of `source_paths`.
That list contains thirteen harness files plus `megatron/profiler/core020_capture.py` and
`megatron/profiler/cmd.py`. `admit`, `qualify` and replay all go through `binding()`.

Why it is wrong: the repository's rule (`target_source_drift`, docstring and use) is that a released
artifact is gated on the source that defines what was measured, while movement of harness files is
*reported* (`harness_source_drift`, `refrozen` / `unobserved`), because the artifact's own content
checks establish that it still describes the case. The second half of ticket 03 will edit
`target_dense_fake_work.py`, `target_dense_timing_matrix.py`, `core020_capture.py` and others. Under
the current check, the full fifteen-step recording (981.59 GB, four H800) becomes unusable after the
first such edit, although not one recorded byte changed.

Expected:

- **Gating set** — what defines the recorded arithmetic and the wire layout: the pinned target
  files, the installed Transformer Engine files, the installed `torch/distributed/distributed_c10d.py`
  and the frozen case configuration. A change in any of them refuses admission, naming the file.
- **Reported set** — every harness file and the two profiler files: their recorded hashes stay in
  the native receipt and the manifest as a record; movement is reported to the consumer through the
  existing drift mechanism, in the same shape the other cases use, and does not block.
- The content checks that already bind the recording stay blocking and unchanged: case, pilot
  window, native business digest, rank audits, per-step inventory digests, block file digests,
  protocol registration name, released qualification report.
- Decide and state where the `STRATEGIES` registration itself belongs. The inventory digests already
  bind every endpoint and layout it produced; if you find a change to `CausalPair` that could alter
  what replay consumes or compares without changing those digests, say which, and bind that property
  explicitly in the manifest rather than through the file hash.
- One classification of the two sets, in one place, used by plan, native receipt, qualification and
  replay. No second parallel list.

Checks: a harness-file byte change after recording is admitted and appears in the drift report;
a change to a pinned target file, an installed Transformer Engine file, the c10d file and the
configuration is each refused; every rejection the first half already demonstrated still rejects.

### B. A call the native library does not make, inside timed regions

Observed: `H/context_operand_runtime.py`, `CopyCompletion.wait` calls
`self.destination.record_stream(consumer)` after `consumer.wait_event(self.ready)`.

Why it is wrong: the installed `context_parallel.py` contains no `record_stream` call. Marking the
library's own receive buffer as used on the consumer stream changes when the caching allocator may
reuse that block, so replay's allocation behaviour inside the timed attention region would differ
from native. Ordering the consumer after the copy is the `wait_event`; the buffer's lifetime is the
library's, exactly as in the native run.

Expected: remove that call. Keep `block.record_stream(producer)` in `ordered_copy`: that tensor is
replay's own preloaded payload and is released by replay. State in the report why the copy's source
stays valid until the copy has executed.

Check: the ordering probe (CPU order test, and the prepared one-H800 command unchanged in what it
proves) still passes; no `record_stream` on a destination remains.

### C. Timed replay does work it does not use

Observed: `ContextOperands.begin` reads and hashes every row's block for every mode. In `timed` mode
the blocks of this rank's own sends are read (384 MiB per rank-step) and discarded; only `strict`
compares them.

Expected: timed mode reads only what it consumes. The inventory digest check of the step stays.

Also measure and report, on CPU, the host cost per exchange of the timed path (the frame snapshot,
the endpoint and layout checks, the copy wrapper) as a median over the fixture, and confirm from the
code path that it performs no device synchronization and no device-to-host copy. If any part of it
sits inside the interval that the timing decorator clocks as the transport call, say so and say how
large it is against the 2 MiB transfer; do not move code to hide it.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD = the commit that adds this brief. The tree carries the
  uncommitted first-half changes; they are the baseline, keep them.
- Writable: `megatron/profiler/`, `tests/`, and the evidence file
  `T/cp2_operand_path_cpu_gates_20261125.json` (regenerate it in place; both plans bind its bytes).
  Leave every other task record, Git state and commits to the lead.
- Environment and commands: as listed in the first-half report. Use fresh output directories for
  probes that create files exclusively. Both full suites need `--continue-on-collection-errors` and
  must keep exactly the failure and error identifiers of
  `T/cp2_simulator_review2_closure_20261125.json`.
- Do not change frozen cases, stored hashes of earlier evidence, the published trace, or simulator
  files. Do not paste installed Transformer Engine source; cite file and line.
- Keep the change small: these are three corrections, not a redesign.

## Acceptance

1. A, B and C behave as stated, each shown by a repeatable check in `H/probe_context_operands.py`
   or an existing test, with the command.
2. The complete operand probe, the ordering check, the capture, replay and constructor probes and
   the focused tests of the first-half report pass again.
3. Both suites keep their recorded failure and error identifiers.
4. Both plan-only commands (pilot of two steps, formal of fifteen) pass; report the new evidence
   hash, both plan hashes and the storage and memory figures, and say which figures changed and why.

## Expected return

- Report language: English.
- Per defect: what changed and where, expected versus observed result of its check, exact commands.
- The final gating set and reported set, as lists.
- The measured host cost per exchange of the timed path.
- Anything not done, any contradiction with this brief, remaining limitations and decisions for the
  lead.
