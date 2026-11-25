# Task: measure elapsed attention landmarks in an unprofiled, operand-qualified replay of `dense_te_cp2` (instrument, report-only pilot, conservation report)

## Goal

Ticket 03 needs measured prices for the nodes of the context-parallel attention graph
(`megatron-sim-engine/src/core/context_attention.py::p2p_attention`). The present price is the
union of GPU-active intervals from a profiled (`nsys`) diagnostic replay. The first real profile
showed that this case is bound by the host: one forward attention invocation is about 0.03 ms of
GPU work and 1.8 ms of host time, a forward parent has 3.7 ms of GPU activity while the native
command lasts 51 to 57 ms. Independent review `0cc4bf8d` (finding **F001**) therefore requires the
scheduling price to be the **elapsed time between observed boundaries on the path the work takes,
measured in a dedicated operand-qualified replay without the profiler**. Read the whole review
before designing; F001's sections "Q1 recommendation", "What to implement before timing" and
"Falsification" are the specification of this task:
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-0cc4bf8d-68d7-4103-ab7c-1c5161392e45/review.md`.
The adopted decisions are in `requirements.md` (section of 2026-11-26) and ticket 03.

This task delivers the **measurement**, not yet the budget artifact or the graph change:

1. A distinct replay purpose of `target_dense_fake_work.py` (name it in the domain's words) that
   runs the operand-qualified timed replay **without `nsys`** and records, per measured step, an
   unrounded sidecar of device-timeline offsets for: parent origin and end; every attention
   invocation; the role boundaries on the streams that issue them (setup, partial and correction
   of each lane, finish; backward: partial through the local query-gradient update, the drain, the
   key/value-gradient correction); the actual post (issue and return); local readiness before the
   dependency; the replay copy / peer-ready proxy; the first dependent work; the join; and the
   replay input/output brackets with the part of each wait that is exposed on the priced path.
   Host issue order is kept in its own clock domain. Boundaries must telescope: the gaps between
   one end marker and the next start are recorded, not lost. No cross-stream wait may be created
   just to read a timestamp; reads are deferred to an existing completion boundary; events are
   preallocated and warmed.
2. The ordinary formal replay modes stay exactly as they are (marker-free); nothing is installed
   in them. The profiled diagnostic (`--attention-budget-diagnostic`, `nvtx`) keeps its present
   purpose and output.
3. An explicit **report-only pilot** admission for the two-step pilot operands: the new purpose,
   and an ordinary marker-free `on` replay of the same pilot for the intrusion comparison, without
   opening formal admission (today `context_budget_protocol.validate_replay_mode` refuses every
   timed pilot replay except the NVTX diagnostic).
4. A reader (CPU) that takes one rank's sidecar and business report and prints a conservation
   report per parent: parent envelope; sum of the telescoping increments on the serial path;
   excluded replay input/output; exposed waits; the remainder (must be zero by construction up to
   the clock resolution you state and justify); per role the elapsed increment beside nothing
   else (GPU-active unions come from the separate profiled run and are joined later by case,
   manifest, rank, step, microbatch, pass, invocation, block and boundary, never by absolute
   time or command UID). And a second reader mode that compares the per-rank forward and backward
   command envelopes of a marked replay with those of a marker-free replay on the same input
   (same replay input/output exclusions), printing absolute and relative differences and spread.
5. CPU controls with a synthetic timeline (no GPU): an inserted host delay on an idle device
   moves the applicable landmark; the same delay hidden behind busy device work is not added
   again; a delayed external release moves only the first dependent work and leaves the local
   increments unchanged; a missing, duplicated or out-of-order boundary, an invocation whose
   identity disagrees with the qualified exchange, and a sidecar from another run, rank, case or
   manifest are refused with a named reason.
6. The exact worker commands for a one-H800 pilot job on the two-step pilot operands, ranks 3 and
   0: marked replay and marker-free replay, each with its output directory and expected files, so
   that a GPU executor can run them without reading the code. State the expected wall time.

Out of scope (the next task, do not start): the versioned budget artifact, `project`, the change
of `p2p_attention` to serial forward composition, the freeze and the formal comparison. Do not
change what the existing budget path computes.

## Approach

- The semantic map of where the boundaries are already exists in
  `tests/integration/megatron_fidelity/context_budget_diagnostic.py` (qualified invocation, stream
  sweep, post, first drain) and in the Transformer Engine source it cites; use it as the map, not
  as the timing implementation (NVTX ranges under `nsys` are the intrusive variant).
- A CUDA event recorded on a busy stream is not the host's post time; keep the two clock domains
  apart and say for each boundary which one it is in.
- `megatron/profiler/cmd.py` rounds command durations to 0.01 ms in its text, comparable to one
  attention partial; the sidecar keeps unrounded offsets from a common per-run device origin with
  explicit stream identity.
- Replay input/output: `CMD.replay_io_range` brackets replay intervals; the operand runtime
  (`context_operand_runtime.py`) orders a preload and a destination copy and a consumer may wait on
  the copy from another stream. Preserve the real dependency; remove only the exposed part on the
  path being priced; a hidden copy that coexists with useful work is not subtracted.
- Bind the sidecar to run purpose, marker version, case, manifest seal, qualification digest,
  rank, source digests (reuse the existing source classification of the diagnostic), hardware and
  runtime identity and `CUDA_DEVICE_MAX_CONNECTIONS`.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets` (fast-forwarded by the lead to the head of
  `trace-fidelity-cp2-simulator` before you start; no job binds this checkout). The sibling
  checkout `trace-fidelity-cp2-simulator` is bound by running GPU jobs: **do not write there**.
- **Do not force a new native recording.** A 1 TB fifteen-step recording of this case is being
  made and qualified from the sibling checkout. `context_operands.py` (`source_paths`, lines 20 to
  35) separates the gating sources that define the recorded arithmetic and wire bytes from
  reported harness sources. Your edits must leave every gating source byte-identical and must keep
  new hooks outside the pinned Transformer Engine arithmetic path. Report, with file:line, what a
  byte change of each file you modify does to the released pilot evidence and to the future formal
  recording, qualification and strict replays when they are consumed later: accepted unchanged /
  accepted with reported drift / refused. If anything would be refused, stop and report before
  relying on it.
- Evidence of this project binds absolute source paths of the checkout that produced it, so the
  real pilot profiles cannot be analysed from this checkout; you need only synthetic fixtures.
- Task records: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. Do not edit
  `progress.md`, tickets, `requirements.md` or `README.md`.
- CPU only: no GPU, no platform job, no cloud-volume access, no `ssh`.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`.
  `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env` exports
  `W P H T I I0 L N M` for this checkout; use your own scratch
  `S=/data/ycfeng/tmp/codex-implement/<request id>` and `TMPDIR=$S/tmp`. Results that must not
  change:
  - `cd "$TMPDIR"; "$P" -B -u "$H/probe_context_budget.py" --directory "$S/<fresh>" --structural-directory "$N"` (exit 0);
  - `REQUEST_LOG="$S/x.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/<fresh>"` (411.97 ms);
  - the focused tests `tests/unit_tests/performance/test_nsys_launch_oracle.py` and
    `tests/unit_tests/profiler/test_context_attention_simulation.py` (count at entry, plus yours);
  - `"$P" -B "$H/probe_context_operands.py" --directory "$S/<fresh>" --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125`
    (exit 0; the operand path with its refusals; note that the text of the "pilot timed replay"
    refusal may change on purpose — say so).
- Repository style: formal English; names from the domain vocabulary (no `helper`, `manager`,
  `process`, `data`, `enhanced_`, `smart_`, `robust_`, `bounded` names); no comment that restates
  the code; no hardware-dependent literal; no second way to do what an existing mechanism does.

## Expected return

Report language: English. The boundaries recorded, each with its clock domain and the Transformer
Engine line it corresponds to; the sidecar format; the changed and new paths; the evidence-binding
table; the CPU controls with expected and actual verdicts; checks with expected and actual results;
the GPU pilot commands of item 6; what the next task (artifact, projection, graph) can rely on and
what remains unmeasured. No commit; the lead reviews, reruns and commits.
