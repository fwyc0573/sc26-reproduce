# Task: refresh the CPU readiness evidence of `dense_te_cp2` after two merges, and make the copy-order probe honest about what one H800 can show

## Goal

The fifteen-step native recording of `dense_te_cp2` (four H800) is the next GPU step of ticket 03.
Its submitter refuses to plan while the CPU readiness evidence
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_operand_path_cpu_gates_20261125.json`
names source hashes that no longer match the checkout
(`submit_target_overlap_operands.py::validate_control_readiness`: "CPU readiness sources missing or
changed"). Since that evidence was written, two accepted changes were merged into this branch:

- the measured attention-budget path (merge `c55f63d`), which changed
  `megatron-sim-engine/src/core/context_trace.py` and, under
  `tests/integration/megatron_fidelity/`, `context_exchanges.py`, `context_operand_runtime.py`,
  `target_dense_fake_work.py`, `target_dense_timing_matrix.py`;
- tensor-state hashing without copies (merge `701b0ee`), which changed `audit_old_dense_work.py`
  and `target_work_audit.py` (identity values unchanged, see
  `codex-implement-f45730b8-336f-426c-9da6-3f574750a670/implementation.md` in the task directory).

Deliver a readiness evidence file at the same path that is **true for HEAD**: every check it
records was rerun on the present sources, with the same commands, expectations and fields as the
present file, so that the formal (not pilot) recording plan of `dense_te_cp2` can be prepared.
Observable acceptance:

1. Every command recorded under `commands` in the present file was rerun on HEAD and its result is
   recorded; a check whose result differs from the present file is reported with before and after,
   not adjusted. Known baseline failures of the two large suites must match, identifier by
   identifier, the baseline in `cp2_simulator_review2_closure_20261125.json` plus anything the two
   merges legitimately added (new tests pass).
2. `validate_control_readiness` accepts the new file for the formal case: preparing the formal
   recording plan to a scratch path (the `formal_plan` command of the present file, with scratch
   outputs, no submission) succeeds. Do not submit anything.
3. The previous file's content stays recoverable from Git history only; do not keep a second copy.

## Second part: the copy-order probe

`tests/integration/megatron_fidelity/probe_context_copy.py` has a CPU half (`cpu_order`, part of the
readiness commands) and an H800 half. The H800 half was run once (job `exp-1125-220658-220430`,
evidence `/data/ycfeng/tmp/cp2-pilot-20261125/order_test_evidence.md`): its *negative control*
(consumers wait on the transport works only, without the added stream dependency) asserted that
the consumers read the stale sentinel, but they read the copied bytes. A later generic probe on
H800 (`/data/ycfeng/tmp/cp2-pilot-20261125/stream_overlap_probe.py`, logs
`overlap_connections_unset.log`, `overlap_single_connection.log`, summary in
`test_report_2026-11-25_dense_te_cp2_attention_budget_cpu.md`) established the cause: with
`CUDA_DEVICE_MAX_CONNECTIONS=1`, which the native recipe requires
(`submit_target_overlap_operands.py`, "Native H800 CP recipe requires CUDA_DEVICE_MAX_CONNECTIONS=1"),
work issued on different streams executes in launch order, so a stale read cannot occur.

Expected behaviour of the H800 half after your change: it still proves that the ordered path
delivers the copied bytes to both consumers (untimed and timed); for the missing-dependency trial
it reports what was observed (stale or copied) together with the value of
`CUDA_DEVICE_MAX_CONNECTIONS`, and fails only when the observation contradicts what that setting
permits according to the measured facts above (under `=1`: copied bytes are the expected
observation; when the variable is unset a stale read is possible but not guaranteed, so neither
observation is a failure). Keep one probe file; keep `cpu_order` behaviour. The `not_run` entry of
the readiness evidence must describe the H800 half as it is now and state that it has not been
rerun on H800 after this change. You cannot run the H800 half (no GPU): verify it by reading and by
whatever CPU-level check is proportionate.

## Scope and constraints

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch
  `trace-fidelity-cp2-simulator`, HEAD `701b0ee`, clean at entry.
- **A one-H800 job is running from this checkout while you work** (pilot strict replay; it imports
  harness and profiler modules from this directory). And the lead edits, in parallel,
  `tests/integration/megatron_fidelity/analyze_nsys_launches.py`, `context_budget*.py`,
  `probe_context_budget*.py` and tests of those. Therefore your write scope is exactly:
  - `tests/integration/megatron_fidelity/probe_context_copy.py`;
  - `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_operand_path_cpu_gates_20261125.json`;
  - your report directory under the task directory.
  Nothing else in the checkout may change, including `megatron/profiler/`, `megatron-sim-engine/`
  and every other harness file. If a readiness check fails on HEAD and its repair needs another
  file: stop that item, keep the evidence, and report it with the failing output and your proposed
  repair. Do not write a passing evidence file around a failing check.
- Because the lead edits the analysis files named above concurrently, do not include their hashes
  in any new binding beyond what the present evidence file already binds (it binds none of them).
- Scratch: `/data/ycfeng/tmp/codex-implement/<request id>/` only (`/tmp` is memory-backed). Probes
  that create directories exclusively need fresh output directories.
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`;
  CPU only, **no GPU or platform job, no cloud-volume access, no submission**. The earlier
  assignments `codex/assignment_cp2_operands_1125.md` and `codex/assignment_cp2_operands_fix_1125.md`
  and their reports in the task directory describe how the present evidence was produced; reuse
  that method. Variables `W P H T I I0 L N M` are exported by
  `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env` for the sibling
  budgets checkout: override `W`, `H`, `T` for this checkout.
- Do not edit `progress.md`, tickets, `README.md`. No commit; the lead reviews, reruns and commits.
- Code style: formal English, domain names (no `helper`, `manager`, `process`, `data`, `enhanced_`,
  `smart_`, `robust_`, `bounded`), no comment that restates the code, no hardware literal.

## Expected return (English)

- Changed paths; per readiness command: expected, actual, verdict, and any difference from the
  previous evidence; the scratch plan-preparation result of acceptance item 2; what the H800 half
  of the probe now asserts and reports, with the reasoning from the measured facts; limitations.
