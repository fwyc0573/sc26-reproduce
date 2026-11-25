# Task: cut the time recording and strict replay jobs spend hashing tensor state, without changing any identity value

## Goal

Recording jobs and strict state replay jobs of this project hold one H800 per rank while the GPU is
idle for about nine minutes per training step. The platform marks a job whose GPU utilization stays
below 13% for about two hours as preemptible and then removes it; two rank jobs were lost this way
on 2026-11-25 (their fifteen-step strict state replay took 2 h 15 min before the first timed
command). The time is spent on one CPU thread computing tensor identities.

Make that work several times cheaper, so that a fifteen-step strict state replay of the
`dense_te_cp1` / `dense_te_cp2` cases stays well under one hour, **with every identity value
byte-for-byte unchanged**. Recorded audits and qualifications must stay comparable with newly
computed identities; no report format, no comparison rule and no gate changes.

Observable acceptance:

1. For every input class the current function accepts, the new code returns exactly the same
   dictionary as the code at entry (same `shape`, `dtype`, `sha256`, `raw_sha256`). The control
   must include at least: float32, float64, bfloat16, float16, integer and bool tensors; positive
   and negative zeros (a tensor with none, with some, and with only negative zeros); NaN values with
   different payloads and signs; infinities; empty tensors; zero-dimensional tensors; non-contiguous
   views and slices; tensors that share storage; the `scale` argument; `None`; NumPy arrays that
   reach it through `target_work_audit.state_identities`. The control compares against the entry
   implementation kept verbatim inside the control (not against stored constants).
2. Whole-state callers (model state, gradient snapshots, optimizer state, reduction operand
   identities — find the complete list of callers that hash per training step in recording and in
   strict replay) return exactly the same nested structure and ordering as before.
3. A measured speedup on CPU for a synthetic state of several GiB that has the tensor-size
   distribution of the real case (take shapes and dtypes from an existing recorded audit or business
   report of `dense_te_cp1`), with the breakdown: time at entry, time after, per thread count.
   Report also the number of bytes that pass through identity hashing per training step in (a) the
   recording and (b) the strict replay of `dense_te_cp1` and `dense_te_cp2`, derived from recorded
   reports, and the predicted per-step time before and after.
4. Existing CPU checks that depend on identities still pass with unchanged values (see
   "Environment"; choose the probes that exercise recording audit, strict replay comparison and
   operand qualification on CPU fixtures), plus the two anchors and the focused tests listed below.

## Approach

Evidence gathered by the lead (measure again yourself where it matters):

- `tests/integration/megatron_fidelity/audit_old_dense_work.py::tensor_identity` does, per tensor
  and on the calling thread: a device-to-CPU copy, `tobytes()` copy, SHA-256, `clone()`, a masked
  write that turns negative zeros into positive zeros, a second `tobytes()` copy and a second
  SHA-256. On the lead's host one GiB of float32 costs 5.76 s in this function, while one SHA-256
  pass over the same memory without a copy costs 1.20 s.
- A strict replay step of `dense_te_cp1` takes 525 to 560 s; a timed replay step that only loads the
  13.7 GB reduction operand and compares it takes 67 to 89 s. So reading is the smaller part.
- Recording steps take 474 to 597 s (`dense_te_cp1`) and 595 to 793 s (`dense_te_cp2` pilot).

Directions that look sound; you choose and may find better ones:

- Hash through the buffer protocol instead of copying to `bytes`.
- When a floating tensor contains no negative zero, the normalized bytes equal the raw bytes, so
  the second pass is not needed. Detect that cheaply and exactly (mind NaN and bfloat16).
- Hash independent tensors concurrently (`hashlib` releases the interpreter lock on large buffers).
  The number of workers must come from the CPUs actually granted to the process (container CPU
  quota or affinity), not from a literal. Keep peak host memory near the present level: do not hold
  CPU copies of the whole state at once. Keep CUDA calls where they are safe.
- Preserve the order of results and all side effects callers rely on (several callers free or
  reuse tensors right after hashing).

Not wanted: a second identity function next to the old one, a switch to select old or new
behaviour, sampling or truncated hashes, a different hash algorithm, any change of what is compared.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets`, HEAD `c912037`. No job binds this worktree. Three untracked
  `execution.json` files under the task directory belong to earlier requests: leave them.
- Task records: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` (`requirements.md`,
  `plan.md`, `progress.md`, `tickets/`). Do not edit `progress.md`, tickets or `README.md`; the lead
  keeps the records and commits.
- Functional scope: harness modules under `tests/integration/megatron_fidelity/` that compute or
  call tensor identities. No change under `megatron-sim-engine/`, `megatron/profiler/`, the pinned
  target checkout or installed packages. No change to gates, source lists, report fields or frozen
  case files.
- **Evidence binding — report before relying on it.** Several submitters list
  `audit_old_dense_work.py` (and other harness files) among the sources whose SHA-256 a recording,
  a qualification or a timing plan binds (`capture_target_native.py`,
  `qualify_target_dense_operands.py`, `submit_target_dense_overlap_qualification.py`, the timing
  matrix submitters, `submit_target_overlap_operands.py::validate_control_readiness`). Establish,
  with file:line evidence, what a byte change of each file you modify does to **already released**
  evidence when it is consumed later, for these three consumers:
  1. `dense_te_cp1` replay timing matrix (recording `20261125cp1inputs`, operand receipts
     `target_dense_te_cp1_operands_20261125cp1operands.json`; worktree
     `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, read-only for you);
  2. `dense_overlap` replay timing matrix of marker `20261121b3formal6` (worktree
     `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, read-only for you,
     three jobs are running from it: do not touch it);
  3. the future fifteen-step `dense_te_cp2` recording, qualification, strict replay and diagnostic
     in this branch after it is merged into `trace-fidelity-cp2-simulator`.
  State for each: accepted unchanged / accepted with reported drift / refused, and what would have
  to be regenerated (a CPU receipt, a qualification job, or a GPU recording). Do **not** weaken any
  gate to make a change admissible; if the cheapest correct change would force a GPU re-recording of
  consumer 1 or 2, say so and prefer an implementation placement that avoids it, or report the
  trade-off for the lead to decide.
- Readiness evidence `task_memory/…/cp2_operand_path_cpu_gates_20261125.json` will be regenerated
  by the lead after the merge; do not regenerate it.
- Writable paths: the working root. Scratch on disk only:
  `/data/ycfeng/tmp/codex-implement/<request id>/` (`/tmp` is memory-backed; keep several-GiB
  fixtures in memory or under that scratch and remove nothing outside it).
- Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`
  (CPU only; **no GPU or platform job, no cloud-volume access**). The environment file of the
  previous request, `/data/ycfeng/tmp/codex-implement/c26c02b5-07c2-4288-968b-e3d28bbdd36b/env`,
  exports `W P H T I I0 L N M`; reuse its values with your own scratch `S`. Existing acceptance
  commands that must keep their results:
  - `cd "$TMPDIR"; "$P" -B -u "$H/probe_context_budget.py" --directory "$S/<fresh>" --structural-directory "$N"` (exit 0);
  - `REQUEST_LOG="$S/x.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/<fresh>"` (411.97 ms, 768 transfers, 1,620/1,620 children);
  - `"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp=…` (40 passed).
  Probes that create directories exclusively need fresh output directories.
- Code style of this repository: formal English, names from the domain vocabulary (no `helper`,
  `manager`, `process`, `data`, `enhanced_`, `smart_`, `robust_`, `bounded` names), no comment that
  restates the code, no literal that depends on hardware.

## Expected return

- Report language: English.
- Changed paths and behaviour; the list of per-step hashing callers found; the value-equality
  control and its result; the measured breakdown and predicted per-step times; the evidence-binding
  table for the three consumers with file:line evidence; checks with expected and actual results;
  remaining limitations.
- If a persistent test is warranted, place it under the appropriate `tests/` directory and keep it
  proportional (a value-equality regression check is warranted here).
- No commit; the lead reviews, reruns and commits.
