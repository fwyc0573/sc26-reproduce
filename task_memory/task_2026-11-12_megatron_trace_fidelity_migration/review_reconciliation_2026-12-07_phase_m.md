# Phase M review reconciliation — 2026-12-07

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Reconciled independent review, AGY review and CC review status before ticket updates and parallel execution. |

## Scope

The review covered the current `trace-fidelity-cp2-consolidation` worktree at `15178550efedf7c43a87f48d77ceef9b6eb0fba0`, the task requirements and plan, Tickets 01–12, current Phase M code/tests, current receipts and durable reports, and the uncommitted changes present in the worktree. The target remains Megatron-Core `core_v0.20.0` at commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.

The accepted execution model remains:

```text
Phase M: CP-disabled dense, expert_replicas, tensor_parallel, dense_overlap,
         expert_replicas_overlap, then an independent MG/source-freeze gate
Phase C: CP readiness/admission, bounded transport evidence, CP1/CP2 validation,
         prediction, then CP4
```

The formal protocol and thresholds remain unchanged: 5 warmup + 10 measured steps × 3 repetitions; compute total/forward/backward/optimizer relative error ≤5%; simulated step relative error ≤10%; all samples retained.

## Review inputs

| Review | Result | Scope and disposition |
| --- | --- | --- |
| Independent review: allocation/release slice | completed | Found no remaining P0/P1/P2 in the narrow tenant-mount slice after its local fixes. Its scope did not cover host-side cloud readback. |
| Independent review: full current worktree | completed | Confirmed host release boundary, mutable approval registry coupling, ticket status, and the need to separate content PASS from release/formal PASS. |
| Independent review: topology/ticket slice | completed | Accepted the Phase M → MG → Phase C shape; required explicit CP4 own readiness/source/operand/admission and evidence-layer separation. |
| AGY review | completed, `gemini-4-carbon-medium`, plan mode | Confirmed P0 host/worker release boundary, P1 mutable approval registry/source-freeze coupling, stale formal reuse refusal, and the need for reachable source closure. |
| CC review | incomplete/skipped | Provider returned `safeguard_stop` with category `frontier_llm`. No CC approval is claimed; no retry, model switch or provider switch was used. |

## Reconciled findings

### R1 — Host/worker release boundary: accepted, P0

`release_measurement()` currently runs in the host process after the worker finishes and calls `capture_artifacts()` against worker-only cloud paths under `/mnt/codesign-exp`. Real strict workers have produced business PASS and platform Succeeded/exit 0/restart 0, while host release fails and leaves the original receipt at `freeze_released=false`.

The correction is worker-side content/artifact validation plus a hash-bound small validation summary on the shared NFS/local report. Host release may validate platform identity, plan/source hashes, image/NFS identity, the NFS summary and the local report; it must not read worker-only artifact paths. Existing receipts remain immutable evidence and are not rewritten. Successful GPU children are not rerun only because host readback failed.

### R2 — Approval registry in source closure: accepted, P1

The mutable `target_timing_resource_approvals.py` registry is an admission input, not execution code. It must not enter a prepared plan's execution source digest. Adding a budget entry must leave an existing plan's source identity unchanged, while changing an actual execution module or dynamically imported runtime source must still fail closed. Historical plans/receipts are not resealed.

### R3 — Reachable source closure at MG/Phase C: accepted, P1 ticket requirement

Ticket12 must publish an actual reachable import/source manifest and enforce it at the Phase C submission seam. Approval-table membership is excluded from the frozen code digest; actual capture/replay/simulator code and reachable dynamic imports remain included. The current ticket update records this requirement; implementation remains in Ticket12 after Tickets09–11.

### R4 — CP4 topology and evidence layers: accepted, P2 documentation correction

CP4 may prepare its own CPU readiness, source identity, operand qualification and staged admission after MG. Ticket08 blocks CP4's comparative conclusion. Ticket04 must not become directly runnable merely because Ticket08 passes without CP4-specific readiness and admission. Tickets 05a/05b/05c and 06/07/08/09/10/12 must distinguish software, CPU, native, strict replay, timing, numerical and gate evidence.

### R5 — Historical and diagnostic evidence boundary: accepted

Ticket11 is done only for `single_gpu_fake_capture_stage_replicated_offline_sim_smoke` and retains `formal_timing_fidelity=false`. CPU PASS, pilot records, worker content PASS, platform terminal PASS and diagnostic observations do not become formal timing or numerical PASS. `op1128a` remains `formal_eligible=false`; the Qwen Q6 failure and prior wrapper/release failures remain visible.

## Consensus route

1. Apply the two minimal CPU-only contract fixes and add focused regressions.
2. Update ticket ownership, blockers and evidence layers without changing the formal scope or thresholds.
3. Run focused CPU tests and inspect all diffs; keep `context_readiness.py` CP-only work parked and unstaged.
4. Commit only the reviewed current-step files and durable review/progress records; push normally to `origin/trace-fidelity-cp2-consolidation`.
5. Continue disjoint Ticket09 and Ticket10 execution in parallel. Do not start Ticket12/MG, Ticket04 or formal Phase C until their recorded blockers are satisfied.

## Current ticket conclusion

- Ticket11: `done` within its explicit offline smoke scope.
- Ticket09: `in-progress`; content and selected strict child evidence exist, but release/readback, fresh Dense closure, all-rank/repetition evidence, bounds and formal numerical acceptance remain open.
- Ticket10: `in-progress`; native acquisition and CPU qualification/readiness exist, but strict replay, allocation bounds, overlap scheduling and formal numerical acceptance remain open.
- Ticket12: `blocked` on Tickets09–11 and reachable source closure.
- Tickets01/03: historical or superseded short-context records.
- Ticket02: structural short-context evidence only.
- Tickets04/05a/05b/05c/06/07/08: blocked by the updated Phase M/MG and case-specific readiness/admission edges.
