# Plan

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Established the interview phase and a provisional execution sequence. |
| 2026-11-12 | Marked the three-way measurement reference as accepted; migration target remains the next interview decision. |
| 2026-11-12 | Fixed the accepted target at core_v0.20.0 / 685fb8b and split model-family scope from configuration/resource selection. |
| 2026-11-12 | Limited mandatory acceptance to GPT and Qwen per Q3; Q4 now selects full-size versus smaller real-reference scope. |

## Current Scope

The current phase is investigation and the user-requested `grill-with-docs` interview. The later execution steps below are provisional, not an approved experiment matrix. No tickets were requested.

Accepted target: NVIDIA/Megatron-LM `core_v0.20.0`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during this task. Mandatory families are dense GPT and Qwen3 MoE; DeepSeek is outside this task's acceptance claims. Q4 selects required model-size coverage; exact topology and GPU resources remain separate later decisions.

| Step | Status | Deliverable and completion condition |
| --- | --- | --- |
| P1: Establish baseline and worktree | completed | Record clean source identity, isolated branch, timing implementation, existing evidence limits, and observable upstream release/main identities. |
| P2: Resolve task decisions | in-progress | Record one-at-a-time answers for reference measurements, migration target, workloads, accuracy, resources, delivery, and explicit shared understanding. |
| P3: Measure and diagnose old implementation | pending | Run the approved paired measurements; account for trace totals versus actual compute/step time; distinguish measured causes from hypotheses. |
| P4: Correct demonstrated capture errors | pending | Make the smallest justified changes; rerun affected measurements against agreed criteria and commit verified changes. A measured finding of no required change is valid. |
| P5a: Map target compatibility | pending | Compare pinned upstream APIs, execution semantics, dependencies, and existing integration points; identify reuse and required migration changes. |
| P5b: Migrate integration | pending | Port the agreed capture/simulation capabilities onto the pinned target with verified source/runtime provenance. |
| P6: Validate and archive experience | pending | Pass the approved model/topology/overlap matrix; produce evidence-based skills and an English completion archive; commit verified deliverables. |

## Dependencies

```text
P1 -> P2 -> {P3, P5a}
P3 -> P4
{P4, P5a} -> P5b -> P6
```

P3 and P5a can advance independently after the relevant interview decisions. Read-only target discovery already belongs to P1. No sub-agents are requested. Independent file reads and public metadata queries may run concurrently.

## Verification Strategy to Finalize in P2

- Accepted in Q1: compare fake runs with/without timing instrumentation, fake computation versus matched real distributed computation, and simulated versus real step time. Finalize aggregation and thresholds in P2.
- Accepted in Q2: use the fixed stable-release target above; preserve the public-source identity evidence in `upstream_metadata.json` and record runtime provenance separately.
- Accepted in Q3: run the required acceptance matrix for GPT and Qwen only. Do not claim DeepSeek qualification from their results.
- Freeze the existing branch at `f43a0510bf2468c615f53e0848041f63c1f74748`; resolve its exact upstream ancestry rather than equating a package version string with a commit.
- Match workload, topology, precision, kernels, input/routing behavior, warmup, and measurement interval before comparing fake and real runs.
- Separate recorded compute totals, compute kernel durations, the union of active compute intervals, host/launch gaps, communication/waits, and end-to-end step time where needed to explain the result.
- Measure profiler perturbation with paired runs and preserve an independent reference; the same timer implementation must not be its own sole correctness oracle.
- Reuse `CMD` NVTX labels, existing trace parsers, Nsight extraction, and the distributed-reference workflow when they meet the agreed measurement contract.
- Diagnose baseline compute before interpreting overlap slowdown; validate the agreed overlap behavior afterward.
- Record exact commands, environment, outputs, pass conditions, observed values, and limits in the task test report. Do not treat a successful exit or functional replay as accuracy evidence.
- Apply `check-progress` after milestones and before closing the task; reread `requirements.md` before completion.

## Preconditions for GPU Work

P2 owns resource decisions and the experiment matrix. Before platform operations, read the required StepMind handbook and applicable skill. Use the personal RJobBackend identity, approved resources, local workspace mount, and cloud artifact placement required by the user. Verify the supplied company image tag/digest and runtime before relying on it. No submission is part of P1.
