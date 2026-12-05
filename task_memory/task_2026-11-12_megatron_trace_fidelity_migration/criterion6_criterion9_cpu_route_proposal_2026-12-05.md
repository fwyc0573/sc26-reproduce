# Criterion6 and Criterion9 CPU route proposal — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Converted the current Criterion6 and Criterion9 evidence gaps into a bounded CPU-only proposal; no GPU plan, submission receipt or approval was created. |

## Purpose and boundary

This document records the next CPU-only route after the current-source Criterion6 preflight and the requested scratch cleanup. It is a route proposal, not a transport measurement, spending approval or GPU authorization.

The fixed target remains Megatron Core commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The current plan-only output for marker `c6_cpu_resume_20261205` is byte-identical under Python 3.10.6 and 3.12.13, has SHA-256 `843c0d92d0ae6de650705ec0e5dab5137c7ee937c4c03e4d964713946e42b413`, and validates all `75/75` source pins. The candidate shape is eight H800 GPUs, 64 CPUs and 256 GiB on `codesign`; the schedule has 675 registered waves plus 30 initialization waves per mode, or 1,410 wave loops across the two modes.

The production approval registries remain empty:

- `CAPTURE_RELEASES = frozenset()`
- `BOUNDS_APPROVALS = frozenset()`

The accepted empirical route keeps compute relative error at most 5% and end-to-end step relative error at most 10%. The physical clock failure remains visible but is not a hard prerequisite for the software contract. The OP1128A pilot remains historical and `formal_eligible=false`; its 26 current-source hash differences prevent formal replay reuse.

## Evidence gap matrix

| Required item | Current evidence | Why it is insufficient | Evidence needed to close it | Can CPU-only work close it now? |
| --- | --- | --- | --- | --- |
| 32 MiB H800 peer-transfer measurement | The reviewed `h800_1128f` acquisition is negative: two warmups are incomplete, simultaneity is 8/9 cells, probe/sham qualification is 7/48, and matched skew is 14/15. The simulator's 0.39 ms value is an extrapolation from a table whose point-to-point rows end at 10 MiB. | The result does not provide a qualified 32 MiB price, and the nearby 32 MiB row belongs to all-reduce. A formal reader cannot treat the extrapolated value as a measured transport cost. | A fresh, source-bound measurement on the actual one-node eight-H800 topology, with all four real stage pairs posting simultaneously, the fixed BF16 32 MiB payload, both declared modes, complete initialization and the existing warmup/completeness/probe/sham/skew gates. The report must state how the measured price changes peer release and the critical path. | **No.** CPU can validate the plan, source identity and reader refusal, but cannot observe the H800 transport. |
| Worker-runtime upper bound | The current plan is structurally valid, but no current worker-start-to-publication bound exists. Historical RJob creation-to-completion includes queue time. The retained local scheduled windows are not a complete worker-runtime measurement. | A queue-inclusive span cannot be used as an upper bound, and scheduled body time excludes setup, first touch, export and publication. | A current-run receipt bound to the exact plan, recording worker start, initialization, both modes, export/publication completion, terminal status and owner exit. The chosen cap must be declared before the run and must include all allocated worker work while excluding queue delay. | **No.** CPU can audit the fields and arithmetic but cannot establish the H800 worker bound. |
| Current output-storage upper bound | The old `h800_1128f` archive has 51 files and 31,566,616 bytes, but it predates the current 30-wave initialization and is already a failed acquisition. | It is not a bound for the current schedule and cannot authorize a terabyte-scale store. | A current-run storage inventory bound to the exact plan, including initialization logs, raw/profile outputs, exported reports, publication metadata and any retained failure diagnostics. Record capacity before/after and the final logical/allocated footprint under the declared cloud path. | **No** for the actual current run. CPU can define the inventory and refusal checks. |
| Criterion9 spending decision | No go/resize/stop decision is published. No production approval is registered. | Without qualified transport, runtime and storage evidence, the cost and stop condition are not reviewable. | A named next stage, exact GPU/CPU/memory/time/storage scope, projected cost, explicit user approval, retained outcomes and predeclared stop conditions. Only independently reviewed evidence may enter the approval registries. | **Partly.** CPU can prepare the decision packet; approval and hardware evidence remain external prerequisites. |

The earlier CPU proposal of a 15-minute worker-start cap and 2 GPU-hours is retained as a proposal in `transport_preparation_2026-12-03.md`. It is not a measured runtime, an approved budget or an upper bound for the current plan.

## CPU work completed and retained

The following CPU evidence is current and sufficient for preflight, but does not close the hardware gates:

1. The current plan-only output is reproducible under both supported interpreters and all source pins match.
2. The target-first Criterion2 harness passed `581` tests with zero failures, errors or skips; its scratch logs and JUnit XML were removed only after the results were recorded.
3. Criterion7's software contract passed its failed-certificate refusal regression; physical clock evidence remains negative and is not relabelled.
4. Source-bound readiness and CPU receipt JSONs remain available for the deterministic PP4 cases.
5. The current OP1128A audit preserves the pilot as historical evidence and refuses formal reuse.

These facts justify continuing with bounded CPU documentation and preflight checks. They do not justify creating a new transport plan, a submission receipt or an approval entry.

## Bounded route

The route is deliberately limited to evidence preparation until a concrete GPU/resource decision exists:

1. Keep the current-source plan-only identity and the 75 source pins as the reference. Do not write a plan or receipt during CPU-only work.
2. Keep the transport result, physical clock failure, missing runtime bound and missing storage bound explicit. Do not replace any missing upper bound with a queue span, a historical archive size, a table extrapolation or a model estimate.
3. Maintain the approval registries empty. Do not promote OP1128A or any historical acquisition into a formal release.
4. If a later user decision authorizes a specific hardware stage, generate a new marker and source-bound plan, revalidate the current sources and exact schedule, then measure the transport, worker runtime and output inventory in that one bounded stage.
5. After that stage ends, inspect terminal status, owner exit, all-rank completeness, source identity, measured transport gates, runtime cap and storage inventory before any Criterion9 decision. A failed or incomplete stage produces a retained stop result; it does not trigger an automatic retry.
6. Only after independent review of those exact records may a named go, resize or stop decision be considered. The decision must identify the next stage and its own resource boundary.

## Current disposition

Criterion6 remains **FAILED/open** because the qualified 32 MiB H800 transport measurement and current worker/runtime and storage bounds are absent. Criterion9 remains **TODO/open** because no reviewed spending decision or explicit approval exists. This proposal is complete as a CPU-only route record; it adds no GPU allocation, no external platform operation, no threshold change and no approval.
