# 12: Independent legacy gate and shared source freeze (MG)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Apply the existing Stage 0 exception to the formal Expert overlap result; the source freeze remains blocked. |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Independently decide whether the migrated legacy simulator is qualified and freeze the shared source closure before Phase C formal acquisition.

**Blocked by:** 09, 10, 11.

**Status:** blocked

- [ ] Independently reopen the five Phase M case results and B.4 smoke evidence; confirm target/runtime/image/environment identity, complete ranks/repetitions, protocol and exact failures.
- [ ] Publish a machine-readable source manifest with repo-relative paths and SHA256 for actual reachable capture/replay/simulator dependencies, including files imported with CP disabled. CP-only exporters/analyzers not used by Phase M do not block this gate.
- [ ] Formal Phase M evidence agrees on the current shared closure. Any differing irrelevant source pins have a specific compatibility justification; no blanket historical reuse or pilot-to-formal promotion is allowed.
- [ ] Separate numerical completion from gate admission. Admit only the existing documented D1 stage0 wait allowance with same-run no-wait and physical-boundary attribution; every other unresolved failure blocks the gate.
- [ ] Enforce the MG source manifest at the actual Phase C submission seams, including local shared profiler/harness/simulator drift. Missing or changed frozen files must fail closed. Approval-table membership stays outside the frozen code digest; reachable code and dynamic imports stay inside.
- [ ] Record B.4 as functional smoke with formal_timing_fidelity=false. Any frozen shared-file change invalidates MG and reopens affected qualification/tests; Phase C may extend its source closure without silently changing frozen shared code.

**Formal4 rep0 gate decision: blocked.** Under [D1](../requirements.md#d1--qwen3-moe-q6-remains-a-truthful-failure), rank 6 is Stage 1 and its total/backward errors (+5.75%/+8.15%) must meet 5%. Rank 2 is Stage 0, but the observed launch queue and concurrent NCCL activity do not establish the required same-run peer-wait attribution; its total/backward errors (+5.72%/+10.19%) remain failures. Rep0 passed its E2E median and bucket structure; neither offsets a failing compute cell. The [formal result and independent review](../test_report_2026-12-10_formal4_rep0.md) leave Ticket 10 in progress, 8/24 timed units released, no rep1/rep2 admission, and no MG source freeze. Ticket 09 retains its separate stop. No acceptance box is closed by this decision.
