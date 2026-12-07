# 12: Independent legacy gate and shared source freeze (MG)

## Modification History

| Date | Change |
| --- | --- |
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
