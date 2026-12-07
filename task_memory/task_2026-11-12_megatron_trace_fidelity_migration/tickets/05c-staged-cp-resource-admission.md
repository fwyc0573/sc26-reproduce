# 05c: Staged CP resource ledger and admission

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Bind each prepared Phase C stage to explicit inputs, source identity, resources, storage, time and stop conditions before allocating hardware.

**Blocked by:** 12 (MG) for formal source-bound admission. CPU ledger drafts may proceed beforehand; no measurement result is required to prepare this ledger.

**Status:** blocked

- [ ] Split legacy criterion 9 into prospective admission here and measured outcome in 05b; no circular dependency on 05b results.
- [ ] Bind exact prepared inputs, runtime/source hashes and accepted authorization to each stage; preserve existing admission/source checks and the old physical approval sets.
- [ ] For 05b enforce 8 H800, <=20min, <=3H800-hours, <=20GiB and at most one platform-failure replacement; business/data failure has no blind retry. Keep the aggregate TASK_GPU_LIMIT=8 across the task.
- [ ] Give 06 and 07 their own readiness/operand/storage budgets. Neither waits for 05b; quota scheduling alone does not create a technical edge.
- [ ] Record go/resize/stop, unknown uncertainty and native failure stop conditions; do not fabricate a measured runtime bound from plan-only output.
