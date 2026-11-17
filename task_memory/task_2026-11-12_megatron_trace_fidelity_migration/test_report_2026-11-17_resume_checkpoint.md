## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Reconstructed worktree ownership and actual qualification failures from current local outputs and personal API. |

# Resume verification

Scope: restore current progress before further implementation. No new model tests, GPU allocations, stop requests, merges, cleanup or code changes.

## Commands and environment

- CWD: `/data/ycfeng/sc26-reproduce`; bash; local `python3` for bounded JSON reads and Git inventory.
- `git worktree list`; `git -C <worktree> status --short`; `git log -3 --format='%h %ai %s'`; `git rev-list --left-right --count trace-fidelity-core020-port...<branch>`.
- Read current requirements, plan and progress in the core020 worktree; inspect November17 reports and original qualification JSONs without importing the model runtime.
- Platform: source `/data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh`; `timeout 60s "$STEPMIND_PYTHON"` with `get_rjob_client().api.get_namespaced_custom_object(group=c.group, version=c.version, namespace=c.namespace, plural=c.plural, name=<exact job>, _request_timeout=15)`. Selected creator/status fields only. SDK interpreter: `/data/ycfeng/tmp/stepmind-env/bin/python`.
- Failure collector: `/data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py <job> --replica <job>-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start <start> --end <end> --timeout 10 --output /data/ycfeng/tmp/sc26-resume-20261117-<job>` under timeout60s. TP window 2026-11-16T17:44:00Z..17:49:00Z; expert window 17:41:00Z..17:46:00Z.

## Expectations and actual results

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Current work location | Identify latest implementation and incomplete work | core020 HEAD230c221; eight worktrees including root | PASS |
| Native Qwen | Verify terminal independently | exp-1117-003755-085426 Succeeded, creator i-fengyicheng, finish17:09:08Z Nov16 | PASS, native execution only |
| TP qualification | All original-input reconstruction checks pass | exp-1117-012121-014991: unsupported reduction group; execution_completed=false, passed=false | FAIL |
| Expert qualification | Fixed input-only reduction reproduces native output | exp-1117-012120-994876: step0 ordinal0 FP32 SUM group[0,1,2,3], shape[81999360], output mismatch | FAIL |
| CPU live platform state | Resolve stale Running handoff | Both Stopped with reason RJobFailed; saved containers exit1/restart0 | PASS for status recovery |
| Detailed failure collector | Retrieve exact replica and full query coverage | Both collectors exit1 at replica HTTP404 before event/audit collection | INCOMPLETE |
| Branch consolidation | All deliverables in final branch | Several branches have unique commits; no merge performed | TODO |

TP finish time: 2026-11-16T17:46:59Z; expert finish time17:44:40Z. Both live creators are i-fengyicheng. Saved launcher receipts recorded Failed before later Stopped status; preserve both observations. Launcher logs end with job-failed RuntimeError followed by cleanup Stop. Application failure messages come from local qualification outputs, not an inferred platform cause. Stop requester/reason/request time beyond these observations remain UNKNOWN; full historical event/audit RCA is incomplete because live replica lookup returned404.

Each qualification output retains eight initial states,960 pipeline comparisons,120 MoE rank-step records. TP retains65880 parallel checks and51 reduction records; expert34560 parallel checks andone failed reduction. These partial counts do not qualify the complete case. Cloud/local result SHA comparison and current source-freeze release are still pending; original large local JSONs and modified receipts were preserved and not staged.

## Retained progress and limits

- Old Qwen: existing plan records both cases, each360 exact native/fake state-steps. This is state qualification, not timing acceptance.
- Corrected old Dense default simulation:30 samples, aggregate relative error1.376305180%, worst7.728178859%, within10%. This is a scoped historical result, not migrated/full-matrix acceptance.
- Dense rank3 same-CMD activity:120 phase comparisons, maximum1.081969449%; raw coarse timing still has73 failures above5%. Formal compute remains false.
- Target Dense rank0:15 steps,255 exact step-field comparisons,60 pipeline receives; other ranks and formal timing remain incomplete.
- Target Qwen native: two cases each8 ranks x15 steps,240 total rank-steps. Native completion does not qualify fake state or timing.
- P6B overlap/full-model fake regressions, P6A full-model real accuracy, P7 final skill/archive and final branch consolidation remain pending.

No numerical acceptance thresholds changed. This checkpoint does not establish that there are no other live jobs across all historical receipts.
