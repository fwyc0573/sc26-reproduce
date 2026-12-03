# Next-step strategy review — long-context CP2

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded the AGY timeout, lead evidence checks and the user's acceptance of a CPU-only plan; execution remains unstarted. |

## Request and boundary

User request: “探讨分析下一步，达成一致后将你的下一步计划输出给我，清晰简洁思路明确”, explicitly invoking `agy-review`.

Published baseline: C `94a1c7aa485d6738df49cef7655c47cfd406fcbd`. The review concerns the next-step strategy for long-context CP2 e2e accuracy, not another review of accepted r20/r12/F031 code closures. All tracked files were clean at preflight. Ninety retained untracked files are outside the proposed-change scope (64 codex provenance, 15 cold1, 11 other intermediates); none may be modified or staged. Lead additions in this discussion are task records only.

Current decision remains no further A capture or transport-control preparation. Discussion does not approve source changes, a new measurement contract, a clock ceiling, formal data collection or spending. Ticket05 remains5/9, with Criteria2/6/7/9 open and `05 -> {06,07} -> 08 -> 04` unchanged.

## Tentative option submitted for critique

Use existing evidence for a bounded CPU-only measurement-method diagnosis before any new hardware request. Determine the simulator's required observables, what is already established, whether the wide clock bounds show an estimator defect or only an uninformative observation, and which required observations are missing. Name the actual remaining Criterion2 paths rather than bypassing a legitimate historical-source refusal. Stop with a concrete evidence-backed choice between a scoped method correction and a separately authorized new experiment. No invented bounds, full analyzer reruns or broad regression campaigns.

The historical warmed-host-issued control is an option to assess, not a new experiment being prepared. It addresses observed startup/readiness issues but is not a demonstrated fix for polling, directional support or B's clock uncertainty. A device gate changes measurement meaning and needs explicit agreement. A diagnostic-only prediction, if proposed, must remain separate from formal acceptance and must state its assumptions.

## Reviewer invocation

- Reviewer: separate AGY CLI process, requested model `gemini-4-carbon-high`, mode `plan`, `--print`, no effort override.
- CWD: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- Command script: `/data/ycfeng/tmp/agy_cp2_next_steps_20261203/run_review.sh`.
- Self-contained prompt: `/data/ycfeng/tmp/agy_cp2_next_steps_20261203/prompt.md`.
- Standard output/error and terminal status: `stdout.md`, `stderr.txt`, `exit.txt` in that scratch directory.
- One invocation, bounded to900 seconds; no automatic retry or model switch. The reviewer may inspect named task records and immediate code dependencies, but may not edit files, run tests/analyzers, access credentials/platform/cloud, delegate, or change Git state.

## Observed review outcome

**No independent review report was obtained.** The one invocation ran from2026-12-03T23:26:55+08:00 to23:41:59+08:00 and hit the lead's900-second timeout. The launcher retained exit124. `stdout.md` is0 bytes; `stderr.txt` is19 bytes and contains exactly `error: interrupted`. The reviewer and its observed child processes are absent afterward. There was no retry, second submission or model change.

This is an imposed execution-limit result, not evidence that the selected model is unsupported or the service is broken. The requested model is known from argv; the actual reviewer inspections, reasoning and findings are not observable from the empty output. The prompt's scope is a requested scope, not a claim that the reviewer inspected those paths. Do not label this `no_findings` or independently approved. Any later AGY attempt requires a new explicit user decision.

## Lead evidence checks and tentative conclusion

These are the lead's own inspections, not AGY findings:

- `tests/integration/megatron_fidelity/cp_p2p_protocol.py:280-317` expressly treats a wide held-out observation as insufficient independent precision validation and retains `held_slack`. `late_peer_profile.py:1473-1548` intersects RAW/API brackets, then adds that slack to the training envelope. Its conservatism is intentional; no demonstrated implementation defect was established by this inspection.
- `calibration_clock_bound_diagnosis_20261203cal02.json` records the worst endpoint's pre-expansion envelope[-12151,21287]ns, left held slack25515235ns, and mixed error25529564ns. The broad held marker is consistent with a long launch-to-device interval; the underlying scheduler cause remains unknown. This does not prove a25ms physical clock offset or a25ms e2e prediction error.
- `late_peer_rule.py:358-557` uses mixed-clock and isolation bounds for control matching, peer-delay/hold decisions and disturbance isolation. Device-only observations are reported separately and do not automatically establish those predicates. A tighter alternative method would need a mathematical and observational justification, not removal of a failing guard or a larger ceiling.
- `late_peer_native.py:165-253` shows the independent sampler retaining alternating training/held probes and observed marker coverage. No producer change or new control preparation was performed.
- The historical transport proposal's failure table documents separate RAW deadline/posting/poll/sham/reference failures. Complete-path initialization addresses a witnessed first-use mechanism, but cannot be claimed to fix all of them; B's clock result cannot replace A's measurement.
- Ticket05 Criterion2 includes still-conditional consumer paths. The accepted allocation registration and F031 integration must be distinguished from a genuinely missing formal observation or a correct historical-source refusal. Ticket07 requires all eight ranks and a separate formal operand/timing release; the short representative-rank results do not substitute for it.

Tentative discussion option: one bounded existing-evidence CPU diagnosis focused on the mathematical meaning and downstream use of B's bounds, plus an exact inventory of remaining input/consumer gaps. It must terminate with either a justified candidate method or a named missing observation. A may only be summarized from existing evidence; no control is prepared. Neither a formal CP2 accuracy claim nor a5%-width result may be invented. **User agreement:** after the timeout and its limitation were disclosed, the user chose “先确认 CPU 路线”. Finalize the existing-evidence CPU-only plan on that basis; do not claim independent review approval. The agreed plan is recorded in `plan.md`; the diagnosis itself, any code change, A control preparation, GPU work and another AGY invocation remain unstarted and unauthorized by this planning decision.

## Verification and limits

Exact invocation, environment, terminal evidence and protection checks are in `test_report_2026-12-03_next_step_review.md`. Three protected file hashes and both empty spending registries remain unchanged; tracked changes are task records only. No code tests, analyzers, new data acquisition, GPU operation, dependency change, commit or publication occurred.

## Bounded check-progress self-check

### 1. Planned work status

Discussion subtasks: PASS3 (scope/evidence inspection, protected-state checks, and user agreement/final plan), FAILED1 (independent AGY report), TODO0. Overall tickets remain PASS1 / BLOCKED4 / TODO3; Ticket05 remains5/9. This is completion accounting, not correctness or approval.

### 2. Drift detection

Window: this user-requested discussion after94a1c7a. Frontier: deciding the next bounded action on Ticket05 without reopening accepted closures.

| Pattern | Verdict | Evidence |
| --- | --- | --- |
| D1 Tooling polish | CLEAR | One requested review invocation; no test/harness extension. |
| D2 Retry loop | CLEAR | One timeout retained, no resubmission or model substitution. |
| D3 Side work | CLEAR | Inspections concern I004/I006 and remaining Criterion2 inputs; user expressly requested route analysis. |
| D4 Stalled frontier | CLEAR | User requires agreement before the next plan; no independent implementation assignment is active. |
| D5 Scope growth | CLEAR | No source, schema, threshold or registry change. |
| D6 Analysis sprawl | CLEAR | Bounded review ended; return the missing review and one decision to the user rather than continue investigating. |
| D7 Off-route | CLEAR | No additional capture/control preparation, GPU work or approval. |

S1/S2/S3/S4/S6: no new evidenced defect. **S5:** Ticket06's blocker description still listed formal allocation-v1 registration as remaining, contradicting accepted Criterion5. This descriptive clause is corrected without changing the05 dependency or any gate. No execution drift is attributed to it.

### 3. Route correction

Branch B: correct only the stale Ticket06 description; retain all agreed scope and criteria. Stop automatic AGY retry and further unrequested diagnosis. The user accepted the disclosed review limitation and chose CPU-only planning; return the concise agreed plan and stop. No source/control/GPU implementation follows from this review or planning agreement.

### 4. Three points requiring attention

1. Independent AGY review is unavailable; the lead's analysis is not a replacement review verdict.
2. Wide timing observations and real clock error are different; a proposed tighter method needs proof, not a guard deletion.
3. The A deferral and remaining formal gates stand; the CPU-only plan is agreed but execution has not been requested.
