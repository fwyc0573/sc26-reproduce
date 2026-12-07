# 10: Legacy gradient-overlap simulation on core_v0.20.0 (M2)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | CPU qualification completed120rank-steps and released1858unchangedsourcepins; strict replay requires the existing case-specific CPU readiness report. |
| 2026-12-07 | Actual Qwen overlap native acquisition completed120rank-steps, verified cloud/local business identity and terminal/source release; CPU qualification started, criteria remain open. |
| 2026-12-07 | Recorded the verified residual CMD guard and new exact native plan preparation; formal acceptance remains open. |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Run dense_overlap and expert_replicas_overlap end to end on the same pinned CP-disabled target, retaining native gradient bucket layout and simulator overlap scheduling.

**Blocked by:** None (can start immediately for disjoint implementation and CPU preparation). Formal GPU measurement requires Ticket09 shared source candidate milestone, not Ticket09 numerical completion.

**Status:** in-progress

- [ ] Capture and qualify each case's own native bucket layout, ordering, operands and source/runtime identity; complete exact fifteen-step strict replay on every rank.
- [ ] Use allocation-v1 per-unit execution across every rank and repetition without cleanpolicy truncation. Define residual policies from observed native evidence when needed; refuse missing evidence instead of inventing costs or bounds.
- [ ] Verify simulator scheduling against native backward triggers, bucket launches, completion and consumer dependencies; retain a focused regression for the supported overlap behavior.
- [ ] Every case, rank and repetition has complete, untrimmed 5-warmup/10-measured/3-repetition evidence. Judge compute total and forward/backward/optimizer at <=5% relative error and simulated step at <=10%; all cells must pass except the separately stated existing D1 gate allowance. Retain predicted/actual values, absolute/relative errors and failures; zero actual values have undefined relative error. A D1-admitted FAIL is never a numerical PASS.
- [ ] Bind formal observations to Ticket09 shared source candidate and record any later source drift; preserve failed cells and apply only the already accepted D1 gate disposition. Own case-specific residual JSON; Ticket09 owns the shared file-policy interface.

Initial edits must be disjoint from Tickets09 and11. Resource scheduling stays within the aggregate eight-H800 ceiling; a quota conflict does not create a ticket dependency.


Current implementation checkpoint: the minimal native Dense residual CMD-coordinate guard is adopted with23new regression nodes passing; full file46PASS/20historical-policy failures, identical failing node set to baseline. The exact production source equals the historical120/120measured-row candidate; counts and ordered matching are unchanged. accepted_policy=false and formal_timing_fidelity=false remain explicit. This does not close native-policy or numerical criteria. Qwen overlap current1 argument qualification remains1661/1661source-matched; the new current-source native plan uses1848pins and explicitly declares both actual SDK mounts before exact budget sealing. The actual8-H800native owner exp-1207-152429-354250 completed120rank-steps,960pipeline operands,2536reductions and420bucket collectives, Succeeded/exit0/restart0 with1848source pins unchanged and successful release. Cloud/local/verifierbusiness hashes match. The real0GPUqualification plan is sealed against these exact outputs and its original executor launcher73767created exp-1207-153626-203347, confirmed Running/restart0 on a CPU node with0GPU/16CPU and the current local NFS; CPU result, strict replay, scheduling and formal numerical acceptance remain pending. The earlier stale scratch proposal is not reused.


The same Qwen overlap CPU owner exp-1207-153626-203347 subsequently Succeeded/exit0/restart0; launcher73767 returned0 and1858source pins released unchanged. It qualified all120rank-steps,960pipeline operands and1866input-only reductions. This advances the input qualification portion of criterion1 only; all-rank strict replay and formal numerical acceptance remain open. The existing operational planner refused a missing case-specific CPU replay readiness report before allocation; the existing CPU readiness mechanism is running with fresh output paths.
