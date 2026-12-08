# 09: Legacy non-overlap simulation on core_v0.20.0 (M1)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Verified the final isolated Dense qualification and documented the formal owner-binding refusal. |
| 2026-12-08 | Recorded actual released fresh Dense native inputs and the isolated frozen-plan CPU continuation; formal criteria remain open. |
| 2026-12-07 | Replaced stale missing-os status with actual Dense failure, verified CPU flags refusal and fresh-input recovery prerequisites; criteria unchanged. |
| 2026-12-07 | Published independently verified shared CODE candidate atc8738a4; retained Ticket10producer defect, formal inputs/bounds/numerical gates as open. |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Run dense, expert_replicas and tensor_parallel from capture through qualified exact replay, matched native/fake execution and simulator comparison with context parallelism disabled on core_v0.20.0 at 685fb8bd970185e9ac3283fe32a5d6667bf4b268.

**Blocked by:** None (can start immediately).

**Status:** in-progress

- [ ] Establish the current-source runtime/capture identity and qualified DP/EP/PP/TP operands for all three cases; fifteen-step strict replay executes the five warmup steps and validates all ranks.
- [ ] Own the shared allocation-v1 case routing for all five Phase M cases. Register evidence-backed operational/measured bounds, leave unknown cases closed, and require CP pilot receipts only for the long CP recording cases that consume them. Missing overlap residual evidence remains an explicit refusal.
- [ ] Repair the orphan optimizer command identity without dropping its work; record a hypothesis and measured before/after result for high-frequency collective instrumentation overhead. D1 allows at most two root-cause repair rounds.
- [ ] Bind fresh dense native-marker/current-source prerequisites instead of mandatory historical captures. Enforce admission_capture_is_current is True; verify explicit native residual-policy file binding through analysis and its source manifest so Ticket10 can own policy JSON without editing the shared registry.
- [x] Publish a shared source candidate milestone for formal Phase M measurement after shared routing, D1 repairs, the residual-policy/native-marker interface and the verified Ticket11 simulator code milestone pass focused verification. This is not a dependency on Ticket11 full-size smoke completion; later shared changes invalidate affected measurements.
- [ ] Every case, rank and repetition has complete, untrimmed 5-warmup/10-measured/3-repetition evidence. Judge compute total and forward/backward/optimizer at <=5% relative error and simulated step at <=10%; all cells must pass except the separately stated existing D1 gate allowance. Retain predicted/actual values, absolute/relative errors and failures; zero actual values have undefined relative error. A D1-admitted FAIL is never a numerical PASS.
- [ ] Keep Qwen Q6 historical FAIL and the existing D1 distinction between numerical verdict and gate admission. No-wait stage1/stage0 ov<1ms compute must meet 5%; only the already accepted stage0 peer-wait failure can be retained with same-run no-wait and physical-boundary attribution. All other unresolved failures block MG.

CPU implementation is an intermediate milestone. Historical dense timing PASS does not establish current-source completion. Shared routing is owned here; Ticket10 owns its native overlap evidence and scheduling, not duplicate routing edits.


Shared CODE candidate publication: `c8738a4296be5d992ffdc2c4637fa18fb03157aa`, adopted after `review_2026-12-07_phase_m_source_candidate.md` verified19/19changed component hashes and supporting capture/simulator evidence. This is criterion5only; the ticket remainsin-progress. Ticket10's former missing-os-import producer defect was fixed and its three CLI branches verified at aedc45f. The later actual Dense rank0 preparation failed before training on missing native dataloader flags; CPU preflight now refuses those old inputs, with24/24stable-source regressions. Fresh native capture, real qualification and same-input planner/child binding remain open. Native executor mount consistency is independently reviewed separately; no unchanged-input Dense retry is allowed. Neither this milestone nor candidate source identity supplies formal input qualification,bounds,numerical acceptance,wholeB.4completion orMG.


### Current Dense CPU continuation, 2026-12-08

In isolated `trace-fidelity-dense-inputs` at032ce96, the supplied `20261207flags1` native release retains saved owner `exp-1207-155550-430928`, Succeeded/exit0/released,1848/1848current source pins and native verification passed. The user-supplied earlier API404 remains a separate absence observation. At 02:32:57 UTC a new exact personal API read returned HTTP200, the same original UID and Succeeded phase; original release files are unchanged. The unchanged qualification plan has1855/1855current pins; actual cloud business/rank digests, four dataloader flag records `[1,1,1]` and all60rank-steps pass local metadata preflight. CPU argument preparation has1661/1661current pins. This closes the fresh native-input prerequisite only. The0GPU/16CPU/64GB qualification, source release, strict replay, timing matrices and numerical gates remain open. The same-input source candidate032ce96 is preserved; this continuation edits evidence/docs only.

### Dense original CPU qualification and release

The original Dense CPU owner `exp-1208-103851-948846` finished at 03:20:21 UTC with container exit 0, zero restarts and a released, unchanged 1,855-file plan. The worker and local/cloud reports agree on SHA-256 `b31047db79aff50b1759b5b4a9ad5dbbca7f89e8466dc6fe6e6144378b2ef30f`. All four native initialization states, 60 rank-steps, 240 pipeline operands and 572 reductions (814 distinct native participant ordinals) passed. No worker was resubmitted.

The original host receipt did not store `qualification_sha256` for this ordinary Dense case. The worker did. The isolated checkpoint proves CPU operand qualification and original source release. The consolidation shared release check on these exact bytes refuses with `dense: historical qualification report is not bound to its release owner`. Preserve both original records; no formal rank, timing result or MG admission follows.
