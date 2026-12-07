# 11: Full-size fake captures consumed by the offline simulator (M3)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Closed all criteria after four fresh GPU captures, actual simulator consumption and independent raw-artifact review. |
| 2026-12-07 | Verified simulator code milestone and reachable source closure; fresh full-size acceptance remains open. |
| 2026-12-07 | Published the reviewed two-phase migration slice; historical evidence is not promoted. |

**What to build:** Consume gpt175b and qwen3_a30b one-GPU fake stage captures through the actual offline simulator and report exactly what the stage replication establishes.

**Blocked by:** None (can start immediately).

**Status:** done

- [x] Preserve ddp_grad_comm backward-trigger identity when selecting/remapping microbatches and choose the simulator overlap mode required by the captured trace.
- [x] Run the actual simulator on representative stage0 and last-stage multi-microbatch traces and both full-size profiles; report complete logical-rank consumption, no pending work, input hashes and simulator source identity.
- [x] The submission source manifest includes actual reachable simulator/capture dependencies; dynamic imports are included and unrelated files are not blanket blockers.
- [x] Keep sole initial ownership of the offline simulator entry and full-profile worker files. Pass the actual admitted microbatch count and overlap configuration; provide the verified shared simulator code milestone to Ticket09 before formal measurements.
- [x] Every result carries scope=single_gpu_fake_capture_stage_replicated_offline_sim_smoke and formal_timing_fidelity=false. Never claim distributed full-size fidelity from this result.
- [x] Recorded captures retain their original capture source identity. Disclose current simulator/capture mismatch and its compatibility limits; obtain fresh captures if a relevant capture change invalidates reuse.

The existing in-progress B.4 changes belong to this slice and must be inspected and verified before completion.

Verified code milestone: actual current-schema stage0/last-stage replay, no-pipelining consumption and finalize bucket waits pass the lead215-test integration and independent160-test review. See the same-date offline smoke report and review. This milestone is available to Ticket09; it does not wait for whole-ticket full-size completion. All four historical full-size inputs remain refused for missing metadata/semantics. Four fresh captures now satisfy the remaining criteria: GPT175B source ranks0/896 and Qwen3-A30B source ranks0/224; each actual two-replica simulator completes all48/32 microbatches with no pending work. Each receipt48/48 and simulator29/29 source pins match. Independent raw-artifact review reports no P1/P2 findings. Evidence: test_report_2026-12-07_ticket11_fresh_gpu.md, review_2026-12-07_ticket11_fresh_gpu.md and the four target_full_profile_fake_result_20261207m3_*.json records. This closes functional Ticket11 only; formal timing/numerical acceptance, Ticket09/10 and MG remain open.
