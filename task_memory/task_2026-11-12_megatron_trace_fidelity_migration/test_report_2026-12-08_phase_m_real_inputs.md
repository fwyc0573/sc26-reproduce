# Phase M actual-input validation — 2026-12-08

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Added independent AGY decision, all-parent inventory, Dense original result and Qwen-overlap rank1 refusal. |
| 2026-12-08 | Recorded actual retained overlap replay and real Expert/TP preparation refusals; no formal PASS. |

## Environment and exact execution

Delivery checkout: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation, HEAD22e47310ffa6643c5cefa3f727150b9cd7a6c32e. Python: /data/ycfeng/envs/megatron-core020-cu130/bin/python,3.12.13. CPU analytical backend H800_SXM, CUDA_VISIBLE_DEVICES empty; no GPU allocation. Existing CP drafts remain dirty and excluded from publication.

Eight exact files were copied with rsync --files-from from shai-ycfeng:/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_timing_20261121b3formal6/ into /data/ycfeng/tmp/ticket10-formal6-on-rep0/. Relative inputs are rank{r}/repetition0_rank{r}_on/samples/{business.json,rank{r}.txt}, r0..3. Copy bytes6,474,846. Personal SSH identity i-fengyicheng was checked first; only selected existing artifacts were read. Original plan and per-rank command reports remain in trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration. Original plan SHA is efac48322118959cf775bb5f25ff6399aa1d31cde91b71e68cb62acb01ec3f7b.

Exact driver command:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/ticket10-formal6-on-rep0/run_sample.py
```

The driver verifies each retained business against its original command record digest, calls timing.validate_capture with the original plan command (including the historical optimizer count), groups buckets by iter and other commands by their own batch counters exactly as capture_samples, checks exact sample business commands, and calls analysis.simulate_sample("historical_event_on",0,5,lines_by_rank,None,output,case="dense_overlap"). The driver preserves the exception in JSON and exits0; the actual simulator subprocess exit1 is the test verdict. The exact engine command appears in the original failure log/traceback path; source digests are recorded in the result JSON.

## Observed results

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Original plan/business bindings | Original plan and four command hashes match | 1/1 plan and4/4business hashes match | PASS |
| Full raw capture contract | Four complete15-step captures,10measured; exact commands/bucket layout | Four validate_capture calls pass; bucket counts [65,65,1,1] | PASS |
| Actual ordinal5 scheduler | Every original bucket UID emitted once, dependencies complete | Simulator exit1: rank2 dp_allreduce_iter5_buffer0_bucket0 negative launch offset -60788.83ms | FAIL |
| Actual Expert rank1 strict prepare | Evidence-bound plan or explicit refusal before allocation | Qwen native prerequisite is not successfully released | REFUSED |
| Actual TP rank1 strict prepare | Evidence-bound plan or explicit refusal before allocation | Same earliest native prerequisite refusal | REFUSED |

Result: validation_2026-12-08_phase_m/overlap_retained_ordinal5_result.json. Original simulator log: validation_2026-12-08_phase_m/overlap_retained_ordinal5_failure.log. Hilbert's complete two-case traceback/source-binding audit remains /data/ycfeng/tmp/phase-m-diagnostic-schema-20261208-e1_74hm2/actual_prepare_audit.json. The audit did not mutate records or create plans.

## Diagnosis and limits

Observed rank2 UID cmd-13e948a93a43 binds the bucket to its actual enclosing dp_allreduce. Host trigger6007170221.60ms, launch6007170221.88ms, return6007227646.44ms; parent CMD end6007231016.96ms and duration6.25ms. Current engine computes launch-(end-duration)=-60788.83ms. The leading hypothesis is a mismatch between host timestamps and replay-excluded duration; independent producer review remains pending. The0.28ms launch-trigger difference is a bucket-group-entry offset, not proven elapsed time from the CMD start, so it must not be substituted as a repair.

Actual Expert/TP native inventories match1652/1652 target hashes per case. Fresh qualification reports match4/4 provenance pins. Their historical native records lack new release fields; their lightweight qualifier report schema never owned target inventory. Fresh qualification wrapper FAIL and content-only dispositions remain intact. Current shared validation must distinguish execution-owner pins from report provenance; no old record may be edited to invent later fields.

No actual matched timing is supplied to this diagnostic. Predicted/actual step, absolute error and relative error are unavailable because simulation failed and actual_ms=None. This proves neither formal timing nor numerical acceptance. Formal accepted Phase M cells remain0,MGandPhaseCblocked.


Read-only diagnosis extension:1320/1320bucketUIDs resolve to the exact originaltriggeroperation, and1320/1320have a negative end-minus-duration offset across all40rank-steps. This rules out missing/wrongtriggeridentity for the inspected record set. Original cmd.py and core020_capture.py digests differ from the current source; see validation_2026-12-08_phase_m/overlap_retained_clock_uid_audit.json. No additional simulation was executed. Exact actual Expert/TP refusals were copied into validation_2026-12-08_phase_m/expert_tp_actual_prepare_refusals.json.

## Independent clock review and actual parent inventory

The lead ran `PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/dense-release-20261208.JtsjofE2/clock_parents.py` on the four exact retained traces. The expectation was one independently identifiable CUDA launch record per bucket if reconstruction were possible. Observed: ranks 0/1 each had 650 buckets and no sub-operations on their 10 parents; ranks 2/3 each had 10 buckets and 10 EP sub-operations. No DDP bucket UID appeared in its parent sub-operations (0/1,320). See `validation_2026-12-08_phase_m/overlap_retained_parent_subops.json` for source hashes and counts. All triggers resolve; offsets calculated from the original host times span −73,107.92 to −3,746.68 ms. No additional scheduler ordinal was run.

AGY (`gemini-4-carbon-medium`, exit 0) inspected `cmd.py`, `core020_capture.py`, `megatron_trace.py`, `simu_engine.py`, Dense/Qwen transport hooks, the original audit and Ticket 10 at `22e4731`. Its executed checks were file/status inspection; it did not rerun the jobs, simulator or tests. The lead separately checked `CMD._compute_elapsed_to`, `_emit_finished_gradient_buckets` and the analytical/host-profile paths. The CUDA prefix that excludes replay is absent from the old bucket records. The host interval between launch and return is observable, but it does not identify the CMD-relative compute prefix. No formal predictions or errors can be calculated from the refused samples.

**Decision proposed for new captures:** add one `compute_launch_offset_ms` to timed DDP bucket events. Record the marker on the parent compute stream immediately before transport and save the number of already-closed replay intervals; use the parent’s existing exit synchronization to read it. Preserve bucket-before-wait ordering for both backward-triggered and self-launched buckets, retain native host timestamp semantics, and allow untimed operand capture to remain untimed. Both analytical replay and metadata-only timing consumers must require a finite measured prefix within the parent interval. Retain the raw host-profile branch for actual events. Tests must exercise both trigger orders, replay before/after launch, untimed mode, UID/order parity between raw text and business records, and an explicit refusal for old timing records. No fallback from host timestamps, clipping or unrelated nested-range guards. Confirm the format before changing capture/consumer code. A future hardware probe should verify new field coverage before any full Dense/Qwen 5/10/3 matrix; its budget is separate from measuring CPU correctness.

## Native/qualification ownership

Dense original `20261207flags1` qualification (`2b62d68`): Succeeded, 16 CPU / 0 GPU, 1,855 original source hashes, 4 exact initialization states / 60 rank-steps / 240 pipeline operands / 572 reductions (814 participant ordinals). Local and cloud report SHA-256 `b31047db79aff50b1759b5b4a9ad5dbbca7f89e8466dc6fe6e6144378b2ef30f` agrees with the worker. AGY independently verified the local inventory. Original host lacks `qualification_sha256`; `require_qualification_release` refuses even at the original path. The old owner is complete. Its container ran 02:38:56–03:20:21 UTC (41m25s); this is a reference cost for an independent CPU qualification, not a bound or permission to repeat the old job.

Qwen `expert_replicas_overlap` rank1 strict: project `prepare_phase_m_allocation_measurement.prepare_plan` against the original qov3 prerequisite records rejects `historical qualification report is not bound to its release owner`. See `validation_2026-12-08_phase_m/qwen_overlap_rank1_release_refusal.json`. The original host released 1,858 pins but did not bind the output digest. No new allocation, output mutation or acceptance follows.
