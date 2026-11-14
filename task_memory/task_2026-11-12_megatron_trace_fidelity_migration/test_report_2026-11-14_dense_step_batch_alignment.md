# Dense complete-step batch alignment

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Removed redundant local simulation copies after retaining selected original/rebased reports and the first complete failure sample. |
| 2026-11-14 | Diagnosed per-step counter mismatch, corrected input preparation and verified20 complete simulations against80 rank-step source records. |

## Outcome and scope

The complete-step input preparer now rebases each operation's capture batch counter to the single-step schedule's zero-based IDs. Durations, command UIDs, timestamps, nested communication records and every non-ID field remain unchanged. The input manifest retains the original per-operation offsets. This fixes the diagnostic simulation input mapping; it does not change the CMD timer, runtime GPU capture, simulator core, communication backend or acceptance threshold.

Two completed corrected Dense repetitions supply20 CMD-only steps, all four ranks and every measured ordinal5–14. After alignment,1040 get_batch/forward/backward/optimizer durations match the actual simulator operations exactly. All80 complete rank compute totals agree with the input sums within the existing loss-suboperation timestamp subtraction precision: maximum absolute difference0.000004730225ms, maximum relative difference0.000002140180%. No compute duration is scaled or trimmed. The two-repetition step comparison is337.442500ms predicted versus303.520224057ms native, absolute33.922275943ms and relative11.176281926%. This diagnostic exceeds10%; three-repetition formal acceptance remains incomplete.

## Observed failure and cause

The initial20 simulations used the unchanged original output-shapes checkout. Every rank had4F/4B/1optimizer and drained queues, but those checks did not establish input-duration preservation. On rank2/repetition0/sample8, the raw backward durations are23.51/71.78/89.55/19.77ms at capture batch IDs12/13/14/15. The actual simulator output used19.77ms four times at schedule IDs0/1/2/3.

`process_mg_profile_files` in `megatron-sim-engine/src/core/simu_engine.py` retains the correct durations under `_by_batch_id`, while also keeping the last value under the operation name. `get_batch_specific_profile_op_data` uses that last same-name entry when the requested schedule batch is absent. The existing complete-step preparer copied run-wide capture counters unchanged into a schedule that restarts at0. Backward overlays could retain command identity while duration lookup still used the different schedule ID. This explains the specific replacement; it does not establish that all uses of the simulator's representative-profile fallback are incorrect.

The fix belongs in `tests/integration/megatron_fidelity/prepare_old_dense_simulation.py`: `rebase_step_trace` aligns the counters for each selected complete step, rejects duplicate/missing IDs, and retains `source_batch_offsets`. Both event modes and the existing same-capture active projection use the aligned records. No core schema/interface changes were required. Raw source captures and the initial simulation output remain intact. The original analysis owner87199 still reads the original checkout; its forthcoming90 baseline outputs must not be accepted without this alignment/integrity check. Repeat the formal preparation/comparison using the corrected branch after the original reader finishes.

## Commands and environment

Source capture: existing job `exp-1113-233310-179776`, pinned company Megatron image, native-matched strict work. Repetitions0/1 were already qualified by `dense_completed_repetition0_1114h.json` and `dense_completed_repetition1_1114h.json`. The eight CMD-only `samples.json` source hashes were checked against those records during read-only recovery. No GPU was allocated, no capture/export was repeated, and no completion flag was changed.

Exact recovery: `python3 /data/ycfeng/tmp/megatron-dense-event-recover-1114k.py`, local Python3.10.6. It sends the retained exact-file query to authenticated `ssh shai-ycfeng` using `timeout 60s systemd-run --user --scope -p MemoryMax=30G python3 -`; remote Python3.12.3. Cloud inputs stay within `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/dense_formal_controls_1113al/`. Only selected small trace records were returned.

Original diagnostic execution: `SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR=/data/ycfeng/tmp prlimit --as=32212254720 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -u /data/ycfeng/tmp/megatron-dense-event-compare-1114k.py`. An initial local systemd scope attempt failed before Python with `Failed to connect to bus: No such file or directory`; its log is retained in the original directory. The successful command uses a30GiB virtual-address limit. Simulator Python3.12.13; analytical backend, overlap off, world/local4, PP2/TP1/EP1, four microbatches. Actual subprocess argv and timelines are referenced by the selected JSON.

Corrected input preparation: `python3 /data/ycfeng/tmp/megatron-dense-event-rebase-1114l.py`. It reuses the production preparation function against the same retained80 rank-step inputs and independently compares all1360 records after parsing: every field except batch_id remains equal. Corrected execution uses the same environment and command as above with `/data/ycfeng/tmp/megatron-dense-event-compare-1114l.py`, selecting the isolated corrected branch. Original execution05:13:00–05:13:05UTC, corrected05:18:30–05:18:36UTC on November14,2026.

Regression command: `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/performance/test_dense_step_preparation.py tests/unit_tests/performance/test_dense_step_comparison.py tests/unit_tests/performance/test_active_compute_trace.py`:21PASS in1.46s. The new regression uses the real profile parser and schedule expansion with different per-microbatch timings, capture offsets0/12 and an independent optimizer counter. Duplicate/missing microbatches are rejected. Python3.9 grammar and `git diff --check`:PASS.

Independent actual-output check: `python3 /data/ycfeng/tmp/megatron-dense-step-integrity-check-1114l.py`, Python3.10.6. It recomputes each native maximum from all four original rank wall times, each simulator finish-minus-start value, all20 absolute/relative errors and both run medians. It compares1040 operation durations and80 complete compute sums to the raw captured records. This check passes; it does not turn the timing disagreement into a pass.

## Observed step comparisons

Each row uses the median of complete steps within a repetition. The combined row is the median of the two run medians. Values are milliseconds; all samples remain retained.

| Input | Repetition | Predicted | Native | Absolute error | Relative error |
| --- | --- | ---: | ---: | ---: | ---: |
| Original, ID mismatch | 0 | 337.925000 | 302.472951 | 35.452049 | 11.720734% |
| Original, ID mismatch | 1 | 318.585000 | 304.567497 | 14.017503 | 4.602429% |
| Original, ID mismatch | Combined | 328.255000 | 303.520224 | 24.734776 | 8.149301% |
| Corrected IDs | 0 | 347.655000 | 302.472951 | 45.182049 | 14.937550% |
| Corrected IDs | 1 | 327.230000 | 304.567497 | 22.662503 | 7.440880% |
| Corrected IDs | Combined | 337.442500 | 303.520224 | 33.922276 | 11.176282% |

Original rows are unqualified predictions because they do not preserve the measured op durations. Corrected repetition0 ranges337.69–467.15ms; repetition1 ranges323.69–339.41ms. Native ranges299.010344–305.556156ms and297.453482–309.120607ms, respectively. The rank2/repetition0/sample8 backward total is now the actual204.61ms. That complete step predicts467.15ms versus native299.451984ms, absolute167.698016ms and relative56.001638%. The native/fake samples are separate runs with matched step identity. The original cause of the unusually long CMD-only backward remains UNKNOWN; rebasing exposes it without attributing it to CPU or GPU behavior.

## Evidence and remaining work

Selected evidence: `dense_completed_event_simulation_original_1114k.json`, `dense_completed_event_simulation_rebased_1114l.json`, `dense_step_batch_alignment_1114l.json`, `dense_step_input_integrity_1114l.json`. Cleanup1115ja removes superseded recovered copies and nineteen later timelines per version; the first complete failure sample inputs/timeline/log, exact query source and selected original/rebased reports remain under `/data/ycfeng/tmp/megatron-dense-event-simulation-1114k/` and `...1114l/`; their source captures remain in the personal cloud directory above.

Complete-input alignment:PASS. Complete-step duration preservation:PASS with the explicitly measured pre-existing split precision. Two-repetition raw-step numerical diagnostic:above10%. Formal three-repetition compute, observer and simulator acceptance:pending. Rebase the full event/active matrix before using the90 comparisons for acceptance. Preserve the source freezes and all existing owners; do not merge code into the original Dense worktree until its capture and analysis readers end. TP2 state, default/overlap, fixed-target migration, B/A and final skills remain unfinished.
