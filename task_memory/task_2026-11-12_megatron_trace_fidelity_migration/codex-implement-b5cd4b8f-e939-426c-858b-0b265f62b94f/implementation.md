The CPU and on-disk investigation is complete. **Exclusion passes for every exchange in the four-rank CPU schedule and every observed H800 pilot exchange. Formal H800 containment remains unverified:** the released formal runs recorded native operands and checked strict replay, but did not retain timed CMD event pairs for ranks 0–3, steps 5–14.

The [durable report](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_cp2_io_outside_timed.md) publishes the interval endpoints, their clock domains, the commands and helper bodies, and the limits of each observation. I checked all four published tables against the run outputs.

| Acceptance item | Result | Evidence |
|---|---|---|
| Coverage | **PASS on CPU** | Four ranks × 15 steps × 192 exchanges: 11,520 qualified BF16 reads, stages and destination restores. The tests also cover strict local-send checking, native send and receive snapshots, both endpoint orders, forward KV, backward KV and backward dKV. |
| Containment | **PASS on CPU and observed H800 slots; NOT ESTABLISHED on formal H800** | The 20 CPU warmup rank-steps had no timed CMD. Across the 40 measured rank-steps, all 7,680 copies occurred between their CMD exclusion clock reads. The retained segments reproduced all 320 reported CMD durations. Eight archived H800 pilot slots supplied 1,536 bounded CP copies and 48 other cuts across 64 parents, on ranks 0 and 3 at step 1. |
| Non-vacuity | **PASS** | The CPU tests checked the restored bytes. The formal native receipt accounted for 24,159,191,040 CP bytes and 169.102 summed rank-seconds writing them. An independent archived diagnostic identified 384 actual 2 MiB device-to-device transfers. No clocks from different runs were combined. |
| Failing control | **PASS** | Moving the final rank-3 dKV copy past the range exit preserved the destination digest but produced `rank 3 step 14 backward mb 0 inv 0 round 1: ['clock', 'clock', 'copy begin', 'copy end']`. The regression expects that refusal; the unprotected invocation exited 1 with exactly one failed test. |
| Existing suites | **PASS** | Expected and observed: **8 / 15 / 49 / 406**, unchanged. The new suite added **13 passing cases**, for **491 passing cases** across the five groups. |

One pilot example shows what is excluded: rank 0's first forward CMD kept `[0,3.808864)` ms, excluded `[3.808864,4.006048)` ms, and resumed timing until `9.236448` ms. The independent producer-stream markers bounded the copy at `[3.895392,3.989312]` ms, inside that cut. Its preload was ready `9.607488` ms before CMD entry.

**Finding about the brief:** only the in-place CP restore needs an active `replay_io_range`. Qualified file loads and staging finish before the captured step starts. Native recording runs in a separate timing-off audit. No missing exclusion was found. The formal native receipt has per-step writer totals, not individual write timestamps; the report therefore shows the individual native writes measured on CPU separately. No producer, timing mechanism, admission rule, manifest, protocol or budget changed.

**Changes in the consolidation worktree:**

- [test_context_operand_refusals.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_operand_refusals.py:82) exposes the existing four-rank qualification while preserving its rank-zero fixture and eight cases.
- New [test_context_io_intervals.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_context_io_intervals.py:21) observes the actual CMD clock reads and tensor copies, checks operand identity and the timed complement, and includes the late-copy control.
- New [report_context_io_intervals.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/report_context_io_intervals.py:17) validates the existing formal writer and selective-pilot receipts and prints their intervals.
- The linked report is the only task-directory change. The worktree was clean at intake, at `4250029` rather than the stated `658e22f`; the intervening commit changed only the lead's assignment log. No Git mutation or sibling-tree write was made.

**Verification commands.** The report reproduces the shell helpers in full, including the pinned Python 3.12.13 interpreter, scratch working directory, `PYTHONPATH` and pytest isolation flags.

```bash
S=/data/ycfeng/tmp/codex-implement/b5cd4b8f-e939-426c-858b-0b265f62b94f/tmp
bash "$S/check" refusals-final test_context_operand_refusals.py
bash "$S/check" exchanges test_context_exchanges.py
bash "$S/check" replay test_replay_costs.py test_work_audit_optimizer.py test_work_audit_moe_snapshot.py test_work_audit_tensor_identity.py test_context_attention_landmarks.py
bash "$S/check" matrix test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py
bash "$S/check" intervals-wiring -s test_context_io_intervals.py
bash "$S/check" red-wiring "$S/test_unprotected.py"  # expected exit 1
bash "$S/runpy" "$S/archive.py" > "$S/archive-wiring.log" 2>&1
bash "$S/pilot-read" recording > "$S/formal.md"
bash "$S/pilot-read" present  # expected refusal: changed instrument source
bash "$S/pilot-read" > "$S/pilot-final.md"
```

The historical pilot passed with its original instrument bytes mounted read-only at their frozen absolute paths; the unmodified reader refused the present-day bytes as expected. No path or hash check was bypassed. The supplementary pipeline/reduction CPU probe also passed for both stages. No GPU run was performed.

**Review decision:** inspect `check_copy`, the late-copy control, and `parent_intervals`; the report's appendices C and D let a reviewer reconstruct the timed segments from each parent and its cuts. If formal device containment is required to close ticket 03, keep the criterion open. The missing evidence is a formal-manifest-bound timed capture with each parent's start/stop, ordered cuts, and within-cut copy bounds for all four ranks and ten measured steps. A strict replay or a summed CMD duration cannot recover those endpoints.
