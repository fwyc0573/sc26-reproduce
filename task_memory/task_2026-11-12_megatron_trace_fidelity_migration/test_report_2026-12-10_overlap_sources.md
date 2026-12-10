# Ticket 10: distinguish the source of GPU work outside timed commands

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Verify separate native and replay policies on all retained repetitions and both replay profile modes; preserve the numeric failures. |

**Result.** The default Expert overlap analysis can now assign every activity outside a timed command in the three original native profiles and both original replay profile modes. These are source/row attribution results. They do not charge any of this work to forward, backward, optimizer or total compute. The original comparison still exceeds 5% in three of 32 rank/phase-or-total medians; the rank 2/6 backward error persists even after accounting for all native outside time. No formal workload unit is published by this check.

| Profiles (ten measured steps per rank) | Qualified | Outside activities | Scalar activities | Other activities |
| --- | ---: | ---: | ---: | ---: |
| Native distributed, three Nsight exports, eight ranks | 240/240 | 13,560 | 3,120 | 10,440 |
| Eight independent replay originals, `on_nvtx` | 80/80 | 4,520 | 1,040 | 3,480 |
| Same eight replay jobs, held-out `nvtx` mode | 80/80 | 4,520 | 1,040 | 3,480 |

**Why it failed before.** Rank 4, ordinal 5 demonstrates the ambiguity: CUPTI memcpy rows 8816 and 8820/8821 all read four bytes D→H under `aten::item`, between two `all_reduce` commands. Row 8816 follows the MIN reduction of the optimizer update flag; 8820 and 8821 follow the MAX of the gradient norm. In the original `on_nvtx` captures there are 40 such update reads and 80 such norm reads on the last stage. The first pipeline stage instead ends directly after its norm reads. Filling a group from counts or device shapes alone cannot distinguish these. Two norm reads at the same source are intentionally one group.

**Decision and scope.** AGY reviewed the mechanism in read-only mode (Gemini 4 Carbon Medium, timeout 1,800 s, exit 0). We reproduced its collision from the original SQLite rows and accepted its recommendation to use the surrounding commands on the same thread and separate the sources of native and replay. We used the observed complete schedule from the final `dp_allreduce`, not a global index or a literal CMD UID. This excludes inserted, removed, tied or crossing commands; each scalar must match the ordered ATen stack, containment and the recorded physical copy direction/width or fill dtype. The framework's existing source/count selectors handle the other activities. The opt-in reader checks provenance only on measured windows. The installed [native](target_qwen_expert_replicas_overlap_native_residual_policy_20261210.json) and [replay](target_qwen_expert_replicas_overlap_fake_residual_policy_20261210.json) policies bind separate executed sources. No other case gained an allowance. Swapping two observationally identical scalar reads while preserving every recorded field cannot be detected from trace identity: role here means the location in the source-bound execution, not independent recovery of a device pointer or a tensor value from a memcpy. The broadcast sentinel initial value is source-derived; it was not read from a captured broadcast payload.

**Actual checks.** Native: `explain_case` examined 5,231,376 device activities in the measured step projections; the 13,560 outside rows agreed with independent original CUPTI identities and correlations. Replay: fresh source/row checks on each mode; the held-out mode agreed for every row, despite zero shared adjacent CMD UID pairs across its 4,520 corresponding rows in the other mode. `require_policy_capture` accepted all eight original fake owners and the independent native owner through the installed defaults; both wrong-kind substitutions were refused. The registered policies differ from their verified candidates only in the evidence text pointing here. Native SHA `a11f036eb29237955bf9093312aaddd2e459c9e115474717241af9571e389d67`; replay SHA `489adda1656d0e3e2fa1d7e0d5607586c5008b0941d43689644e8487d4a5adb7`. The rank-4 real `on_nvtx` capture produced byte-for-value identical compute, communication, replay I/O, host and per-operation duration summaries on all ten measured steps with the reader off and on. Absolute delta = 0; relative error undefined for zero-valued baseline quantities. This is a bookkeeping retest; the earlier [backward RCA](test_report_2026-12-10_backward_overlap.md) and [full E2E](test_report_2026-12-10_colocated_e2e.md) are separate.

**Commands and environment.** `kun-workspace-vgen2`, Python 3.12.13 at `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (`PY`), SQLite 3.50.4 for native. `D=/data/ycfeng/tmp/t10-r4-probe-dec10`. Input identities, full per-ordinal rows, commands, 30-minute reviewer prompt and output are in the [352-file evidence archive](phase_m_expert_overlap_20261210_sources.tar.gz) (plus SHA index). Reuse the profile exports bound to their original receipts. Do not regenerate source bindings to accept a changed capture.

```sh
for r in 0 1 2 3 4 5 6 7; do
  systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/paired-policy/applied/verify.py" "$r" || exit 1
done
(cd "$D/paired-policy/heldout" && bash run_matcher.sh 0 1 2 3 4 5 6 7 && "$PY" -B compare.py)
for rep in 0 1 2; do
  systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/native-policy/verify.py" "$rep" || exit 1
done
"$PY" -B "$D/native-policy/summarize.py"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/paired-policy/applied/clock.py"
"$PY" -B -m pytest -q tests/unit_tests/profiler/test_expert_overlap_scalars.py tests/unit_tests/profiler/test_target_dense_q6_launcher.py
```

Eight regression cases use the original rank-4 command tail. The original passes; an extra or missing reduction, crossing commands, wrong issuer thread, wrong device width, crossing ATen ancestry and an extra `.item()` are rejected. With existing Q6 launcher tests: **33 passed**. Adding `test_target_dense_residuals.py`: **79 passed, 20 failed**. With the same two pre-existing suites and `target_dense_residuals.py` from `9979f98`: **71 passed, the same 20 failed** (identical test IDs). Each rejects an old Dense/non-overlap policy whose saved `trace-fidelity-target-reductions/.../core020_capture.py` hash no longer matches. No historic pin was changed. [Allocation estimate and limits](test_report_2026-12-10_expert_overlap_formal_estimate.md) · [sealed estimate evidence](phase_m_expert_overlap_20261210_estimate.tar.gz).
