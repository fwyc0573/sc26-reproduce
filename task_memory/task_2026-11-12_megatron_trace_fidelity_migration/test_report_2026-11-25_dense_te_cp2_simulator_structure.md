# Test report — simulator consumption of context-parallel exchanges, `dense_te_cp2` (structural)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First version: lead acceptance of commit `10f1431` (correction after review `d5510b05`). |

## What was being decided

Whether the simulator, on the route the formal comparison uses, consumes every record of a real
`dense_te_cp2` step and predicts each context-parallel transfer once, and whether a completed export
proves that nothing in the source trace was dropped. This is structure only. The attention compute
costs are placeholders (`remainder_ms 0.13`, `partial_ms 0.10`, `correction_ms 0.02` per pass), so
the step time below is not an accuracy result; ticket 03 owns the numerical comparison.

Passing conditions were fixed in the correction brief
(`codex/assignment_cp2_simulator_fix_1125.md`): the native sample completes on four ranks with 768
transfers priced once each and all source children accounted for; the reviewer's counterexamples are
rejected before any export; cases without context parallelism are unchanged; no new suite failures.

## Environment and inputs

| Item | Value |
| --- | --- |
| Worktree / commit | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, `10f1431`; comparison baseline `3714c11` |
| Interpreter | `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13, Torch 2.11.0+cu130) |
| Environment | `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONPATH=<worktree>/megatron-sim-engine:<worktree>`, `TMPDIR` under `/data/ycfeng/tmp/cp2-sim-accept-1125/` |
| Native sample | `/data/ycfeng/tmp/cp2-gpu-20261125/samples/rank{0..3}.{txt,json}` from job `exp-1125-180940-019259`; `rank0.txt` SHA-256 `b339478100fdba609464da608d2e48b8ed091e4cd4e3153dad7e53ef984e616b` |
| Lead scratch | `/data/ycfeng/tmp/cp2-sim-accept-1125/` (scripts, exports, logs) |
| Evidence file | `cp2_simulator_source_consumption_20261125.json` (implementer's results plus `lead_acceptance`) |

## Results

All commands below were run by the lead, except the three marked "host executor", which need
loopback networking and were run by Pi `cp2-sim-accept-1125` with logs in
`/data/ycfeng/tmp/cp2-sim-accept-1125/pi/`.

| Check | Command | Expected | Actual | Verdict |
| --- | --- | --- | --- | --- |
| Native replay completes | `python -B native_replay.py <worktree> <samples> <fresh dir>` | four ranks complete, no pending work | step 411.97 ms, `no_pending_work true`, ranks finish at 411.51 / 411.97 / 411.68 / 411.74 ms | PASS |
| Transfers priced once | same export | 768 transfers (256 forward, 512 backward), 1,610,612,736 bytes, 192 sends and 192 receives per rank | identical | PASS |
| Source children accounted for | `attention.reconciliation` in the export | every child of the source trace scheduled or counted as a local call | 1,620 of 1,620: 1,536 endpoint views, 4 dense bucket views, 8 other collective views, 72 local single-member calls | PASS |
| Independent count of source children | count of child records in the four raw rank files, without the engine intake | equal to the reconciled total | 399 + 399 + 411 + 411 = 1,620 | PASS |
| Reviewer counterexamples | `reviewer_cases.py` (misplaced send, unlabelled reduction, bad bucket extent, duplicate field, wrong case) | each rejected naming rank, parent and child, no `simulation.json` | all five rejected, no export | PASS |
| Readers and reconciliation | `readers.py` | both timeline readers reject expanded attention; a removed endpoint, bucket or local call and a duplicated bucket fail reconciliation; profile mode and mixed tensor-parallel children are rejected; `dense_te_cp1` rank-0 report unchanged | as expected; `dense_te_cp1` step 34.98 ms, forward 8.0 ms, backward 8.0 ms | PASS |
| Focused tests | `pytest tests/unit_tests/profiler/test_context_attention_simulation.py` | 13 passed | 13 passed | PASS |
| Capture tests (host executor) | `pytest tests/unit_tests/profiler/test_context_exchanges.py` | 15 passed, none skipped | 15 passed | PASS |
| Engine suite (host executor) | `pytest megatron-sim-engine/tests --continue-on-collection-errors` | no new failures against the recorded 12 IDs | 9 failed, 187 passed, 3 errors; ID sets identical | PASS (suite itself remains red) |
| Profiler suite (host executor) | `pytest tests/unit_tests/profiler --continue-on-collection-errors` | no new failures against the recorded 22 IDs | 21 failed, 850 passed, 1 error; ID sets identical | PASS (suite itself remains red) |
| Cases without context parallelism | six synthetic cases at `3714c11` and at the corrected tree, with a predictor request observer | identical step times and request logs | `dense` 35.27, `expert_replicas` 72.06, `tensor_parallel` 74.23, `dense_overlap` 34.87, `expert_replicas_overlap` 36.86, `dense_te_cp1` 34.98 ms on both; 508 requests byte-identical | PASS |
| Stricter parsing on real traces | `scan_duplicates.py` over 90 real trace files | no duplicate field | 2,372 command lines, 6,447 child records, none | PASS |

Predicted reduction sizes on the native sample: dense gradient reduction 13,760,724,992 bytes on
ranks `[0, 1]` and 13,727,203,328 bytes on `[2, 3]`; shared-embedding reduction 838,860,800 bytes on
`[0, 2]` and `[1, 3]`; pipeline payloads 1,048,576 bytes with shape `[128, 1, 4096]` as captured.

## One correction made during acceptance

The correction brief said the native last stage records two single-member tensor-group reductions per
forward microbatch. The raw rank files show three (one MAX, two SUM). The fixture was changed to
three, which moves its totals from 1,612 children and 64 local calls to 1,620 and 72. Fixture step
times did not change (96.97 ms; 97.97 ms with either delayed edge).

## Limits

- Step time 411.97 ms comes from placeholder attention costs and is not compared with any native
  timing. No relative error is defined here.
- The implementer's comparison on ten real dense samples (180 identical predictor requests) and the
  sub-step precision check were read but not rerun by the lead.
- The pre-existing suite failures (missing simulator profiles and dependencies, frozen
  residual-policy provenance) are unchanged and out of scope.
- A second independent review (`codex-review` `4c3ac0ba`) is in progress; ticket 02's simulator
  criteria are ticked only after its verdict.
