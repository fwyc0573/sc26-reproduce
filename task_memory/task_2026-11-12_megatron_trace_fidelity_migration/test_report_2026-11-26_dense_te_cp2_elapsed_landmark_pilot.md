# Test report: elapsed-time landmark pilot of `dense_te_cp2` on one H800 (ticket 03)

| Date | Change |
| --- | --- |
| 2026-11-26 | First version: pilot of the landmark instrument (`6dc97a3`, merged `5f3dba4`); result refused as timing evidence because of marker cost. |

## Scope

First GPU run of the elapsed-time landmark instrument that review `0cc4bf8d` F001 asked for: for
ranks 3 and 0, one operand-qualified replay with landmarks and one marker-free control, two measured
steps each. Purpose: decide whether the instrument may be used for the full-window price
acquisition. No ticket 03 criterion is ticked by this report.

## Environment

- Job `exp-1126-051630-512691`, creator `i-fengyicheng`, node `gpu-h800-0146`, one H800, 8 CPU,
  128 GB, not preemptible; container 2026-11-25 21:20:53Z to 21:35:46Z, `Succeeded`, exit 0,
  no restart, no platform event.
- Checkout `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator` at `5f3dba4`;
  six bound source files identical at start and end.
- Worker command: `tests/integration/megatron_fidelity/run_attention_landmark_pilot.sh <D>`;
  executor prompt `/data/ycfeng/tmp/ds4_runs/prompts/cp2-elapsed-pilot-1126.md`.
- Cloud output `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_pilot2_elapsed_20261126`;
  local copies (byte-identical) `/data/ycfeng/tmp/cp2-elapsed-20261126/`.
- Readers: `report_attention_landmarks.py --conservation` and `--intrusion`.

## Results

| # | Check | Passing condition | Actual | Verdict |
| --- | --- | --- | --- | --- |
| 1 | Business report of each of the four replays | `passed` and `completed` true | true for all four | PASS |
| 2 | Conservation: parent time equals local work + replay I/O + validation + exposed wait + transport | every parent admitted, remainder within clock resolution | 8 of 8 parents per rank, 0 refused, largest remainder 0.0 ms | PASS |
| 3 | Marker intrusion: marked parent against marker-free parent | small against the 10% step criterion (no threshold was predeclared; report only) | forward +22% to +60%, backward +39% to +54% (table below) | **FAIL as timing evidence** |

Parent durations in milliseconds (replay I/O excluded on both sides, four parents per phase):

| Rank | Phase | Marked median | Marker-free median | Difference min / median / max | Relative min / median / max |
| --- | --- | --- | --- | --- | --- |
| 3 | forward | 63.67 | 50.61 | 11.19 / 13.11 / 14.88 | 22.2% / 25.5% / 27.6% |
| 3 | backward | 61.27 | 41.23 | 17.96 / 19.62 / 21.56 | 39.4% / 47.6% / 53.8% |
| 0 | forward | 69.21 | 49.75 | 10.88 / 19.46 / 31.08 | 22.4% / 39.0% / 60.4% |
| 0 | backward | 61.94 | 42.25 | 19.37 / 19.44 / 20.02 | 43.4% / 46.0% / 47.5% |

Lead's analysis of the sidecars (`rank{3,0}_attention-landmarks.json`):

- Marks per parent: 632 (rank 3 forward), 626 (rank 0 forward), 1,042 (backward). Every mark
  records a CUDA event and a host timestamp.
- Difference divided by mark count: 17 to 23 µs per mark in 14 of 16 parents; 43 and 50 µs in the
  first two forward parents of rank 0.
- Most marks are replay bookkeeping (validation, restore, I/O, preload, peer readiness), not role
  boundaries.
- Each event keeps `boundary`, `invocation`, `block`, host time, thread id, stream and device
  offset; each parent keeps replay I/O intervals, wait exposures and local joins.

## Observations and inferences

- Observation: the marker-free control parents (forward about 50 ms, backward 41 to 42 ms) are
  close to the native command times of the earlier four-rank capture (`forward_step` 51 to 57 ms,
  `backward_step` 41 to 48 ms). Whether this makes the replay a faithful elapsed-time source is
  not established; it is a question to review `fc0d9140`.
- Inference: the marker cost grows with the number of marks (about 20 µs each), so the marked
  run's role durations are inflated unevenly and cannot be used as prices.

## Limits and next step

- Two measured steps, two ranks; no threshold was predeclared.
- The price method is routed to review `fc0d9140`
  (`codex/review_request_cp2_elapsed_marker_cost_1126.md`). The lead's proposal: a lighter
  instrument (host timestamps at role boundaries, device stamps only where a device completion is
  the quantity) admitted by a predeclared gate against the marker-free control; no rescaling and no
  subtraction of a calibrated marker cost.
