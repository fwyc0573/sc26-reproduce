**The fit screen is not ready for submission.** The existing pilot identity supports CP2 operand recording and strict replay, but cannot identify a CP1 pilot or an ordinary native off/profiled run. I stopped at the registry and receipt boundary specified in the assignment. No GPU job was submitted, no cloud volume was accessed, and neither rung has a measured fit verdict.

The [durable report](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_fit_screen_route.md) contains the full file inventory, commands, derivations and refusal messages. All project writes were under `tests/integration/megatron_fidelity/`, `tests/unit_tests/profiler/`, or that one report. The lead’s task edits were preserved; I made no Git mutation.

| Acceptance item | Result |
|---|---|
| Three-mode route, second-iteration device peaks and runtime configuration | **FAIL — identity change required.** No worker, screen receipt, board-memory measurement, validator-fault isolation or automatic rung advancement is claimed. |
| Pilot/formal separation | **PASS for the existing pilot.** Real released short CP2 pilot evidence was refused by operand manifest binding, qualification, native timing reference, replay matrix, price producer and price reader. Formal evidence was refused in pilot slots. End-to-end refusal of a new long-screen receipt remains **unverified** because none exists. |
| Depth ladder and frozen arguments | **PASS** for the declared 32→28 order, distinct evidence identities, symmetric 16→14 layers per stage and exact depth-only argv change. **FAIL** against the existing cache-isolation assertion, detailed below. |
| Worker-readable preparation | **PASS, four of four cases.** Each published aggregate binds its actual argument receipt and readable source files. Both CP2 structural plans passed CPU construction. Generic preparation still refuses as a substitute for structural and wire qualification. |
| Regression and new tests | **512 passed, 2 failed** across distinct pytest cases. The requested suites account for 467 passes and both failures. Host Gloo passed 15/15. |

**What changed.** `target_timing_cases.py` declares the pair ladder and preparation paths. Two new `frozen_cases/*_s4096_l28.json` files bind their respective 32-layer parents by hash. `probe_target_model_constructors.py` reads each frozen scalar from the pinned parser and identifies a missing or mismatched flag. `prepare_target_dense_overlap_timing_cpu.py` publishes to registered worker-readable destinations. `target_dense_timing_matrix.py` keeps the file-read and ancestor-traversal checks and applies the existing pilot refusal to every native-reference slot. `context_budget.py` and `analyze_target_dense_q6.py` give explicit pilot refusals. New `report_fit_screen_inputs.py` verifies the CPU artifacts and reports geometry; it is not a training entry point. New `test_fit_screen_inputs.py` supplies 18 passing controls.

`fit_preparation/` contains four aggregates and six argument files. On the first 28-layer attempts, publication correctly refused the two new frozen files at mode 0600. After changing only those files to 0644, both producers passed in fresh argument slots without overwriting the originals. The reader returns the exact bound paths, including `retry1/` for both 28-layer cases. The earlier private-scratch failure was an ancestor-traversal problem: changing the leaf file’s permissions alone cannot fix it.

**Store and staging, derived from the registered shapes:**

| Rung / case | CP staging per rank per step | Two-step CP send store, all ranks | Estimated major operand-store subtotal |
|---|---:|---:|---:|
| 32 / CP1 | 0 | 0 | 100,217,503,744 B |
| 32 / CP2 | 6 GiB | 48 GiB | 251,437,744,128 B |
| 28 / CP1 | 0 | 0 | 88,940,232,704 B |
| 28 / CP2 | 5.25 GiB | 42 GiB | 222,440,751,104 B |

CP2 has 192 or 168 receives per rank per step: four microbatches × layers per stage × three exchange rounds. Each BF16 K/V block is 33,554,432 bytes. The subtotal also includes initialization, dense gradient inputs, embedding reduction inputs and pipeline operands. It is not a measured disk extent, device peak or quota bound. The TE constructors returned first/last stage parameter counts of 3,448,569,856 / 3,431,800,832 at depth 32 and 3,045,810,176 / 3,029,041,152 at depth 28.

Selected ranks are **0/1 for CP1 and 0/3 for CP2**. The first stage owns positions; the last owns the output head and final norm and returns loss. The odd CP2 member also posts receive first and has a distinct defined-half rule for its last dKV send. These ranks exercise the requested extremes; native capture still needs every rank. Strict replay needs no third stored step, but it does need initialization and released operands from all peers. The separate existing CP2 structural prerequisite runs 15 steps and traces the last one; it refuses to double as a two-step operand recording.

**Verification commands.** `S=/data/ycfeng/tmp/codex-implement/d5e75765-16a1-4c36-b693-8bab43c0ab43/tmp`. The retained `check` wrapper uses pinned Python 3.12.13, the isolated working directory and the requested pytest flags. The durable report gives the expanded environment and preparation commands.

```bash
bash "$S/check" exchanges test_context_exchanges.py
bash "$S/check" operands test_context_operand_refusals.py
bash "$S/check" matrix test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py
bash "$S/check" controls test_cp2_placement.py test_context_io_intervals.py test_replay_costs.py test_long_context_cases.py
bash "$S/check" reductions test_dense_reduction_replay.py
bash "$S/check" fit-final test_fit_screen_inputs.py
bash -c '. "$1/env" counts; "$P" -B "$H/report_fit_screen_inputs.py"' _ "$S"
bash -c '. "$1/env" planners; "$P" -B "$S/planners.py"' _ "$S"
bash -c '. "$1/env" history; "$P" -B "$S/history.py"' _ "$S"
bash -c '. "$1/env" wire; export OMP_NUM_THREADS=1; "$P" -B "$H/probe_context_operands.py" --directory "$TMPDIR/blocks" --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125' _ "$S"
git diff --check
```

Observed: exchanges 15/15, operand refusals 8/8, matrix group 406/406, placement 7/7, intervals 13/13, replay costs 11/11, long cases 7/9, dense reductions 27/27, new controls 18/18. The scaled BF16/Gloo probe completed eight rank-steps each for two-step pilot capture and strict replay and exercised 40 refusals. Baseline comparison against `3501e48` found all nine prior registry entries unchanged, including frozen argv, evidence paths and policies, and identical per-rank command rows and counts for the four prior TE cases. `git diff --check` passed.

**Decisions for Claude.** First, authorize extending the existing `pilot_steps` identity across CP1 and native measurement children. `TimingCase.operand_window` currently requires a registered CP wire protocol; applying CP2’s protocol to CP1 would misdescribe the run. Native capture permits a pilot only with work audit, and formal native timing forbids audit. The honest structure is one controller sequencing a recorder, released qualification, ordinary off/profiled native children and strict singleton children. An in-flight worker cannot issue its own predecessor’s terminal release. Second, authorize distinct 28-layer cache paths as the sole operational argv difference, or resolve the conflicting requirement another way: `test_long_context_cases.py:52` explicitly forbids any other case from using either 32-layer cache path. Both failures are that assertion; it was not weakened. Finally, declare how to obtain the mode-variation allowance before measuring. No fit estimate in this handoff substitutes for that decision.
