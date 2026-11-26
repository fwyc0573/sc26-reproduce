The formal simulator consumed the new `qualified-cp-local-readiness-v1` artifact on CPU. Delaying rank 1’s post by 20 ms increased rank 0’s exposed wait from **3.058193 to 23.058193 ms** and moved its pipeline successor’s start from **112.258193 to 132.258193 ms**. Rank 0’s local readiness remained **0.2 ms**, and the entire frozen price file stayed byte-identical. This proves the contract; it supplies **no long-sequence measurement or H800 price**.

The [durable test report](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_price_contract.md) records input provenance, commands, expected versus actual results, and a verdict for each of the seven acceptance items.

**Assignment and scope.** Implemented ticket 05 criterion 3 in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. Writes were confined to that worktree and the authorized private scratch. The other assignment’s four-stage changes were present at startup and subsequently committed by their owner; I did not edit its reserved files. The review tree reached `dae9f01`. I made no commit, task-record update, submission, or registry change.

**Changes.** Paths below are relative to the working root.

| File | Change and reason |
| --- | --- |
| `tests/integration/megatron_fidelity/context_readiness.py` **(new)** | `freeze`, `evaluate`, and `read` implement the positive price path. They bind the workload, execution environment, ordinary operand release, strict replay, clocks, run purpose, host/stream policy, and directed transport. They pool ordinals 5–9, use 10–14 only to veto the selection, and reconstruct the artifact from its referenced bytes before admission. |
| `megatron-sim-engine/src/core/context_attention.py` | `p2p_attention` and `AttentionGraph.schedule` advance each rank’s host enqueue clock, propagate blocking waits, charge each matched direction once after both effective posts, and calculate exposed wait at the dependent action. Readiness graphs require separate transport service. |
| `tests/integration/megatron_fidelity/analyze_target_dense_q6.py` | `read_formal_budget`, `checked_budget`, and `bind_context_sample` connect the price to the selected operand release and traces. Native callers exclude CPU fixture evidence. |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | `context_prices` and `simulate` bind the price to the production scheduler and report the domain and directed service provenance. |
| `tests/integration/megatron_fidelity/context_budget.py` | Closed direct formal admission via the historical v5 `bound_budget` reader. Retained its writer: `probe_context_budget.simulated_window` still consumes diagnostic cells, and `attention_elapsed_plan.create_plan` consumes the per-rank launch ledger references. |
| `tests/integration/megatron_fidelity/probe_context_budget_controls.py` | Updated the legacy control to verify that the same union artifact remains usable diagnostically and refuses formally. |
| `tests/unit_tests/profiler/test_context_attention_simulation.py` | Replaced a mocked formal success for an invented format with an explicit unknown-format refusal. |
| `tests/unit_tests/profiler/test_context_readiness.py` **(new)** | Exercises two complete four-rank scheduler runs and the required refusals, including relabelled union content, acceptance-derived evidence, missing service, and an inclusive exchange span. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_price_contract.md` **(new)** | Records the contract evidence, baseline comparison, reproduction commands, and limits. |

**Independent inputs.** The short `dense_te_cp2` case supplied its real timing-off native operand recording, successful qualification owner, qualification (`64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`), and four ordinary strict replay reports. Local clocks were scripted separately from the producer using the existing placement example’s device intervals. Baseline, sham, and delayed-peer control observations were also scripted. Transport came from actual 2 MiB POSIX pipe transfers timed on one CPU clock; this is neither NCCL service nor a 32 MiB extrapolation. The existing `native_sample` structural fixture supplied the command traces. No native acceptance duration or profile supplied a price, selected a policy, or validated the result.

**Verification.** The focused test exercised all **156** local price cells, **160** held-out parent comparisons, and **768** uniquely charged directed transfers per execution, each with two endpoint views. All six required refusal categories passed with reason-specific messages. Missing transport and inclusive exchange service both refused before an output file was written.

The final focused command was run from private scratch using the assignment’s exact `PYTHONPATH` and Python 3.12.13:

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
S=/data/ycfeng/tmp/codex-implement/3cd6b300-4e17-426a-94b2-9c291b550b32/price-check
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
U=$W/tests/unit_tests/profiler
mkdir -p "$S/exact-tmp"
PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W" \
  SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR="$S/exact-tmp" PYTHONDONTWRITEBYTECODE=1 \
  env -C "$S" "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib \
  --assert=plain -p no:cacheprovider -q -rP --tb=short "$U/test_context_readiness.py"
```

- **PASS:** 25 contract tests. An earlier standalone collection attempt exposed a sibling fixture import dependency; the corrected module passed with the exact requested path.
- **PASS:** 36 existing graph/simulation tests and 434 adjacent timing, operand, placement, long-case, and launch-oracle tests. `git diff --check` passed.
- **PASS for observed regression preservation; FAIL as an all-green suite:** `bash "$S/check" -q --continue-on-collection-errors "$U" --ignore="$U/test_context_exchanges.py"` produced 1,082 passes versus 1,057 at baseline. Both had 58 failures, 27 errors, and one skip. Comparing all 85 failure/error identities gave no additions or removals. Existing failures include package import conflicts and stale frozen source hashes. The last fixture-import adjustment was verified by the focused command above.
- **NOT_RUN:** Gloo exchange subprocess module, GPU execution, and native acceptance. Temporary ledgers and pytest outputs were removed; the small verification logs remain in scratch.

**Review handoff.** Inspect the release and clock checks in `context_readiness.evaluate`, the transfer and wait edges in `context_attention.py`, and the early/late assertions in `test_price_drives_formal_scheduler_with_acceptance_sealed`. Rerun the focused command for the causal witness; fresh pipe measurements change absolute times. No blocker remains for review of this CPU exercise. Actual long-case admission still requires ticket 07’s operand release and strict evidence, followed by ticket 08’s full price window, resolved policy, and measured directed transport at the target size. Final acceptance and commits remain with Claude.
