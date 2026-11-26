**Outcome.** Implemented the two forward CP2 peer dependencies from review `bf6c98bb` for ticket 03. Production simulation and held-out projection use the same registered attention strategy. The selector refuses all three review counterexamples. All required CPU checks passed; no native mechanism was selected.

The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch `trace-fidelity-cp2-simulator`. The checkout was clean at `a1e9cd1`, ahead of the assigned `8184b8d`; none of the eight editable files differed between those commits. Only those eight files changed. No new repository files, commits, task-record edits, or changes to the protected runtime and landmark files were made.

**Observed fixture results.** Times are milliseconds from parent arrival. Each pair is **queue-held / ready-stream**. The post was at 2 ms in every case.

| Peer dependency | Local partial start, release at 3 ms | Join at 3 ms | Local partial start, release at 12 ms | Local correction start at 12 ms | Join at 12 ms |
|---|---:|---:|---:|---:|---:|
| None | 2 / 2 | 12 / 12 | 2 / 2 | 15 / 6 | 18 / 16 |
| Partial start held from post | 3 / 3 | 13 / 13 | 12 / 12 | 19 / 19 | 22 / 22 |
| Host issue held at first drain | 2 / 2 | 12 / 12 | 2 / 2 | 15 / 15 | 18 / 18 |

The independent-stream fixture distinguishes host return from device completion: with the drain held until 12 ms, `correction.0` starts at 12 ms while `partial.1` is still running. The serial fixtures also show why an equal join under both lane policies cannot identify either policy.

**Changed files.** Here `H` means `tests/integration/megatron_fidelity`.

| File and review point | Change and reason |
|---|---|
| `megatron-sim-engine/src/core/context_attention.py:63,192,226` | Added `PeerHolds(partial_start, drain_return)`, separate from the three `ForwardLanes` values. The post hold adds both returned transfer handles to `partial.0`’s device predecessors. The drain hold uses the previous post’s handles for a zero-cost `drain_return`, which permits `correction_issue`; the correction retains its own compute predecessors. Neither edge moves the post. Both holds can be represented if independently established. |
| `H/context_budget.py:28,102,132,244` | Versioned the artifact and applied the bound conditions to the occurrence and pooled native projections. The replay comparison retains its posting-stream copy. Both projections now expose local partial and correction device starts alongside post, local readiness, and join. |
| `H/context_budget.py:286,326,348,550` | **`delayed_release_policy(control, rank_row)` is the per-rank selection point for the native evidence reader.** It returns `(ForwardLanes, PeerHolds)`. The serial path requires one matching control per rank and agreement across ranks. V1 requires a passing sham, an early baseline, completion of `partial.0` before the delayed release, and pre-release submission of the later work. It can return a fixture lane policy with no peer hold; it cannot establish either new hold. Unprovenanced v1 controls are refused for non-synthetic receipts. The existing overlapping-lane path is unchanged. |
| `H/simulate_trace_step.py:183` | Binds the execution conditions to this replay’s strategy **before** `AttentionReplay.bind` builds the graphs. The numerical report exports the reproduced regime, including both condition flags. The global strategy registration is not mutated. |
| `H/context_budget_analysis.py:384` | Obtains the two start landmarks from the first device activity attributed to each local role, rather than its host launch timestamp. |
| `H/probe_context_budget.py:425` | Checks nine readiness cells per rank, including both forward starts. |
| `H/probe_context_budget_controls.py:258,375` | Supplies independently calculated starts for the placement control and keeps the non-fixture reader control’s receipt kind consistent with its business report. |
| `tests/unit_tests/performance/test_nsys_launch_oracle.py:612` | Tests the three counterexamples independently, including queue and host-held traces with identical device completion times. Also checks positive lane witnesses and missing-rank refusal. |
| `tests/unit_tests/profiler/test_context_attention_simulation.py:484,536,562` | Checks production/projection landmark equality, asymmetric directed releases, early–late–early rescheduling on one graph, single charging of each transfer, backward graph equality, and numerical export for both serial policies and each hold. |

The frozen artifact is `qualified-cp-role-medians-v5`. It carries `lane_regime.peer_holds = {"partial_start": bool, "drain_return": bool}` beside the lane policy, identity, verdict, and invocation count. It retains the per-rank input digests and GPU-active role prices. The reader recomputes the regime and held-out comparisons; editing the artifact to claim a hold does not authorize it. Existing v4 artifacts need regeneration from their inputs.

**Verification.** Used Python 3.12.13 at `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, with `CUDA_VISIBLE_DEVICES=`. Commands below use `S=/data/ycfeng/tmp/codex-implement/f07f30a6-22be-4e59-9118-7510e65ee89f`. `source "$S/check-env"` sources the assigned `run-env` and directs temporary files and caches to private scratch. File-creating checks need fresh output paths on rerun.

```sh
source "$S/check-env"
cd "$TMPDIR"
"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/pytest"
REQUEST_LOG="$S/anchor.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/anchor"
"$P" -B -u "$H/probe_context_budget.py" --directory "$S/probe" --structural-directory "$N"
for r in 0 3; do
  pilot=/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank$r
  "$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile "$pilot/samples/business.json" "$pilot/diagnostic.sqlite" --output "$S/pilot$r.json"
done
"$P" -B "$S/frozen_entry.py" partial_start
"$P" -B "$S/frozen_entry.py" drain_return
cd "$W"
git diff --check
git status --short --branch
```

| Check | Expected and observed | Status |
|---|---|---|
| Focused tests | **60 passed** in 35.49 s; one existing invalid-escape warning in `sim_parallel_state.py`. Fixture landmarks matched the table. Backward nodes, edges, times, and prices matched the no-hold graph. | PASS |
| Structural replay | **411.97 ms**, completed, no pending work; **768** transfers, **1,610,612,736 bytes**. | PASS |
| Budget probe | Exit **0**; 49,280 attributed activities, 68 price cells, 160 held-out parents, 3,840 waits, and 768 transfers through simulation. | PASS |
| Real pilot reports | Both exited **0**. Rank 0: **64/64** serial in issue order. Rank 3: **64/64**. These are early replay observations. | PASS |
| Frozen-budget numerical handoff | Both scratch checks exited **0**. Each used four synthetic serial SQLite profiles, the real freeze, budget reader, and `simulate()` entry. The test supplied the hold only at the future selector hook and used specified CP link costs. Per condition: **160/160** held-out parent comparisons passed; **256/256** forward invocations matched independently calculated partial starts, correction starts, and joins; 68 cells, 768 transfers, correct exported flags. | PASS |
| Refusal checks | Review post-held, late-host-issue, and failed-sham witnesses all refused. Separately, `release_controls([dict(receipt, synthetic_fixture=False)])` refused v1 for missing native provenance. Loading the synthetic post-held budget without its selector substitution refused it with `forward lane regime does not reproduce`. | PASS |
| Write scope | `git diff --check` exited **0**. Status showed exactly the eight authorized modified paths and no untracked additions. | PASS |

**Remaining work and review handoff.** No implementation blocker remains. Claude should inspect the distinction between the current and preceding post’s handles in `p2p_attention`, the rank-consensus gate, and the pre-build binding. The focused tests and frozen-budget handoff checks above exercise those points directly.

**NOT_RUN:** native delayed-peer measurement, GPU jobs, elapsed-time pricing, and the formal 5%/10% comparison. The separate diagnostic must establish the hold and its provenance; a hold that masks lane arbitration supplies no evidence for choosing between the two serial policies. If the later elapsed price for `partial.0` includes host issue before its gated device start, split that role at `p2p_attention`’s `work('partial_attention', ...)`: retain the measured issue increment before the gate and put only device service after the grouped completion. For `correction.0`, the existing `correction_issue` follows drain return and precedes device service; that is the boundary for a measured issue increment. Charge each increment once.
