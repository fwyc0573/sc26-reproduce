**The numerical entry point now applies and reports the forward-lane policy derived from the frozen budget.** Both serial policies passed through the real `simulate_sample` subprocess. The structural replay stayed at **411.97 ms**, with **768 transfers** and **1,620/1,620 children** reconciled. All required CPU checks passed.

**Scope.** I worked on ticket 03, case `dense_te_cp2`, in `W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch `trace-fidelity-cp2-simulator`. At entry, HEAD was `d8437b4`, one records-only commit beyond the assigned `7352cd5`; the implementation files matched the assigned baseline. There were no tracked local edits or applicable `AGENTS.md`/`CLAUDE.md` instructions. Four untracked native receipt files were present at entry; two operand-qualification records appeared during verification. I left all of them untouched. Repository writes were limited to the five authorized files below. No engine edit, commit, task-record edit, or GPU operation was needed.

**Changes.** `H` below is `$W/tests/integration/megatron_fidelity`.

| File and line | Change |
|---|---|
| `H/simulate_trace_step.py:170,185,214` | `simulate` retains the validated `BoundBudget`, passes `bound.cells` to replay construction, and calls `bound.bind_forward_lanes(replay.graphs)` immediately after `replay.bind` creates the graphs and before `engine.start_running()`. The numerical report takes its regime directly from that same binding. The no-budget branch does not acquire or export a measured regime. |
| `H/context_budget.py:539` | Removed the obsolete `BoundBudget.prices` accessor. After migrating `simulate`, its only repository callers were two probe reads and a unit assertion testing the old refusal. No Python caller remains. The budget reader and its evidence checks are unchanged. |
| `H/probe_context_budget.py:230,265,291,399,492` | The end-to-end probe receives the binding, checks the exported regime and prices against it, and uses `.cells` for source-drift and price checks. |
| `tests/unit_tests/performance/test_nsys_launch_oracle.py:612` | Removed the assertion about the deleted accessor. The test still exercises full-window coverage, both release policies, missing or ambiguous controls, and changed execution identity. |
| `tests/unit_tests/profiler/test_context_attention_simulation.py:511` | Added two numerical-entry regression cases. With known role prices and controlled link delays, the real replay and engine must produce the expected early and delayed joins and return the supplied binding’s regime. This test substitutes the loader result; the separate fixture check below uses the real loader. |

**Numerical output.** `simulation.json` now contains `attention.lane_regime = {policy, verdict, invocations, identity}` alongside `attention.budget_ref` and `attention.budget_cells`. `identity` contains `case`, `strategy`, `device`, `drivers`, `torch`, `te_sha256`, and `CUDA_DEVICE_MAX_CONNECTIONS`. Both serial exports matched the complete frozen regime, including `verdict: "serial-in-issue-order"` and `invocations: 2560`. Their policy strings were `serial-in-issue-order/queue-held` and `serial-in-issue-order/ready-stream`. The overlapping probe exported `independent-streams`.

**Verification.** Commands used Python 3.12.13 at `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, with CUDA hidden. The [scratch environment](/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/run-env) sources the assigned `58b6ee2d-21ee-4568-91e9-b292383636a1/run-env`, redirects outputs and caches into this assignment’s scratch, and changes to `$TMPDIR`. The commands below use `S=/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af` and were run with fresh output paths.

```sh
source /data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/run-env
for arm in queue-held ready-stream; do
  REQUEST_LOG="$S/pre-$arm.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$S/serial_entry.py" "$arm" > "$S/serial-$arm.log" 2>&1
done
"$P" -B "$S/refusals.py" > "$S/refusals.log" 2>&1
"$P" -B -u "$H/probe_context_budget.py" --directory "$S/probe" --structural-directory "$N" > "$S/probe.log" 2>&1
REQUEST_LOG="$S/native.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/native" > "$S/native.log" 2>&1
"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/suite" > "$S/suite.log" 2>&1
for r in 0 3; do
  D=/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank$r
  "$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile "$D/samples/business.json" "$D/diagnostic.sqlite" --output "$S/pilot-rank$r.json" > "$S/pilot-rank$r.log" 2>&1
done
git -C "$W" diff --check
```

**PASS — original serial artifacts.** [The verification driver](/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/serial_entry.py) consumed the two original freezes produced by `handoff_serial.py`, without regenerating them. It ran each through `simulate_sample` with ordinary analytical transfer times, then repeated with 1 ms added to just the first rank-0→1 forward transfer. All four runs exported their exact bound regime and 68 price cells. In each run, all 256 forward joins and 256 local correction starts matched an independent calculation from the frozen role prices and the observed simulated transfer release. Each completed all 768 transfers. For rank 1, microbatch 0, invocation 0, the times in ms **from the local post** were:

| Policy | Peer release, early / delayed | Local correction start, early / delayed | Join, early / delayed |
|---|---:|---:|---:|
| Queue-held | 0.17 / 1.17 | 0.99 / 1.83 | 1.43 / 2.27 |
| Ready-stream | 0.17 / 1.17 | 0.99 / 0.33 | 1.43 / 2.05 |

These are the original frozen fixtures’ prices. With the previous report’s model-table prices, the new committed-source regression cases reproduced **12 / 18 ms** for queue-held and **12 / 16 ms** for ready-stream. [Queue-held results](/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/serial-queue-held.log) · [Ready-stream results](/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/serial-ready-stream.log).

**PASS — invalid evidence.** [The refusal driver](/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/refusals.py) submitted three modified budgets with updated file digests to `simulate_trace_step.py`. All three CLI calls exited 1 and wrote no simulation report. Removing `lane_regime` produced `forward lane regime does not reproduce`; removing one rank’s release control produced `serial lane regime requires a matched delayed peer release control for each rank`; supplying a valid opposite-policy control for one rank produced `mixed delayed release behavior across ranks`. The driver exited 0. [Refusal log](/data/ycfeng/tmp/codex-implement/fa360652-16bd-4b1f-aa35-8f24517b60af/refusals.log).

| Other required check | Observed result |
|---|---|
| Full budget probe | **PASS**, exit 0: 49,280 activities, 160 held-out parents, 3,840 waits, 3,360 priced nodes, 68 cells, 768 transfers; independent-stream fixture **648.49 ms**. |
| Native structural anchor | **PASS**, exit 0: **411.97 ms**, 256 forward and 512 backward transfers, **1,620/1,620** children, no pending work. The entire `attention` and `ranks` sections matched the previous structural export; only the two output-directory fields differed in the full report. |
| Focused suites | **PASS**, **48 passed** in 37.33 s (46 existing plus two new cases); one pre-existing invalid-escape warning. |
| Real two-step pilot profiles | **PASS**, exit 0 on ranks 0 and 3. Each reported **64/64** forward invocations serial in issue order. Both reports’ samples and overlap evidence matched the prior reports exactly; only `source_drift` changed. |
| Diff and scope | **PASS**, `git diff --check` clean; `git diff --name-only` listed only the five files above. `git diff --exit-code 7352cd5 --` for the six protected sources and `context_attention.py` returned 0. |

**Remaining work and review handoff.** No adapter blocker remains. Review the load, graph bind, and export together at `simulate_trace_step.py:170,185,214`; the two regression cases distinguish applying the policy from merely printing its name. To repeat acceptance, use fresh output paths for the serial driver, refusal driver, structural anchor, and probe. The historical scratch `handoff_serial.py` ends with an assertion on the deliberately retired `.prices` accessor; its existing frozen artifacts remain valid, as the real-entry runs demonstrate.

For the separate elapsed-price work (F001), the current artifact is `format: qualified-cp-role-medians-v4`. The fields to coordinate are `format`, `inputs` and their receipt/sidecar hashes, `statistic`, `node_statistic[role]`, `cells[key]`’s selected price field (currently `active_ms`), and `comparison_basis`. The new clock must also be reflected in `samples`’ role and wait landmarks, their seals, and the derived `comparisons`, `readiness`, `segment_bias`, and `transferable` verdict. `active_ms`, `gpu_activity_ms`, and `forward_overlap` remain diagnostic observables. The numerical consumer still needs the same stage/position/pass/role keys and millisecond units in `budget_cells`; its `attention.compute_provenance` currently says `frozen diagnostic replay role unions` (`simulate_trace_step.py:126`). The elapsed sidecar’s identity, clock/units, and marker version must agree with the qualified inputs and `lane_regime`. **NOT_RUN:** GPU late-peer experiments, an elapsed-price freeze, or formal native timing comparison. This CPU result establishes adapter behavior; it does not select a serial policy for the real run.
