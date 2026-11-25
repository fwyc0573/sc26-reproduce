**Both real `dense_te_cp2` profiles now pass the unwrapped `context_budget.py --report-only` entry point.** Rank 0 accounts for all 6,361 measured device activities; rank 3 accounts for all 6,271. Each measured step is qualified and has zero unknown activities. The role, wait, forward-overlap, parent, and compute samples match the surveys exactly. The complete adversarial probe passed, the focused suite passed **42/42**, and the structural anchor remained **411.97 ms**.

**Assignment and scope.** I implemented review `0cc4bf8d` findings F002 and F003 in `W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`. Below, `H=$W/tests/integration/megatron_fidelity`, `T=$W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, and `S=/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1`. I read the review, relevant requirements, plan, ticket 03, capture and replay producers, and pinned training call sites. No applicable repository `AGENTS.md` or `CLAUDE.md` was found. Edits stayed within the six granted integration modules, the performance test directory, and two new evidence files in `T`. I did not change the capture, simulator, pricing, forward order, bound JSON files, tickets, or progress records. No commit or GPU operation was performed.

**Changes and attribution rules.**

| Changed file | Behavior and reason |
|---|---|
| `H/analyze_nsys_launches.py:47`, `:116`, `:313`, `:374` | Keeps the PID/correlation join, launch-thread lookup and asynchronous device completion semantics. For budget analysis, indexes entered command identities and UID occurrences, resolves ownership before classification, and passes the step thread’s command ranges to the bookkeeping check. Only successfully witnessed bookkeeping leaves the measured step’s unknown list. |
| `H/context_budget_analysis.py:17`, `:195`, `:273`, `:364` | `launch_ownership` finds the innermost entered CMD and validates explicit compute and comm phases against their enclosing ownership level. A nested entered command starts a new level. Autograd provenance must identify a command actually entered in that process and diagnostic coordinate. A phase-only `all_reduce` or `broadcast` needs the pinned producer, its emitted label shape, a fresh UID, compatible rank/stage/iteration, and containment. Replay I/O takes precedence only after validation. The sample reports the collective and issuer separately. A standalone collective with nested replay I/O on the step thread has a null issuer. |
| `H/context_budget.py:39`, `:319`, `:325` | Binds the legacy phase interpretation to the recorded `core020_capture.py` and `cmd.py` digests, and the training gap inventory to the reviewed schedule and training source digests. Records the residual reader as an analysis source. Report-only and budget construction share `read_profile`, which opens SQLite `mode=ro&immutable=1`. |
| `H/target_dense_residuals.py:26`, `:51`, `:87` | Reuses the existing same-thread provenance validation, normalized operator names, source groups and device interval summaries. For CP2 diagnostics, the **ordered, complete** operator stack must fit wholly inside one uniquely identified gap between adjacent step-thread command or phase boundaries. The activity kind, sequence and count in each registered gap must match. An extra command, phase, invocation, autograd, I/O or unknown scope cannot match that stack. Earlier native/fake policies continue to receive their original set of names. |
| `H/probe_context_budget.py:120`, `:487` | Shares the synthetic attention-parent generator with the two training-schedule fixtures and runs their controls in the existing CPU gate. |
| `H/probe_context_budget_controls.py:15`, `:66` | Adds the narrower-comm and replay-I/O counterexamples, both rank schedules and reviewed correlations, broadcast, a nested optimizer issuer, and adversarial changes to identity, stack, thread, position and count. |
| `tests/unit_tests/performance/test_nsys_launch_oracle.py:604` | Runs both training-schedule controls in focused pytest. |
| `T/cp2_pilot_launches_20261126_rank0.jsonl.gz`, `T/cp2_pilot_launches_20261126_rank3.jsonl.gz` **(new)** | Full measured-step launch ledgers, one JSON object per device activity, in host launch order. Each contains activity identity, correlation, TID, stream, launch and device timestamps, and budget owner. Bookkeeping owners include group, ancestry and exact schedule position; collective records retain both identities. Both files were decompressed and compared to the reader’s rows. |

At entry, the seven edited source/test files were clean. The review’s `execution.json` and the native-input plan/submission JSON files were already present as untracked work. HEAD advanced independently from `f1c0bb5` to `96f6551` through task-record changes, including tracking the review execution record. I left those files intact.

**Real launch ledger.** The full files are [rank 0](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_pilot_launches_20261126_rank0.jsonl.gz) and [rank 3](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_pilot_launches_20261126_rank3.jsonl.gz). The CLI reports are `$S/accepted-rank{0,3}.json`.

| Step 1 partition | Rank 0 | Rank 3 |
|---|---:|---:|
| Attention-parent compute | 5,292 | 5,104 |
| Named work outside attention parents | 810 | 864 |
| Replay I/O | 243 | 284 |
| Witnessed step bookkeeping | 16 | 19 |
| **Total** | **6,361** | **6,271** |

All bookkeeping launches used the actual step `global_tid`: **281477157748866** on rank 0 and **281485982565008** on rank 3. In the table, the milliseconds are **both** summed device time and interval union: these activities did not overlap. The CLI ledger contains each activity’s two boundary names and ordinal within that gap.

| Bookkeeping group and position | Rank 0 correlations | Rank 0 ms | Rank 3 correlations | Rank 3 ms |
|---|---|---:|---|---:|
| Token initialization, after the second zero-grad phase and before the first batch/receive | 362444 | 0.001152 | 237835 | 0.000992 |
| Token accumulation, once per microbatch: rank 0 after the warmup send or steady forward; rank 3 between loss and backward | 375756, 389061, 419154, 449231 | 0.005248 | 251538, 280878, 310210, 339542 | 0.005536 |
| Rerun decision, construct/read on opposite sides of the first standalone reduction | 483199, 483307 | 0.003712 | 355590, 355698 | 0.004064 |
| Samples seen, construct/read on opposite sides of broadcast before optimizer entry | 483325, 483331 | 0.003200 | 355716, 355722 | 0.003648 |
| Observer norm, first read after optimizer exit | 487188 | 0.003072 | 359557 | 0.003040 |
| Update success, construct/read around the first post-optimizer reduction | 487208, 487280 | 0.002944 | 359577, 359649 | 0.003008 |
| Norm statistic, ordered reads and construction around the next reduction | 487288, 487307, 487379, 487385 | 0.007232 | 359657, 359676, 359748, 359754 | 0.007617 |
| Last-stage loss reporting, stack and sum before its reduction, division afterward | — | 0 | 359766, 359780, 359851 | 0.006496 |
| **Total** | **16** | **0.026560** | **19** | **0.034401** |

Rank 0 correlation **483089** is `replay_io`, issued by `dp_allreduce/cmd-ac0fa6b38ae3` with child `all_reduce/cmd-18264e51ee57`. Rank 3 correlation **355480** is `replay_io`, issued by `dp_allreduce/cmd-6f40181de5f7` with child `all_reduce/cmd-c11897cb6a2c`. Across the complete step, rank 0 had **43** such collective-labelled replay-I/O activities: 17 DP-issued, 5 optimizer-issued and 21 standalone. Rank 3 had **84**: 17 DP-issued, 5 optimizer-issued, 36 forward-issued and 26 standalone. None was counted as transport or attention compute.

**Every difference from the surveys.** I compared the complete JSON documents, then recombined the two exclusion buckets from the actual device intervals and required exact equality with the survey’s original `outside_parent` summary.

| Changed field | Rank 0 | Rank 3 | Reason |
|---|---|---|---|
| `samples[0].exclusions.outside_parent` — count; kernel, memory, summed, union ms | `826; 76.465403, 0.067583, 76.532986, 76.532986` → `810; 76.459003, 0.047423, 76.506426, 76.506426` | `883; 76.069215, 0.094142, 76.163357, 76.163357` → `864; 76.056191, 0.072765, 76.128956, 76.128956` | The survey included unowned bookkeeping in this bucket. |
| `samples[0].exclusions.step_bookkeeping` — same field order | Added `16; 0.006400, 0.020160, 0.026560, 0.026560` | Added `19; 0.013024, 0.021377, 0.034401, 0.034401` | Separate witnessed exclusion. |
| `samples[0].step_bookkeeping` | Added 7 groups | Added 8 groups | Source, count, correlation, thread, ancestry, schedule position and device times. |
| `samples[0].collectives` | Added 43 activity records | Added 84 activity records | Exposes issuer and child identities without changing the replay-I/O total. |
| `source_drift.refrozen` | Added `context_budget.py`, `context_budget_analysis.py`, `target_dense_residuals.py` | Same | The first two readers changed; the third is now recorded as a reader dependency. `analyze_nsys_launches.py` was already in the survey’s drift list. No entries were removed. |

There were **no other differences**. In particular, all eight parents per rank, all role occurrences and totals, waits, 64 forward-overlap observations per rank, 768 landmarks per rank, input digests, and pre-window orphan lists matched.

**Control verdicts.** The complete assertion output is `$S/probe-accept.log`. I also compared it with the prior `hash1720-probe.log`: all 44 pre-existing review controls were present, as were all 17 top-level refusals and 14 pilot refusals. The legacy fixture’s numerical results, assignment inventory and placement observations matched.

| Control | Expected | Actual |
|---|---|---|
| Both synthetic `dp_allreduce → compute → comm → all_reduce → replay_io → aten::add_` captures, correlations 483089 / 355480 | DP issuer, distinct child, replay I/O | Both matched |
| Broadcast under an entered issuer without replay I/O | Issuer retained; broadcast child classified as communication | Matched on both ranks |
| Entered optimizer inside DP around the collective | Nearest optimizer is issuer; child and replay-I/O role retained | Matched on both ranks |
| Foreign optimizer compute alone; `[15,17)` around a narrower `[16,17)` comm or replay-I/O scope | Refuse the foreign compute at correlation 1/TID 1 | All three refused |
| Invented comm op, wrong child stage/rank/iteration, unregistered producer, child moved to another TID | Refuse | All refused |
| Existing `nested_optimizer`, `between_commands`, worker with its own autograd CMD | Accept with actual issuer | Accepted; worker correlation 589/TID 2 remained backward `partial.0` |
| Invented autograd CMD on worker | Refuse | Refused |
| Complete witnessed training gaps | Accept exactly 16 / 19 activities | Matched; no unknown activities |
| Recognizable zeros stack in the wrong gap; missing or extra activity | Refuse even with recognizable ancestry | All refused |
| Duplicate operator ancestry; operator stack crossing a command boundary; duplicate candidate schedule gap | Refuse ambiguous or clipped evidence | All refused |
| Same-time second launch on another thread with its own copy of the ATen stack | Refuse the other launch | Correlation 999999/TID 3 refused |
| Existing `short_prefix`, `short_tail` | Refuse | Correlations 1 and 146 on TID 1 refused |
| Orphan before the measured window / straddling / inside | Report before-window orphan; refuse the other two | Matched |
| Missing parent, held sample, exchange, invocation, landmark, prefix or tail | Refuse | All refused |
| Shifted backward landmarks and forward join; below/above placement tolerance; non-gating bias | Reject displaced landmarks; preserve threshold and descriptive-bias verdicts | Matched |
| Empty lane or missing lane scope; partial overlap and no-opportunity controls | Report incompleteness but refuse freeze; preserve measured overlap/issue verdicts | Matched |
| Strict receipt, coverage, source drift, digest, simulation binding, pilot and formal-admission controls | Preserve all existing positive and negative decisions | Matched; 49,280 fixture activities, 68 role cells, 160 held parents, 3,840 held waits |

**Verification commands.** All runs were CPU-only, with CUDA hidden, Python 3.12 from `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, and bytecode disabled. `$S/run-env` sources the supplied environment and redirects checkout paths and caches to `W` and `S`. The following commands use the actual output names; use fresh names for a rerun.

```sh
S=/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1
source "$S/run-env"
cd "$W"
for rank in 0 3; do
  D=/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank${rank}
  "$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile "$D/samples/business.json" "$D/diagnostic.sqlite" --output "$S/accepted-rank${rank}.json"
done
cd "$TMPDIR"
"$P" -B -u "$H/probe_context_budget.py" --directory "$S/probe-accept" --structural-directory "$N"
REQUEST_LOG="$S/anchor-accept.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/anchor-accept"
"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/focus-accept"
"$P" -B "$S/pilot_evidence.py"
"$P" -B "$S/compare_controls.py"
"$P" -B "$S/baseline.py"
```

All seven checks above **PASS**: both CLI exits 0; probe exit 0; anchor **411.97 ms**, completed, 768 transfers / 1,610,612,736 bytes, no pending work; focused pytest **42 passed, 1 pre-existing syntax warning**; ledger conservation and survey comparison exact; legacy control comparison passed; and the complete non-budget `analyze()` result on each immutable profile was identical to the entry revision. `git diff --check` passed. The launch-ledger SHA-256 values are `87184af2b70e7afcb69310957349bf8b392924c25f2fecaf5e2b6054b252de52` (rank 0) and `f782e72b75e44f4ed5decb44524d8dd8378af9bce626bc1053e9a76ad4ea6d0b` (rank 3).

One intermediate ambiguity test **failed its error-message assertion**: the reader refused the duplicated gap but returned a generic missing-witness message before reporting its multiplicity. I removed the redundant early multiplicity check. The final probe and focused tests confirm the refusal identifies two gaps.

Additional, non-required legacy check: `"$P" -B -m pytest "$W/tests/unit_tests/profiler/test_target_dense_residuals.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/legacy"` — **21 passed, 20 failed**. I repeated the suite with the entry-revision modules preloaded using `PYTHONPATH="$S:$PYTHONPATH" "$P" -B -c 'import baseline,sys,pytest; [baseline.baseline_module(n,n) for n in ("analyze_nsys_launches","target_dense_residuals")]; sys.exit(pytest.main(sys.argv[1:]))'` and the same pytest arguments, using `--basetemp="$S/baseline-legacy"`. The same 20 test IDs failed for the same reason: the policy pins `trace-fidelity-target-reductions/megatron/profiler/core020_capture.py` to `a50a7360…`, while that external file hashes to `42057bb1…`. The source check remains enforced. No external file or policy was modified to obtain a pass.

**Remaining decisions for Claude.** Review the owner-level validation at `H/context_budget_analysis.py:17` and the gap inventory at `H/target_dense_residuals.py:51` alongside the two real ledgers. Rerun the unwrapped reports and CPU checks above with fresh outputs. There is no outstanding F002/F003 implementation blocker for the supplied profiles.

Ranks 1 and 2 have no registered diagnostic bookkeeping pattern. An otherwise ownerless activity there is refused; the implementation does not borrow the pattern from the other CP position or treat the native/fake residual policies as qualification. A changed source, stack, gap, order, or count requires new evidence. If a future capture cannot distinguish two call sites, add an independent diagnostic call-site range or ledger before admitting either. For future collective labels, change the read-only producer `core020_capture.py::observed` to emit the active enclosing command UID explicitly, or null when standalone, alongside a separate child operation/UID. Version that instrument and test the new labels before replacing the pinned compatibility rule. No full-window, GPU, pricing-basis, or forward-order qualification was attempted.
