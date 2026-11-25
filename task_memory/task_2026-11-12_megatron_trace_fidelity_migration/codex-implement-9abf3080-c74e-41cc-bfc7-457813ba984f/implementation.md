**Corrections A–E are implemented and verified on CPU.** A frozen budget remains usable after reported source edits; a qualified two-step pilot can produce an overlap report but cannot supply prices. The forward graph and its lane composition are unchanged. No GPU, cloud, commit, or sibling-worktree action was taken.

The working root `W` was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch `trace-fidelity-cp2-budgets`, HEAD `8603346`. The tree was clean on entry. Writes stayed within `H=tests/integration/megatron_fidelity`, the named evidence file in `T=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, and private scratch. The regenerated [CPU evidence](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_attention_budget_cpu_gates_20261125.json) has SHA-256 `ddfdda2e3863de69f179c40730995db366a1eacb0ccd9a17ac324a5bd257d866`.

| Correction | Changes and observed result |
|---|---|
| A — source binding | `H/context_budget_diagnostic.py::budget_source_paths` extends the operand classification. `H/context_budget.py::{freeze,bound_budget}` retain each diagnostic snapshot, the freeze snapshot, per-rank differences, input digests and sample seals. `bound_budget` returns prices and drift; `H/simulate_trace_step.py` consumes the prices, and `H/analyze_target_dense_q6.py::analyze_formal` reports drift beside `context_native`. **PASS:** independently changing a scratch copy of `simu_engine.py`, `context_budget_analysis.py`, or `analyze_target_dense_q6.py` admitted identical prices and named the changed file. Each of nine immutable-file changes was refused by path. A differing rank-1 simulator hash was listed and admitted at freeze. A separate CLI freeze reproduced the samples, cells, held-out comparisons, overlap summaries, and ledger contents. |
| B — step windows | New `H/context_budget_protocol.py` reads warmup, measured count, and compute limit from the released Dense timing matrix referenced by `target_dense_timing_matrix.DEFAULT_MATRIX`. `measured_window` checks `case.steps` after operand-window selection; `budget_windows` splits the formal measured window once. `H/analyze_target_dense_q6.py::{capture_samples,bind_context_sample,simulate_sample}` use the window or case count for trace selection, offsets and full-window admission. **PASS:** formal training steps were 5–9, held-out steps 10–14; a 14-step formal case was refused by case name with its conflicting counts. Missing `case.steps` produced an explicit error. |
| C — pilot and overlap | `H/target_dense_fake_work.py` records `pilot_steps` and the process’s actual `CUDA_DEVICE_MAX_CONNECTIONS`, including null if unset. Its CLI and `H/context_operand_runtime.py::ContextOperands.replay` use the same pilot admission rule. `H/context_budget_analysis.py::forward_overlap` intersects the two lanes’ device interval unions. `H/context_budget.py::report_profile` uses the same attribution as freeze and reports per-parent role counts, sums and unions, per-invocation overlap, exclusions, and pooled fractions. **PASS:** the pilot’s first two forward invocations had identical lane durations (0.5 and 0.6 ms), but overlaps of **0.5 ms / 100%** and **0 ms / 0%**. Across 64 invocations, min/median/max were **0 / 0.5 / 1**. Report-only wrote no ledger or budget. Both freeze and binding a purported full budget with re-digested pilot inputs refused it as report-only. The retained first-half CPU pilot qualification also opened through the real operand constructor with `nvtx` and one warmup. |
| D — held-out readiness | `H/context_budget.py::{compare_held,readiness_summary}` compare signed local-ready timestamps against observed and occurrence-graph readiness. Exposed waits remain visible, including when clipping would hide a position error. Each landmark uses the protocol compute limit times that parent’s measured active time; both compute-envelope conditions retain their prior scales. The file records maximum and empirical 95th-percentile absolute fractions and signed medians by invocation, separately for each stage, position, pass, exchange and comparison basis. **PASS:** on a 28.855575 ms parent, the limit was 1.442779 ms. A 1.154223 ms shift (4%) passed; a 1.731335 ms shift (6%) failed. Compute union stayed unchanged to floating-point precision in both controls. |
| E — formal limitations and evidence | `H/analyze_target_dense_q6.py::analyze_formal` emits one simulation limitation each for `event_on_nvtx` and `active_on_nvtx`, explaining why CP scheduling needs the qualified, unprofiled `event_on` trace. `H/probe_context_budget.py` exercises A–E, including formal report assembly separately from real-data admission. The named JSON evidence was regenerated and its recorded implementation hashes were checked against final bytes. |

These are all nine changed or new source files plus the evidence file. The only changed symbol in the first-half operand runtime is the replay constructor’s pilot admission. Copy ordering, preload, the exchange wrapper, the diagnostic role mapping, and the simulator graph were not edited. The budget format is now `qualified-cp-role-medians-v2`; the earlier synthetic v1 file does not contain the new measurements.

**Budget source policy.** Nine files gate consumption, in addition to the bound operand manifest and released qualification digest:

- `H/frozen_cases/dense_te_cp2.json`.
- In the pinned target: `pretrain_gpt.py`, `megatron/training/training.py`, `megatron/core/extensions/transformer_engine.py`, `megatron/core/pipeline_parallel/schedules.py`.
- In installed `transformer_engine/pytorch/attention/dot_product_attention`: `context_parallel.py`, `backends.py`, `dot_product_attention.py`; in installed Torch: `torch/distributed/distributed_c10d.py`.

The 29 reported sources are:

- In `H`: `context_operands.py`, `context_operand_runtime.py`, `target_timing_cases.py`, `capture_target_native.py`, `target_work_audit.py`, `run_target_overlap_operands.py`, `qualify_target_dense_operands.py`, `target_dense_fake_work.py`, `target_dense_replay.py`, `target_reduction_capture.py`, `dense_reduction_replay.py`, `audit_old_dense_work.py`, `compare_dense_work_audits.py`, `context_budget.py`, `context_budget_analysis.py`, `context_budget_diagnostic.py`, `context_budget_protocol.py`, `analyze_nsys_launches.py`, `analyze_target_dense_q6.py`, `context_exchanges.py`, `simulate_trace_step.py`, `target_dense_timing_matrix.py`.
- `megatron/profiler/{core020_capture.py,cmd.py}`, `megatron-sim-engine/src/core/{context_attention.py,context_trace.py,simu_engine.py}`, `tests/performance/analyze_nsys_cmd_kernel_breakdown.py`, and `T/target_dense_timing_plan_20261119formal2.json`.

Reported source movement does not waive input integrity: every rank’s business JSON, SQLite and launch ledger must still match their frozen digests.

**Verification.** The exact CPU environment is in `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env`: pinned Python 3.12.13, `CUDA_VISIBLE_DEVICES=` and private scratch. After sourcing that file, the principal commands were as follows; exclusive outputs need fresh paths on rerun.

```bash
cd "$TMPDIR"
"$P" -B "$H/probe_context_budget.py" --directory "$S/verified" --structural-directory "$N"
D=$S/verified
"$P" -B "$H/context_budget.py" --case dense_te_cp2 --profile "$D/rank0.json" "$D/rank0.sqlite" --profile "$D/rank1.json" "$D/rank1.sqlite" --profile "$D/rank2.json" "$D/rank2.sqlite" --profile "$D/rank3.json" "$D/rank3.sqlite" --output "$D/cli.json"
"$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile "$D/pilot/rank0.json" "$D/pilot/rank0.sqlite" --output "$S/pilot-report.json"
"$P" -B "$S/admission_checks.py"
REQUEST_LOG="$S/native.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/native-anchor"
"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/final-focus"
"$P" -B -m pytest "$W/megatron-sim-engine/tests" -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp="$S/engine-current"
"$P" -B -m pytest "$W/tests/unit_tests/profiler" -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp="$S/prof-verified"
cd "$W"
PYTHONPATH="$I0/observer:$PYTHONPATH" "$P" -B "$I0/six_cases.py" six
REQUESTS="$S/real-verified.requests" PYTHONPATH="$I0/observer:$PYTHONPATH" "$P" -B "$I0/regression.py" real-verified
"$P" -B "$S/compare_current.py" > "$S/regressions-final.json"
git diff --check
```

- **PASS:** budget probe and both CLI paths exited 0. All 49,280 activities were accounted for, including 7,680 excluded replay copies. The full fixture supplied 68 prices to 3,360 simulator nodes and passed 160 held-out parents / 3,840 landmarks. The formal CLI without a budget exited 1 before creating a report. Diagnostic `off` and `on` requests exited 2; ordinary `off` and `on` reached operand admission without importing the diagnostic.
- **PASS:** native structural anchor **411.97 ms**, **768** transfers charged once, **1,620/1,620** children reconciled. Structural fixture **96.97 / 97.97 ms**. Six synthetic cases and ten real dense samples matched the retained timelines, prepared traces, step times, and all **508 + 180** predictor requests. Focused tests: **40 passed**. `git diff --check` passed.
- **Full suites: raw FAIL; regression check PASS.** Engine: 187 passed, 9 failed, 3 collection errors. Profiler: 855 passed, 21 failed, 1 collection error. Every failure/error identifier matched `T/cp2_simulator_review2_closure_20261125.json`. During implementation the profiler suite caught a dependency on a mocked count field and then unreadable permissions on the new module; both were corrected before the final run.

**Prepared pilot commands — GPU NOT_RUN.** The evidence entry `prepared_not_executed.one_pilot_rank_replay_export_report` contains the complete worker environment and recipe. With one allocated H800, `r=0`, a fresh shared `D`, `C=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112`, and the pinned `M`, `P`, `H`, and `T`, its three commands are:

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output="$D/rank$r/diagnostic" "$P" -B "$H/target_dense_fake_work.py" --case dense_te_cp2 --rank "$r" --target-source "$M" --native-directory "$C/target_dense_te_cp2_native_inputs_20261125cp2inputs_pilot2" --qualification-report "$T/target_dense_te_cp2_operands_20261125cp2operands_pilot2.json" --timing-mode nvtx --pilot-steps 2 --warmup-steps 1 --attention-budget-diagnostic --output-directory "$D/rank$r/samples"
nsys export --type=sqlite --output="$D/rank$r/diagnostic.sqlite" "$D/rank$r/diagnostic.nsys-rep"
CUDA_VISIBLE_DEVICES= "$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile "$D/rank$r/samples/business.json" "$D/rank$r/diagnostic.sqlite" --output "$D/rank$r/overlap-summary.json"
```

Replay writes the pilot business report, rank trace and `.nsys-rep`; export writes SQLite; the last command writes only the overlap-summary JSON. The pilot inherits `CUDA_DEVICE_MAX_CONNECTIONS`. The pilot, full replay/export, and freeze recipes all passed `bash -n`.

**Handoff to Claude.** Review the two readiness comparisons in `compare_held`, the device-interval intersection in `forward_overlap`, and the shared pilot admission rule. The final budget probe and exact-ID comparator are the main checks to rerun. Neither the real pilot nor the full qualification JSON was present at the registered path in this worktree. Once the pilot qualification and its released owner receipt are available, the next decision is whether the measured fused kernels overlap enough to support the existing graph. The CPU fixtures establish that the report distinguishes overlap from serialization; they do not establish which occurs on H800.
