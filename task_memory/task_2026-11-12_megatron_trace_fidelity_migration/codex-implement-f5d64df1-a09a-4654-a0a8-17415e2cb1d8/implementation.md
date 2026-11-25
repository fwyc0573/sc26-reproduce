The bound `dense_te_cp2` replay now rejects every demonstrated false success before writing `simulation.json`. The unchanged native sample still completes in **411.97 ms**. Both fixture perturbations still move the step from **96.97 to 97.97 ms**. All required checks finished; final acceptance remains with Claude.

Work was performed in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator` at `618db65`. Changes are confined to the engine, tests, and the one authorized [closure evidence file](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_simulator_review2_closure_20261125.json). Its SHA-256 is `2797c646a66c143054f2fbf4f7b6d27a5910ef7efdf8925632f8ab8057db9688`. It contains input and output hashes, individual diagnostics, predictor observations, suite identifiers and rerun commands. No commit, capture, stored-hash update, GPU run or other task-record edit was made. The untracked `codex/review_request_cp2_operands_design_1125.md` appeared independently and was left untouched.

| Finding | Change and observed check |
|---|---|
| F008 — membership and producer | The shared classifier resolves memberships from engine placement and admits the frozen parent/group/primitive combinations in one table. On native and fixture inputs, false singleton and wrong-pair embedding declarations failed at rank 0, `dp_allreduce`, child 1; the optimizer equivalents failed at rank 0, `optimizer_step`, child 0. A rank-0 broadcast naming root 1 failed at `get_batch`, child 0; moving it to `optimizer_step` failed at child 1. With a real CP2×TP2 placement, declaring `[0]` could not hide the resolved `[0,1]` TP group. The correctly declared mixed TP operation also remained unsupported. |
| F003 — one-element buckets | A DP reduction under `dp_allreduce` is a dense bucket regardless of size. Both stripped-label variants failed at rank 0, `dp_allreduce`, child 2 on both inputs. The labelled control produced six dense views, including two four-byte views; the real four-byte model-group optimizer reduction still passed. |
| F011/F012 — raw binding and duplicate diagnostics | Binding compares every parsed command field, owner and command name after independently calculating the documented batch-ID rebase. A prepared-only PP extent change failed at rank 1, `send_forward`, batch 0, command ordinal 2, identifying `input__shape`. A prepared-only batch swap also failed at binding. Duplicating the finalize parent reported rank 0, `dp_allreduce`, duplicate batch 0. |
| F009 — peer agreement | Physical all-reduces must agree on ordered members, element count, dtype and operator; PP peers must agree on extent and dtype. Pricing uses the agreed operand. Halving rank 0's embedding extent, changing its optimizer SUM to MAX, or halving only rank 1's PP send each failed on both input families. An instrumented backend saw **zero requests in all six runs**. Changing the PP extent consistently in source and preparation passed: rank 1's send and rank 3's receive both reported **524,288 bytes**. |
| F001 — independent reconciliation | Intake retains immutable source signatures, including nested values. Completion checks both emitted views and the request actually passed to the predictor. Halving the completed send payload, changing its nested shape, or changing the priced request each failed at rank 0, `forward_step`, child 0 on both inputs. Missing and duplicate view checks still passed their rejection tests. |
| F010 — local call ownership | Completion compares a local call with the logical rank, parent, microbatch and UID of its carrying segment. Moving rank 0's first broadcast to the optimizer or another `get_batch` microbatch failed with the source and carrier identities. Unchanged attachments and the split-parent positive control passed. |
| F006 — pipeline handoff | For bound replay, PP matching retains full arrival precision and finishes both peers from their common start. With `correction_ms=0.004`, the first rank-0 parent still finished at `4.613999999999998` ms; send arrival changed from `4.61` to `4.613999999999998`, and both peer finishes from `4.77` to `4.773999999999998` ms. All **16** forward/backward handoffs finished at `max(send arrival, receive arrival) + duration`, with no send preceding its parent. The subtick step stayed at **90.81 ms**. |
| Model-placeholder decision | Direct model-placeholder execution at CP2 now refuses the unsupported mode, identifying rank 0, `forward_step`, child 0 on both inputs. The profile-mode rejection remains in force. |

The independent native observer recorded **768 unique directed charges, each once**: 256 forward and 512 backward, totaling **1,610,612,736 bytes**. All four ranks and all 32 attention parents completed. Raw-to-export accounting matched **399, 399, 411, 411** children by rank: **1,620/1,620**, comprising 1,536 endpoint views, four dense bucket views, eight other collective views and 72 local calls. All 32 native PP views retained `[128,1,4096]` BF16 at 1,048,576 bytes. The CPU worker independently admitted the same 768 transfers and byte total without importing Torch or the scheduler.

Full precision also propagates through later timestamps. On the unchanged native export the largest difference was `53.54` → `53.54000000000031` ms; on the base fixture it was `61.16` → `61.16000000000016` ms. No other simulated field changed. The receipt records maxima for every arm, all 16 subtick handoffs, and the hash and path of [every old/new timestamp by JSON pointer](/data/ycfeng/tmp/codex-implement/f5d64df1-a09a-4654-a0a8-17415e2cb1d8/timing-deltas.json).

Changed files, relative to the working root:

- `megatron-sim-engine/src/core/context_trace.py`: `CAPTURE_CALLS`, `capture_memberships`, `read_children`, `TraceChild`, `PhysicalOperand` and `AttentionReplay` implement admission, immutable intake, peer agreement and completion checks.
- `megatron-sim-engine/src/core/context_attention.py`: retains the actual directed prediction request and separates its member list from emitted metadata.
- `megatron-sim-engine/src/core/simu_engine.py`: prices agreed operands on bound replay, preserves the PP dependency clock, identifies the logical owner of split commands, and rejects unsupported model-placeholder replay.
- `tests/integration/megatron_fidelity/context_exchanges.py`: `context_spec` shares frozen geometry and topology between worker and formal admission; `rank_commands` reports excess parents with rank and batch.
- `tests/integration/megatron_fidelity/analyze_target_dense_q6.py`: `bind_context_sample` checks all raw/prepared command fields and uses the shared specification.
- `tests/integration/megatron_fidelity/prepare_old_dense_simulation.py`: includes rank and duplicated batch IDs in the early rebase diagnostic.
- `tests/integration/megatron_fidelity/simulate_trace_step.py`: admits the bound trace before initial cost estimates and exports the CP bytes and group from the actual predictor request.
- `tests/integration/megatron_fidelity/submit_target_overlap_operands.py`: includes topology and operand-sizing imports in the worker source inventory; no job was submitted.
- `tests/unit_tests/profiler/test_context_attention_simulation.py`: covers source and prepared mutations, independent reconciliation, logical ownership and the subtick handoff through both peers.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_simulator_review2_closure_20261125.json`: new evidence file; verified byte-for-byte against the generated receipt.

| Verification | Result |
|---|---|
| Native and fixture source mutations | **PASS:** 36 expected rejections with no success export, four positive controls. |
| Completed-view, request, owner, preparation, mixed-topology and model probes | **PASS:** all 20 expected rejections; earlier rejection and reader controls retained their behavior. |
| Focused simulator and capture files | **PASS: 33 passed.** Gloo CP2/CP4 direct and batched tests and the four-rank bucket test executed. |
| Non-CP comparison | **PASS:** six synthetic cases and ten real dense samples matched both comparison baselines on per-rank operations, times, prepared rank files and predictor logs: 508 synthetic and 180 real requests. |
| Full engine suite | **FAIL as recorded:** 9 failed, 187 passed, 3 errors. All 12 failure/error IDs matched the baseline exactly. |
| Full profiler suite | **FAIL as recorded:** 21 failed, 855 passed, 1 error. All 22 failure/error IDs matched the baseline exactly. |
| Additional dense preparation test file | **2 failed, 2 passed before and after.** Both existing failures use an MPU fixture without `cp_size`; duplicate/missing-batch tests passed. The unrelated fixture was left alone. |
| Receipt assertions and `git diff --check` | **PASS.** |

For review, start with `read_children`, `AttentionReplay.from_rank_traces`, `prediction_bytes` and `reconcile`, then inspect the PP common-start calculation and the subtick test. The following commands rerun the main acceptance checks with Python 3.12.13, CUDA hidden, H800 simulator settings and private scratch. Use fresh destination names if repeating them. The receipt's `commands` array records the exact executed commands, including the full suites and both non-CP differential drivers.

```sh
source /data/ycfeng/tmp/codex-implement/f5d64df1-a09a-4654-a0a8-17415e2cb1d8/env
cd "$S/tmp"
REQUEST_LOG="$S/review-native.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/review-native"
"$P" -B "$S/source_cases.py" review-source
"$P" -B "$S/faults.py" review-faults
"$P" -B "$S/pricing.py" review-pricing
"$P" -B -m pytest "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" "$W/tests/unit_tests/profiler/test_context_exchanges.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/review-focus"
```

No implementation blocker remains. Claude owns acceptance, commits and ticket updates. The 411.97 ms result is a structural replay with placeholder costs; measured role-specific compute budgets and numerical accuracy remain ticket 03 work. No additional input defenses, parser migration or attention strategy were introduced.
