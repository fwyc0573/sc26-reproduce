The formal analytical subprocess now charges **768 directed CP transfers once each**, retains all **1,536 endpoint views**, and completes the step on all four ranks. Delaying only forward microbatch 0, invocation 0, round 0, edge `0→1` by 1.00 ms moved the first remote-block consumer from **0.40 to 1.40 ms**. Independent local attention stayed at **0.23–0.33 ms** in both runs.

The work was performed in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, from clean HEAD `a0969888a00af45268cbf63c7ef09c2c01a4854f`. Changes are confined to `megatron-sim-engine/`, `tests/`, and one new case evidence file. There were no pre-existing uncommitted changes. No capture code, frozen arguments, existing receipts, ticket records, or other worktrees were modified. No commit or GPU operation was performed.

**Changes, in the six agreed edits**

1. **Topology and sample binding.** `tests/integration/megatron_fidelity/analyze_target_dense_q6.py` (`bind_context_sample`, `simulate_sample`) binds the resolved attention settings and explicit compute costs to the original rank sidecars and prepared traces. It checks case, topology, rank, measured ordinal, ordered source commands, inclusive timing basis, and digests. `tests/integration/megatron_fidelity/simulate_trace_step.py` passes `case.cp` to the existing group constructor and verifies the prepared rank files before replay. Rank-local children stay out of the representative stage schedule. In `megatron-sim-engine/src/core/simu_engine.py`, adding `cp` to both F/B entries of `CMD_SUBOP_PARALLELISM` opens the previously closed TP1/EP1 gate.
2. **Endpoint normalization.** The new `megatron-sim-engine/src/core/context_attention.py` defines `Endpoint` and the two wire directions: `isend → send_cp`, `irecv → recv_cp`. In `simu_engine.py`, the profile and trace readers defer CP launches to their exact rank, command and batch. This prevents either reader from pricing a raw launch, treating `duration=0.0` as a link cost, or converting host gaps into compute. The operation tables register CP P2P with recorded peers; steady-state P2P fusion is restricted to PP. The unproduced `cp_reducescatter` was removed from the engine, `megatron-sim-engine/tests/performance/compare_cc_backends.py`, and `tests/performance/reconstruct_ws256_groundtruth_profile.py`. `megatron-sim-engine/tests/unit/test_global_placement_fail_fast.py` retains its placement check using `send_cp`.
3. **Match before pricing.** `tests/integration/megatron_fidelity/context_exchanges.py` exposes the existing matcher’s validated pairs through `paired_exchanges`; `match_exchanges` still returns the capture-side counts. Both callers use the same endpoint classification, channel-order checks, and round inventory. `Transfer.request` prices the physical pair `[src,dst]` through the existing backend and keeps the full ordered CP group as provenance. `simu_engine.py` refuses unpaired CP endpoints in the ordinary queue, inferred-peer and group matching paths, before generic payload maximization. Singleton TP calls observed inside a dense forward parent have no remote edge and do not enter ring matching.
4. **Parent scheduling.** `AttentionReplay`, `AttentionGraph`, and the single registered `p2p_attention` strategy emit the remainder, local partials, nonblocking posts, matched transfers, first uses, corrections, and joins. Each rank keeps its own parent arrival time. The strategy models forward stream alternation and ordered corrections, and backward draining of both handles before dKV correction. `simu_engine.py::_schedule_context_parent` holds subsequent rank commands until their join, writes both endpoint timeline views from one prediction, and records one zero-duration coarse completion marker. This lets existing PP dependencies observe the predicted finish without charging the native parent or its waits to `compute_ms`. The legacy TP/EP scheduling path remains in use for the existing cases.
5. **Dense buckets and PP payloads.** `simu_engine.py::extract_sub_operations` checks each actual CP dense bucket’s recorded ordered membership against its rank’s DP-with-CP group before fallback pricing or singleton filtering. It retains bucket identity, offset, unpadded count, padded extent, dtype and reduction op. The formal reader checks bucket inventories across participants. Ordinary scalar reductions are not classified as buckets. The existing rank overlay already preserves captured PP extents; the change records predictor bytes and group so that preservation can be checked at the backend boundary.
6. **Export and evidence.** `simulate_trace_step.py::attention_report` exports transfer identity, both endpoint records and parent reference intervals, predecessors, readiness, finish, and timing provenance. It verifies each expected timeline view exactly once, checks parent completion against its join, and checks the rank queues, blocked state, pending joins, and communication pool before declaring completion. Observed-inclusive and predicted parent elapsed are separate fields. The new `tests/unit_tests/profiler/test_context_attention_simulation.py` exercises the formal subprocess, targeted perturbation, invalid inputs, and CP4 peer selection. The new [CPU evidence file](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_simulator_structural_cpu_20261125.json) records the measured test outcomes, source and report hashes, per-case comparisons, and unchanged failure IDs.

**Acceptance results**

| Item | Result | Expected and observed |
|---|---|---|
| 1. Visibility | PASS | Both F/B dimension entries contain `cp`; both phases produce endpoint views at TP1/EP1. The base report has 256 forward and 512 backward directed transfers. |
| 2. Decisive perturbation | PASS | The backend observer delegated to the real analytical predictor. Exactly one request changed: its cost rose from 0.17 to 1.17 ms. The first dependent partial moved from 0.40–0.50 to 1.40–1.50 ms; the independent partial retained both endpoints of its interval. |
| 3. Frozen-shape fixture | PASS | 768 unique charges; 1,536 endpoint views; 1,610,612,736 sent bytes. CP and DP-with-CP groups were `[0,1]` and `[2,3]`, while plain DP was singleton. Each rank recorded a two-rank reduction; the synthetic padded 40,000,000-byte bucket cost 0.29 ms. PP stayed `[128,1,4096]` BF16 from source through preparation to the 1,048,576-byte predictor request. Completed ranks `[0,1,2,3]`; zero unmatched transfers and no pending joins. |
| 4. Rejection before export | PASS | Eight invalid samples produced no `simulation.json`: wrong peer, crossed invocation, crossed round, missing terminal send **and** receive, differing endpoint shapes, and missing/singleton/wrong-stage bucket groups. Each error identified the rank and transfer or bucket. In the separate CP4 check, rank 2 sent to 3 forward and 1 backward; both phases refused guessed peer 0. |
| 5. Existing cases | PASS on available real input and six synthetic comparisons; five real comparisons NOT RUN | Complete rank operation lists, extents, memberships, predictor requests and durations, and step completion matched before and after. Input provenance is detailed below. Existing overlap, padded-bucket and placement checks passed. |
| 6. Suites | PASS for no new failure; both full suites remain red | Engine: **187 passed, 9 failed, 3 errors** before and after. Profiler: **837 → 848 passed**, **21 failed, 1 error** both times. Exact failed/error node IDs matched. No hashes were refreshed and no tests were skipped to obtain the comparison. |
| 7. Report | PASS | The two formal exports were checked for actual endpoint views, predecessor finish versus node readiness, join-derived parent elapsed, native reference intervals, compute-only accounting, and no pending work. A separate replay using retained dense pipeline ordering, including steady-state PP fusion, completed with 768 transfers; all 16 downstream PP sends started at or after the relevant parent join. |

**Legacy input provenance.** For `dense`, the real comparison used every rank’s `business.json` and `rankN.txt` under `/data/ycfeng/tmp/sc26-dense-compare-inputs-20261119/target_dense_timing_fit_20261119zzdj_rankN/rankN/`. The staged manifest was verified. All ten repetition-0 `event_on_nvtx` samples, ordinals 5–14, matched on the formal subprocess route, including all 180 predictor requests. This was a diagnostic capture, not a rerun of the released numerical comparison.

| Legacy case | Complete local real input | Separate synthetic HEAD → working-tree result |
|---|---|---|
| `dense` | Ten `zzdj` samples above | 35.27 → 35.27 ms; 18 matching requests |
| `expert_replicas` | NOT RUN; located a rank-0 business report, not all eight timed rank inputs | 72.06 → 72.06 ms; 130 requests |
| `tensor_parallel` | NOT RUN; located a rank-4 business report, not all eight timed rank inputs | 74.23 → 74.23 ms; 196 requests |
| `dense_overlap` | NOT RUN; `/data/ycfeng/tmp/b3m2-gpu-20261125a/repetition0_off_samples` has bucket observations without the complete timed parent step | 34.87 → 34.87 ms; 20 requests |
| `expert_replicas_overlap` | NOT RUN; no complete local timed rank set identified | 36.86 → 36.86 ms; 136 requests |
| `dense_te_cp1` | NOT RUN; no complete local timed rank set identified | 34.98 → 34.98 ms; 8 requests |

The six supplemental comparisons used case-specific topology and microbatch counts, with synthetic PP, TP/EP, DP and overlap records as applicable. Both revisions received identical prepared inputs. An initial synthetic expert-overlap probe placed a bucket before its zero-duration expanded trigger marker; **both** revisions refused the negative launch offset. The reported comparison places the synthetic launch at the trigger boundary and completes on both. No engine behavior was changed for that probe.

**Executed verification.** Commands ran from the assigned root with Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2, CUDA hidden, and H800 analytical configuration. `S` below is the assigned private scratch directory. Use a fresh output directory when repeating an exclusive-write probe.

```sh
S=/data/ycfeng/tmp/codex-implement/67a363a7-f049-4f5d-9654-c3662dadadc4
source "$S/env"
V=/data/ycfeng/tmp/codex-review/e0cb61d3-df8a-495f-a390-7073bfe67f83/tmp/spec-axis-verification
"$P" -B "$V/paired.py" "$S/pair-before" > "$S/pair-before.json"
```

The pre-edit probe reproduced the original defect: with 1,536 source endpoints and with none, both arms exported zero CP views and finished at 51.07 ms.

```sh
"$P" -B -m pytest -q tests/unit_tests/profiler/test_context_attention_simulation.py tests/unit_tests/profiler/test_target_overlap_simulation.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_global_placement_fail_fast.py -p no:randomly -p no:cacheprovider --basetemp="$S/acceptance" > "$S/acceptance.log" 2>&1
```

Items 1–5 and 7: **75 passed**. For item 6, the following commands ran once with `t=before` before source edits and once with `t=after` on final source:

```sh
"$P" -B -m pytest megatron-sim-engine/tests -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp="$S/engine-$t" > "$S/engine-$t.log" 2>&1
"$P" -B -m pytest tests/unit_tests/profiler -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp="$S/prof-$t" > "$S/prof-$t.log" 2>&1
```

Both full suites exited 1 in both states. The engine failures/errors concern missing collective-sim code/profiles, a missing simulation-input directory, and missing imports including `pandas`. The profiler retains 20 residual-policy hash failures, the order-sensitive shutdown failure, and the collection error in `test_scaling_replay_cache_paths.py`.

```sh
# Real dense inputs: run once with t=before, then with t=final.
PYTHONPATH="$S/observer:$PYTHONPATH" REQUESTS="$S/$t.requests" "$P" -B "$S/regression.py" "$t" > "$S/reg-$t.log" 2>&1
cmp "$S/before.requests" "$S/final.requests"
cmp "$S/reg-before.log" "$S/reg-final.log"
# Supplemental six-case comparisons against a read-only archive of the original revision.
mkdir -p "$S/base-tree"
git archive a0969888 -- megatron-sim-engine tests/integration/megatron_fidelity tests/performance tests/unit_tests/profiler/test_target_overlap_simulation.py | tar -xf - -C "$S/base-tree"
(cd "$S/base-tree" && PYTHONPATH="$S/observer:$PWD/megatron-sim-engine:$PWD" "$P" -B "$S/six_cases.py" six-head > "$S/six-head.log" 2>&1)
PYTHONPATH="$S/observer:$PYTHONPATH" "$P" -B "$S/six_cases.py" six-final > "$S/six-final.log" 2>&1
"$P" -B "$S/pipeline_order.py" > "$S/pipeline_order.log" 2>&1
"$P" -B "$S/verify_cp2.py"
git diff --check
```

These checks passed. `verify_cp2.py` cross-checked raw results and wrote the new evidence file, SHA-256 `09516db7094be257069801da7fd4b6225971d5b4f2a71caf0951b1768bbe0caf`.

**Review handoff.** Inspect `p2p_attention` for the two local handle dependencies and correction order, `_schedule_context_parent` for the join back to the pipeline, and the bucket check before group fallback in `extract_sub_operations`. Rerun the 75-test command with a fresh `--basetemp`; the most discriminating single test is `test_one_edge_moves_only_dependent_attention`.

No record-contract extension or material scope decision was needed. This is structural evidence only. The fixture places a 0.13 ms non-attention remainder at parent entry and assumes 0.10 ms per local partial and 0.02 ms per correction. Native CP transfer completion, independent compute budgets, and numerical agreement were **not measured**. The ten-sample formal admission is unchanged. When the native rank files become available, Claude can replay the structural sample with its sidecars and explicitly identified assumptions; ticket 03 still needs qualified compute inputs and a matched native timing window.
