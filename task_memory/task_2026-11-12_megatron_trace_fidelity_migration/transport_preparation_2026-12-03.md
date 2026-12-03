# Track A CPU transport preparation — 2026-12-03

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Implemented and CPU-verified fixed complete-path initialization; retained startup guarantees and rank/mode diagnostics; compared a changed full acquisition with a smaller diagnostic contract. Date is UTC. |

## Result and scope

**CPU deliverable complete: 73 targeted checks pass. Recommend one changed full acquisition through the existing runner/reader, subject to the lead's explicit resource decision, rather than first building a new small-control contract.** No GPU execution is authorized or performed by this slice.

Baseline `69bb336`; `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`; `H=C/tests/integration/megatron_fidelity`; this task directory is `T`. Scratch `S=/data/ycfeng/tmp/transport_preparation_20261203`. The user's **恢复必要准备 (Recommended)** answer supersedes only the old CPU-preparation ban; it does not change measurement meaning or acceptance. The lead owns acceptance, Git and GPU decisions.

Changed files:
- `H/cp_p2p_benchmark.py`
- `C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py`
- This new report; private scripts/logs remain in `S`.

No protocol/profile/clock/spending/approval code, existing task record or original frozen evidence was edited. No SQLite read, full analyzer, historical suite/review, GPU/platform/authentication, SSH, cloud read, installation, recursive delegation or Git/index/ref mutation occurred. The latest requirements reopening was reread. Existing unrelated untracked paths were preserved.

## Evidence, implementation and limits

The original bootstrap executed all-reduce, bidirectional P2P/default-stream Work wait and Gloo barrier/broadcast. It did not execute the actual consumer-stream Work wait, int16-view `torch.index_select` with the exact offsets/result shape, submission-eligibility path, polling/no-poll observation tail, or result readback before registered waves. The source-level finding and direct-test seam were sent to the lead before edits.

The authentic A report/proposal identifies first consumer spans **57,238,070 ns** and **57,040,238 ns**, including **33,633,814 ns** and **33,407,806 ns** of `cuLibraryLoadData`; subsequent consumer scopes are about 44 microseconds. These are retained observations, not new extraction. The omission supports initialization. It does **not** establish that initialization fixes the minimal startup deadline miss, later posting variation, missing post-eligibility negatives, sham mismatch or directional-reference gaps.

The producer now reuses the **same wave body** in a fixed initialization phase, then the unchanged registered phase:

- Initialization takes repetition 0 and the first existing `WARM_PAIRS` pair: trials **-4 then -3** in schedule order. Exactly **30 waves**, two for every existing condition: A eight conditions, B two, C four, D one. Every rank executes 12 active initialization observations, covering both direct roles, its actual bidirectional parity, minimal polling/no-poll paths and the profile one-poll path.
- Initialization fully drains consumer work, readbacks, calibration tails and all-rank barriers. Its observations remain in the existing mode log as `T05 initialization: <JSON>` with explicit **rank and mode**; NVTX uses **t05-init**. Registered JSON schema and **t05** scopes are unchanged. The existing profile reader selects `t05:%` and does not treat initialization as registered slots.
- After initialization output and a barrier, profile baseline calibration and **all original 675 waves per mode** execute. All five warmups, ten retained trials, three repetitions, original identities and denominators remain. The registered wave body is AST-identical to baseline except for its record destination; `rendezvous` and `probe_then_sync` are AST-identical.

The original all-reduce -> bidirectional batch -> default-stream Work.wait -> first barrier/broadcast -> helper/main affinity sequence and exact baseline anchor/probe keys are retained and asserted. Native batch/Work/consumer identity, ready-marker position, source/provenance checks, thresholds and 16 polls / 160 microseconds / at least 10-microsecond spacing remain unchanged. There is no flag, alternate benchmark, device gate, CUDA graph, outcome-selected exclusion, retry-until-stable rule or new reader/registry.

CPU proves execution/order/identity, not H800 startup improvement, complete hardware initialization, effective-post alignment, consumer latency or fresh formal admission. Original A negatives and clock **1000 ns FAIL / 250000 ns provisional only** remain unchanged. Ticket 05 stays 5/9; spending remains unapproved.

## Exact CPU verification

Python **3.12.13**, `/data/ycfeng/envs/megatron-core020-cu130/bin/python`; no installs. Setup is saved verbatim at `S/env.sh`:

```bash
export C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
export H="$C/tests/integration/megatron_fidelity"
export S=/data/ycfeng/tmp/transport_preparation_20261203
export P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export TARGET=/data/ycfeng/tmp/megatron-target-685fb8b
export PYTHONPATH="$TARGET:$H:$C/megatron-sim-engine:$C"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM
export TMPDIR="$S/tmp" XDG_CACHE_HOME="$S/cache" MPLCONFIGDIR="$S/mpl" TORCH_HOME="$S/torch" TRITON_CACHE_DIR="$S/triton" TORCHINDUCTOR_CACHE_DIR="$S/inductor"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
cd "$S"
```

Final command, after the lead's rank/mode and bootstrap-assertion corrections:

```bash
"$P" -B -m pytest -c /dev/null -p no:cacheprovider --rootdir="$S" --basetemp="$S/tmp/final" \
  "$C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_worker_rendezvous_and_consumer_order" \
  "$C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_work_probe_preserves_only_pre_call_negatives" \
  "$C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_registered_pair_transition" -q
"$P" -B "$S/inspect_local_evidence.py" > "$S/local_evidence.json"
git -C "$C" diff --check -- tests/integration/megatron_fidelity/cp_p2p_benchmark.py tests/unit_tests/profiler/test_cp_p2p_benchmark.py
```

| Check and expectation | Observed | Result/evidence |
| --- | --- | --- |
| Red-capable direct capture before producer fix: complete initialization before baseline | 0 observations versus 4 expected | Expected FAIL, `red_scope.log`: 1 failed / 1.33s. Earlier red run reached the missing-phase direction mismatch: `red.log`, 1 failed / 1.50s. |
| Initial fixed producer direct cases | 64 passed / 3.79s | PASS, `green.log`. |
| Immediate polling and real eight-rank Gloo neighbors | 9 passed / 6.89s | PASS, `neighbors.log`. |
| Final corrected direct + neighbors | **73 passed / 7.75s** | PASS, `final.log`; 64 = eight ranks × four strata × two submission-query outcomes, each exercising both modes. |
| Fixed selection and source invariants | 675 registered, 30 initialization, 12 active initialization per rank; original wave body and direct helpers unchanged as stated | PASS, `inspect_local_evidence.py`, `local_evidence.json`. |
| Bounded whitespace check | exit 0 | PASS. |

Direct tests assert registered record keys, separate rank/mode initialization evidence, hook restoration, exact native parity/Work/consumer order, polling limits, deadline chronology, bootstrap order and baseline keys. No hardware service-price pass is inferred. All tests run from scratch CWD with no source-tree bytecode/cache writes. Reproduction should use a fresh scratch/basetemp path rather than overwriting retained logs.

## Fixed prospective choice and actual costs

### Recommended: changed full acquisition, existing contract

Use **one eight-H800 node**, all ranks 0–7 and pairs [0,1], [2,3], [4,5], [6,7]. Same BF16 **32 MiB per direction**, transport/runtime/affinity recipe, two independent launches (**minimal**, **profile**), original ordering and **675 waves per mode**. The sole measurement-preparation change is the verified fixed **30-wave initialization per mode**. Total execution: **1,410 waves**, of which 1,350 belong to the registered acquisition. Keep every original trial and every failure.

This is a **changed acquisition**, not an unchanged retry. It tests whether the demonstrated startup omission matters while also exposing the still-open posting, negative-poll, six-pair sham and directional-reference failures under the actual formal schedule. It promises none of those outcomes. Do not additionally move readiness or reorder references in this candidate: those would make separate changes whose effect this CPU deliverable has not established.

Existing execution/admission route: `submit_cp_p2p_benchmark.py -> run_cp_p2p_benchmark.py -> cp_p2p_benchmark.py`, then `analyze_cp_p2p_benchmark.py` and the existing evaluator. Use a **new marker/plan bound to current sources**; never rewrite the old registration or historical verdict. No selector, reader, schema or approval-registry change is needed. A successful job still does not qualify a price or authorize spending: unchanged full completeness, floors, probe/sham, skew and independent-bounds gates apply.

### Alternative, only if separately approved: smaller diagnostic contract

The minimum fixed panel that retains all hypotheses and all **six warm probe/sham opportunities per cell** is: the same eight ranks and 15 conditions, three repetitions, four paired trials **(-4,-3,-2,-1)** plus one diagnostic trial **0** per condition. Thus **225 waves per mode** (180 warm comparisons + 45 diagnostic trials), plus 30 initialization waves per mode, **510 executions total**. Less rank/condition coverage cannot test all four-pair contention or both directional reference pools; fewer warm pairs cannot exercise the present six-pair requirement. One diagnostic trial per repetition can expose failure but cannot establish a retained-population tail or an 8/10 cell floor.

If selected, fix adjacent reference-block ordering prospectively: each pair's `(A0,A1,C)`, `(A1,C,A0)`, `(C,A0,A1)` across the three repetitions; similarly `(B0,B1,D)`, `(B1,D,B0)`, `(D,B0,B1)`. Within every block retain the stated five trials in order. Keep original condition identities, no fitted offsets or post hoc matching expansion. This tests the adjacency hypothesis as a separate design, not as an already proved repair.

**Missing support / minimum future change:** the current producer generates `schedule()` and the runner/analyzer require equality with the full plan, so they do not execute/admit this subset unchanged. An explicitly diagnostic-purpose, frozen schedule would need to be threaded through the existing producer/runner, and a narrowly separated diagnostic reader would reuse `Profile.endpoint`, `wave_outcome`, `probe_qualification` and `joint_prediction` without invoking full-schedule admission. It must reject use as a formal transport/spending receipt. This is an expanded schedule/admission contract, not a missing general transport stack. No such selector, format or reader was implemented. The small panel cannot masquerade as the full 675-wave acquisition or formal admission.

### Measured timing versus proposed cap

Only existing local retained JSON/report/log evidence was used; no SQLite or platform query:

| Quantity | Evidence/value | Limit |
| --- | --- | --- |
| Full minimal scheduled window | rank0 first deadline -> last measurement barrier: **4.697612381s** | Excludes initial runtime setup and final teardown; includes the retained first deadline failure. |
| Full profile scheduled window | same landmarks: **4.625522132s** | Excludes export and final teardown. |
| Between those windows | last minimal measurement barrier -> first profile deadline: **88.849102504s** | Observed same-host RAW elapsed interval, not a breakdown of setup/export; includes launch-transition work. |
| First minimal deadline -> last profile measurement barrier | **98.172237017s** | Not the total allocated runtime. |
| Smaller-panel body estimate | 225/675 × combined full windows = **3.108s**, versus **9.323s** full | Linear planning estimate only, not measured control runtime; initialization/first-touch differs. Saving only about **6.215s** of scheduled work. |
| Existing allocation | plan: **8 H800, 64 CPU, 256 GB requested**, codesign, one non-preemptible replica | Archived platform receipt reports 250 GiB limit; reuse the existing request, no live quota claim. |
| Proposed one-attempt cap | **15 minutes from worker start, 8 H800 = 2 GPU-hours** | **Proposed cap, not measured runtime or approved spending.** Exclude pending queue time; include setup/capture/export/publication while allocated. |

The two observed scheduled windows total only about nine seconds, versus an approximately 89-second launch-transition interval. Therefore a new small-control contract saves little measured body time while adding implementation/admission risk. **Prefer the changed full run.** Initial setup, export and complete allocated duration are not separately timed in the inspected retained records. The launcher spans submission at Dec2 17:05:25 to success at Dec3 07:58:49 local time, which includes unknown queue time and must not be called GPU runtime. The 15-minute cap is a concrete approval proposal with margin, not a runtime prediction derived from that queue span.

Evidence: `T/test_report_2026-12-03_p2p_32mib_h800_1128f.md`, `T/t05_p2p_platform_h800_1128f.json`, `/data/ycfeng/tmp/launch_h800_1128f.log`, and archive `/data/ycfeng/tmp/t05_p2p_h800_1128f/{minimal-0.json,profile-0.json}`. Selected JSON SHA256s and arithmetic are in `S/local_evidence.json`. The allocation settings also remain in `H/submit_cp_p2p_benchmark.py`.

### Exact prerequisites and stop conditions

Before any allocation: lead accepts source/test diff; freeze a new current-source plan/marker using the unchanged builder; CPU-check exact runtime/library/source paths, 675-wave schedule, registration equality, and archive destinations; verify offline dependencies/Nsight support and local-source mount recipe; then the lead separately performs authorized auth/quota checks and keeps the launcher alive. No GPU is allocated to wait for missing CPU prerequisites. The 73 tests establish the changed producer path; a fresh full-plan preflight and source freeze were **not executed** by this delegate.

Approve or revise the **one-run, eight-H800, 15-minute/2-GPU-hour cap** before submission. Keep the initializer, complete original capture and negative outcomes, then perform existing CPU analysis after release. No selected-wave rerun, stabilization loop or automatic second acquisition. If the cap is reached, retain partial evidence and use the prescribed stop procedure; do not silently extend the allocation. If startup passes but other predicates fail, identify their actual witnesses and choose the next bounded measurement change rather than claiming this repair resolved them. No device gate or changed effective-post meaning is proposed.

## Check-progress: bounded slice completion

### 1. Planned work status

**PASS 3 | BLOCKED/FAILED/SKIPPED 0 | TODO 0** for this delegated CPU slice only: source finding/lead notification; verified producer/test delivery; fixed control comparison with budget/prerequisites. Ticket 05 criteria are not advanced.

### 2. Drift detection

Window: this assignment through final 73-case verification. Frontier: Ticket 05 startup preparation and the next explicit resource decision; B and Ticket01 remain independent lead-owned work.

| Pattern | Verdict | Evidence |
| --- | --- | --- |
| D1 Tooling polish | CLEAR | One existing direct test and two immediate neighbor nodes; stop after passing checks. |
| D2 Retry loop | CLEAR | One producer fix; red-capable test before it, green afterward. Lead's two concrete omissions corrected once. |
| D3 Side work | CLEAR | Only the assigned startup omission and prospective execution choice. |
| D4 Stalled parallel frontier | CLEAR | No new dependency on B/Ticket01 and no duplicate delegation. |
| D5 Scope growth | CLEAR | No new selector/reader/schema/registry or generic benchmark. |
| D6 Analysis sprawl | CLEAR | Delivered code and compared actual measured body cost, then stopped exploration. |
| D7 Off-route | CLEAR | CPU reopening honored; GPU and expanded contract unimplemented. |

S1–S6: no remaining slice defect. The old preparation-ban paragraph is historical; current requirements record its explicit supersession. Attribution: none.

### 3. Route correction

**Branch A:** no delegate changes to governing records. No drift behavior to stop. Lead accepts/commits the bounded fix, chooses the proposed changed full acquisition/resource cap or another explicit course, then continues the overall task. Do not introduce a small-control contract merely because it was considered first.

### 4. Three points requiring attention

1. The full acquisition is now meaningfully changed by initialization, and the existing body is cheap relative to the observed launch transition.
2. CPU correctness is not a positive hardware measurement; posting/poll/sham/skew and clock failures remain open.
3. The next actual prerequisite is lead acceptance plus a concrete GPU scale/time decision, not more historical testing or a mandatory new reader.
