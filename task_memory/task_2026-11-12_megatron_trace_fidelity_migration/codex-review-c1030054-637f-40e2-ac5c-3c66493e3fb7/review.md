## 1. Review context

**Request.** Review Ticket 05 Slice A against Decision 1 and F005 of design review `85dfcae4`, and decide whether to launch the 8-H800 benchmark. Reviewer: `gpt-6.2-astra-azure-sys-bg`, `xhigh`, November 28, 2026.

**Resolved scope.** Working root `W=/data/ycfeng/sc26-reproduce/.worktrees/t05-p2p-32mib`. Both `HEAD` and the requested base resolve to `89c89eb9219481679c18d89588839c53ef9d6bac`; the index is clean. The review compares that commit with the working files, including untracked files that `git diff` does not show. Below, `H/` means `tests/integration/megatron_fidelity/`, `U/` means `tests/unit_tests/profiler/`, `E/` means `megatron-sim-engine/src/core/`, and `T/` means `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`.

Reviewed the two unstaged files, `H/context_readiness.py` and `H/simulate_trace_step.py`; the eight untracked files `H/{cp_p2p_protocol.py,cp_p2p_benchmark.py,cp_p2p_profile.py,run_cp_p2p_benchmark.py,submit_cp_p2p_benchmark.py,analyze_cp_p2p_benchmark.py,evaluate_t05_transport_sensitivity.py,CP_P2P_BENCHMARK.md}`; and `U/test_cp_p2p_benchmark.py`. The implementation report and its execution record are not implementation changes. I used the report, relevant callers, released PP4 traces, archived test results, and the pinned runtime as evidence. No source, Git state, or task record was changed; no job was submitted.

**Governing evidence.** I found no applicable `AGENTS.md` or `CLAUDE.md`. I used the named assignment, implementation report, `T/plan.md:533–564`, Ticket 05 at `T/tickets/05-long-cp-fit-and-pilot.md:56–59,157–161,318–333`, and the non-substitution rule at `T/requirements.md:760–773`. The named prior review is absent from this worktree; I read its Decision 1 and F005 in the sibling `trace-fidelity-cp2-consolidation` worktree at the same `T/codex-review-85dfcae4-0eb1-4d83-a414-a34b8919fb09/review.md:24–50,117–123`. Earlier four-GPU traces are evidence about exporter behavior and timing scale, not measurements of this eight-GPU workload.

## 2. Assessment

**Verdict: `changes_required`. NO-GO for the full 8-H800 acquisition.** The registered NCCL library issues a normal internal wait that the analyzer treats as an invalid PyTorch prerequisite. I reproduced the rejection without a GPU. A successful worker exit and eight exported databases would therefore not establish that the run yielded usable prices. Independently, the spending runner can accept default-kernel trace bytes as deterministic and can accept an empty file as support for a measured bound. Keep Criterion 9 unknown.

| Requested contract | Assessment |
|---|---|
| F005 partition, B-wave membership and overlap, C/D exclusion | **Satisfied in the tested reader.** Unselected A+B refuses; explicit selection gives 0.10 and 0.30 ms, respectively. Missing/late pairs, mixed orientation and disjoint device interiors refuse. Raw trials and bounds survive selection. All 25 original readiness tests pass unchanged. |
| Geometry, schedule, sentinel and interval arithmetic | **Satisfied on inspected code and CPU fixtures.** Four real groups, 33,554,432 bytes per direction, parity order, both A/B orientations, 675 attempts and 450 retained waves per acquisition. The directed formula and `0 <= E < d` checks are correct for the supplied bounds. Poison, offset-specific reads, exact Work, RAW anchors and held-out GPU markers are present. **Live endpoint reconstruction is not qualified** (F001, F006). |
| Worker and evidence retention | **Partial.** The two Python plans agree; `rjob`, 8 H800, `codesign`, mount, `umask 022` and a 56-file manifest are present. Native-route matching, profiler output placement and per-wave failure retention need changes (F004, F007, F008). Actual node behavior is unverified. |
| PP4 directed and grouped replay | **Partial.** The released graph runs with 768 directed transfers through `ReadinessBudget.service`/`bind_strategy`. C/D are compared to the maximum of two finishes under matched skew; the signed discrepancy enters once at group release. I found no halving of C/D and no mutation of the analytical table. Post-lag propagation and first-use reporting are wrong in reachable alternatives (F005, F009). |
| Joint 5% screen; unknown bounds; no kernel substitution | **Violated.** The runner evaluates joint alternatives and the ordinary default-graph path returns only a conditional hardware width. The alternate graph index and axis readers bypass the intended evidence boundary (F002, F003); exact-threshold classification also has a rounding defect (F010). |
| Historical files and regressions | **Satisfied at the checked scope.** Both protected files match the base. The 48 focused tests passed. Archived before/after results match for all 610 historical test identities; that suite had pre-existing nonpasses. No full-monorepo or live hardware pass is claimed. |

## 3. Findings

### F001 · P1 high · High confidence — The analyzer rejects NCCL’s own pre-launch wait

`H/cp_p2p_profile.py:167–193` scans **every** `StreamWaitEvent` from the start of `post` to the first NCCL kernel launch. It requires the preceding record for each wait to be `EventRecordWithFlags`. This conflates two owners. PyTorch records the caller stream for its PG prerequisite; inside group end, NCCL also makes its launch stream wait on its internal device stream. In NVIDIA NCCL `v2.28.9-1`, `src/enqueue.cc:1491–1503` calls `ncclStreamWaitStream`, and `src/misc/strongstream.cc:354–357` implements it with **plain** `cudaEventRecord` followed by `cudaStreamWaitEvent`. I confirmed the call chain in the actual registered `libnccl.so.2` by disassembly. The earlier exporter observed both plain records and stream waits (`T/test_report_2026-11-26_late_peer_event_identity.md:41–55`).

**Reproduction:** The unmodified `U/test_cp_p2p_benchmark.py:313–328` SQL fixture admits the endpoint. Keep its valid flagged c10d dependency and add an internal plain record on stream 44 at `[261,262]`, then a wait on PG stream 22 at `[264,265]`, inside `group_end` and before launch at 270. Actual: `ValueError: prerequisite is not the pinned c10d stream record`. Expected: recognize the separate internal ordering and retain the valid c10d dependency. **Impact:** normal fully observed endpoints can reject across all four strata. This is an analyzer rejection, not a claim that NCCL itself deadlocks.

**Correction and check:** Attribute the c10d record/wait to the per-operation issue scope before group end; validate NCCL-internal dependencies separately. Keep refusing missing c10d evidence, a foreign stream, or unexplained work. Test one- and two-operation batches with both kinds of wait, then exercise the reader on an actual pinned export before the full acquisition.

### F002 · P1 high · High confidence — Relabeling default sidecars admits unchanged default timings as deterministic

`H/evaluate_t05_transport_sensitivity.py:298–324,344–345,388–401,619–625` trusts the caller’s graph index and the sidecars whose hashes that same index supplies. `check_recorded_attention` checks the readback fields, and `bind_structural_sample` checks arguments and topology, but this path does not bind them to an independently released deterministic capture. `run.graph_case` subsequently controls the non-substitution guard.

**Reproduction:** Keep all eight released `structural_rankN.txt` files byte-for-byte unchanged. In scratch copies of the sidecars, change the case name, change the one differing argument (the cache directory to `...-pp4-det-cache`), and add `environment='0'`, `torch_deterministic=False`, and eight `True` module readbacks. Rehash those copies into a new graph index. `graph_from_capture` accepted the graph as `dense_te_cp2_s4096_pp4_det`; passing its returned identity to the hardware width guard with illustrative extrema `[100,103]` returned **`within`, width 0.03, no missing bounds**. This isolates the graph gate; it is not a measured 3% hardware result. Expected: those default timings can produce only a conditional result, as required by `T/requirements.md:766–773`.

**Correction and check:** Require a deterministic producer/verified release that independently binds the original acquisition, rank trace and sidecar hashes, recipe and readback. Until that exists, treat an index as structural input only. Repeat the relabeling test, including the matching cache argument; it must remain conditional or refuse.

### F003 · P1 high · High confidence — An empty evidence file qualifies an unmeasured spending axis

`H/evaluate_t05_transport_sensitivity.py:594–618` validates labels, `measured: true`, and the digest of an existing file. No reader connects that file’s contents to the axis, case, units, bounds, or approved measurement producer. The documentation acknowledges external responsibility at `H/CP_P2P_BENCHMARK.md:58`; the output does not distinguish such declarations from verified hardware bounds.

**Reproduction:** Point all five H800 axis records to the SHA-256 of the same zero-byte file and declare `traffic_residual_ms=[0,0]`. With acquisition and graph loading stubbed solely to isolate axis admission, the **real CLI axis reader and `alternatives()`** passed a complete alternative and the zero residual to evaluation. Expected: a missing measured traffic bound gives `unknown`, even when the input JSON has a valid checksum. A legitimate P2P capture cannot supply that separate missing measurement.

**Correction and check:** Reproduce each axis from a typed producer receipt, or require an independently approved bounds manifest that binds those values to reviewed sources and their scope. Where no verifier or approval exists yet, emit only a conditional width. Test empty, unrelated, wrong-case and reused evidence, including a claimed zero residual.

### F004 · P1 high · High confidence — Two captures on the same wrong transport qualify as the target route

`H/submit_cp_p2p_benchmark.py:116–128` leaves route-changing NCCL settings inherited. `H/analyze_cp_p2p_benchmark.py:32–40,172–179,203–217` accepts any channel line containing `-> ... via`, then checks that minimal and profiled runs agree. It does not establish that the route belongs to the measured peer/device mapping or matches the target workload’s transport. Pinning the NCCL library alone cannot establish either fact.

**Reproduction:** In the eight-rank SQL acquisition fixture, set `NCCL_P2P_DISABLE=1` for both modes, use the same `0[0] -> 1[1] via SHM/direct/direct` line even for rank 7, and refresh the inventory hashes. `analyze()` returned **`complete=True`** and included that line in rank 7’s receipt. Expected: an unregistered route or evidence for other devices cannot qualify the pair. An inherited override is a practical trigger; no corrupt trace is required for both runs to agree on the wrong path.

**Correction and check:** Register the target transport policy and route evidence, control or refuse conflicting inherited settings, and validate the route for each real pair and device mapping. A legitimate alternate route can be named as a separate characterization. Check that two identically misconfigured acquisitions and a copied other-pair route both refuse target qualification.

### F005 · P1 high · High confidence — A PG post lag also delays independent local compute

`H/evaluate_t05_transport_sensitivity.py:250–255,268` inserts `effective_post` after local issue/readiness, then returns the resulting posts to the ordinary strategy. `E/context_attention.py:196–207,277–285` uses those posts as predecessors of the **local** partial. Thus a lag specified as time from issue to effective transport post also stalls local work, even for independent streams with `partial_start=False` and `drain_return=False`. The separate issue and hold axes cannot express a PG-only delay in this implementation.

**Reproduction:** On the released PP4 graph with the CPU A price and independent lanes, changing only the rank post lag from 0 to 0.15 ms moved the first rank-1 **local block-0 partial** from 1.031 to 1.181 ms. Expected for a delay on the PG stream after issue: the directed transfer and its dependent consumer move; locally runnable work does not acquire that dependency. This changes the overlap and therefore can distort the whole-step width.

**Correction and check:** Give the local strategy its issued-post nodes; use the effective-post nodes as prerequisites of the directed transfers. Represent a real issuing-host or compute-lane hold only through its measured policy. Test the same lag with holds disabled and enabled, asserting local partial, link release and dependent-consumer times separately.

### F006 · P2 medium · High confidence — A late group-end return discards a proven positive service interval

`H/cp_p2p_profile.py:212–222` takes the **later** of group-end scope exit and calibrated NCCL kernel start for `P+`. In the one-kernel case with the ready-stream dependency proved, the kernel already running proves that local submission and eligibility have occurred. A descheduled Python thread can leave the enclosing scope much later. This error widens the bracket conservatively, but can make a qualifying observation unusable.

**Reproduction:** Delay only the group-end/post scope exits and the subsequent host wait/consumer submission in the SQL fixture, preserving their order and the absolute GPU kernel execution. Returned post `[357,5123]`, release `[5040,5290]`, guaranteed kernel interior `[472,5040]` ns. `service_interval()` rejected the nonpositive lower bound although the device evidence proves at least **4,568 ns**. In the archived short-case witness, all 48 group-end scopes were 75.791–106.220 µs, already wider than this plan’s 50 µs spread limit if the ready marker has finished on entry. That last observation is a feasibility warning, not a prediction of 32 MiB timings.

**Correction and check:** Use the earliest proven sufficient upper witness for the matched operation, accounting for every necessary submission if a batch contains multiple kernels, or implement the independent local gate from Decision 1. Retain the uncertainty. A delayed host return must not defeat an earlier sufficient device witness; a genuinely late fourth pair must still refuse.

### F007 · P2 medium · High confidence — Live profiling and SQLite export reintroduce the known JuiceFS bottleneck

`H/run_cp_p2p_benchmark.py:54–68,79–89` sends eight `nsys` outputs and all eight SQLite exports directly to the cloud mount. The earlier eight-rank investigation attributed an additional **500–1,200 ms** in a different native workload to direct JuiceFS profiling and moved output to worker-local storage (`T/progress.md:6592–6604`; see `H/run_late_peer.py:44–67` and `T/plan.md:184–185`). This implementation selects the same problematic destination while trying to resolve 50 µs simultaneity. The actual slowdown for this particular run is unknown.

**Correction and check:** Capture and export on worker-local `$TMPDIR`, verify closure and hashes, then copy the original reports, SQLite files and logs to the fresh cloud directory before publishing the inventory. A command-construction test should show local `--output` paths for profile and export and matching hashes for the subsequent cloud copies.

### F008 · P2 medium · High confidence — One absent trial can suppress the entire rejection report

`H/analyze_cp_p2p_benchmark.py:153–171,225–240` treats the set of rank-wave IDs as a rank-wide invariant. Removing one minimal wave from an otherwise valid rank JSON and refreshing its inventory hash made `analyze()` raise `ValueError: foreign rank, trial inventory or runtime`. No `waves[].rejected` was produced. On the SQLite side, a single absent scope slot causes every slot for that rank to be marked rejected. This conflicts with the requirement to preserve each attempted wave and its reason; unrelated valid observations are lost from the analysis.

**Correction and check:** Keep identity, digest and runtime mismatches fatal. After those pass, join each expected wave to its rank records and scopes by ID. Mark the affected wave incomplete, preserve the other outcomes, and set `complete=False`. Test two waves with one missing endpoint or one missing SQL slot; the unaffected wave must survive and the spending screen must remain closed.

### F009 · P2 medium · High confidence — The reported first consumer can be the local block that never reads the received data

`H/evaluate_t05_transport_sensitivity.py:349–380` chooses the first partial/correction carrying the release ID. With `partial_start=True`, both forward partials carry it: block 0 because of a policy hold, block 1 because it consumes remote data (`E/context_attention.py:277–287`). The existing readiness contract explicitly names forward `partial.1` as the consumer (`H/context_readiness.py:419–425`).

**Reproduction:** With the released graph, `partial_start=True` and 0.15 ms post lag, `boundary()` selected `block0/partial_attention` and reported **0.10 ms** exposed wait. The same edge’s actual `block1/partial_attention` consumer reported **0.25 ms**. This misstates the requested mechanism and can misidentify what changed on a critical edge, even when the step total is unchanged.

**Correction and check:** Identify the consumer by invocation, round, phase and semantic role; report policy-held local work separately. Assert `partial.1` for forward and the matching `correction.<round>` for backward across all hold policies.

### F010 · P3 low · High confidence — Exactly 5% can be reported as exceeding the gate

`H/evaluate_t05_transport_sensitivity.py:388–401` compares a binary-float quotient directly to `0.05`. `spending_width([200.2,210.21], [], 'H800_SXM', CASE)` returned width `0.0500000000000001` and `exceeds`; the two scheduler times differ by exactly 5%. The existing `[100,105]` test passes because that representation happens to round differently.

**Correction and check:** Apply the inclusive comparison in integer scheduler ticks, or exact decimal arithmetic at the reported precision. Do not introduce a tolerance. Test an exact decimal boundary and one tick on either side.

## 4. Verification

All probes used scratch. These definitions identify the paths used below:

```sh
W=/data/ycfeng/sc26-reproduce/.worktrees/t05-p2p-32mib
H=$W/tests/integration/megatron_fidelity
U=$W/tests/unit_tests/profiler
S=/data/ycfeng/tmp/codex-review/c1030054-637f-40e2-ac5c-3c66493e3fb7/tmp
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
SM=/data/ycfeng/tmp/stepmind-env/bin/python
D=/data/ycfeng/tmp/codex-implement/1ceef131-eb6d-46ab-be6d-c5df9a678e2a/tmp
N=/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1
export TMPDIR="$S" XDG_CACHE_HOME="$S/cache" SIMULATOR_HARDWARE_TYPE=H800_SXM
export PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$H:$W/tests/unit_tests/performance:$U:$W/megatron-sim-engine:$W"
```

| Check | Result and limits |
|---|---|
| `git rev-parse HEAD '89c89eb^{commit}'`; `git status --short --untracked-files=all`; `git diff --cached --quiet`; `git diff --check 89c89eb`; `git diff --exit-code 89c89eb -- megatron-sim-engine/src/core/comm_sim/nccl_comm.py task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json` | **PASS.** Expected scope, empty index, clean tracked diff check and unchanged protected files. New implementation/test files are mode 0644. |
| From `$S`: `"$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q --tb=short --basetemp="$S/pytest-review" "$U/test_cp_p2p_benchmark.py" "$U/test_context_readiness.py"` | **PASS. 48 passed, zero skips**, 96.97 s; one unrelated invalid-escape warning. Includes the released eight-rank graph and synthetic SQL acquisition. |
| `"$P" -B "$H/submit_cp_p2p_benchmark.py" --plan-only > "$S/py312.json"`; same command with `"$SM"` to `py310.json`; `cmp "$S/py312.json" "$S/py310.json"`; `sha256sum "$S/py312.json"` | **PASS.** Python 3.12.13 and 3.10.6 emitted identical bytes, SHA-256 `b60272fc29cd79eed15a41740b63ff08eea585634257a39783200ffe85f00ef5`. Plan-only output is not a submission receipt. Local StepMind `steptron/utils/stepmind.py:899–922` confirms that the configured `rjob` branch mounts the checkout and waits. |
| `"$P" -B "$S/prereq.py"`; `objdump -dC --start-address=0x74500 --stop-address=0x75000 "$N"`; `objdump -dC --start-address=0xe70a0 --stop-address=0xe7180 "$N"` | **FAIL — F001.** Added normal NCCL ordering should admit; it rejects. The installed binary calls `ncclStreamWaitStream` at `0x7486f`; its helper calls plain `cudaEventRecord` at `0xe70af` and `cudaStreamWaitEvent` at `0xe70c0`. Library SHA-256 `1c8618b866734cbdd5401715d6178be763ece283b7f808ecf86dedab211162c1`. |
| `"$P" -B "$S/probes.py" "$S"`; `"$P" -B "$S/interval.py"`; `"$P" -B "$S/axes.py"` | **FAIL — F002–F006, F008–F010**, with expected/observed values above. The graph and lag probes use the released PP4 graph. The route and wait probes use synthetic SQL. The axis probe isolates admission; it does not mock a hardware verdict into existence. F007 is a source comparison against recorded platform behavior, not a newly measured slowdown. |
| Before/after historical parity | **PASS for archived parity; NOT_RUN as a new full regression.** I independently parsed `$D/before.xml` and `$D/final-regression.xml` keyed by `(classname,name,outcome)`: all 610 matched, comprising 585 passes, 8 failures and 17 errors. This is the implementer’s 13-module historical set, not the entire repository. |
| Actual `--execute`, H800 acquisition, real export, deterministic spending decision | **NOT_RUN.** No GPU submission was authorized. This host has no `/dev/nvidia0`, worker `nsys`, or `/mnt/codesign-exp`. The archived Nsight 2024.4.2 command shows precedent for `rank%q{RANK}` and per-rank SQLite export, but does not certify this collector’s output. |

## 5. Open questions and next actions

1. **Before allocating eight GPUs:** fix F001, F004, F006, F007 and F008. Pass the pinned-call-sequence and mixed good/bad-wave fixtures, then preflight a small real exporter sample under separate authorization. Verify the PG prerequisite, exact Work wait, sentinel consumer, actual route, and calibration bounds in that sample. The historical exporter did not expose every optional CLI flag; the presence of required rows is the meaningful check.
2. **Unverified hardware questions:** Can B/D satisfy the 50 µs spread with measured clock uncertainty? Does the minimal acquisition produce a positive lower witness and resolve concurrency? Do all four native routes and rank placements match? Only the original rank records, channel logs and calibrated traces can settle these. A failed check must leave the relevant bound unknown; do not relax the predeclared threshold to admit it.
3. **Before using the sensitivity result:** fix F002 and F003 so a trusted deterministic capture and independently supported axes are required. Fix F005 and F009, then F010. Rerun the released structural graph for transport effects, retaining its conditional label, and the deterministic graph only when its own release exists.

There is no measured 32 MiB H800 price, deterministic hardware width, or authorization to spend on the operand store in the inspected evidence.
