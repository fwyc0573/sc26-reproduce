**1. Assignment and outcome.** Implemented the unprofiled, operand-qualified elapsed measurement for `dense_te_cp2` in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`. All required CPU checks passed. The structural replay remains **411.97 ms**, and all **nine gating-source digests** match the released pilot manifest. No new native recording is required by these changes. Marker intrusion and numerical prices on H800 remain unmeasured; the worker command below produces the evidence needed to assess them.

The scope was F001 of review `0cc4bf8d`, the November 26 requirements, and ticket 03. Writes were confined to the assigned worktree and request scratch. No task record, pinned target, installed TE file, sibling checkout, budget calculation, `project`, or simulator graph was changed. No commit or GPU job was made. Four untracked `execution.json` files were present at entry, under implementation requests `9abf3080`, `c26c02b5`, `f45730b8`, and review `41d461b8`; they were left intact.

**2. Changes and measurement contract.** Here `H` means `tests/integration/megatron_fidelity/`. These are all eight changed or added files. The evidence column describes later consumption at the recording’s original absolute checkout, after its live source freeze has been released.

| File and review point | Change | Effect of changing these bytes on released pilot and subsequent formal operand evidence |
|---|---|---|
| `H/target_dense_fake_work.py:130,250,272,326` | Adds mutually exclusive `--attention-replay landmarks` and `--attention-replay marker-free` purposes beside the existing NVTX diagnostic. Only `landmarks` installs the collector. Both purposes bind identity outside timed work. | **Accepted with reported harness drift** for native manifest, qualification and strict consumption. The direct replay resubmits this path, so drift is `refrozen`. It is also a diagnostic instrument: do not mix old and new instrument bytes across ranks in a diagnostic set. |
| `H/context_operand_runtime.py:80` | Enforces the same admission at the operand boundary. Changes no recorded arithmetic, endpoint, Work wait or copy implementation. | **Accepted with reported harness drift** for native manifest, qualification and strict consumption; `unobserved` in a direct replay that submits only the driver. Also a diagnostic instrument across ranks. |
| `H/context_budget_protocol.py:47` | Admits qualified `on` landmarks with the registered warmup and explicitly admits the two-step marker-free `on` control. Unflagged timed pilots remain refused. | **Accepted unchanged** by the operand manifest, qualification and strict receipts. This is a reported source of the separate diagnostic. |
| `H/target_dense_timing_matrix.py:575` | Rejects either report-only purpose as ordinary timing evidence, even for a full-window marked replay. | **Accepted unchanged** by the operand manifest and direct strict admission; **accepted with reported drift** where later prerequisites inspect the native/qualification owners’ outer source sets. |
| New `H/context_attention_landmarks.py:24,42,178,347` | Binds run identity, observes the qualified TE and operand boundaries on their actual streams, and writes the sidecar after training. | **Accepted unchanged** by historical native, qualification and strict consumers; absent from their frozen sets. Bound as `instrument` for the new measurement. |
| New `H/report_attention_landmarks.py:98,185,258,322,342` | Checks ownership, inventory, identity and serial conservation; compares marked and control command envelopes. | **Accepted unchanged** by historical native, qualification and strict consumers. Bound as `reported` for the new measurement. |
| New `tests/unit_tests/profiler/test_context_attention_landmarks.py:138,217,257,292` | Adds CPU stream, delay, corruption, admission, sidecar and reader controls, including backward on a separate issuing thread. | **Accepted unchanged**; outside the evidence source sets. |
| New `H/run_attention_landmark_pilot.sh:1` | Runs the four unprofiled worker processes and both reports on one H800 using the released pilot paths. | **Accepted unchanged**; outside the historical evidence source sets. |

The binding rules are `H/context_operands.py:20–35,188–213`, `H/qualify_target_dense_operands.py:115–119`, and `H/target_dense_timing_matrix.py:217–233,254–322`. `refrozen` versus `unobserved` depends on what the consuming submission lists; neither weakens an immutable-source check. Diagnostic source classification and the prohibition on mixed instruments are at `H/context_budget_diagnostic.py:103` and `H/context_budget.py:56–75`. I compared bytes for the frozen case, four target Megatron sources, three TE sources and c10d: **9/9 matched**, including TE `context_parallel.py` SHA-256 `4e2b1d2fa2786d6527a0d1aeeec922fd5731b4c29d63e944fdb81d4513c421c5`. No path alias was added to admission. These findings apply to **released** evidence. `H/run_target_overlap_operands.py:131,181` checks all submitted sources during a live recording; wait for jobs binding the sibling checkout to release it before integrating there.

**Boundaries.** TE references below are to the pinned Transformer Engine 2.20.2 `pytorch/attention/dot_product_attention/context_parallel.py`. Device positions are CUDA events on the named stream. Each row also carries host issue order, from a separate `perf_counter_ns` clock and native thread ID. No duration is formed by subtracting readings from different clocks.

| Boundary | Clock, stream and meaning | Source site |
|---|---|---|
| Parent origin/end; invocation entry/return | The measured parent reuses its ordinary CMD start/stop events. Invocation boundaries use the current stream of the actual forward or autograd caller. Prefix, inter-invocation and tail gaps remain in the parent. | `megatron/profiler/cmd.py:415–457`; TE forward `1588,2427`, backward `2430,3167` |
| Forward setup and post | Invocation entry through first actual post. The exchange wrapper identifies the qualified round; the inner batch wrapper records separate host call issue/return and device queue positions. A queued device event is not interpreted as the host’s post time. | TE `1905–1934`, batch at `137` |
| Forward partials | Start/end inside each selected lane, the real drain on the receiving lane, and first K use. The increment includes the gap to the next observed boundary; an empty role is retained. | TE `1927,1930,1945` |
| Forward corrections, join and finish | Both correction stream scopes; predecessor-release marker, consuming stream before/after its real wait, and both sides of the final `wait_stream`. Finish runs from the joined work through invocation return. | TE `2145,2147–2245,2247,2427` |
| Backward setup, post and partial | Each block’s post, partial start and first K use on the backward stream. The partial continues through the local dQ update to the **first** drain, not merely to the end of the attention kernel. | TE `2694–2699,2727,2731,2733,2890–2933,2953–2954` |
| Backward drain and dKV correction | Records each underlying Work wait, including the repeated drain of the previous exchange. Records correction entry, first dKV modification for the registered rank/layout, end at loop-back, and loop completion. The backward return suffix belongs to the last correction. | TE `2696–2697,2953–2957,2996,3001,3009,3014,3017,3036,2694,3048,3167` |
| Replay validation, preload, copy and local readiness | Host and device brackets around exchange validation/restoration and experiment I/O. The existing preload and copy-ready event positions supply the device release proxies. Producer and consumer events flank their existing waits; copy completion is not treated as a native peer arrival. | `H/context_operand_runtime.py:38–66,98–126,150–203`; `megatron/profiler/cmd.py:315–340` |

The sidecar is `attention-landmarks.json`, protocol `cp-attention-elapsed-v1`. Its identity includes run UUID, purpose, case, pilot window, rank, manifest seal, qualification SHA-256, classified source hashes, GPU UUID/name/capability, Python/Torch/TE/CUDA/driver identity, and `CUDA_DEVICE_MAX_CONNECTIONS`. `business.json` repeats the identity and binds the sidecar bytes by SHA-256. Each measured step contains step events and parents keyed by pass and microbatch. Each region has a device origin relative to the common run origin; its events carry unrounded local offsets, stream, thread, host order, semantic boundary and applicable invocation/block/lane. The shorter parent-relative offsets preserve precision for small increments. The actual post also carries host `call_ns` readings.

The collector warms a reusable timing-event pool on the unmeasured step, refuses to grow it during measurement, and reads after the existing step completion (`megatron/profiler/core020_capture.py:800,807`). It introduces no cross-stream wait to obtain a timestamp. Existing timed CMD I/O event pairs are reused. Ordinary formal modes install no landmark hooks. `--attention-budget-diagnostic` remains the separate profiled NVTX path.

The conservation report partitions each parent into **serial local role increments + transport + exposed replay I/O + replay validation/restoration + exposed waits + remainder**. It subtracts only the part of a pending release exposed on the stream being priced; an independent hidden copy contributes zero, and overlapping wait/I/O is excluded once. Internal correction and join waits are identified separately from external waits. The reader checks against the independent ordinary CMD envelope with its own I/O brackets and 0.01 ms rounding. The conservation remainder must be within **0.0005 ms**, the approximately 0.5 µs resolution documented for `cudaEventElapsedTime` in the installed `nvidia/cu13/include/cuda_runtime_api.h:2987`. An invalid serial observation retains raw clocks and a named refusal; it does not yield a scalar role price. The intrusion reader uses the ordinary CMD durations on **both** runs, with identical CMD I/O exclusions. It reports signed, absolute and relative differences per command and min/median/max/population standard deviation by pass.

**3. Verification.** Commands used the pinned `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, with `CUDA_VISIBLE_DEVICES=`. To reproduce the environment: `S=/data/ycfeng/tmp/codex-implement/05521516-752a-4a67-90fa-bc8b38b0cae0; source "$S/env"`. The following are the executed check commands; use fresh output names on rerun.

```sh
cd "$TMPDIR"
"$P" -B -u "$H/probe_context_budget.py" --directory "$S/budget-final" --structural-directory "$N"
REQUEST_LOG="$S/x.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/anchor"
"$P" -B "$H/probe_context_operands.py" --directory "$S/operands-final" --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125
"$P" -B -m pytest -q -p no:cacheprovider "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" "$W/tests/unit_tests/profiler/test_context_attention_landmarks.py"
bash -n "$H/run_attention_landmark_pilot.sh"
"$P" -B "$H/report_attention_landmarks.py" --help
cd "$W" && git diff --check
```

| Check | Expected → observed | Verdict |
|---|---|---|
| Existing budget probe | Exit 0 → exit 0; 68 keys, 160 held-out fixture parents, 3,840 held-out waits. No change to the pricing path. | PASS |
| Structural native replay | 411.97 ms → **411.97 ms**, 768 transfers, 1,610,612,736 bytes, no pending work. | PASS |
| Operand probe | Exit 0 with qualification and refusal controls → exit 0. The unflagged timed-pilot refusal now says a separate report-only attention replay is required. | PASS |
| Focused suites | 42 tests collected at entry + 15 new → **57 passed** in 25.71 s; one existing invalid-escape `SyntaxWarning` in `sim_parallel_state.py`. | PASS |
| Worker syntax, reader CLI, tracked diff whitespace | Exit 0 → all exited 0; reader exposes `--conservation` and `--intrusion`. | PASS |
| H800 pilot, real marker intrusion, hardware role values, four-rank/full-window holdout | CPU-only assignment → no job submitted or real profile analyzed. | NOT_RUN |

The new CPU controls exercise the collector, the actual `ordered_copy` and `CopyCompletion.wait`, the writer, and both reader modes. On an idle device, adding 3 ms to host issue moved the partial by **3 ms**. Behind 5 ms of queued useful work it added **0 ms**. With 1 ms initially hidden by a same-stream copy it exposed **2 ms**. Moving an independent release from 1 to 9 ms moved first dependent backward use from **4 to 9 ms**, left every local role increment unchanged, and raised two-block exposed wait from **0 to 8 ms**; only two waits had positive exposure despite multiple Works and repeated drains. Two 3 ms copies on the priced stream produced **6 ms I/O, 12 ms local, 0 ms wait, 0 remainder**. The controls also checked unchanged dependency-wait count, no measured pool growth, and no event read before completion. Missing, duplicate and reordered boundaries, a mismatched qualified invocation, and sidecars from another run, rank, case, manifest or qualification were each refused with the expected reason. Synthetic intrusion returned the injected **+1 ms** difference in both passes and refused a different GPU identity.

**4. Remaining work for Claude: one-H800 pilot.** After review and integration at the released evidence’s **original absolute checkout**, run the following on one H800, 8 CPUs and 128 GB in `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. The worker needs the existing pilot volume, qualification and pinned interpreter. These are worker commands, not job-submission commands.

```sh
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator
D=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_pilot2_elapsed_20261126
bash "$W/tests/integration/megatron_fidelity/run_attention_landmark_pilot.sh" "$D"
```

`$D` must be fresh. This single invocation sets the pinned runtime and `CUDA_DEVICE_MAX_CONNECTIONS=1`, and runs plain Python without `nsys`. It uses native inputs `target_dense_te_cp2_native_inputs_20261125cp2inputs_pilot2` on the volume and qualification `target_dense_te_cp2_operands_20261125cp2operands_pilot2.json` in the original checkout’s task directory. All four commands use `--case dense_te_cp2 --pilot-steps 2 --warmup-steps 1 --timing-mode on`:

| Order | Rank / `--attention-replay` | Output directory |
|---|---|---|
| 1 | `3 landmarks` | `$D/rank3/landmarks` |
| 2 | `3 marker-free` | `$D/rank3/marker-free` |
| 3 | `0 marker-free` | `$D/rank0/marker-free` |
| 4 | `0 landmarks` | `$D/rank0/landmarks` |

Each replay writes `business.json` and `rank<R>.txt`; marked runs also write `attention-landmarks.json`. Each rank directory receives `landmarks.log`, `marker-free.log`, `intrusion.json` and `conservation.json`. Expect **about 25–35 minutes of worker time** for the four sequential replays, excluding scheduling. This is a planning estimate from the earlier two-step pilot; input-volume throughput and first-process startup can change it. The budgets checkout cannot stand in for the original absolute source paths, and this assignment did not modify the bound sibling.

**5. Review handoff.** Inspect the innermost post wrapper, the distinction between producer release and consumer readiness, and the interval partition in `report_attention_landmarks.py:185`. Rerun the CPU checks above. On the worker, inspect both rank reports: expect four forward and four backward parents per measured rank-step, complete inventories, and a remainder within one device tick for each admitted parent. Compare marked/control differences and spread **before** treating any elapsed increment as transferable. A refusal or material marker effect is a result to retain, not a reason to relax admission.

The next task can rely on qualified occurrence identities and separate host/device landmarks. It can join the independent GPU-active ledger by **case, manifest, rank, step, microbatch, pass, invocation, block and semantic boundary**—never absolute time or CMD UID. This two-step pilot cannot establish repeatability, behavior under a real delayed peer, all-rank seriality, or held-out prediction. The versioned budget artifact, projection, graph composition, freeze and formal 5%/10% comparison remain untouched and unverified.
