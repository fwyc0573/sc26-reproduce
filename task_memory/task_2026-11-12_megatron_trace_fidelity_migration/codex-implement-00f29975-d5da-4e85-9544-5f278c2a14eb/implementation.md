**Outcome.** The separate `dense_te_cp2` native late-peer diagnostic is ready for GPU execution. It includes the frozen trial plan, four-rank worker, profile reader, witness recomputation, and handoff commands. **91 CPU tests passed.** No GPU or platform client was used, and no native ordering was selected.

The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`. The branch was `trace-fidelity-cp2-budgets`; actual HEAD was `59b840b`, one assignment-document commit above the brief’s `d2829c1`. Project edits stayed under `tests/`; test outputs and caches went to the assigned scratch directory. Four pre-existing untracked `task_memory/.../execution.json` files were left untouched. No commit, task-record, simulator, pinned target, or installed-library change was made.

**Design and decision rule.** The new purpose is `native-late-peer-order`. The registered run has five warmup steps followed by undisturbed, late-peer, and sham steps at zero-based ordinals 5, 6, and 7. Each condition uses microbatch 0 and invocations 1, 5, 9, and 13 on both pipeline stages. Receivers alternate 0/1 on stage 0 and 2/3 on stage 1. That gives 24 designated exchanges, two matched triples per receiver, and eight deliberate delays in the entire run. Forward, backward, and optimizer work use the native path; the operand recorder is disabled.

Immediately before the designated batch, the receiver writes one byte and proceeds. Only the late peer waits for that byte and sleeps for the planned 10 ms. The sham exercises the signal write/read without waiting or sleeping. The hook passes through the original grouped Work. It adds no receiver event or synchronization. Intervening layers separate disturbances; the reader additionally requires both endpoints’ previous Work, role activity, and join issue to have drained before the next disturbance, including across pipeline stages. A failed isolation check withholds both single and coexisting constraints.

The release landmark R comes from the **receiver’s NCCL stream**: the group-end launch, its NCCL device activity, the subsequent event record, and the matching wait on the consuming stream. When the export lacks an event device timestamp, the reader retains causal lower and upper bounds. Neither the sender’s post nor the host wait return substitutes for R. The reader compares the imposed delay and outstanding interval against the complete undisturbed correction opportunity; it does not require the late `partial.0` to have finished. Deciding inequalities use the receiver’s own timeline.

| Qualified observation | Native result |
|---|---|
| `partial.0` progresses normally, drain returns before R, remote partial waits, and local correction completes before R | `ready-stream` |
| Later work is submitted before R; otherwise runnable local correction starts only after the released remote partial finishes | `queue-held` |
| The local partial is submitted on time but its first device start moves past the spanning NCCL work | `held from the post` |
| The issuing thread demonstrably blocks at the drain and issues later roles only after return | `host issue held at the drain` |

A late host return alone does not establish a host block or queue order. Partial holds, real concurrent compute, failed shams, insufficient opportunity, unexplained stalls, inconsistent trials or ranks, and unresolved deciding inequalities withhold selection. Two independently proven holds can be retained together. Every result sets `serial_policy_qualified=false`: the separate full-window replay still owns serial-compute qualification. The reader emits no role or gap prices, link estimates, slowdown, residual, or step-time target.

**Changed files.** Below, `H` means `tests/integration/megatron_fidelity`.

| File and line | Change |
|---|---|
| `H/capture_target_native.py:49`, `:212` | Existing file: validates the explicit `--late-peer-plan` opt-in and installs the hook only on its registered native NVTX path. Rejects operand audit and incompatible modes. |
| `H/context_attention_landmarks.py:24`, `:31` | Existing file: shares the pinned TE source check and forward lane/join sites with the new observer. The elapsed instrument keeps its own recording behavior. |
| `H/frozen_cases/late_peer_trials.json:1` | New: predeclares conditions, sites, delay, timing tolerances, expected worker regime, and exclusions. |
| `H/late_peer_plan.py:29` | New: expands the case registry and spec into the exact rank/step/invocation schedule; verifies the plan before use. |
| `H/late_peer_native.py:18`, `:39`, `:63` | New: implements the peer-only delay, captures actual NCCL and wait settings, and brackets the real TE, batch, Work, and join calls. |
| `H/submit_late_peer.py:16`, `:62` | New: freezes sources and acceptance exclusions, then uses the existing native StepMind admission, submission, and release path. |
| `H/run_late_peer.py:14`, `:23` | New: runs one torchrun with per-rank Nsight sessions; checks the complete native case and inventories reports, SQLite exports, sidecars, and NCCL logs. |
| `H/late_peer_profile.py:63`, `:157`, `:243` | New: reuses the launch analyzer and `CausalPairInvocation`, extracts the role and grouped-event evidence, and records unresolvable observations. |
| `H/late_peer_rule.py:59`, `:139` | New: applies the paired rule, sham, uncertainty, disturbance-isolation, repetition, and rank-agreement checks. |
| `H/report_late_peer.py:18`, `:84` | New: validates the released inventory and profile identities, seals the witness, and independently recomputes stored verdicts. |
| `tests/unit_tests/profiler/test_late_peer_native.py:40`, `:144`, `:196` | New: four-rank SQLite timelines, provenance rejection cases, and a native-hook fixture covering every forward exchange. |
| `H/LATE_PEER.md:1` | New: operator commands, schema, decision rule, resource estimates, and interpretation limits. |

**Witness schema.** The envelope contains `reader`, `rule`, `plan`, `plan_sha256`, `profiles_sha256`, `receipt_sha256`, `job`, `node`, `cards`, `topology`, `nsys`, `profile_command`, `excluded`, `ranks`, `witness_sha256`, and `verdicts`. The plan carries run/marker/purpose, target and source identities, arguments, trial coordinates, receiver/peer map, and tolerances. Each `ranks[rank]` includes raw file digests, actual worker settings, and invocation records keyed by plan slot. Records retain post/group-end/drain/join ranges and TID; individual NCCL and four-role launch/device records with stream and correlation IDs; wait and join APIs; stream priorities; and the Work completion proof or refusal reason. Both peers’ posts are retained. Per-rank verdicts include matched slots, sham results, repeated observations, and rank agreement. `--recompute` uses the saved witness alone; extracting it again verifies the raw files against the released inventory.

**CPU verification.** Commands below used `source /data/ycfeng/tmp/codex-implement/00f29975-d5da-4e85-9544-5f278c2a14eb/cpu-env`. This selects `/data/ycfeng/envs/megatron-core020-cu130/bin/python` as `$P`, the pinned target as `$M`, this checkout as `$W`, and its integration directory as `$H`, with `CUDA_VISIBLE_DEVICES=` and scratch-only outputs.

- **PASS — final combined suite:** `cd "$W" && "$P" -B -m pytest -q -p no:cacheprovider tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/profiler/test_context_attention_simulation.py tests/unit_tests/profiler/test_context_attention_landmarks.py tests/unit_tests/profiler/test_late_peer_native.py`. **91 passed in 83.84 s**: 63 existing and 28 new; one pre-existing simulator `SyntaxWarning`.
- **PASS — hook selectivity:** the test exercised **2,048 forward exchanges**, preserved the original Work objects, covered the 48 designated endpoints, and observed exactly **eight sleeps**, all on the planned peer at the planned post.
- **PASS — decision table and integrity:** synthetic four-rank profiles exercised all four positive observations and the refusal cases. Moving only `partial.0` across R distinguished a post hold from queue order. A late drain return with late launches and no blocking proof remained unresolved; a failed sham could not select a policy. Missing rank, changed raw bytes, changed worker setting, wrong peer/condition, reused acceptance identity or digest, and a modified stored verdict were refused.
- **PASS — ordinary capture unchanged:** ran `"$P" -B "$H/probe_target_capture.py" --target-source "$M" --output "$TMPDIR/native-before.json"` before editing and the same command with `native-after.json` after editing. `cmp "$TMPDIR/native-before.json" "$TMPDIR/native-after.json"` succeeded for all **16** ordinary combinations. Both files had SHA-256 `9aa58a66895eac392b61b8cfa91838bd880b22a25f094e35a6cef12bd94788fb`.
- **PASS — ordinary pinned-case preparation:** `CUDA_DEVICE_MAX_CONNECTIONS=1 "$P" -B "$H/prepare_target_overlap_cpu.py" --case dense_te_cp2 --target-source "$M" --temporary-directory "$TMPDIR/ordinary-native" --output "$TMPDIR/ordinary-native.json"`. All four logical ranks reported four microbatches and two exact native dataset-helper checks each, with no late-peer field. An initial attempt without the connection setting failed at the target’s configuration assertion; rerunning with the registered setting passed.
- **PASS — offline plan and launcher:** `/data/ycfeng/tmp/stepmind-env/bin/python -B "$H/submit_late_peer.py" --spec "$H/frozen_cases/late_peer_trials.json" --marker 20261126latepeer01 --plan-only > "$TMPDIR/plan-handoff-final.json"`. All **1,827** source digests matched. The installed `torchrun` parser accepted the generated command as four `nsys` workers, native NVTX capture, eight training steps, and no operand audit. Planned run ID: `761f7197cfa7554d94bdbc87a15df112`.
- **PASS — standalone reader:** `"$P" -B "$H/report_late_peer.py" --plan "$TMPDIR/offline-final/plan.json" --output "$TMPDIR/offline-final/witness.json" > "$TMPDIR/offline-final/verdicts.json"`, then `"$P" -B "$H/report_late_peer.py" --recompute "$TMPDIR/offline-final/witness.json" > "$TMPDIR/offline-final/recomputed.json"` and `cmp "$TMPDIR/offline-final/verdicts.json" "$TMPDIR/offline-final/recomputed.json"`. The 327,116-byte synthetic witness reproduced four `queue-held` fixture observations byte for byte. These are not GPU findings.
- **PASS — patch hygiene:** `git diff --check`; also checked all ten new files for trailing whitespace. **NOT_RUN:** platform dry run, four-H800 submission, native profile extraction, and real-policy selection.

**GPU handoff.** From the working root in the established personal StepMind submission environment, run the dry run, submit once after admission, then read after successful owner release:

```sh
H=$PWD/tests/integration/megatron_fidelity
T=$PWD/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
S=/data/ycfeng/tmp/stepmind-env/bin/python
M=20261126latepeer01
export STEPMIND_BACKEND=rjob
"$S" -B "$H/submit_late_peer.py" --spec "$H/frozen_cases/late_peer_trials.json" --marker "$M" --dry-run
"$S" -B "$H/submit_late_peer.py" --spec "$H/frozen_cases/late_peer_trials.json" --marker "$M"
CUDA_VISIBLE_DEVICES= "$P" -B "$H/report_late_peer.py" --plan "$T/target_dense_te_cp2_late_peer_plan_$M.json" --output "/data/ycfeng/tmp/$M-witness.json"
CUDA_VISIBLE_DEVICES= "$P" -B "$H/report_late_peer.py" --recompute "/data/ycfeng/tmp/$M-witness.json"
```

The worker exclusively creates `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_late_peer_20261126latepeer01`; this directory was not accessed. Allow **5–20 minutes after allocation**, plus queue time. Estimated per rank: **20–200 MB** `.nsys-rep` and **60–600 MB** SQLite; reserve at least **8 GB** in scratch and cloud. These are planning estimates.

**Review handoff and remaining decision.** Claude should inspect `event_chain`, `decision`, and the peer gate before submission, and rerun the combined CPU command after any revision. GPU execution must establish whether Nsight exposes the group-end kernels and matching Work record/wait with enough resolution. A locally inspected older export contained event and stream IDs but no event device timestamp. If causal bounds or the predeclared clock uncertainty span the deciding inequality, the reader withholds selection. Missing or contradictory run identity fails integrity validation. Check the planned 1 µs endpoint uncertainty against the actual profiler regime before using a result. The next authorized executor owns the platform dry run and native capture; only categorical native ordering and provenance may go forward, with replay qualification still separate.
