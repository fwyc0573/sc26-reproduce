**Outcome.** The corrected reader recovered the batched-post NCCL kernel and all four roles in every one of the 48 invocation rows. Ranks 0, 1, 2 and 3 each have **two matched triples, no selection, sham not evaluated, `rank_agreement=false`, and `serial_policy_qualified=false`**. All eight triples now report `ambiguous completion: no unique grouped Work event`. This is a property of the exports: none contains a CUDA event record with the identity consumed by the corresponding drain wait. The corrected reader exited 0, witness recomputation was byte identical, and the final combined CPU suite passed all 98 tests.

**SQLite diagnosis.** The original assertion that the disputed kernel belonged to a different `cmd_trace` was false in all 48 cases. Its analyzer `cmd_uid` was **NULL**, not another command's UID. The shared analyzer assigns `nccl:coalesced` an inferred `comm` phase with `op=forward_step` and no UID, then uses that phase as the activity's identity. In the raw NVTX ranges, the enclosing entered command and its explicit compute and communication phases all have the invocation's own UID.

Joining each kernel to its CUDA API by process and correlation shows the same mechanism on every rank: one `ncclDevKernel_SendRecv`, one successful `cuLaunchKernelEx` on the invocation's issuing thread, and a host API wholly inside `invocation → lane → post → group_end`, also enclosed by `ncclGroupEnd`. It was the only device launch attributed to that group-end in each sample. No disputed kernel was launched by a neighboring lane or command.

The earlier placement counts compared **device execution** to host scopes. The following columns are mutually exclusive and count complete containment by the indicated diagnostic scopes. All nine intervals in the last column started inside the invocation and crossed its exit.

| Rank | Local issuing TID | NCCL stream | Group-end inside post | Post/lane, outside group-end | Lane only | Invocation only | Crosses invocation exit |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 240 | 35 | 3 | 0 | 5 | 2 | 2 |
| 1 | 226 | 35 | 9 | 0 | 1 | 0 | 2 |
| 2 | 230 | 39 | 4 | 0 | 1 | 4 | 3 |
| 3 | 234 | 39 | 8 | 1 | 0 | 1 | 2 |

For example, on rank 0, correlation `900953` executed inside a lane and belonged to `cmd-006411474553`; `1032427` crossed invocation exit and `1036019` fit inside group-end, both under `cmd-ff0ec54e09eb`. On rank 2, the corresponding examples are `927868` under `cmd-f55e7d001edf`, and `1052078` and `1055654` under `cmd-c4d6a452c0f5`. The [timing-free ownership ledger](/data/ycfeng/tmp/codex-implement/7ffbfed8-7c19-4aa0-b24c-f634cc52a229/checks/ownership.tsv) gives all 48 slots, command UIDs, correlations, full and local TIDs, devices, contexts, streams and placements. All 48 kernel identities were checked against the final witness.

**Why the new refusal is warranted.** Each group-end contains a successful `cudaEventRecordWithFlags_v11010` with no correlated `CUPTI_ACTIVITY_KIND_CUDA_EVENT` row. Ordinary event records are present but name a different event. For example, on rank 0, slot 0, record correlation `900955` names event `2990` on NCCL stream `35`; the internal wait `900956` consumes it. The flagged record `900961` has no event row. The actual drain wait `901083` consumes event `6104` on stream `23`. Even searching the entire export by process, device, context and event ID finds no recording for that drain event. The same check failed to find a recording for **all 48 drain waits and all 48 join waits**. This establishes missing profiler evidence; it does not establish that the native runtime failed to record an event.

**Implementation and scope.** Work stayed in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch `trace-fidelity-cp2-budgets`, HEAD `582e2a6`, plus assigned private scratch. Four existing files changed; no project file was added:

- `tests/integration/megatron_fidelity/late_peer_profile.py` (`ranges`, `extract`, `profile`): verifies the invocation's innermost explicitly entered `forward_step` command, including UID, rank, stage and iteration. It attributes device work by the correlated host launch on that invocation's TID under that command. A nested command or other thread owns its own launches; neither can supply a role or substitute for the group-end kernel. Conflicting owners at the Work or join scopes, or another thread issuing onto the same device/context/stream during group-end, withhold selection. The group-end still requires its own contained NCCL launch. The Work event chain is unchanged.
- `tests/integration/megatron_fidelity/report_late_peer.py` (`reader_sources`, `inspect_profiles`, `replay`): the original plan froze the offline reader too, so an ordinary source-equality check correctly rejected the edited extractor. V2 accepts the exact historical v1 reader/extractor digest pair or the current pair, rejects mixed or unknown manifests, and still requires the rule and shared analysis modules to match the plan. The witness seals the actual reader digests separately from the capture-time digests. Sealed v1 witnesses still replay with their original verdicts. No preserved plan, receipt or inventory was rewritten.
- `tests/unit_tests/profiler/test_late_peer_native.py`: adds SQLite coverage for the UID-less coalesced phase, foreign-thread and nested-command exclusion, conflicting group-end ownership, equal stream numbers in distinct CUDA contexts, and source-manifest compatibility.
- `tests/integration/megatron_fidelity/LATE_PEER.md`: documents reanalysis provenance, host-launch ownership and the event-identity evidence to verify before another capture.

All four changed files are mode `0644` and pass the worker's `verify_readable`. The four earlier untracked `execution.json` files, the untracked assignment, and the three untracked launcher manifests were present on entry and left intact. No change to the frozen spec, native hook, peer gate, sham, decision table, release landmark or simulator was needed. No price, slowdown, residual or step-time target was produced.

**Verification.** Commands below ran from the working root after `source /data/ycfeng/tmp/codex-implement/7ffbfed8-7c19-4aa0-b24c-f634cc52a229/checks/env`. This selects `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13) as `$P`, hides GPUs, and places caches and outputs in private scratch `$C`. `$D` is `/data/ycfeng/tmp/cp2-latepeer-20261126`, `$H` is the checkout's `tests/integration/megatron_fidelity`, and `$PLAN` is the original `target_dense_te_cp2_late_peer_plan_20261126latepeer01.json`.

```sh
"$P" -B "$C/ownership.py" "$D/profiles" > "$C/ownership.txt"
"$P" -B "$C/events.py" "$D/profiles" > "$C/events.txt"
"$P" -B "$C/event_coverage.py" "$D/profiles" > "$C/event_coverage.txt"
"$P" -B "$H/report_late_peer.py" --plan "$PLAN" --profiles "$D/profiles" --output "$C/final-witness.json" > "$C/final-verdicts.json"
"$P" -B "$H/report_late_peer.py" --recompute "$C/final-witness.json" > "$C/final-recomputed.json"
cmp "$C/final-verdicts.json" "$C/final-recomputed.json"
"$P" -B "$H/report_late_peer.py" --recompute "$D/witness.json" > "$C/v1-recomputed.json"
cmp "$C/v1-recomputed.json" "$D/witness_stdout.json"
"$P" -B -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_late_peer_native.py
"$P" -B -m pytest -q -p no:cacheprovider tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/profiler/test_context_attention_simulation.py tests/unit_tests/profiler/test_context_attention_landmarks.py tests/unit_tests/profiler/test_late_peer_native.py
git diff --check
```

- **Reproduced before editing:** the original reread reproduced witness seal `ac9cec95b258a521424f1fecdb044338876fc469e19071edacb02630dcecd741` and 48 `unowned or foreign launch` rows. The initial five ownership regression cases failed against that reader as expected.
- **PASS — final native reread and both recomputations:** the [corrected witness](/data/ycfeng/tmp/codex-implement/7ffbfed8-7c19-4aa0-b24c-f634cc52a229/checks/final-witness.json) has seal `83a02c75de5bef4a919ed1c8cf0d66b54fff2b9720c3f205700e343a4d015a48`. The [categorical verdicts](/data/ycfeng/tmp/codex-implement/7ffbfed8-7c19-4aa0-b24c-f634cc52a229/checks/final-verdicts.json) and recomputed stdout both have SHA-256 `8cfca0a29611a3d05284d28fd562a29e399a171cf10ba14c9507f25ee77f57f9`. Both `cmp` commands exited 0.
- **PASS — final CPU and hygiene checks:** 35 late-peer tests; 98 combined tests with one pre-existing simulator `SyntaxWarning`; `git diff --check` clean. An intermediate combined run had 96 passes and one source-manifest failure because the extractor changed after its fixture froze the sources. The fixture digest matched the earlier extractor exactly; no other source differed. The final combined run used fixed sources and passed.
- **NOT RUN:** GPU jobs, cloud operations, `.nsys-rep` re-export, commits and task-record updates.

**Review handoff.** Review the distinction between entered command and inferred phase in `extract`, and the v1 digest-pair check in `reader_sources`. To repeat the native check, use a fresh `--output` filename; witness creation is exclusive. No implementation blocker remains. The native ordering remains undecided. If further acquisition is authorized, first verify that the profiler/exporter exposes the flagged record's correlation, event ID and source stream and links it to the drain and join waits on their consuming streams. The existing `.nsys-rep` files were preserved; whether a different exporter could recover those identities without another run is unverified. Neither the peer post nor the host wait return can fill the missing evidence.
