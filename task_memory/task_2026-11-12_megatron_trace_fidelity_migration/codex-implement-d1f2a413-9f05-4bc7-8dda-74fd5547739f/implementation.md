Implemented the process-scoped CUDA context lookup and verified it on all four preserved captures of `exp-1126-130800-906245`. The device refusal is gone. Each rank retains the same 12 drain pairs and 12 join pairs, including the same record and wait correlation IDs. **93 tests passed**, up from 90. The timing evidence still withholds policy selection.

**Capture results.** Before the repair, every rank’s verdict was `selection: null`, reason `drain wait and grouped Work have different CUDA device IDs`. Rank 0’s own invocation rows resolved, but its receiver triples also required its peer. After the repair, all 48 invocation rows resolve. Each capture contains exactly one context-table row, for context 1; every kernel and every resolved drain and join device agrees with the device shown below.

| Rank | Process ID | Resolved device | Selection before → after | Exact reason after | Triples before → after | Drain / join pairs | Rank agreement before → after | Serial qualified before → after |
|---:|---:|---:|---|---|---|---|---|---|
| 0 | 240 | 0 | none → none | `timestamp uncertainty spans deciding inequality` | 2 → 2 | 12 / 12 | false → false | false → false |
| 1 | 226 | 1 | none → none | `timestamp uncertainty spans deciding inequality` | 2 → 2 | 12 / 12 | false → false | false → false |
| 2 | 230 | 2 | none → none | `inconsistent trials` | 2 → 2 | 12 / 12 | false → false | false → false |
| 3 | 234 | 3 | none → none | `timestamp uncertainty spans deciding inequality` | 2 → 2 | 12 / 12 | false → false | false → false |

Seven triples passed sham. In each, the first deciding comparison found an apparent 1,440–1,632 ns overlap between a `correction.0` copy and a `partial.1` kernel, inside the rule’s 2,000 ns uncertainty window. Rank 2’s `[4, 12, 20]` triple had that same refusal; `[6, 14, 22]` returned `failed sham`. In the latter, the baseline and sham disagreed on role order, and the post-relative `partial.1` device-start difference was 1,810,410 ns against a 750,000 ns tolerance. These are evidence limits independent of device identity. The rule and its tolerances were unchanged.

**Changes.** The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. Actual HEAD was `cfd97cd`, one task-record commit after the assigned `d03a9aa`; the reader and tests were identical at those commits. Only two tracked files changed, both within the two authorized directories:

- [late_peer_profile.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/late_peer_profile.py:70): `context_device` is the sole context-table lookup. It requires exactly one distinct, non-null device for the captured process and named context. `sync_activities` reads only context, event and stream from synchronization rows, binding the activity to the call’s global process and correlation. `wait_activity`, the synchronize classifier and `join_event` all receive the resolved device. The classifier uses `sync_ctx` and `sync_dev`, preserving the kernel-derived variables. The drain and join checks, `check_record_stream`, and the successor query retain their proof obligations.
- [test_late_peer_native.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_late_peer_native.py:40): the existing SQLite fixture now records each rank’s actual device in the context, kernel and CUDA-event rows while leaving synchronization devices at zero. The prior wrong-device test now falsifies the context mapping and still expects the original refusal. Three new cases cover a missing table, a context mapped to two devices, and a join context mapped only in another process. No test or digest expectation was removed.

No project files were added. The lead’s two pre-existing untracked CP1 receipts, `target_dense_te_cp1_operand_cpu_20261126cp1formal3.json` and `target_dense_te_cp1_timing_cpu_20261126cp1formal3.json`, were untouched. No Git mutation, capture write, re-export, or GPU operation was performed.

**Witness replay.** The supplied digest is the SHA-256 of the emitted verdict JSON. The original sealed witness still replays byte-identically at `0dc7ea729ec0b103524882f7e79a6c8303d242f27cb23e9ac5152bde39018cd4`. The [new witness](/data/ycfeng/tmp/codex-implement/d1f2a413-9f05-4bc7-8dda-74fd5547739f/verify/after.json) also replays byte-identically to its extraction output; its verdict SHA-256 is `d0a14705bb3e1bca0b1175426f21944e66d5bef7e8030b5db02dfed8eb350369`. The embedded `witness_sha256` changed from `e2055d3ccbfc28dc27546366d5489bcb2f2161a38d9be72ea9e43081ff70f3e1` to `c64133c2075611418d86c77d1e90d37adaaa384b7ec1efb4ddaffd39734d0577`.

Rank 0’s invocation rows are identical. On ranks 1–3 the old witness stopped before storing a wait device. All 36 affected rows now contain `completion`, `join_event` and `other_dependencies` in place of `unresolved`; `completion.wait.device` and `join_event.device` equal the rank. The only other changed top-level fields are `reader_source_sha256` (extractor only), `witness_sha256`, and `verdicts`.

**Verification commands and observed results.** Both sealed extractions used a private read-only bind at the budgets checkout path recorded in the original source manifest. Only the extractor was overlaid; the original receipt, inventory and frozen shared modules remained in force. The independent audit then ran the consolidated checkout directly.

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
B=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets
H=$W/tests/integration/megatron_fidelity
HB=$B/tests/integration/megatron_fidelity
PLAN=$W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_late_peer_plan_20261126latepeer01.json
R=/data/ycfeng/tmp/cp2-latepeer-20261126/profiles
S=/data/ycfeng/tmp/codex-implement/d1f2a413-9f05-4bc7-8dda-74fd5547739f/verify
OLD=/data/ycfeng/tmp/codex-implement/d66b0125-b410-4292-9725-fdf9ebc77fff/verify
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=$S SQLITE_TMPDIR=$S XDG_CACHE_HOME=$S/cache MPLCONFIGDIR=$S/mpl
export PYTHONPATH=$H:$W/megatron-sim-engine:$W
cd "$S"
# before-profile.py was copied from the worktree before editing.
PYTHONPATH=$HB:$B/megatron-sim-engine:$B bwrap --ro-bind / / --dev /dev --bind "$S" "$S" --ro-bind "$S/before-profile.py" "$HB/late_peer_profile.py" -- "$P" -B "$HB/report_late_peer.py" --plan "$PLAN" --profiles "$R" --output "$S/before.json" > "$S/before-verdicts.json"
cmp "$OLD/containment.json" "$S/before.json"
PYTHONPATH=$HB:$B/megatron-sim-engine:$B bwrap --ro-bind / / --dev /dev --bind "$S" "$S" --ro-bind "$H/late_peer_profile.py" "$HB/late_peer_profile.py" -- "$P" -B "$HB/report_late_peer.py" --plan "$PLAN" --profiles "$R" --output "$S/after.json" > "$S/after-verdicts.json"
"$P" -B "$H/report_late_peer.py" --recompute "$OLD/containment.json" > "$S/old-replay.json"
cmp "$S/before-verdicts.json" "$S/old-replay.json"
"$P" -B "$H/report_late_peer.py" --recompute "$S/after.json" > "$S/after-replay.json"
cmp "$S/after-verdicts.json" "$S/after-replay.json"
sha256sum "$S/old-replay.json" "$S/after-replay.json"
"$P" -B "$S/audit.py" > "$S/audit.txt"
"$P" -B "$S/refusals.py" > "$S/refusals.txt"
"$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q "$W/tests/unit_tests/profiler/test_late_peer_native.py" "$W/tests/unit_tests/profiler/test_context_attention_landmarks.py" "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" > "$S/pytest.log" 2>&1
git -C "$W" diff --check
```

**PASS:** both extractions, all three byte comparisons, and the [capture audit](/data/ycfeng/tmp/codex-implement/d1f2a413-9f05-4bc7-8dda-74fd5547739f/verify/audit.txt). The audit denied SQLite reads of `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION.deviceId` and still reproduced every sealed invocation and verdict. **PASS:** [isolated test suite](/data/ycfeng/tmp/codex-implement/d1f2a413-9f05-4bc7-8dda-74fd5547739f/verify/pytest.log), Python 3.12.13, `93 passed in 191.42s`; `git diff --check` was clean.

**Review handoff.** No implementation blocker remains. Review the `(processId, contextId)` lookup and the three negative fixtures, then rerun the isolated suite and the witness comparison if needed. The reader creates witness files exclusively, so a fresh extraction needs new output filenames. The preserved run establishes device identity and pairing; it does not establish a serial policy.
