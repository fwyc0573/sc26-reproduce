Implemented and verified NVTX containment pairing for the late-peer drain and join. **Each rank has 12 unique drain pairs and 12 unique join pairs.** The original event-identity refusal is gone. All four ranks still withhold selection for a different, observed reason: the drain wait and grouped NCCL kernels report different CUDA device IDs on ranks 1–3. The same-device check remains in force.

For run `exp-1126-130800-906245`, the exact **before** reason on every rank was `ambiguous completion: no unique grouped Work event`. The exact **after** reason on every rank is `drain wait and grouped Work have different CUDA device IDs`.

| Rank | Selection, before → after | Matched triples, before → after | Contained drain / join pairs | Completed rows in final witness | Kernel / wait device ID | Rank agreement | Serial policy qualified |
|---:|---|---:|---:|---:|---:|---|---|
| 0 | none → none | 2 → 2 | 12 / 12 | 12 / 12 | 0 / 0 | false | false |
| 1 | none → none | 2 → 2 | 12 / 12 | 0 / 12 | 1 / 0 | false | false |
| 2 | none → none | 2 → 2 | 12 / 12 | 0 / 12 | 2 / 0 | false | false |
| 3 | none → none | 2 → 2 | 12 / 12 | 0 / 12 | 3 / 0 | false | false |

The pair counts distinguish API attribution from a proven completion. On ranks 1–3 the reader stops at the device check before storing a completion or join. A separate read-only audit checked the unique contained calls and ran the actual `join_event` proof on all 48 invocations: every join resolved from stream 23 to stream 7. Rank 3’s 12 drain pairs used only 10 distinct wait event IDs. Rank 0’s own rows resolved, but each receiver triple also requires its rank 1 peer. Consequently none of the eight triples reached sham evaluation. Agreement and serial qualification were false both before and after.

**Bound derivation.** On all 12 resolved rank 0 rows, `record['stamp']` was null. The lower bound equaled the later of the last NCCL kernel’s device end and the Work record API’s start. **No eligible same-NCCL-stream successor tightened any of the 12 upper bounds**; all 12 used the first dependent `partial.1` device start and passed the reversed-bounds check. Ranks 1–3 stopped before bound derivation. No host wait return or invented device timestamp was used.

**Changes and scope.** Work was performed in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` at `dd1197d`. All three modified project files are within the authorized integration and profiler-test directories:

- [late_peer_profile.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/late_peer_profile.py:87): `event_chain` requires one successful contained PyTorch flagged Work record, after the last kernel API, and one successful contained drain wait. The API distinction matters: every real group also contained two plain NCCL records, one **after** the kernel API. `join_event` pairs the contained calls in issue order and checks both correction streams. If an export supplies independent record-stream evidence, a contradiction still refuses. The recycling guard and timestamp-dependent branch are gone. The consuming-stream, synchronization, blocking-poll and reversed-bounds checks remain; an event synchronization is compared with the event ID observed on the paired **wait**.
- [test_late_peer_native.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_late_peer_native.py:40): the fixture now emits anonymous flagged records, unrelated plain NCCL records, repeated wait IDs, and actual same-stream successor activity where the scenario needs a tighter bound. The former `ambiguous event` case now supplies two contained Work records instead of changing a wait ID. Ten additional cases exercise missing, duplicate, mistimed, wrong-thread, wrong-device and wrong-stream evidence. No test was deleted.
- [LATE_PEER.md](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/LATE_PEER.md:34): replaced the obsolete requirement to recover a flagged event ID with the containment, stream and interval rules.

No project files were added. The pre-existing untracked `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex/assignment_late_peer_containment_1126.md` was left untouched. No Git mutation, GPU work, re-export, or capture or receipt write was performed.

**Verification.** The full reader accepts `--plan` plus `--profiles`; raw SQLite files alone are insufficient for a sealed witness. It also verifies the original receipt, inventory, source manifest, rank reports and capture hashes. Direct CLI extraction from the consolidated path **failed before extraction** with `Late peer: changed reader source: unsupported source manifest`: the frozen manifest uses absolute paths from the budgets checkout and pins a different `context_budget_analysis.py` digest. I kept the manifest gate unchanged. For the sealed after-run, a private read-only bind exposed only the changed extractor at the recorded path, leaving all frozen shared dependencies intact. An initial namespace invocation without `--dev /dev` failed at Python startup for lack of random bytes; the command below succeeded.

Commands executed, with shared path variables factored out. The reader creates witnesses exclusively; use fresh output names or a fresh scratch directory for a rerun.

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
B=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets
H=$W/tests/integration/megatron_fidelity
HB=$B/tests/integration/megatron_fidelity
D=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
Q=target_dense_te_cp2_late_peer_plan_20261126latepeer01.json
R=/data/ycfeng/tmp/cp2-latepeer-20261126/profiles
S=/data/ycfeng/tmp/codex-implement/d66b0125-b410-4292-9725-fdf9ebc77fff/verify
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=$S SQLITE_TMPDIR=$S XDG_CACHE_HOME=$S/cache MPLCONFIGDIR=$S/mpl
cd "$S"
export PYTHONPATH=$H:$W/megatron-sim-engine:$W
# Initial direct CLI: FAIL at the original source-manifest gate.
"$P" -B "$H/report_late_peer.py" --plan "$W/$D/$Q" --profiles "$R" --output "$S/before.json"

export PYTHONPATH=$HB:$B/megatron-sim-engine:$B
# Baseline: PASS, reproduced the recorded refusal and witness seal.
"$P" -B "$HB/report_late_peer.py" --plan "$B/$D/$Q" --profiles "$R" --output "$S/before.json" > "$S/before-verdicts.json"
# Final sealed extraction: PASS, new substantive refusal.
bwrap --ro-bind / / --dev /dev --bind "$S" "$S" --ro-bind "$H/late_peer_profile.py" "$HB/late_peer_profile.py" -- "$P" -B "$HB/report_late_peer.py" --plan "$W/$D/$Q" --profiles "$R" --output "$S/containment.json" > "$S/containment-verdicts.json"
"$P" -B "$H/report_late_peer.py" --recompute "$S/containment.json" > "$S/replay.json"
cmp "$S/containment-verdicts.json" "$S/replay.json"

export PYTHONPATH=$H:$W/megatron-sim-engine:$W
"$P" -B "$S/audit.py" > "$S/audit.txt"
"$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q "$W/tests/unit_tests/profiler/test_late_peer_native.py"
git -C "$W" diff --check
```

**PASS:** sealed extraction and byte-identical replay; replay output SHA-256 `0dc7ea729ec0b103524882f7e79a6c8303d242f27cb23e9ac5152bde39018cd4`. **PASS:** the [audit](/data/ycfeng/tmp/codex-implement/d66b0125-b410-4292-9725-fdf9ebc77fff/verify/audit.py) used the consolidated modules directly and reproduced every invocation row and verdict in the [sealed witness](/data/ycfeng/tmp/codex-implement/d66b0125-b410-4292-9725-fdf9ebc77fff/verify/containment.json). **PASS:** 45 tests in 176.76 s on Python 3.12.13; `git diff --check` was clean.

**Review handoff.** Review the flagged-versus-internal record distinction, the independent drain and join stream checks, and the [per-rank audit output](/data/ycfeng/tmp/codex-implement/d66b0125-b410-4292-9725-fdf9ebc77fff/verify/audit.txt). The remaining decision concerns device attribution, not pairing: synchronization rows report device 0 on all ranks, while the kernel and CUDA context-info rows report each rank’s device. All report context 1. The checks did not establish a mapping that reconciles those device IDs. If a policy selection is still needed, establish that mapping independently before changing the same-device requirement.
