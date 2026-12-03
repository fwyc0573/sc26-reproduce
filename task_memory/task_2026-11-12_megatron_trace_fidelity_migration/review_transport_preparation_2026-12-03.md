# Independent review: Track A CPU transport initialization

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 UTC | Completed one independent, read-only review against `69bb336`; identified one regression-test omission and verified producer invariants, reader containment, and local cost arithmetic. |

## Findings

### [P2] Restore the persisted sentinel assertion in the expanded worker test — `tests/unit_tests/profiler/test_cp_p2p_benchmark.py:3213–3217`

The replaced test explicitly checked `row['token'] == p.tokens(0, token_source)`. The expanded test supplies expected tokens from its `readback()` mock but never checks that either phase actually records those tokens. `validate_query()` checks polling and timing fields, not tokens. This loses an existing guarantee precisely where initialization and registered records now share wave IDs and must remain separate. A narrow CPU fault injection, changing only the producer's in-memory `token=actual` assignment to `token=[]`, still passes the expanded rank-0/A test in both modes (`1 passed in 0.98s`). Both emitted records are rejected by the existing `worker_record_errors()` token check. Restore an expected wave/rank/direction token assertion for every active row in **both** the initialization and registered records. No repository source or test file was changed by this demonstration.

No other actionable defect was identified in the reviewed snapshot. In particular, this finding is a regression-test omission, **not** evidence that the current producer writes incorrect tokens.

## Code-readiness assessment

The producer implementation has no identified executable correctness defect in this review. Its bounded initialization is consistent with the authorized CPU preparation and preserves the existing measured wave body. The complete change still needs the sentinel regression assertion restored before claiming that the expanded test preserves the original guarantees. The lead owns that remediation, its narrow verification, acceptance, and commit; a second general review is not requested.

This is not Criterion 6 acceptance, evidence of improved H800 behavior, or approval for hardware expenditure. The user's subsequent empirical-outcome acceptance decision does not change this review's initialization-correctness scope. Historical negatives remain historical negatives; this review neither resolves clock guarantees nor registers physical approvals.

## Scope and actual reviewer configuration

- `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- `T=C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`
- `H=C/tests/integration/megatron_fidelity`
- Baseline: `69bb336`.
- Reviewed changes only: `H/cp_p2p_benchmark.py`, `C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py`, and `T/transport_preparation_2026-12-03.md`.
- Reviewer: the configured `general-purpose` agent, actual runtime **thinking high**. The requested xhigh setting was not available under the runtime lock. Provider/model settings were preserved; their concrete identifiers were not exposed in the review context. No model change, retry, or recursive delegation occurred.
- This was one review, paused once to clarify permission for baseline inspection and then resumed. The lead explicitly permitted read-only `git show`/`git diff`; no Git/index/ref mutation occurred.

Reviewed source SHA256s:

| Path relative to C | SHA256 |
| --- | --- |
| `tests/integration/megatron_fidelity/cp_p2p_benchmark.py` | `e6e2972b7f2df30323abbcd8e0d545df9f4a82a72a1a32e0e45eb2adb10a8b45` |
| `tests/unit_tests/profiler/test_cp_p2p_benchmark.py` | `fea81289f2c6decfd06031c7cc74e0f636c224f97729d419886c38105be63453` |

## Inspected artifacts and conclusions

### Requirements and exact changes

Read the latest continuous-execution and “恢复必要准备” sections of `T/requirements.md`, the current-execution section of `T/plan.md`, and the subsequent empirical-outcome decision on the final requirements reread. Read the complete preparation report and exact two-file working diff against `69bb336`, including the original replaced test body. Did not read the full historical progress log or reopen historical review campaigns.

The exact diff adds the `WARM_PAIRS` import, phase-dependent NVTX prefix, two fixed phases, initialization filtering/private record, and initialization stdout/barrier. It does not edit the original bootstrap, group construction, buffers, ready-marker location, query helper, rendezvous helper, or polling constants.

### Producer and measurement preservation

- Initialization selects repetition 0 and membership in `WARM_PAIRS[0]`, retaining schedule order **-4, then -3**. Direct enumeration confirms **30 initialization waves**, two in each of **15 conditions**, covering all four pairs and the original A/B directions and C/D bidirectional parity.
- Every rank has **12 active initialization waves**. Its active paths include send-only, receive-only, and its native bidirectional order; minimal limits are `{0,16}`, profile limit is `{1}`.
- An independent AST comparison confirms the original registered wave body is unchanged except for the record destination and the new initialization-selection guard. `rendezvous()` and `probe_then_sync()` are AST-identical to baseline.
- Both phases use the same group, buffers/offsets/result shape, batch calls, exact profile group-end Work check, consumer stream, Work wait, gather, submission eligibility, polling, synchronization, readback, and calibration tail. `ExitStack` restores profile hooks before the post-measure barrier and before the next wave.
- Every wave retains rendezvous, the post-measure all-rank barrier, and the final all-rank barrier after readback/calibration. Initialization output has a further barrier before baseline/registered execution. No conditional barrier mismatch or new CUDA dependency cycle was found.
- Initialization records are separate objects, stdout includes rank/mode, and registered JSON still uses the original schema. The original **675 waves per mode**, five warmups, ten retained trials, three repetitions, identities, and denominators remain. There is no retry-until-stable rule, conditional omission, device gate, or new selector/reader.

### Existing reader containment

Read the directly implicated code in `H/cp_p2p_profile.py`, `H/analyze_cp_p2p_benchmark.py`, and `H/run_cp_p2p_benchmark.py`; did not launch the full analyzer or open any trace SQLite database.

`Profile.__init__()` selects NVTX labels with `like 't05:%'`, so `t05-init:` labels are not registered scopes or duplicate wave IDs. This alone does not discard process-wide CUDA activity, so the ownership and isolation paths were also inspected:

- `api()`/`kernels()` assign calls and correlated kernels by the current registered scope's time interval.
- Event ownership checks use the current record/wait identities and bounded lifetimes; preceding initialization recordings are not automatically assigned to a registered Work.
- The endpoint's unexplained-wait scan starts at that endpoint's `cal0` fence. Its unrelated-work scan tests overlap with the measured interval.
- `active_pair_overlap()` excludes preceding activity through the calibrated window bounds. `idle_overlap()` brackets early idle measurements from the baseline block, which now follows the fully drained initialization.
- The analyzer iterates the registered plan/JSON slots, requires profile scope ownership within those slots, and validates baseline chronology before the first registered deadline.

Thus the real producer's completed initialization is contained by the existing reader without adding a format or weakening an ownership rule. This is a source-level conclusion for the current Nsight route, not a new hardware validation. Hypothetical alternate-exporter behavior was not promoted to a finding.

### Original and expanded test guarantees

Compared the original test directly with the replacement. The expanded test restores/asserts the bootstrap all-reduce → parity-correct bidirectional batch → default-stream Work wait → first Gloo barrier/broadcast → helper/main affinity order, baseline anchor/probe keys, and equal affinity receipts between modes. It adds all eight ranks, all four strata, both direct orientations, both submission-query outcomes, initialization-before-baseline checking, phase namespace/record separation, active/idle observations, and send/recv hook restoration. `validate_query()` still enforces the selected negative-poll field and polling chronology; dropping the old separate query-equality line does not lose that check. The original persisted-token check is the discrete omission reported above.

Also inspected the unchanged immediate neighbors `test_work_probe_preserves_only_pre_call_negatives` and the real eight-rank Gloo `test_registered_pair_transition`. The latter directly checks cross-pair post-measure/drain chronology. The expanded mocked test is not claimed to reproduce CUDA/NCCL execution.

### Supplied logs and local cost evidence

Inspected actual filenames before use under `/data/ycfeng/tmp/transport_preparation_20261203`: `final.log`, `green.log`, `neighbors.log`, `red.log`, `red_scope.log`, `env.sh`, `local_evidence.json`, `inspect_local_evidence.py`, and the saved edit scripts/source-before hashes. The executor's final log records **73 passed in 7.75s**; the earlier red-scope log reaches the missing-initialization check with 0 observations versus 4 expected. These are inspected executor results, not reviewer reruns.

Independently read only the two supplied local rank-zero JSON files and recomputed:

| Quantity | Reviewer result |
| --- | --- |
| Minimal first deadline → last measurement barrier | 4.697612381 s |
| Profile first deadline → last measurement barrier | 4.625522132 s |
| Combined scheduled windows | 9.323134513 s |
| Last minimal barrier → first profile deadline | 88.849102504 s |
| First minimal deadline → last profile barrier | 98.172237017 s |
| 225/675 linear subset body estimate | 3.107711504333333 s |
| Corresponding estimated body saving | 6.215423008666666 s |
| Proposed 8 GPUs × 15 minutes | 2 GPU-hours |

The file SHA256s match the supplied evidence: minimal `dc1e4f1b66b4e0312ed6f51a2acdde077aecc6871c9bd2bdac5e078e2947e5cd`; profile `74f9223e8c5f2e82d1a4134b179475e101c58ffe6d93f4a5bc18a18a69c4fff1`.

The changed-full total is **1,410 waves**, versus the proposed subset's **510**, both including 30 initialization waves per mode. The report correctly labels the subset timing as an estimate, excludes unknown allocation/setup/export time from the measured windows, and treats 15 minutes as a proposed cap rather than measured runtime. Inspected `H/submit_cp_p2p_benchmark.py` allocation fields and the retained local `T/t05_p2p_platform_h800_1128f.json`: 8 H800 / 64 CPU / 256 GB requested and an archived 250 GiB platform limit are represented without a live-capacity claim. No cloud or platform query was made.

## Executed checks

### Environment and read-only comparison

All Python checks ran from the explicit scratch CWD `/data/ycfeng/tmp/transport_init_review_20261203`, using `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, observed Python **3.12.13**. No dependencies were installed.

```bash
export C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
export S=/data/ycfeng/tmp/transport_init_review_20261203
cd "$S"
export PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$C/tests/integration/megatron_fidelity:$C/megatron-sim-engine:$C"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export SIMULATOR_HARDWARE_TYPE=H800_SXM PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TMPDIR="$S/tmp" XDG_CACHE_HOME="$S/cache" MPLCONFIGDIR="$S/mpl"
export TORCH_HOME="$S/torch" TRITON_CACHE_DIR="$S/triton" TORCHINDUCTOR_CACHE_DIR="$S/inductor"
```

Read-only Git commands:

```bash
git -C "$C" diff 69bb336 -- tests/integration/megatron_fidelity/cp_p2p_benchmark.py tests/unit_tests/profiler/test_cp_p2p_benchmark.py
git -C "$C" show 69bb336:tests/unit_tests/profiler/test_cp_p2p_benchmark.py | sed -n '2975,3155p'
```

An inline `python -B -` check read the baseline producer with `git show 69bb336:tests/integration/megatron_fidelity/cp_p2p_benchmark.py`, compared ASTs with source locations omitted and `phase_record` normalized to `record`, enumerated the actual schedule, and recomputed the two local JSON landmarks above. **PASS**: identical wave body/helpers; 675 registered + 30 initialization waves; 15 conditions; 12 active initialization waves/rank; quoted JSON hashes and arithmetic reproduced. No SQLite was read.

### Unmodified affected direct test

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest \
  -c /dev/null -p no:cacheprovider --rootdir="$S" --basetemp="$S/tmp/direct" \
  "$C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_worker_rendezvous_and_consumer_order" \
  -q > "$S/direct.log" 2>&1
```

**PASS: 64 passed in 3.59s.** These are eight ranks × four strata × two readiness outcomes, with both modes inside each case. No broad suite or repeat of the nine unchanged neighbor cases was run by the reviewer.

### In-memory sentinel fault check

The existing diff removed a value assertion, so one additional affected case was run to determine whether the replacement actually preserved it:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B - > "$S/sentinel_probe.log" 2>&1 <<'PY'
import os
from pathlib import Path
import pytest
import cp_p2p_benchmark as worker
path = Path(worker.__file__)
source = path.read_text()
assert source.count('token=actual,') == 1
# Fault injection is confined to this Python process; no source or test file is changed.
exec(compile(source.replace('token=actual,', 'token=[],'), str(path), 'exec'), worker.__dict__)
S = os.environ['S']; C = os.environ['C']
print('FAULT: persist token=[] instead of the result readback in every wave record')
code = pytest.main(['-c', '/dev/null', '-p', 'no:cacheprovider', '--rootdir=' + S,
                   '--basetemp=' + S + '/tmp/sentinel_probe',
                   C + '/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_worker_rendezvous_and_consumer_order[True-0-one_pair_one_dir]', '-q'])
print('Fault-injected test exit:', code)
raise SystemExit(code)
PY
```

Expected from the original guarantee: test failure. Actual: **1 passed in 0.98s**, exit 0 — **FAIL to detect the injected sentinel corruption**.

A final inline CPU call to `worker_record_errors()` on the two generated `waves['0']` records confirmed `query_errors == []` and `token_errors == ['sentinel token mismatch (poison, stale trial, direction or offset)']` in both modes. Actual persisted token: `[]`; expected: `[1, 5012, 10023, 15034, 20045, 25056]`. This invoked the narrow row validator only, not `analyze()`.

Scratch evidence: `S/direct.log`, `S/sentinel_probe.log`, and `S/tmp/sentinel_probe/test_worker_rendezvous_and_con0/{minimal-0.json,profile-0.json}`. The baseline's explicit token equality establishes that the omission is introduced by the test rewrite; no historical test suite was rerun.

## Limits and milestone self-check

No GPU, cloud, authentication, SSH, platform, installation, dependency change, full analyzer, trace SQLite scan, source/test fix, or Git mutation occurred. Scratch output was confined to `S`; this report is the only persistent workspace write. No current physical-clock arithmetic was re-reviewed, and initialization was not asserted to fix the known posting, polling, sham, reference, clock, or acceptance failures.

For this delegated slice, exact-diff inspection, producer/reader examination, narrow CPU verification, local cost verification, and report delivery are complete. The check-progress self-check found D1–D7 clear: one bounded review, one evidence-driven single-case fault probe, no review/delegation loop, and no expansion into hardware or admission changes. S1–S6 revealed no defect in this review assignment. Branch A: leave governing records unchanged. The next action is the lead's restoration and narrow verification of the sentinel assertion, followed by the lead's acceptance/commit decision and continued all-ticket execution. Hardware improvement, fresh source freeze/preflight, and any concrete resource approval remain outside this review.
