# CPU-only measurement-method diagnosis: test report

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded exact arithmetic reproduction, lead rerun/equality, source checks, protection checks and retained execution failures. |

## Scope and environment

This verifies the user-confirmed bounded diagnosis, not hardware accuracy, formal clock-v2, a lane policy, spending or long-CP2 timing acceptance. Requirements and plan remain in this task directory. Baseline C HEAD was `94a1c7aa485d6738df49cef7655c47cfd406fcbd`.

```text
C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
H=$C/tests/integration/megatron_fidelity
T=$C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
A=/data/ycfeng/tmp/calibration_20261203cal02/analysis
S=/data/ycfeng/tmp/cp2_cpu_diagnosis_20261203
Q=/data/ycfeng/tmp/stepmind-env/bin/python
```

Q and lead `/usr/bin/python3` are Python3.10.6. No conda activation, install, Torch/GPU initialization, cloud operation or network read occurred. JSON-heavy execution used a60-second timeout and user-systemd scope with MemoryMax30G, scratch CWD, explicit H-only PYTHONPATH and `-B`/`PYTHONDONTWRITEBYTECODE=1`. No SQLite or native admission reader was invoked. No broad test suite or historical closure was repeated.

Source under test: `H/analysis_calibration_bounds.py`, SHA256 `d302d089a7213cbbab301edc686633bdc96b7b11b915666a1f33201ce5d73a52`. This is the sole new source file; existing source/test behavior is unchanged.

## Results

| Check | Passing condition | Actual | Result |
| --- | --- | --- | --- |
| Selected evidence identity | All four selected inputs match original manifest; manifest matches known trust-root hash | 4/4; original manifest39 entries, SHA256 `ae3e4386f8f27d4c78b14dd151547722ff326dd86a76a439e2193ef3356b632a` | PASS, not full-capture reauthentication |
| Endpoint/probe coverage | Every expected endpoint and retained timestamp/probe accounted for, no duplicates or omission | 96 endpoints,6720 timestamps,4880 probes =2488 train+2392 held | PASS |
| Original certificate arithmetic | Recomputed host offset, residual, slack, drift, q, same-device, mixed and isolation fields equal recorded values | 96/96 exact; worst mixed25529564ns and isolation25540582ns | PASS |
| Saved probe arithmetic | RAW/API intersections valid; every saved API constraint, extent, width and launch/fence gap equals original | 4880/4880 exact | PASS |
| Held diagnostic | All held intervals checked, not dropped or refitted | 2392 original-consistent;1364 inside both training intervals,223 containing both,805 partial | PASS for interval arithmetic, not precision validation |
| Conditional result labelling | Training-cone-only field remains separate; no original certificate replaced or policy reader called | 8156–121724ns; all96 above1000ns; no original method/threshold change | PASS for conditional diagnosis only |
| Necessary controls | Reproduce direct lead calculation without formal verdict | 3/32 endpoint comparisons obstructed for any e>=0, spanning3/16 triples; tightest remaining cell e<53284ns | PASS |
| Device geometry | Keep every endpoint and distinguish geometric observation from eligibility/policy | 96 lack positive cross-lane kernel overlap;7 satisfy existing1000ns device allowance; no serial-policy inference | PASS |
| Lead fresh execution | Final standalone script exits0 and all four outputs equal assignment bytes | exit0,4.451s;4/4 byte-identical | PASS |
| Current-path inventory | Check decisive current selectors/refusals; distinguish saved results and selected-path absence from executed tests/global search | Recording selector exists; long observer release/rules absent; bookkeeping/residual policies absent; current formal slots absent; approval sets empty | PASS for bounded source/presence inspection |
| Protected state | Three protected hashes unchanged; both approval sets empty | 3/3; `CAPTURE_RELEASES=BOUNDS_APPROVALS=frozenset()` | PASS |
| Source syntax | New script parses on Python3.10.6 | `ast.parse` passed | PASS |

The exact saved-versus-recomputed nonzero mixed/isolation bounds have absolute difference0ns and relative difference0. No prediction-versus-hardware simulation comparison was run; an e2e error percentage is therefore not applicable. Conditional values are model implications, not predictions with independently measured true residuals.

## Exact arithmetic execution

Clock assignment initial and final executions used the same script and four selected original inputs, writing under `S/clock`. Both exited0; the final execution added coverage/constant-interval assertions and incorporated the already checked necessary-predicate calculation. It did not change a production method.

```bash
cd "$S/clock"
timeout 60s systemd-run --user --scope -p MemoryMax=30G \
  env PYTHONPATH="$H" PYTHONDONTWRITEBYTECODE=1 \
  "$Q" -B "$H/analysis_calibration_bounds.py" \
  --analysis-dir "$A" --output-dir "$S/clock" \
  > arithmetic_final.stdout.json 2> arithmetic_final.stderr.txt
rc=$?; printf '%s\n' "$rc" > arithmetic_final.exit.txt
```

Lead fresh-output execution, after the wrapper failure described below:

```bash
mkdir -p "$S/lead_validation"
cd "$S/lead_validation"
TIMEFORMAT='elapsed_s=%R user_s=%U system_s=%S'
{ time timeout 60s systemd-run --user --scope -p MemoryMax=30G \
  env PYTHONPATH="$H" PYTHONDONTWRITEBYTECODE=1 \
  "$Q" -B "$H/analysis_calibration_bounds.py" \
  --analysis-dir "$A" --output-dir "$S/lead_validation" \
  > verified.stdout.json; } 2> verified.stderr.txt
rc=$?; printf '%s\n' "$rc" > verified.exit.txt; exit "$rc"
```

Observed stderr: only systemd scope announcement and `elapsed_s=4.451 user_s=4.350 system_s=0.097`. Observed exit0. No timeout/resource increase or fallback occurred.

The lead equality check used `/usr/bin/python3 -B`, scratch CWD:

```python
from pathlib import Path
import hashlib, json
s = Path('/data/ycfeng/tmp/cp2_cpu_diagnosis_20261203')
for name in ('clock_endpoints.json', 'clock_held_constraints.json',
             'clock_summary.json', 'clock_predicate_precision.json'):
    assert (s/'lead_validation'/name).read_bytes() == (s/'clock'/name).read_bytes()
a = json.loads((s/'lead_validation/clock_summary.json').read_text())
assert a['manifest']['sha256'] == 'ae3e4386f8f27d4c78b14dd151547722ff326dd86a76a439e2193ef3356b632a'
for row in [*a['authenticated_inputs'].values(), a['manifest'], a['script'], a['clock_source']]:
    assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
```

Observed file hashes:

| Output | SHA256 |
| --- | --- |
| clock_endpoints.json | `2cf2e8f7fbc1e2aff27cba5b84a874589331ec241498d43ad644e95a26626f89` |
| clock_held_constraints.json | `bb6621da1c79bd26c519dd472e26cfd98e27f7d195a3b773b6381ef83de65d23` |
| clock_summary.json | `9e3e2f2b4324219c62f9ca8475652ac6f3680b1a5c164ecf05cf4a124c3ad870` |
| clock_predicate_precision.json | `ac2c1bcddc6300000d3d5fc1455e9096523537c0183168a969e246deff95fefc` |

The lead's earlier independent one-shot command is retained in `S/predicate_command.md`; its output matches the final predicate output byte-for-byte. All96 endpoint values are retained in the task CSV; the summary, predicate output and lead-verification JSON are retained byte-for-byte under the `calibration_bound_*` / `calibration_predicate_precision_*` paths linked from the main report. The larger detailed expansion remains scratch, reproducible from the original durable inputs.

## Source and current-path checks

Clock provenance: `git show dad3653:<path>` reproduces the full historical `cp_p2p_protocol.py` and `late_peer_profile.py` hashes in the authenticated witness. AST comparisons found the five arithmetic methods (`drift/host/calibrate/residual/gpu`), DRIFT_PPM, `raw_clock` and `measured_bounds` identical. The constructor differs as recorded below; all96 actual anchor lists satisfy the historical stricter guard. Commands and complete outputs: `S/clock/commands.md`, `source_arithmetic_identity_v2.json`.

The lead read the final script and both assignment reports, then directly checked:

- `report_context_io_intervals.py:60–163`: actual case selector and released-recording guards.
- `attention_elapsed_plan.py:277–292`: actual case-bound observer lookup/refusal.
- `context_budget.py:427–434` and `target_dense_residuals.py:312–324`: measured-bookkeeping refusal and unqualified missing residual policy.
- `context_readiness.py:551–645`: exact5–9/10–14 price windows, local/strict/transport/policy inputs, ordinary release and purpose/source gates.
- `late_peer_rule.py:358–557`: actual control, host/post, opportunity and isolation dependencies.
- Original negative/final integration records and current task requirements/plan/tickets.

The inventory's standard-library check ran `timeout 60s /usr/bin/python3 -B inspect_inputs.py > inspected_inputs.txt` from `S/gaps`, Python3.10.6, exit0. The lead read that script and the registry's `evidence()`/long-case construction, then ran `timeout 60s /usr/bin/python3 -B "$S/gaps/inspect_inputs.py" > gap_presence.txt` from `S/lead_validation`; `cmp gap_presence.txt "$S/gaps/inspected_inputs.txt"` passed byte-for-byte. Exact selected filenames/fields are retained there. Absence is scoped to current local registry-selected paths; no cloud scan, production-module execution or formal consumer trial was run.

## Retained failures and limits

1. The clock assignment initially asserted entire-class AST equality and received `AssertionError: {'DRIFT_PPM': True, 'ClockMap': False}`. Current C additionally allows adjacent nonoverlapping host anchors; the historical constructor required a strict gap. The corrected provenance check separately reports that difference, compares unchanged arithmetic methods and checks all actual inputs against the historical guard. No source code was repaired; this is not a generic legacy exception. Original failure: `S/clock/source_identity_initial_failure.txt`.
2. Lead's first timing wrapper attempted `/usr/bin/time`, which is absent: **`Failed to find executable /usr/bin/time: No such file or directory`**, exit1. The diagnostic itself did not execute and `runtime.txt` was not created; its attempted read returned ENOENT. Retained logs: `S/lead_validation/arithmetic.stderr.txt`, `arithmetic.exit.txt`. The actual rerun used the existing bash `time` keyword with unchanged script, inputs, resource limits and assertions. No package was installed.
3. The gap-inventory runtime ended **error, `This operation was aborted`** after writing the18689-byte report and supporting files. No cause is established and no successful final agent completion is claimed. The lead accepted the inspected artifact/source claims, not the failed lifecycle status. No restart or replacement review was requested.
4. Initial filename-discovery misses and an overbroad instruction-file directory search are retained in progress; permission/ENOENT results were not interpreted as product defects and no permissions changed.
5. Earlier AGY exit124 still supplies no independent report. These assignments and lead checks do not retrospectively change it into `no_findings` or review approval.

No true hardware clock offset, global rate guarantee, timestamp reconstruction error, scheduler cause, clean-regime ratio, transport price, sensitivity width, formal all-rank price or e2e accuracy was measured here. All original measurement refusals, protected fixtures and empty approvals remain effective.

## Packaging and task-state checks

The explicit path list is `S/diagnosis_paths.txt`:16 intended files, consisting of six tracked task documents plus ten selected new files (including the two prior planning/review records). `git diff --name-only`, `git diff --cached --name-only`, `git ls-files -u`, `git ls-files --others --exclude-standard`, exact HEAD/branch/main-ref checks and selected content checks passed before staging. The92 starting untracked paths all remain; the eight diagnosis additions produce100 before staging. This verifies path preservation, not content hashes for every unrelated untracked file. No private-key/AWS-key/GitHub-token/Bearer-value pattern was found in the intended files; no raw log, credential, codex provenance or cold1 path is selected.

CSV verification found96 unique rank/slot rows and94 dominated by held slack. Ticket05 has exactly five checked and four open criteria. There is no MERGE_HEAD or unmerged index entry. One exact-text ticket edit refused an incomplete context and was corrected to the actual unique line; the failed attempt applied no edit. No source change resulted. The latest requirements were re-read. Delivery is one normal local diagnostic commit; no push or new external action is part of this execution.

Initial staged `git diff --cached --check` exited2 on the new CSV's97 CRLF endings (the standard-library writer default). The original bytes are retained in `S/lead_validation/endpoints_initial_crlf.csv`; `S/csv_format_correction.json` records the cause. Normalization changed line endings only: parsed header and all96 rows are exactly equal. After re-staging that CSV, `git diff --cached --check` passed for all16 intended paths. No arithmetic rerun or source edit was needed. The90 unrelated prior untracked paths remain outside the index.
