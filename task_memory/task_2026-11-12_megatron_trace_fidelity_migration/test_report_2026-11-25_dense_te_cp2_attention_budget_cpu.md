# Test report: `dense_te_cp2` attention-budget path on CPU (ticket 03, second half)

| Date | Change |
| --- | --- |
| 2026-11-25 | First version: lead's acceptance reruns of commit `c912037` and the generic H800 two-stream probe. |

## Scope

The code that turns a diagnostic replay into measured attention prices for the simulator
(`tests/integration/megatron_fidelity/context_budget*.py` and its consumers), after two correction
rounds that closed independent review `41d461b8`. Everything here uses synthetic fixtures on CPU.
**No native H800 measurement of the budget exists yet**; no ticket 03 criterion is ticked by this
report.

## Environment

- Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, commit `c912037`.
- `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13), `CUDA_VISIBLE_DEVICES=`.
- Variables from `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env`
  (`W P H T I I0 L N M`), scratch `S=/data/ycfeng/tmp/cp2-budgets-accept-1125`, `TMPDIR=$S/tmp`.

## Checks rerun by the lead

| # | Command | Passing condition | Actual | Verdict |
| --- | --- | --- | --- | --- |
| 1 | `cd "$TMPDIR"; "$P" -B -u "$H/probe_context_budget.py" --directory "$S/run1600-probe" --structural-directory "$N"` | exit 0; every adversarial control refuses with its named reason; the unmodified fixture freezes | exit 0; 68 price cells, 49,280 GPU activities attributed, 160 held-out parents and 3,840 exchanges compared; control groups launch, inventory, landmarks, freeze, lanes and formal all as expected | PASS |
| 2 | `REQUEST_LOG="$S/run1600-native.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/run1600-native-anchor"` | structural simulation of the recorded exchanges unchanged: 411.97 ms | 411.97 ms (ranks 0 to 3 finish at 411.97 / 411.97 / 411.68 / 411.74 ms; 192 context sends and receives per rank) | PASS |
| 3 | `"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp="$S/run1600-focus"` | 40 passed | 40 passed | PASS |

Log files: `$S/run1600-probe.log`, `$S/run1600-native.log`. Evidence file written by the probe run of
the implementer: `cp2_attention_budget_cpu_gates_20261125.json` (SHA-256 `4cdbbd4b6a56d0c8…`).

## Checks reported by the implementer and not rerun by the lead

- Profiler unit suite: 855 passed, 21 failed, 1 error; simulator engine suite: 187 passed, 9 failed,
  3 errors. Both need `--continue-on-collection-errors`. The implementer compared the failing
  identifiers with the baseline in `cp2_simulator_review2_closure_20261125.json` and found them
  identical. The lead inspected that comparison but did not rerun the two suites.
- Six synthetic and ten recorded dense regression results unchanged (508 and 180 predictor requests).

Source: `codex-implement-c26c02b5-07c2-4288-968b-e3d28bbdd36b/implementation.md`.

## What the controls establish

- A GPU launch whose issuing thread disagrees with the enclosing command is refused with its
  correlation and thread; work that ended before the first measured step is reported, not refused.
- A budget cannot be frozen or bound when a parent, an invocation, an exchange or a landmark is
  missing from the samples, even if the seals are recomputed.
- The held-out comparison checks the observed post, local-ready and join positions; a 5 ms shift
  inside a 17.2 ms parent is refused, a 4% error passes, a 6% error fails.
- A freeze needs, per rank, the diagnostic report, its SQLite export and that rank's full-window
  strict replay report; pilot, wrong-rank, wrong-case, wrong-manifest and failed reports are refused.
- The measuring files must be identical across the four ranks' diagnostics.
- A formal comparison without a bound budget, with placeholder prices, or with diagnostic, pilot or
  synthetic evidence in place of timed evidence is refused.

## Generic H800 probe: do two CUDA streams overlap? (observation, 2026-11-25 16:02Z)

Job `exp-1125-235613-933044` (one H800), script `/data/ycfeng/tmp/cp2-pilot-20261125/stream_overlap_probe.py`,
logs `overlap_connections_unset.log` and `overlap_single_connection.log` in the same directory;
60 trials per setting (4 layouts x 3 matrix sizes x 5 rounds).

| `CUDA_DEVICE_MAX_CONNECTIONS` | Small kernels (1024, 4096) | Large kernels (8192) | Two streams together / sum of each alone |
| --- | --- | --- | --- |
| unset | the second stream was never submitted while the first was outstanding | kernels of the two streams alternate (142 of 144 interleaved) | 0.99 to 1.03 |
| `1` (the setting the native recipe requires) | same | strict launch order: the first stream finishes before the second starts | 1.00 to 1.01 |

Observation: with the required setting, GPU work issued on two streams runs one after the other in
launch order; without it the work alternates but the total time is still the sum. Inference, not yet
measured on the real attention: the two forward lanes of one attention invocation cannot shorten
each other on one H800, so the simulator's present parallel composition of the two lanes may
under-predict. The decision waits for the one-rank pilot diagnostic of the real case
(`forward_overlap` in the budget report).

## Limits

- Fixtures are synthetic; prices, held-out errors and lane overlap of the real case are not measured.
- The 5% compute error limit is read from the timing protocol; no other tolerance was introduced.
