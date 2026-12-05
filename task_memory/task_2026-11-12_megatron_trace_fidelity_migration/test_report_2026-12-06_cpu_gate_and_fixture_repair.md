# CPU gate and relocated-checkout fixture repair — 2026-12-06

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-06 | Recorded the reproducible `TRACE_PARSER` source-escape failure, the minimal relocated-checkout fixture repair, CPU regression results, cleanup guards and unchanged Criterion6/9 limits. |

## Scope and acceptance target

This step repaired the test fixture exposed by the CPU gate continuation. The acceptance target was the existing source-bound approval test in `tests/unit_tests/profiler/test_cp_p2p_benchmark.py`, together with the selected P2P source/reopen checks and the staged-budget checks. The production source-walk and containment behavior was not changed.

The test must exercise a relocated editable checkout. Every source loaded by `target_dense_timing_matrix.task_module_sources()` must be inside the temporary `ROOT`, including the parser loaded through the path-bound `TRACE_PARSER` variable. The test must also preserve the approval-plan byte freeze and source-drift refusal assertions.

## Environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Host interpreter: Python 3.10.6
- Test interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13)
- Pytest: 8.4.1
- `PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler`
- `PYTHONSAFEPATH=1`
- `PYTHONNOUSERSITE=1`
- `PYTHONDONTWRITEBYTECODE=1`
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`
- `CUDA_VISIBLE_DEVICES=`
- Pytest isolation: `--noconftest --import-mode=importlib -p no:cacheprovider`

## Reproduction and diagnosis

The original red loop was run before the fix:

```bash
PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q --noconftest --import-mode=importlib -p no:cacheprovider \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_approvals_advance_without_rebinding_frozen_originals[empty]' \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_approvals_advance_without_rebinding_frozen_originals[populated]'
```

Actual result: **2 failed in 2.50s**. Both cases failed at `target_dense_timing_matrix.py:172` with:

```text
ValueError: Source escapes local checkout: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine/src/core/megatron_trace.py
```

The fixture copied the integration Python files into `tmp_path/sources`, copied the harness and the Nsight helper into `tmp_path`, and changed `submit.timing.ROOT` to `tmp_path`. It did not copy the path-loaded parser or update `submit.timing.TRACE_PARSER`, which still pointed to the original worktree. The containment refusal was therefore the expected production behavior for an incomplete relocated checkout.

The ranked diagnosis was tested in order. The first hypothesis predicted that copying the parser into the temporary checkout and rebinding `TRACE_PARSER` would make both cases pass. That prediction was correct. The production `_checked_local_source()` implementation was left unchanged, and no import-cache workaround was required.

An earlier CPU-gate run also hit a setup-only failure because the parent directories supplied to `--basetemp` did not exist. Creating the two approved parent directories resolved that setup issue before the checks below. It did not change test behavior.

## Implemented repair

The fixture now saves the original `ROOT` and `TRACE_PARSER` before monkeypatching, copies `megatron-sim-engine/src/core/megatron_trace.py` to its corresponding path under the temporary checkout, and sets `submit.timing.TRACE_PARSER` to that copied file. The existing temporary `ROOT` semantics, source-drift mutations and approval registry checks remain unchanged.

Changed file:

- `tests/unit_tests/profiler/test_cp_p2p_benchmark.py`

## Verification

The repaired red loop was rerun with the same two parameterized nodes:

```bash
PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q --noconftest --import-mode=importlib -p no:cacheprovider \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_approvals_advance_without_rebinding_frozen_originals[empty]' \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_approvals_advance_without_rebinding_frozen_originals[populated]'
```

Result: **2 passed in 24.07s — PASS**.

The selected P2P source/reopen checks were then run with a fresh temporary base directory:

```bash
PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q --noconftest --import-mode=importlib -p no:cacheprovider \
--basetemp=/data/ycfeng/tmp/trace-fidelity-cpu-gates-20261206/p2p \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_plan_parity_and_schedule' \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_reopen_sql_inventory' \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_deterministic_spending_boundary' \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_four_pair_cell_accounting_and_independent_reopen' \
'tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_target_route'
```

Result: **9 passed in 8.53s — PASS**. The parameterized cases expanded the five selected test functions to nine test nodes.

The complete staged-budget check file was run with the same interpreter and isolation:

```bash
PYTHONPATH=tests/integration/megatron_fidelity:tests/unit_tests/profiler \
PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q --noconftest --import-mode=importlib -p no:cacheprovider \
--basetemp=/data/ycfeng/tmp/trace-fidelity-cpu-gates-20261206/budget \
tests/unit_tests/profiler/test_target_timing_budget.py
```

Result: **9 passed in 0.18s — PASS**.

`git diff --check` passed after the source change. No `[DEBUG-...]` instrumentation was added, and the production source containment path remains covered by the repaired fixture.

## Scratch cleanup

The test scratch root was `/data/ycfeng/tmp/trace-fidelity-cpu-gates-20261206`. The first cleanup invocation detected its own command line because the target path was passed as an argument; it performed no deletion. A second checker stored under `/tmp` excluded itself and its ancestors from the process scan and completed the full guard sequence.

Before deletion, the checker confirmed:

- current-user ownership (`uid=10250`);
- direct containment under `/data/ycfeng/tmp`;
- a regular non-symlink root directory;
- no foreign symlink target;
- zero external process-command-line references;
- zero external readable `/proc/*/fd` references; and
- zero `lsof` rows for the target (`lsof` exit code 1 because no rows matched).

The guarded removal deleted **312 files, 37 directories and 16 symlinks**, totaling **18,200,377 logical bytes** and **18,907,136 allocated bytes**. The target directory and the temporary checker were both absent after cleanup. Other task directories, including `/data/ycfeng/tmp/codex-review` and `/data/ycfeng/tmp/codex-implement`, were not inspected for deletion and were not changed.

## Status and limits

This step establishes a correct CPU/mock relocated-checkout fixture and passes the selected source, approval, reopen and staged-budget checks. It does not provide a qualified 32 MiB H800 transport measurement, a current worker-runtime upper bound or a current output-storage upper bound. It therefore does not close Criterion6 or Criterion9.

Ticket01 remains open for fresh current-source formal native inputs and qualification, formal replay and matched numerical comparison. The retained `op1128a` stores remain historical two-step pilot evidence and are not upgraded. Ticket05 remains **7/9 verified**; Criterion6 is **FAILED/open**, Criterion9 is **TODO/open**, and the production approval registries remain empty. No GPU/RJob, cloud write/delete, new capture/control, threshold change, force-push or main-branch change occurred.
