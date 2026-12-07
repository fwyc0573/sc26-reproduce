# Ticket publication and overlap CPU verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded the reviewed ticket graph, source/worktree boundaries and actual CPU scheduling checks. |

## Environment and scope

Working tree: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation.
Initial revision: ba0d1c3. Target: core_v0.20.0 at685fb8bd970185e9ac3283fe32a5d6667bf4b268.
Host publication checks use Python3.10.6; overlap checks use the absolute venv interpreter
/data/ycfeng/envs/megatron-core020-cu130/bin/python, Python3.12.13, Torch2.11.0+cu130;
no conda activation. CUDA_VISIBLE_DEVICES is empty. No GPU/RJob was submitted or stopped.

## Commands and observed results

1. `python3 /data/ycfeng/tmp/trace-fidelity-tickets-20261207/validate_tickets.py`
   Expected: all blocker references exist, DAG, no01 active blocker, no05b->06/07 edge,
   correct MG order, history tables, truthful CC scope and superseded parent05.
   Actual: passed=true,15 ticket files,11 active graph nodes. PASS.
   Initial draft checks exposed missing spaces in the new06/07 blocker sentence and an absent
   history table on the old checkpoint; both were corrected. The validator was also corrected to
   accept the existing UTC-date history header; no old evidence was rewritten.
2. `git diff --check` from the worktree: expected no whitespace errors; exit0, no output. PASS.
3. Existing overlap scheduler suite, exact command (CWD /data/ycfeng/tmp/trace-fidelity-overlap-20261207):

```bash
env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler/test_target_overlap_simulation.py -q --basetemp=/data/ycfeng/tmp/trace-fidelity-overlap-20261207/pytest > /data/ycfeng/tmp/trace-fidelity-overlap-20261207/pytest.log 2>&1
```

Expected: existing native bucket/trigger/wait scheduling and refusal regressions all pass.
Actual:53 passed in6.88s, exit0. PASS. Raw log is temporary; this durable report retains the result.

## Review disposition and limitations

Local independent reviewer approved the proposal and then the four adopted AGY deltas.
AGY returned REQUEST_CHANGES with architecture acceptance and four required corrections; all are
assigned concrete acceptance criteria, not claimed implemented. CC is incomplete/skipped after
provider safeguard_stop/frontier_llm, with no repeat or route change. Review evidence is in
review_2026-12-07_vertical_tickets.md. Ticket-source publication does not establish GPU fidelity.

No new predicted/actual hardware values or numerical error ratios exist in this step. Historical
FAIL remains FAIL; formal09/10, real B.4 simulator closure11, MG12 and Phase C remain open.
