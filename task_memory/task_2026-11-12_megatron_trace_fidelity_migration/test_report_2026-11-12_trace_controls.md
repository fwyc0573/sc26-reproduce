# Trace Control Regression Report

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded failing controls, minimal correction, and CPU validation limits. |

## Scope and Environment

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`, branch `trace-fidelity-megatron-upgrade`, pre-change HEAD `cae8b40`. This qualifies P3 measurement controls; it does not establish GPU timing accuracy or complete P3/P4.

CPU interpreter: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6. Host Torch2.1.0+cu121 is reused through system site packages. Pytest8.3.5 is installed only in this test venv. No CUDA device was used; CUDA calls and NVTX were mocked while loading the real CMD source.

Environment commands:

```bash
python3 -m venv --system-site-packages /data/ycfeng/tmp/megatron-fidelity-cpu-venv
python3 -m venv --without-pip --system-site-packages /data/ycfeng/tmp/megatron-fidelity-cpu-venv
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pip install -i http://mirrors.i.basemind.com/pypi/simple/ --trusted-host mirrors.i.basemind.com pytest==8.3.5
```

The first command failed because Debian's `ensurepip` is unavailable. The second creates the isolated venv without ensurepip; the existing system pip then installs into the venv. System Python was not modified.

## Failing Regression and Cause

```bash
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py
```

Before the fix: **9 failed / 4 passed in7.76s — FAIL**. Exact raw log: `/data/ycfeng/tmp/megatron-trace-controls-red.log`. Examples: off still created two timing events; inactive decorators/async paths called global synchronize three times; NVTX-only created an async trace key when none was expected; explicit-duration update wrote a record despite do_trace=False.

Confirmed control-flow causes: CMD timing/window checks ignored do_trace, current CMD installation ignored the capture window, and subop/async timing depended only on current CMD existence. NVTX phase synchronization was independent of timing enablement. These observations reproduce the earlier `cmd_trace_control_check.json` evidence; they are not measured GPU latency.

Correction: centralize the existing window and do_trace conditions in CMD; install current CMD only for timing or active NVTX; skip off parent/subop/async records and timing; balance cleanup for inactive and exceptional exits; preserve NVTX-only attribution without synchronization. Guard fake-mode trace output with the existing do_trace flag. Trace-on timer choices, synchronization defaults, and rounding remain unchanged.

## Passing CMD Validation

```bash
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_subop_sync_mode.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_cmd_ddp_overlap_schema.py
```

After correction: **27 passed in4.52s — PASS**. Raw log: `/data/ycfeng/tmp/megatron-trace-controls-green.log`.

| Expectation | Actual | Verdict |
| --- | --- | --- |
| Off/inactive: no events/sync/records/current CMD residue | All asserted zero/empty/None | PASS |
| NVTX-only: no timing/sync/records, balanced parent and compute/comm phases | Three pushes/pops, zero timing/sync/records | PASS |
| NVTX inactive: no ranges or timing | All asserted zero | PASS |
| Workload exception in NVTX-only | Original exception propagates, two balanced pushes/pops | PASS |
| Trace-on parent and decorated compute | Two events, two records, two global syncs, one parent/one subop | PASS |
| Existing event/global sync, scaling metadata, trace schema and NVTX | Existing assertions pass after explicit do_trace=True fixtures | PASS |

Event elapsed values0.25/0.42ms in fixtures are placeholders. Predicted/actual GPU compute and step times, absolute error, and relative error are **NOT MEASURED**, so no numerical acceptance is asserted.

## Higher-Level Validation Pending Runtime

```bash
/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/distributed/test_ddp_overlap_trace.py tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/test_training_optimizer_microphase.py
```

**4 collection errors in1.83s — ENVIRONMENT BLOCKED**. First error: `ModuleNotFoundError: No module named 'transformer_engine'` from `megatron/profiler/comm_utils/interception_comm.py:3`. Raw log: `/data/ycfeng/tmp/megatron-trace-integration.log`. No higher-level assertion ran. Do not install an arbitrary compiled TE on the host or suppress imports; qualify the supplied baseline image and run these checks with its actual runtime. Fake output guarding still needs an actual fake training execution.
