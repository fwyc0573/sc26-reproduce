# Trace Control Regression Report

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded failing controls, minimal correction, and CPU validation limits. |
| 2026-11-12 | Recorded original dense GPU controls and corrected independent sample boundaries; compute attribution remains unqualified. |
| 2026-11-12 | Preserved original dense controls and independent NVTX boundary repair; recorded cross-thread attribution limits. |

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

## Actual Dense Original Controls

The applicable higher-level baseline suite subsequently passed44 cases in the qualified image; see `test_report_2026-11-12_dense_fit.md`. Original fake timer controls ran in `exp-1112-195840-687430` on1 H800/codesign with the prescribed Python3.9.18/Torch2.1.2 environment. All four logical ranks executed off/on/NVTX modes,1 warmup and1 measured sample per mode. Each sample is one F/B and one optimizer, not a complete native four-microbatch step. Training/timer source hashes and exact vectors are in cloud reports and `old_dense_controls_1112a.json`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-controls-1112a-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-controls-1112b-launch.py
python3 /data/ycfeng/tmp/megatron-read-original-nsys-boundary.py
```

| Rank | Off sample ms | On sample ms | NVTX/profiler sample ms | On F/B/optimizer ms |
| --- | ---: | ---: | ---: | --- |
| 0 | 140.556564 | 132.718877 | 141.902236 |18.33 /15.93 /75.02 |
| 1 | 134.265844 | 133.637798 | 142.024864 |17.43 /15.82 /75.05 |
| 2 | 120.029542 | 121.714877 | 141.205328 |18.92 /15.41 /65.11 |
| 3 | 134.143653 | 129.849885 | 146.528161 |17.91 /16.01 /65.46 |

Exact values are authoritative in `old_dense_controls_1112a_result.json`; this table is a compact display. Off/NVTX modes recorded no timing commands. Single samples and startup variability do not determine perturbation or accuracy; the accepted5/10/3 protocol remains pending. No matched-native reference is present; predicted/actual model errors are NOT QUALIFIED.

The initial stacked sample NVTX range was closed prematurely by caller FWD range_pop: rank0 reported135+ms whole sampling but Nsight sample contained only FWD. Actual original wrapper rank0 wall141.902236ms versus broken NVTX span37.836430ms confirms the harness failure. Fixed only the independent sample marker to range_start/range_end and reran affected NVTX modes in `exp-1112-200939-008355`,1 H800, new cloud output path. Source timers remain unchanged during both original runs.

| Rank | Corrected whole sample NVTX ms | All launch-correlated kernel union ms | Kernels | Outlive host CMD | Compute oracle |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 |135.308376 |96.659758 |1795 |187 | UNQUALIFIED |
| 1 |155.554428 |96.499960 |1795 |186 | UNQUALIFIED |
| 2 |133.839899 |86.020687 |1645 |63 | UNQUALIFIED |
| 3 |138.044817 |86.020899 |1645 |63 | UNQUALIFIED |

Corrected sample spans agree with the wrapper's wall spans within0.05ms. No orphan runtime correlations were found. However, phase/parent attribution is missing for backward/autograd work on other CPU threads and most compute phases, and memcpy/memset activities are outside this kernel-only extraction. The all-kernel unions above are observations, not accepted actual compute. No numerical error against them is reported as an accuracy verdict. Actual forward parent kernel unions are5.140833/5.110761/5.514909/5.522441ms; original event spans17.43–18.92ms also include launch gaps and different instrumentation conditions. Those unpaired quantities alone do not establish a correction factor.

Original broken projections are in `old_dense_controls_1112a_nsys_unqualified.json`; corrected results are `old_dense_controls_1112b_nsys_result.json`. Raw profiles remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_controls_1112{a,b}/`. The next oracle change must prove thread/operation provenance and account for all required work before formal measurement.


Rank0 launch-thread query of the corrected original profile found1175 kernels/83.411654ms duration sum on the main CPU thread and620 kernels/13.248104ms on a second CPU thread during backward. The CUDA runtime/kernel correlation is complete, but the CMD ranges are on the main thread. Selected SQL result: `old_dense_autograd_threads.json`; query script: `/data/ycfeng/tmp/megatron-query-autograd-thread.py`. This observation motivates an autograd operation-provenance probe; time-window coincidence alone does not establish compute/communication classification. Duration sums here are distinct from kernel unions in the table.
