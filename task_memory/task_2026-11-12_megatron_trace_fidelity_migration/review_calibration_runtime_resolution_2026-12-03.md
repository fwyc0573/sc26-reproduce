# Review: I005 calibration CUDA runtime resolution

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Completed one bounded, independent review of the two-file runtime-resolution fix, inspected retained CPU/native evidence, and independently passed three affected CPU tests. |

## Findings

**No findings.** Verdict: `no_findings`.

**CPU/CODE READY** for the lead's fresh `20261203cal02` calibration continuation, subject to the existing source-pinning and submission prerequisites. **GPU calibration remains unverified.** This review does not close Criterion 7, register clock bounds, qualify GPU functionality, or change Ticket 05's acceptance status.

## Reviewer and scope

Reviewer: delegated general-purpose agent, using the configured model; no recursive delegation. Reviewed the complete working-tree diff against HEAD for only:

- `tests/integration/megatron_fidelity/late_peer_native.py`, resolver at lines 104–113.
- `tests/unit_tests/profiler/test_late_peer_intervals.py`, new parametrized regression at lines 833–883.

Reviewed source SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `late_peer_native.py` | `be7c05949c09cb84c4e4c6dd33d5e8f0d05f47acf79695f02caa109a4831d91f` |
| `test_late_peer_intervals.py` | `bdf71d116415903032c0350ab2821db611a7327acfd8ba4a9fb836fdea4a8416` |

Read the current requirements supplement, plan and relevant Ticket 05 state in sibling `trace-fidelity-cp2-consolidation`, the lead's dated `test_report_2026-12-03_calibration_failure_20261202cal01.md`, and this worktree's `test_report_2026-12-03_calibration_runtime_resolution.md`. The completed r20 closure was not reopened. No source, threshold, argument, resource, registry, Git or platform change was made by this reviewer.

## Correctness and lifecycle assessment

1. **The repair addresses the demonstrated failure.** Retained `native.log` lines 1391–1392 explicitly warn that both `libcudart.so.12` and `libcudart.so.13` are loaded. The immediately following traceback reaches the old process-wide cardinality guard through `observed -> calibration_stream -> _loaded_cudart`. The retained real-library CPU reproduction fails at that same guard with two distinct runtime files. The later six NCCL initialization timeouts are not evidence against this resolver repair.
2. **Resolution is tied to Torch, not an arbitrary runtime choice.** `ctypes.CDLL(torch._C.__file__)` resolves symbols through the imported extension's dependency scope, rather than selecting the first mapped path, choosing a CUDA major by a literal, or falling back to another library. Independent `readelf -d` inspection confirms the actual pinned extension needs `libtorch_python.so`, which directly needs `libcudart.so.13`; `libc10_cuda.so` also directly needs CUDA 13. The retained `dladdr` probe calls the corrected production resolver and attributes create, destroy and version symbols to the same canonical CUDA-13 library while CUDA 12 is also mapped. The printed addresses agree with that process's direct CUDA-13 handle and differ from CUDA 12.
3. **Private-stream ownership is unchanged.** The diff leaves `calibration_stream` intact: device-scoped native `cudaStreamCreateWithFlags(..., 1)`, `cuda.ExternalStream` wrapping the returned pointer, and matching device-scoped `cudaStreamDestroy` in `finally`. It still avoids the Torch stream pool. Argument declarations, cached handle ownership, sampler use and teardown ordering are unchanged. The new tests exercise the real resolver call path with external-boundary doubles, including normal completion and a body exception; the existing pool-wrap test still verifies separation from pooled model streams.
4. **There is no protocol or resource expansion.** This diff does not change workload arguments, attention settings, clock thresholds, inputs, CPU 64, memory 250 GiB, eight H800, or nonpreemptible allocation. It does not alter cuDNN's own runtime selection.

## CPU evidence and independent verification

Existing evidence inspected under `/data/ycfeng/tmp/calibration_runtime_resolution_20261203`:

- `probe.py`, `symbol_probe.py`, and `minimal_probe.py`: actual installed-library probes, not substitutes for the production resolver.
- `red_probe_2.log` and `minimal_red.log`: original resolver rejects CUDA-12/CUDA-13 coexistence; the minimized reproduction does not need TE to trigger the guard.
- `green_probe_multiple.log`, `green_probe_single.log`, and `green_symbol_probe.log`: corrected resolution succeeds for both single and dual mappings; dual-mapping symbol ownership is CUDA 13.
- `regression_red.log`: both new parameter cases fail at the original production guard before repair.
- `regression_green_p.log`: those two cases plus pool-wrap pass, **3 passed in 0.54 s**, in P, Python **3.12.13**, Torch **2.11.0+cu130**, CUDA build **13.0**. These are inspected implementation-agent results, not reviewer reruns.

The reviewer independently executed exactly three affected test cases with Q, Python **3.10.6**, using the already-existing pytest installation specified in the assignment. No dependency was installed. Exact command:

```bash
WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer
Q=/data/ycfeng/tmp/stepmind-env/bin/python
cd /data/ycfeng/tmp/calibration_runtime_resolution_20261203
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages:$WB/tests/integration/megatron_fidelity:$WB/megatron-sim-engine:$WB/tests/performance \
timeout 60s "$Q" -B -m pytest -p no:cacheprovider -q \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_calibration_stream_resolves_torch_dependency_with_multiple_runtimes" \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_exclusive_calibration_survives_pytorch_pool_wrap"
```

Expected: both resolver/lifecycle cases and pool-wrap pass. Actual: **PASS — 3 passed in 0.60 s**, exit 0. This resolves the earlier Q attempt's missing-pytest invocation gap for these three tests only. No broad suite or additional dynamic probe was run. `git diff --check -- <the two reviewed paths>` also passed.

Independent ELF inspection used `readelf -d` with `grep NEEDED` on these existing files:

```text
/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/torch/_C.cpython-312-x86_64-linux-gnu.so
/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/torch/lib/libtorch_python.so
/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/torch/lib/libc10_cuda.so
```

## Verification limits and handoff

The combined evidence is adequate CPU proof of this narrow runtime-resolution correction and supports proceeding to the identically configured fresh-marker calibration. It does not prove real stream creation/destruction on H800, profiler interception, GPU marker isolation, attention execution, complete rank reports, measured bounds, or absence of another worker blocker. Real stream lifecycle is covered here with boundary doubles, not actual GPU calls.

The worker's CUDA-12 path, origin, exact build and symbol bindings remain unknown; its coexistence warning is observed. The CPU probe's explicitly loaded CUDA-12 path must not be attributed to that worker. No change to cuDNN runtime selection is inferred or recommended from this diff alone.

The failed `20261202cal01` result remains failed: eight incomplete reports, zero calibration blocks and no bounds. Terminal status and all 1,845 pre-fix source-pin checks are the lead's verified authority, not a platform inspection repeated by this reviewer. The lead owns refreshed source pins, Git, task-state updates and the serial `20261203cal02` submission with unchanged resources and arguments.

Progress self-check applied at the bounded-review milestone: requirements/diff inspection, retained-evidence assessment and the three-test independent check are complete; D1–D7 are CLEAR within this assignment. No scope or dependency correction is needed. The next action is lead-owned fresh calibration, not another historical closure or broad CPU pass. Review stops here.
