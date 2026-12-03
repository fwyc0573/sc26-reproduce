# Calibration CUDA runtime resolution: CPU RCA and minimal repair

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded authentic worker failure, actual CPU red/green library-resolution evidence, dependency-scoped repair, targeted lifecycle regression and remaining GPU limits. |

## Scope and disposition

This is a new authentic H800 blocker following the completed Track B r20 closure, not a repeat closure or a clock-policy change. The lead supplied terminal/source-release authority for `20261202cal01`, RJob `exp-1203-163835-999870`: Failed at 10:29:52Z, container/owner exit 1, zero restarts, eight H800 on `gpu-h800-0260`, all 1,845 source pins independently verified after release. This CPU-only executor did not independently query the platform.

**CPU repair PASS. GPU calibration remains unverified.** Only `late_peer_native.py`, one targeted test in `test_late_peer_intervals.py`, and this new report were edited. No commit, submission, plan/spec/registry update, timeout change, NCCL cleanup, runtime installation, cache mutation, network operation or GPU work was performed. The lead owns acceptance and any fresh-marker successor. The old failed receipt remains failed.

## Authentic evidence and root cause

Read-only original evidence directory:

`/data/ycfeng/tmp/calibration_20261202cal01_failure/failed_diagnostics/`

`native.log` immediately before the first resolver error contains two cuDNN Frontend warnings:

```text
Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13. Using libcudart.so.12. Set CUDNN_FRONTEND_CUDART_LIB_NAME to select one explicitly.
```

The rank-0/rank-1 call path enters `calibration_stream`, then `_loaded_cudart`, then rejects `len(paths) != 1` with:

```text
ValueError: Late peer: cannot identify the loaded CUDA runtime for calibration
```

Other ranks subsequently time out after 600,000 ms setting up NCCL. That downstream timeout is not the repaired cause. There is no completed `profiles.json` or completed calibration rank sample; retained `samples/rank*.json` are partial failure diagnostics, not completed measurement evidence.

**Proved implementation defect:** the resolver incorrectly equates the process-wide presence of exactly one mapped CUDA runtime with the ability to identify Torch's runtime. Different runtime versions can be present while Torch's dependency symbols remain unambiguous.

**Worker confidence: high for runtime multiplicity as the trigger.** The original warning explicitly names both versions immediately before the resolver failure, and actual CPU co-loading reproduces the exact exception. Worker `/proc/self/maps` was not retained. The worker's CUDA-12 path, origin, exact build and symbol bindings are unknown; the CPU library path below is not asserted to be the worker's path. This repair does not change cuDNN's own runtime selection.

## CPU feedback loop and ranked hypotheses

Scratch directory (all new temporary files/logs are here):

`/data/ycfeng/tmp/calibration_runtime_resolution_20261203/`

Pinned P runtime: Python **3.12.13**, Torch **2.11.0+cu130**, CUDA build **13.0**. Real `torch` and `transformer_engine.pytorch` were imported from the existing P installation. The CWD was scratch, not the repository, so local `megatron` did not shadow pinned target source. `PYTHONDONTWRITEBYTECODE=1` and `-B` prevented Python bytecode-cache writes.

Actual mapped libraries in the controlled two-runtime CPU probe:

| Mapped path | `cudaRuntimeGetVersion` | Device/inode |
| --- | ---: | --- |
| `/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13` | 13000, rc 0 | 64784 / 1708294219 |
| `/data/ycfeng/envs/openmopd-py312/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12` | 12080, rc 0 | 64784 / 572584658 |

The second library already existed and was explicitly loaded into the CPU probe with `ctypes.CDLL`. No installation or runtime-file modification was needed. Plain Torch/TE imports mapped only CUDA 13 and passed before the fix. Adding the real CUDA 12 library made the unchanged production resolver fail twice with the exact worker exception. A minimized probe retaining Torch plus the second library, but removing TE, also failed. Thus TE import itself is not required to trigger this resolver defect; coexistence is the load-bearing condition. No Nsight binary was executed.

The following hypotheses were ranked and communicated before the symbol-resolution tests:

1. **Multiple runtimes violate a false uniqueness assumption.** Prediction: with both real libraries mapped, Torch's dependency handle still resolves create/destroy/version to CUDA 13. **Confirmed.**
2. **Maps parsing or naming creates a false count.** Prediction: parser entries do not correspond to distinct canonical runtime files. **Rejected for this CPU reproduction:** two distinct files, inodes, version values and symbol addresses were observed.
3. **Runtime has not been mapped yet.** Prediction: runtime mappings/symbols are absent at failure. **Rejected for this CPU reproduction:** both runtimes and the needed symbols were present. The worker warning independently argues against absence there.

## Authoritative dependency mechanism and smallest fix

`readelf -d` on the actual installed ELF files shows:

```text
torch/_C.cpython-312-x86_64-linux-gnu.so -> libtorch_python.so
libtorch_python.so -> libcudart.so.13
libc10_cuda.so -> libcudart.so.13
```

`ctypes.CDLL(torch._C.__file__)` asks the dynamic loader for symbols in the already-loaded Torch extension's dependency scope. This avoids a process-global first-match choice, a directory search, hard-coded CUDA major selection, and fallback behavior. The installed Transformer Engine code also obtains CUDA runtime version symbols through its own core-library handle (`transformer_engine/common/__init__.py`, `_cuda_runtime_major`), rather than requiring a globally unique runtime map.

The production change is limited to `_loaded_cudart`:

```diff
-    # Use the runtime that Torch actually loaded (the wheel's library need not be on LD_LIBRARY_PATH).
     import ctypes
-    paths = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
-             if '/libcudart.so.' in line}
-    require(len(paths) == 1, 'cannot identify the loaded CUDA runtime for calibration')
-    lib = ctypes.CDLL(paths.pop())
+    import torch
+    # Resolve through Torch's dependencies; other CUDA runtimes may also be mapped.
+    lib = ctypes.CDLL(torch._C.__file__)
```

Existing ctypes argument declarations and caching remain unchanged. `calibration_stream` is unchanged: native `cudaStreamCreateWithFlags(..., 1)`, `cuda.ExternalStream`, and matching `cudaStreamDestroy` in `finally`, outside the PyTorch stream pool. Device scoping, attention settings, clock/sampler semantics and immutable inputs are unchanged. No material protocol/interface change was required.

`dladdr` on the corrected production result confirms that create, destroy and runtime-version symbols all reside in the CUDA-13 mapping. In `green_symbol_probe.log`, the resolved create address is `140211084629600`, destroy is `140211084634768`, and runtime-version is `140211084718880`: each exactly equals that same process's direct CUDA-13 handle address and differs from CUDA 12. Addresses are process-specific, not persistent identifiers.

## Regression at the real call seam

New test:

`tests/unit_tests/profiler/test_late_peer_intervals.py::test_calibration_stream_resolves_torch_dependency_with_multiple_runtimes`

Two parameter cases exercise the actual `calibration_stream -> _loaded_cudart` path. Only external boundaries are substituted: fixture maps with two runtimes, Torch's extension identity, ctypes loading and CUDA device/ExternalStream objects. The resolver itself is not mocked. Both normal body completion and a raised body exception must produce exactly:

```text
resolve -> create(flags=1) -> ExternalStream(ptr=99, device=7) -> body -> destroy(ptr=99)
```

The loader must receive Torch's extension path, not an arbitrary runtime path. Argument types are checked. The cache is cleared before/after each case. The test fixture paths are explicitly synthetic, not claimed worker maps.

Before production repair: **2 failed in 1.01 s**, both at the exact original uniqueness exception. After repair, these two cases plus existing `test_exclusive_calibration_survives_pytorch_pool_wrap` passed: **3 passed in 0.54 s**. The existing test continues to establish that calibration does not reuse a wrapped Torch stream-pool slot.

## Exact commands and observed results

Common setup used for the P probes and tests:

```bash
WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer
S=/data/ycfeng/tmp/calibration_runtime_resolution_20261203
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
EXTRA=/data/ycfeng/envs/openmopd-py312/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12
cd "$S"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$WB/tests/integration/megatron_fidelity:$WB/megatron-sim-engine:$WB/tests/performance
set -o pipefail
```

The retained `probe.py` imports real Torch/TE, prints actual runtime maps, versions, file identities and create-symbol addresses, then directly calls production `_loaded_cudart`. The retained `symbol_probe.py` additionally resolves each symbol with `dladdr` and asserts canonical CUDA-13 identity.

| Exact invocation (after setup) | Expected / actual result | Evidence |
| --- | --- | --- |
| `timeout 60s "$P" -B probe.py` before repair | Single runtime; exit 0, CUDA 13 selected. PASS control. | `red_probe_1.log` (historical filename; this control was green) |
| `timeout 60s "$P" -B probe.py "$EXTRA"` before repair, twice | Exact original ValueError; exit 1 both times. Expected RED reproduced. | `red_probe_2.log`, `red_probe_3.log` |
| `timeout 60s "$P" -B minimal_probe.py "$EXTRA"` before repair | Torch without TE still yields two mappings and same exception, exit 1. Expected RED. | `minimal_red.log` |
| `timeout 60s "$P" -B symbol_probe.py "$EXTRA"` before repair, candidate handle | Three symbols resolve to CUDA 13. PASS after canonical-path correction below. | `symbol_probe_canonical.log` |
| `timeout 60s "$P" -B probe.py "$EXTRA"` after repair | Both actual runtimes mapped; production resolution succeeds, exit 0. PASS. | `green_probe_multiple.log` |
| `timeout 60s "$P" -B probe.py` after repair | Single-runtime behavior retained, exit 0. PASS. | `green_probe_single.log` |
| `timeout 60s "$P" -B symbol_probe.py "$EXTRA"` after repair | Corrected production resolver's three symbols all match CUDA-13 identity; exit 0. PASS. | `green_symbol_probe.log` |

The minimized reproducer's full body is:

```python
import ctypes
from pathlib import Path
import sys
import torch
from late_peer_native import _loaded_cudart
extra_runtime = ctypes.CDLL(sys.argv[1])
print('\n'.join(sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/libcudart.so.' in line})), flush=True)
_loaded_cudart()
```

Targeted test commands, with no cache provider or automatically loaded plugins:

```bash
# Before fix: 2 failed at the exact production exception.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 60s "$P" -B -m pytest -p no:cacheprovider -q \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_calibration_stream_resolves_torch_dependency_with_multiple_runtimes"

# After fix: 3 passed in 0.54 s.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout 60s "$P" -B -m pytest -p no:cacheprovider -q \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_calibration_stream_resolves_torch_dependency_with_multiple_runtimes" \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_exclusive_calibration_survives_pytorch_pool_wrap"
```

Logs: `regression_red.log`, `regression_green_p.log`.

Q compatibility attempt used Python **3.10.6** and no target-source path:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=$WB/tests/integration/megatron_fidelity:$WB/megatron-sim-engine:$WB/tests/performance \
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -B -m pytest -p no:cacheprovider -q \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_calibration_stream_resolves_torch_dependency_with_multiple_runtimes" \
  "$WB/tests/unit_tests/profiler/test_late_peer_intervals.py::test_exclusive_calibration_survives_pytorch_pool_wrap"
```

**NOT RUN:** interpreter exited 1 with `No module named pytest` before test collection (`regression_green_q.log`). No dependency was installed or borrowed from another interpreter. Required pinned-P validation passed; Q compatibility remains unverified.

Dependency inspection:

```bash
SITE=/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages
readelf -d "$SITE/torch/_C.cpython-312-x86_64-linux-gnu.so" | grep NEEDED
readelf -d "$SITE/torch/lib/libtorch_python.so" | grep NEEDED
readelf -d "$SITE/torch/lib/libc10_cuda.so" | grep NEEDED
```

Preservation checks:

```bash
git -C "$WB" diff --check
cd "$S"
sha256sum -c protected_before.sha256
```

Both passed. The saved manifest covers original `native.log`, `failure.json`, old untracked plan/submission receipt, and unchanged `t05_spending_evidence.py`. Existing `codex-*` directories were not modified or staged. No full 1,006/603 suite or SQLite campaign was run.

## Investigation errors and validation limits

- Initial `symbol_probe.log` failed its own string-equality assertion because `dladdr` returned Torch's dependency path containing `../..`, whereas maps contained the canonical path. Actual symbol addresses and versions already matched. The scratch probe was corrected to compare `Path.resolve()` identities and passed; original failed log retained. Production code never uses this comparison.
- Local Nsight discovery included timed-out filesystem searches (60 s and 25 s); these were stopped by their command timeouts and abandoned once actual installed-library coexistence supplied the required red loop. No Nsight execution or installation followed.
- Actual CPU probes call only runtime-version/symbol-resolution APIs, not native stream creation/destruction or model computation. Stream lifecycle behavior is verified with boundary doubles, not a GPU.
- No worker maps, Nsight interception behavior, live CUDA context, real private-stream creation, clock calibration, attention execution, completed rank sample or Criterion 7 acceptance is established by this result.
- High confidence in the narrow resolver repair does not imply that a new GPU run has no other blocker. Any future run requires the lead's fresh marker and newly pinned source evidence; do not overwrite or relabel `20261202cal01`.

## Progress self-check

RCA and post-fix checkpoints applied the `check-progress` skill. The bounded frontier is this new Ticket-05 runtime blocker, not historical r20 remediation. Actual CPU reproduction, dependency selection, regression and prescribed evidence are complete. All D1–D7 execution-drift checks are CLEAR at handoff: no broad suites, library-search retry campaign, registry change or extra feature was added. Q's missing pytest is explicitly retained, not repaired outside scope. Authoritative plan/progress still describe the earlier queued job; the newer delegated Failed/source-released authority supersedes that snapshot, and updating task status remains the lead's responsibility. No specification, criterion or dependency change is needed.

Next ownership: lead reviews the bounded diff and this report, owns Git/task-state updates, and decides any fresh-marker H800 continuation. This executor stops without submitting or committing.
