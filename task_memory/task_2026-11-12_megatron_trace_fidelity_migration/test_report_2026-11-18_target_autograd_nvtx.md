# Target native autograd engine NVTX

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Reproduced the missing engine observer context and verified its restoration across all existing CPU capture modes. |

The pinned target observer now enters `torch.autograd.profiler.emit_nvtx()` for native `nvtx` and `on_nvtx` steps. This restores the engine ranges already consumed by the existing launch analyzer to attribute GPU work launched after a backward node's post hook. The `off` and `on` modes do not enter this context. Native model, optimizer and communication behavior are unchanged by this observer correction.

The existing Dense profile contains 22,080 unassigned CUDA activities across 120 measured rank-steps. Read-only SQLite diagnosis `exp-1118-233825-810030` confirms that some launches have only the whole-step range. The old native observer already enables the engine profiler; the target coarse observer omitted it. The existing analyzer combines `autograd::engine::evaluate_function:` with the child CMD node identity. This is a source-supported explanation for missing backward-node tail attribution, not proof that every unassigned activity shares that cause. Gradient zeroing, loss-side work and communication scope coverage remain separate open issues.

The CPU probe executes native forward, loss and backward seams for ranks 0 and 2, each in `off`, `on`, `nvtx` and `on_nvtx` modes. CUDA events and the engine profiler context are mocked. It requires exactly one balanced engine context in observer modes, no context in other modes, unchanged optimizer call counts and complete hook restoration.

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-core020-port
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -u \
  tests/integration/megatron_fidelity/probe_target_capture.py \
  --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
  --output /data/ycfeng/tmp/sc26-target-engine-green-20261118at.json \
  > /data/ycfeng/tmp/sc26-target-engine-green-20261118at.log 2>&1
```

Before the two-line observer fix, the same strengthened probe exited 1 with `AssertionError: Missing native autograd engine NVTX context`; evidence is `/data/ycfeng/tmp/sc26-target-engine-red-20261118at.log`. After the fix it exited 0, printed `TARGET_CAPTURE_CPU_PASS 8` and reported `execution_completed=true`, `passed=true` for all eight cases. Environment: Python 3.12.13, Torch 2.11.0+cu130; pinned target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.

The unchanged launch-oracle and kernel-classification regression files also pass 23 tests under Python 3.10.6 / pytest 8.3.5:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q \
  tests/unit_tests/performance/test_nsys_launch_oracle.py \
  tests/unit_tests/performance/test_analyze_nsys_cmd_kernel_breakdown.py
```

A proposed kernel-name fallback was rejected and fully reverted because it violated two existing provenance tests. Call scope remains authoritative. No GPU recapture has yet verified the engine-context correction, no previously unknown activity has been reclassified as accepted compute, and no formal timing criterion is passed by this CPU result.
