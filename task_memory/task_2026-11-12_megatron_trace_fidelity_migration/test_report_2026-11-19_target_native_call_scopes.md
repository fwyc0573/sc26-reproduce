# Target native zeroing and communication observation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Reproduced missing zeroing scope and verified observer-only ranges for the actual Dense native calls. |

The target coarse observer now marks native model/optimizer gradient zeroing as optimizer compute, matching the existing old-version convention. It marks the Dense native `torch.distributed.all_reduce`, `broadcast` and `P2PCommunicator._communicate` calls as communication. These wrappers are installed only in `nvtx/on_nvtx` modes and retain the original arguments, results and launch behavior. They emit the existing CMD phase format without adding CMD records, CUDA events or boundary synchronization. The existing CMD constructor is shared by timed operations and these observation ranges.

Evidence motivating the change is the completed Dense SQLite diagnosis `exp-1118-233825-810030`: unlabeled fill kernels and P2P launches, plus native all-reduces labeled compute by enclosing optimizer/finalization ranges. Source inspection confirms zero_grad_buffer/optimizer.zero_grad at the beginning of native train_step and the listed communication calls in Dense finalization, optimizer and pipeline code. This change does not classify kernels from their names. It does not claim coverage for other collective APIs or inline native loss/sample-count arithmetic.

The existing CPU probe was strengthened to require these scopes in the function body, execute communication both outside and inside optimizer CMDs, preserve passed tensor identities and verify patched functions are restored. Native forward/loss/backward execute on CPU; CUDA events, engine NVTX and communication bodies are mocked.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -u \
  tests/integration/megatron_fidelity/probe_target_capture.py \
  --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
  --output /data/ycfeng/tmp/sc26-target-call-scopes-green-20261119c.json \
  > /data/ycfeng/tmp/sc26-target-call-scopes-green-20261119c.log 2>&1
```

Before the capture fix, the strengthened probe exited1 with `Missing native optimizer_step compute scope`; `/data/ycfeng/tmp/sc26-target-call-scopes-red-20261119c.log` retains the traceback. Afterward it exited0 with `TARGET_CAPTURE_CPU_PASS 8`, `passed=true` and `execution_completed=true`. Both off cases retain zero records/ranges; on retains10/14 CMDs and zero ranges; nvtx retains zero CMDs; on_nvtx retains10/14 CMDs. Each observer case adds six ranges for the two zeroing calls and four communication calls exercised by the fixture.

The existing launch-oracle and classification regression files pass23 tests in0.20s under Python3.10.6/pytest8.3.5:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 \
  /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q \
  tests/unit_tests/performance/test_nsys_launch_oracle.py \
  tests/unit_tests/performance/test_analyze_nsys_cmd_kernel_breakdown.py
```

GPU recapture is required to measure the remaining unknown activities and confirm that native launches occur inside their actual communication ranges. The falsifiable expectation is fewer unknown activities than the original22,080, with zeroing and the wrapped communication calls gaining explicit ranges; complete attribution is a separate, stronger requirement. No formal compute or simulator accuracy is passed by these CPU results.
