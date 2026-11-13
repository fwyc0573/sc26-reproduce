# Complete TP2 Qwen Replay Entry

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Connected TP2 mapping and optimizer replay to the existing complete-training entry; verified local command/lifecycle checks. |

## Change and scope

`replay_qwen_expert_receives.py` now accepts qualified parallel and optimizer operands for the approved TP2 case. It enters `replay_parallel_mappings` before model construction, creates the per-step TP/EP and reduction readers on the first forward microbatch, and checks complete consumption after each optimizer step. It uses the existing native pipeline replay and work/state observers. TP1 retains its qualified expert-boundary and buffer-ring inputs.

`run_qwen_expert_receive_probe.py` selects the existing TP1 or TP2 case from the supplied qualification, builds all selected rank commands through `run_old_qwen_fit.py`, and retains the native scheduler, deterministic-backward mode, work comparison and strict state comparison. TP2 readiness must match the selected native report, all native ranks and the complete step window. `load_qualified_inputs` checks source identity, native-report identity and operand metadata before startup without loading large tensors.

These changes prepare the complete GPU diagnostic. There is no actual TP2 NCCL or complete GPU training-state result yet. Native TP2 operands remain pending behind the existing Dense resource dependency. Coarse compute operations, timing semantics, strict numerical equality and formal thresholds are unchanged.

## Local verification

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`.
Runtime: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6, Torch2.1.0+cu121, pytest8.3.5.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_complete_replay.py tests/unit_tests/profiler/test_qwen_optimizer_replay.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/performance/test_qwen_backward_observation.py tests/unit_tests/profiler/test_dense_state_comparison.py
```

Expected: all16generated TP1/TP2 rank commands preserve two complete native steps, eight microbatches, logical topology, scheduler and deterministic backward; mismatched qualification fails. The entry installs mappings before setup, shares one replay across a step's microbatches, routes denseDP2/singleton expert/MP4 reductions correctly and rejects incomplete consumption. Existing arithmetic, observer-failure and state checks pass.

Observed: **51 PASS, 1 warning, 2.13s**. The TypedStorage warning is pre-existing. Lifecycle tests use injected module/replay boundaries; they establish orchestration and refusal behavior, not GPU kernels or optimizer arithmetic. Scalar arithmetic has its separate synthetic tests in `test_report_2026-11-14_qwen_optimizer_replay.md`.

Initial lifecycle check:8PASS/2FAIL, both `KeyError: inspection` before setup because the synthetic command fixture lacked operand metadata. Adding that fixture field resolved both cases. Production qualification checks were unchanged.

Python3.9 grammar and `git diff --check` PASS. The native waiter's five CPU-qualified files and its owner source remain unchanged. Dense remains13/72commands; source isolation is preserved.

## Company-runtime preparation

Worker: `/data/ycfeng/tmp/megatron-complete-qwen-image-preflight-1114g.py`.
Launcher: `/data/ycfeng/tmp/megatron-complete-qwen-preflight-launch-1114g.py`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-complete-qwen-preflight-launch-1114g.py --dry-run > /data/ycfeng/tmp/megatron-complete-qwen-preflight-dry-run-1114g.json
```

SDK dry-run PASS:0GPU/8CPU/64GB, personal codesign backend, existing company image/localNFS, required nodeAffinity excluding Dense0346. The prepared worker runs only the23new CPU checks and an end-to-end native-format synthetic optimizer qualification/replay (8ranks ×2steps ×3reductions=48). Synthetic outputs are produced for this fixture; they must never be described as actual native NCCL evidence. Actual submission/result remains pending.
