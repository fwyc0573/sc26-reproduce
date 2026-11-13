# Complete TP2 Qwen Replay Entry

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Consumed successful company CPU run,48synthetic reductions and20unchanged source hashes; released its source freeze. |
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

SDK dry-run PASS:0GPU/8CPU/64GB, personal codesign backend, existing company image/localNFS, required nodeAffinity excluding Dense0346. The prepared worker runs only the23new CPU checks and an end-to-end native-format synthetic optimizer qualification/replay (8ranks ×2steps ×3reductions=48). Synthetic outputs are produced for this fixture; they must never be described as actual native NCCL evidence. The actual result is recorded below.

## Company-runtime result

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-complete-qwen-preflight-launch-1114g.py > /data/ycfeng/tmp/megatron-complete-qwen-preflight-launch-1114g.log 2>&1
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-query-complete-qwen-dense-1114g.py
```

Job `exp-1114-023205-051111`, owner86653: **Succeeded**, owner/container exit0, restart0. Worker ran2026-11-14 02:32:53–02:33:02 HKT on node0221, distinct from Dense0346. Actual Python3.9.18, Torch2.1.2, pytest8.4.1. New checks: **23PASS,1warning,2.62s**. End-to-end CPU fixture: **48/48 input-only reduction outputs exact**,28peer groups,8ranks ×2steps, full worker6.879424833s. All synthetic scalar outputs equal7 with absolute/relative error0. These values are CPU arithmetic evidence; no simulator or actual native GPU comparison was performed.

PersonalAPI verifies creator i-fengyicheng, company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4, current localNFS source `/data/ycfeng`,0GPU/8CPU/64GB and required node exclusion. All20source hashes are unchanged. Owner exit0 was consumed through `write_stdin`; its source freeze is released. The native waiter's five original inputs and owner source remain unchanged, and the original Dense reader's276hashes remain unchanged.

Cloud directory: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_complete_image_preflight_1114g`.

Local business: `qwen_complete_image_preflight_1114g.json`; live/platform receipt: `qwen_complete_preflight_live_1114g.json`; final owner receipt: `qwen_complete_preflight_submission_1114g.json`.

Local/cloud business SHA256: `5fc10a7f3c09412539f0619527d027bf4de72b9d5903fdbcafbc1e024ec2baf1`.
Cloud pytest log SHA256: `ea1f746a6e4dcde89ecf7d2ae5949cbb2b8662761efc367995ca9fcc923ba3ba`.
The exact cloud qualification is `fixture/optimizer_ready.json`; synthetic raw inputs remain under `fixture/inputs/tensor_parallel` and must not be used as the actual native reference.

This closes the new CPU prerequisite. Do not extend or rerun the passing CPU harness. Next: consume the existing real native TP2 capture, qualify its actual parallel/pipeline/optimizer operands and execute complete fake GPU steps with strict state comparisons. Formal compute/observer/simulator/default/overlap, migration,B,A and final skill remain unfinished.
