# Logical TP Gradient Norm Selection

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Reproduced actual optimizer selection error, applied the existing logical TP resolver, and qualified the company CPU runtime. |

The actual `MegatronOptimizer.get_main_grads_for_grad_norm` calls `tensor_parallel.param_is_not_tensor_parallel_duplicate`. The old implementation uses physical TP rank0, so a fake logical TP rank1 includes replicated gradients. The minimum change reuses the existing `_get_tensor_parallel_world_size_and_rank` resolver in `layers.py`; native rank selection remains physical through the same resolver, and sharded parameters remain selected on every TP rank.

Regression executes actual optimizer methods, actual shared/TP filters and the existing resolver on CPU parameters. It compares fake and native selected tensor identities, shared/no-grad exclusion and the resulting squared norm sum. This exercises the real optimizer caller; it does not emulate CUDA arithmetic or establish an actual scalar/state PASS.

Exact local commands:

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_tensor_parallel_grad_norm.py
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_tensor_parallel_grad_norm.py tests/unit_tests/profiler/test_qwen_tp_embedding_replay.py tests/unit_tests/profiler/test_qwen_complete_replay.py tests/unit_tests/profiler/test_qwen_optimizer_replay.py tests/unit_tests/profiler/test_qwen_parallel_mapping_replay.py
```

Before fix1114ap:2FAIL/4PASS2.11s, both failures logicalTP1 replicated gradient inclusion. After fix1114aq:53PASS4.81s. Python3.12.13 in the existing CPU environment. The first `/usr/bin/python3` command failed because pytest is absent; original1114ao log retained. No package was installed and the established test interpreter was reused. Python3.9 grammar and `git diff --check` PASS.

Company CPU prerequisite `exp-1114-163735-069455`, owner83749exit0: same53tests and2 actual imported filter checks PASS, qualified native publication hashes/optimizer operand checks retained. RuntimePython3.9.18/Torch2.1.2. Exact test/probe commands and immutable native paths are in `qwen_tp_grad_norm_cpu_1114ar.json`; submission/source hashes in `qwen_tp_grad_norm_cpu_submission_1114ar.json`. The startup delay is image pull1m53.936856844s, with worker then Succeeded; no GPU was allocated.

Next actual rank1 diagnostic uses `probe_qwen_tp_grad_norm.py`. It records both physical and logical parameter selections. When they differ, it executes the actual clipping function with the original physical filter and stops at the scalar before reduction/clipping mutates state; then executes the normal corrected path under unchanged strict native replay. Selected indices/attributes, both scalar values and native operand path are retained. Other possible causes remain changed post-DP gradients and norm accumulation order until actual scalar and complete state comparisons settle them.

Actual GPU scalar/state and formal timing remain pending. No tolerance, native operand or communication reconstruction change was made.

Actual diagnostic1114as failed before model setup. Its child imported `/research/d1/gds/ytyang/yichengfeng/fork_megatron/Megatron-LM/megatron/core/__init__.py`, then failed `ModuleNotFoundError: No module named megatron.profiler`. This is a worker import-path defect, not a result for the scalar hypothesis. Original traceback in `/data/ycfeng/tmp/megatron-qwen-tp-grad-norm-worker-error-1114as.log`.8RCAcategories completed;289source hashes unchanged and independently released (`ended_owner_verification_1114as.json`). Container/owner exit1/restart0, platformFailed; controller cleanup followed application failure, initiating manual-stop fieldsUNKNOWN.

Correction is in successor worker1114aw: explicitly set projectPYTHONPATH before torchrun, preserving inherited platformNCCL variables. CompanyCPU1114ax exp-1114-164609-187048 owner10595exit0 succeeds in a fresh subprocess at `/data/ycfeng`, with exact core import resolving to the current worktree. It reuses unchanged53checks/native qualification. Import command/path/env recorded in `qwen_tp_grad_norm_path_cpu_1114ax.json`;37hashes independently verified/released before actual successor. No dependency installation or GPU environment preparation is performed inside the worker.

Actual rank1 diagnostic1114aw (`exp-1114-164833-446371`) completed on one H800, owner82175/container exit0/restart0, Succeeded. Independent personal API/source verification `ended_owner_verification_1114ay.json` releases289 unchanged hashes. Python3.9.18/Torch2.1.2; exact command, operands, parameter selections and raw comparisons in `qwen_tp_grad_norm_rank1_1114aw.json`.

| Step | Original physical filter local scalar | Native / corrected logical local scalar | Absolute error before | Relative error before |
| --- | ---: | ---: | ---: | ---: |
| 0 | 45590.5 | 45586.16015625 | 4.33984375 | 0.009520090605% |
| 1 | 43185.72265625 | 43181.59765625 | 4.125 | 0.009552680364% |

Both original scalars fail strict equality; both corrected scalars PASS exact equality (zero absolute/relative error). The real selector includes43 dense gradients with the physical filter versus13 with the logical filter, excluding30 replicated gradients; the12 expert gradients are identical under both filters. The original scalar observation stops before replay/clipping mutates state. Actual pre/post-DP gradients, optimizer moments/main weights, model weights, scheduler and optimizer scalars all match native after both corrected updates. TP/EP replay consumes977 boundaries per step with every local input and reconstructed output exact.

Full raw state comparison remains FAIL:12/13 checks PASS per step; batches differ because native first-stage TP rank1 returns labels/loss_mask null while fake returns dataset tensors. Original audit inspection confirmed the other three batch fields exact for all16 microbatches. This is a separate actual loader field-selection defect; do not normalize the comparison or call complete state PASS. Native/fake real-loader CPU regression1114az has6FAIL/12PASS2.63s, specifically logicalTP1first/laststage inactive fields. Both original and corrected scalar arithmetic are independent of those inactive fields. No formal timing or migration acceptance follows.
