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
