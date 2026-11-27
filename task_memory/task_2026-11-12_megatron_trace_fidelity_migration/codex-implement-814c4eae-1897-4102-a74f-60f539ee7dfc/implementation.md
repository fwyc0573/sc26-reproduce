The strict replay now identifies the exact reduction and quantifies the operand difference before refusing it. The native-backward probe and its one-GPU submission path are implemented. All 31 CPU tests passed. Construction checks confirmed that the environment variable changes the deterministic setting on all eight attention layers. **Actual backend dispatch and gradient repeatability remain unmeasured:** no GPU operation or job submission was performed.

**Scope and changes.** Work was confined to `tests/integration/megatron_fidelity/` in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, initially clean at `5880180`. The implementation follows I003 and ticket 05. No frozen case, timing default, pinned target, task record, or unrelated repair changed. The five changed paths, relative to that harness directory, are:

| File | Change |
|---|---|
| `dense_reduction_replay.py` | `check_local` retains its `torch.equal` acceptance rule. On failure, `DenseReductionReplay.all_reduce` identifies rank, step, zero-based ordinal, ordered members and operation. A shape or dtype mismatch reports both layouts. A value mismatch reports counts, maxima and an example before the replay advances or changes the operand. |
| `tensor_difference.py` (new) | Computes shared statistics in bounded blocks. Replay uses its existing numeric equality; the probe compares storage bits, including signed zero and NaN payloads. Relative error uses the absolute reference value as denominator. |
| `probe_native_backward.py` (new) | Builds the first native GPT pipeline stage from the frozen PP4 case, including its embedding and eight transformer layers. Each cell starts a fresh process with the TE variable unset or set to `0` before construction. Two passes reuse weights, tokens and upstream gradient; reset gradient buffers; and restore Python, NumPy, Torch and Megatron RNG state. The probe compares every trainable parameter’s local `main_grad` before synchronization, and compares forward outputs to identify a possible confounder. Hooks record the TE backend actually called in each layer and pass, its sub-backend when provided, and the module’s deterministic setting. |
| `submit_native_backward.py` (new) | Prepares the four-cell matrix and reuses the existing native RJob admission, worker recipe, source verification and release mechanism. All cells run sequentially within one H800 allocation. `--plan-only` inspects the plan without platform access. |
| `test_native_backward_probe.py` (new) | CPU tests cover the actual refusal path, numeric versus bitwise comparisons, isolated environment settings, backend observation, and verdict handling when forward outputs differ. |

**Refusal acceptance — PASS.** The test perturbed two BF16 elements in the second recorded reduction. The actual exception was:

```text
Fake local collective input differs from native; replay refused: {"shape": [2, 2], "dtype": "torch.bfloat16", "elements": 4, "differing_elements": 2, "max_abs": 1.0, "max_rel": 0.25, "example": {"index": [0, 1], "actual": 129.0, "reference": 128.0}}; rank=1 step=7 ordinal=1 members=[1, 3] op=SUM
```

The maximum absolute and relative differences came from different elements. The test also confirmed that refusal left both the operand and replay ordinal unchanged.

**Executed checks.** Commands below started at the working root. The scratch environment sets `P` to `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2), `H` to the harness directory, and `S` to private scratch. CUDA devices were hidden.

```sh
source /data/ycfeng/tmp/codex-implement/814c4eae-1897-4102-a74f-60f539ee7dfc/tmp/test-env
"$P" -B -m pytest -q -s -p no:cacheprovider --basetemp="$S/probe-pytest" "$H/test_native_backward_probe.py"
"$P" -B -m pytest -q --basetemp="$S/dense-pytest" -p no:cacheprovider tests/unit_tests/profiler/test_dense_reduction_replay.py
"$P" -B "$H/probe_native_backward.py" --describe > "$S/describe.json"
/data/ycfeng/tmp/stepmind-env/bin/python -B "$H/submit_native_backward.py" --marker i003probe01 --plan-only > "$S/plan-final.json"
git diff --check
```

- **PASS:** 4 new tests and 27 existing replay tests. `git diff --check` passed for the tracked diff.
- **PASS:** The description and submission plan matched the generated matrix exactly: `(256, unset)`, `(256, 0)`, `(4096, unset)`, `(4096, 0)`. All 1,828 source hashes verified. The plan requests one GPU, eight CPUs and 256 GB host memory.
- **PASS, construction only:** The following commands exercised the production parser and stage builder against the pinned target with CPU Gloo and meta tensors. The fixture supplied SM90 metadata and rejected CUDA initialization. Both sequence lengths produced eight real TE attention modules and 1,837,531,136 stage parameters. All eight modules reported `deterministic=False` when the variable was unset and `True` when it was `0`. All cells used seed 1234 and FP32 gradient accumulation. An initial fixture attempt passed an unsupported explicit Gloo pipeline-backend override; using the initialized Gloo group without that override resolved it. No production change was needed.

```sh
cd "$S"
env NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 "$P" -B check-stage.py dense_te_cp2_s4096_pp4 0
env -u NVTE_ALLOW_NONDETERMINISTIC_ALGO "$P" -B check-stage.py dense_te_cp2 default
env NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 "$P" -B check-stage.py dense_te_cp2 0
env -u NVTE_ALLOW_NONDETERMINISTIC_ALGO "$P" -B check-stage.py dense_te_cp2_s4096_pp4 default
```

**GPU acceptance — NOT RUN; lead action.** From the worktree root in the authenticated StepMind host environment, submit the full matrix with:

```sh
PYTHONPATH=/data/ycfeng/steptron STEPMIND_BACKEND=rjob /data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_native_backward.py --marker i003probe01 --execute
```

Expect four `NATIVE_BACKWARD_CELL` records and one `NATIVE_BACKWARD_POLICY_COMPARISON` record. The per-parameter results will be in `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/native_backward_observations_i003probe01.json`. Review the forward comparison, both passes’ backend observations and gradient statistics together. An `execution_error` is an incomplete observation, not a repeatability verdict.

The probe uses the live first-stage dimensions but runs the full local sequence on one card, with no PP or CP traffic. A differing gradient demonstrates nonrepeatability for that pair; an equal pair does not establish universal determinism or distributed CP2 behavior. The CPU evidence establishes that TE receives the requested policy. It does not justify changing calibration defaults or relaxing strict replay equality.
