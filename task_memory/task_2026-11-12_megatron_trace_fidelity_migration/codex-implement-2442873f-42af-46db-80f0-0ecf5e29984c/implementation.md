**1. Assignment and outcome.** `dense_te_cp1` is registered and CPU-qualified. The pinned target accepted its frozen arguments, and its GPT builder constructed both pipeline stages with real Transformer Engine attention in all 32 layers. Both CPU receipts passed. The native operand submission plan verified all 1,812 source hashes and requests two H800s. No GPU or platform job was started.

This completes the assigned CPU work, not ticket 01’s measurement. `dense_te_cp1` is **unmeasured**: it is neither a passing numerical control nor a measured-and-diagnosed failure. There is no evidence yet about first-stage peer wait for this case.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, branch `trace-fidelity-context-parallel`, base `de7524412c210e8adb190a18636fa231710c0b3e`. The allowed project paths were `tests/`, `megatron/profiler/`, and the migration task directory. Changes are confined to the test harness, its tests, and two new case-specific receipts. No commit, task-record update, simulator edit, or existing receipt edit was made.

**2. Frozen configuration and changes.** The new [frozen configuration](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/tests/integration/megatron_fidelity/frozen_cases/dense_te_cp1.json) records the target commit, world size, exact argv, and the provenance of the transferred values. Its SHA-256 is `a5fb48f55ebb9b8b9f99d397ca5248fdd4df6313ab9770052f9477427e21235e`.

| Decision | Values and reason |
|---|---|
| Carry the dense shape forward | From `overlap_cases/dense_overlap.json`, SHA-256 `0c1e75e3febc59729c9bcb1e4f699b98c0a63b9c829a6ddf391a8d9207e38f24`: 32 layers, hidden 4096, FFN 16384, 32 heads, sequence 256, maximum positions 2048, TP1, PP2, microbatch size 1. Sequence 256 divides evenly by `2 × CP4 = 8`. |
| Preserve training and input settings | 15 iterations; LR `0.00015`, minimum `0.00001`, cosine decay over 320000 iterations, weight decay `0.01`, warmup fraction `0.01`, clipping `1.0`; mock cyclic data, `NullTokenizer`, vocabulary 51200 divisible by 128; log interval 1, one evaluation iteration, evaluation interval 100000. These preserve the source case’s workload and cadence. |
| Match the requested topology | World 2, explicit EP1 and CP1, global batch **4** instead of 8. The target resolved DP1 and calculated four microbatches per step. The registered window is five warmup plus ten measured steps. |
| Select the control under study | `transformer_engine` replaces `local`; BF16 replaces FP16, and the FP16 initial loss scale of 128 is removed. No experts, sequence parallelism, distributed optimizer, gradient overlap, or bucket override. Causality was checked on the actual attention objects. |
| Isolate evidence and cache | Worker data cache `/data/ycfeng/tmp/megatron-core020-dense-te-cp1-cache`; distinct native, operand, and formal markers `20261125cp1inputs`, `20261125cp1operands`, `20261125cp1formal`. CPU dataset construction used a separate scratch cache shared only between its two logical ranks. |

All changed integration files below are under `tests/integration/megatron_fidelity/`:

| Files | Behavior and reason |
|---|---|
| `frozen_cases/dense_te_cp1.json` **(new)**; `target_timing_cases.py` | Register the case with timing stem `target_dense_te_cp1`, its own evidence paths, and no native or fake residual policy. Frozen cases can locate their own readiness and qualification before native data exists. Check the frozen world size against the registry. |
| `capture_target_native.py`; `prepare_target_overlap_cpu.py` | Admit a named frozen case for CPU preparation; run the real parser and dataset provider for each rank, retain the resolved configuration and microbatch count, and check them on receipt consumption. Restrict the scratch cache override to CPU preparation. The local layer-norm probe does not stand in for TE evidence. |
| `probe_target_model_constructors.py` | `probe_te_control` builds the two full stage trees. `inspect_te_stage` checks every layer’s core module against both the pinned Megatron TE class and the installed TE base class, as well as causal mask, CP, sequence parallelism, and stage ownership. `te_stage_matches` checks the resulting evidence on consumption. The legacy local constructor probe remains available. |
| `prepare_target_dense_overlap_timing_cpu.py`; `submit_target_overlap_operands.py` | Run the constructors alongside all-rank preparation, capture, and dense replay fixtures. Skip the DDP bucket fixture for this non-overlap case. Before preparing native submission, require the right case, both observed TE stages, the exact operand receipt, and matching source hashes. The historical Dense worker recipe supplies runtime setup only; its operands, timing and verdict are not used. |
| `target_work_audit.py`; `run_target_overlap_operands.py` | The first actual audited training step will inspect the live GPT module and resolved configuration again. The worker validates BF16 loss-scale behavior, all work/state boundaries, PP operands and reductions, without requiring an overlap bucket layout. This GPU branch was inspected, not executed. |
| `qualify_target_dense_operands.py`; `submit_target_dense_overlap_qualification.py`; `run_target_dense_overlap_qualification.py` | Bind later operand qualification to this case’s native directory, rank count, microbatches, PP peers and fifteen steps. For this case that means 30 rank-steps and 120 received PP operands, instead of the historical four-rank totals. |
| `target_dense_fake_work.py`; `target_dense_timing_matrix.py` | Use the case’s own native command, operands and qualification instead of the calibrated Dense defaults. Refuse missing native evidence. Construct 24 planned capture commands across two ranks, three repetitions and four modes, without a DDP bucket requirement. |
| `run_target_dense_timing_matrix.py`; `submit_target_dense_timing_matrix.py`; `submit_target_native_timing.py` | Route the registered case to its own worker recipe and native timing plan. Require an untimed exact state replay before timing; `pre_dp_grads` remains a required comparison for this non-overlap case. |
| `analyze_old_dense_native_controls.py` | Route this control to case-specific residual accounting. It cannot receive the calibrated local Dense native allowance. The existing policy gate leaves attribution unqualified without accepted case-specific evidence. |

`tests/unit_tests/profiler/test_target_timing_cases.py` adds five passing cases covering evidence isolation, command routing and counts, rejection of incorrect resolved TE/SP/CP values, and rejection of a substituted local stage or missing receipt binding.

New durable evidence: [operand CPU receipt](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp1_operand_cpu_20261125cp1operands.json), SHA-256 `1a5a1af53f02c74146948a1ed1a7e09fc89cea5fc9ae48e8d58970669a14fe78`; [timing readiness receipt](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp1_timing_cpu_20261125cp1formal.json), SHA-256 `d9782433ee54038d4bdac40c6f1ca8644a318426d4c219c43bc35ce706592ee3`. The two pre-existing untracked caller files, `codex/assignment_dense_te_control_1125.md` and `codex-review-faf3fdec-f193-437b-9ca1-8e6bc0bf59b7/execution.json`, were left alone.

**3. Verification.** Commands below ran from the working root. The shared environment was established with:

```sh
S=/data/ycfeng/tmp/codex-implement/2442873f-42af-46db-80f0-0ecf5e29984c/checks
source "$S/env"
```

`P=/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13); `T=/data/ycfeng/tmp/megatron-target-685fb8b`; `I=tests/integration/megatron_fidelity`; `D=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`. CUDA was hidden, bytecode disabled, `MASTER_ADDR=127.0.0.1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and temporary files and caches were under private scratch.

**Acceptance 1 — PASS, pinned parser.** `"$P" -B "$S/parse-control.py"` called the pinned `pretrain_gpt.parse_and_validate_args()` and `gpt_config_from_args()` on the frozen argv with zero visible CUDA devices and no device-property or availability patch. Readback: `world=2, TP=1, PP=2, EP=1, CP=1, DP=1, transformer_impl=transformer_engine, sequence_parallel=False, bf16=True, fp16=False, params_dtype=torch.bfloat16, num_experts=None, use_distributed_optimizer=False, overlap_grad_reduce=False, ddp_bucket_size=None, seq_length=256, micro_batch_size=1, global_batch_size=4, train_iters=15, loss_scale=None, cp_comm_type=['p2p']`. It returned the dedicated worker cache path. The pinned parser sets `sequence_parallel=False` at TP1 (`megatron/training/arguments.py:1342`); the readback, not the absence of a flag, is the evidence.

`"$P" -B "$S/verify-source-and-diff.py"` reported `PINNED_SOURCE_PASS 685fb8bd970185e9ac3283fe32a5d6667bf4b268 Python files 1652`. The extracted target has no `.git` directory and the archived tarball named in `target_source.json` was unavailable for rehashing. Instead, the check matched the configured commit and extracted path, then compared the complete current Python file set and every digest with the prior pinned source manifest. No historical numerical evidence was used.

**Acceptance 2 and 4 — PASS, model construction and readiness.** Final producer command:

```sh
"$P" -B "$I/prepare_target_dense_overlap_timing_cpu.py" --case dense_te_cp1 \
  --target-source "$T" --temporary-directory "$S/probe2" \
  --native-cpu-output "$D/target_dense_te_cp1_operand_cpu_20261125cp1operands.json" \
  --output "$D/target_dense_te_cp1_timing_cpu_20261125cp1formal.json"
```

Exit 0: `TARGET_OVERLAP_ARGUMENTS_CPU_PASS dense_te_cp1`, `TARGET_CAPTURE_CPU_PASS 16`, `TARGET_TE_META_CONSTRUCTORS_PASS dense_te_cp1`, `TARGET_DENSE_NATIVE_REPLAY_CPU_PASS 2`, and `TARGET_OVERLAP_TIMING_CPU_READY dense_te_cp1`. Both logical ranks prepared four microbatches and checked 60 train, four validation and four test samples each. The 16 capture-fixture cells and two replay-fixture stages are harness checks, not a TE training run.

| Logical rank | Inspected core attention in the constructed stage | Mask | Model parameter elements |
|---|---|---|---:|
| 0, preprocessing stage | 16 × `megatron.core.extensions.transformer_engine.TEDotProductAttention` | causal | 3,440,181,248 |
| 1, postprocessing stage | 16 × `megatron.core.extensions.transformer_engine.TEDotProductAttention` | causal | 3,431,800,832 |

Torch `2.11.0+cu130` loaded before Transformer Engine `2.20.2`, and the real installed TE classes imported on this executor. The unmodified TE base constructor rejects an ordinary CPU construction with `RuntimeError: TransformerEngine needs CUDA.` The probe supplied SM90/availability metadata and used `FakeTensorMode`, meta storage and disabled parameter initialization; it verified every parameter’s backing storage was meta. No TE module or attention constructor was replaced. This establishes the constructed model’s attention implementation, not CUDA allocation, backend dispatch or kernel execution.

Real singleton Gloo rendezvous succeeded on the host for the logical-rank probes. The independent two-process Gloo checks also passed:

```sh
"$P" -B -m pytest -q -p no:randomly \
  tests/unit_tests/profiler/test_parallel_collective_capture.py::test_actual_gloo_collectives_preserve_results_and_qualify_all_sends \
  tests/unit_tests/profiler/test_qwen_parallel_replay.py::test_actual_gloo_sends_reconstruct_with_current_local_inputs
```

Output: `2 passed in 6.45s`.

`PYTHONPATH="$I" "$P" -B "$S/native-plan.py"` called the actual native operand `prepare_plan`, checked its argv against the frozen configuration, and rehashed the complete plan. Output: `NATIVE_PLAN_PASS dense_te_cp1 gpu 2 cpu 16 steps 15 microbatches 4 source_hashes 1812 all_match True`; `plan_submitted False`. Its cloud destination is `target_dense_te_cp1_native_inputs_20261125cp1inputs`. Only a private scratch copy of the plan was written. Neither the plan nor the source manifest needs scratch probe outputs on the GPU worker.

**Acceptance 3 — PASS, original five cases.** `PYTHONPATH="$I" "$P" -B "$S/snapshot.py"` was run before and after the change. `cmp "$S/registry-before.json" "$S/registry-final.json"` exited 0; both files hash to `ee730222cac93bfe89a06aff7b7ac60f4cdbbc35a9473ebc0be74f013bbe7e56`. The snapshot includes stems, markers, topology, native/frozen argv, evidence and cloud paths, and digests of existing evidence at those paths.

`CUDA_DEVICE_MAX_CONNECTIONS=1 "$P" -B "$S/parser-compare.py"` independently resolved both sets of argv with the pinned target. All **902 parser fields** were byte-identical before and after for each of `dense`, `dense_overlap`, `expert_replicas`, `expert_replicas_overlap`, and `tensor_parallel`. The old TP2 case required `CUDA_DEVICE_MAX_CONNECTIONS=1`; an initial comparison without it stopped at the target’s assertion. `"$P" -B "$S/old-counts.py"` compared `de75244` with the working tree for every old rank and mode, using identical layout inputs for overlap: `ALL_RANK_MODE_COUNTS_IDENTICAL 5 cases 128 cells`, SHA-256 `a1ddce74f9988d07bfdc52bcec81b1c574ca258d414baafcdba9ab82f8f93fe3`. Fixture layouts here test count compatibility; they are not published evidence.

**Acceptance 5 — PASS against baseline; full suite remains red.**

```sh
"$P" -B -m pytest tests/unit_tests/profiler -q -p no:randomly --continue-on-collection-errors
"$P" -B -m pytest tests/unit_tests/profiler/test_target_{timing_cases,dense_timing_matrix,overlap_operands,overlap_simulation,qwen_operands}.py -q -p no:randomly
"$P" -B -m pytest tests/unit_tests/performance/test_target_dense_q6{,_pipeline}.py -q -p no:randomly
```

| Check | Observed result |
|---|---|
| Full profiler before changes | Exit 1: `21 failed, 783 passed, 3 warnings, 1 error` |
| Full profiler after changes | Exit 1: `21 failed, 788 passed, 3 warnings, 1 error`; all 22 failure/error lines identical, five additional passes |
| Five registry-dependent suites, final stable tree | Exit 0: `360 passed, 22 warnings in 41.41s`, versus the supplied 355-pass baseline |
| Q6 performance unit suites | Exit 0: `35 passed in 0.28s` |

The unchanged failures are 20 stale residual-policy hash checks and the order-sensitive process-group shutdown test. The collection error is `test_scaling_replay_cache_paths.py`: `ModuleNotFoundError: megatron.profiler.utils`. The two Gloo tests account for the difference from the lead’s 23-failure namespace baseline. An auxiliary five-suite run overlapped a source edit and refused the transient freeze (`354 passed, 1 failed`); it was not used as the baseline. The stable rerun passed without refreshing hashes or skipping tests.

**Acceptance 6 — PASS, scope.** `git diff --check` exited 0. `git diff --name-only -- '*.json'` produced no output. `git status --short -- megatron-sim-engine megatron/profiler tests/integration/megatron_fidelity/overlap_cases "$D/requirements.md"` produced no output. `git status --short --untracked-files=all` showed only the 18 modified Python files described above, the new frozen configuration and two new CPU receipts, and the two pre-existing caller files. All 18 changed Python files parsed successfully.

**4. Remaining work for Claude.** The first hardware action is a fresh two-H800 native operand audit. There is no known outstanding CPU code or receipt prerequisite for that submission. Use the normal StepMind owner environment, review live capacity under the existing eight-H800 ceiling, and invoke the following only when authorized:

```sh
STEPMIND_BACKEND=rjob "$OWNER_PYTHON" -B "$I/submit_target_overlap_operands.py" \
  --case dense_te_cp1 \
  --cpu-qualification "$D/target_dense_te_cp1_operand_cpu_20261125cp1operands.json"
```

**NOT_RUN:** live platform admission, native CUDA training and TE kernel dispatch, strict replay of actual operands, matched off/NVTX timing, formal simulation from this case’s traces, native/send/receive/simulator payload-byte comparison, and numerical attribution. Following the native run, qualify the 30 rank-steps and 120 PP receives, perform strict replay on each rank, and retain every rank and repetition for the established 5% compute / 10% step protocol. Use the case’s formal marker `20261125cp1formal` explicitly as `--native-marker` for downstream Q6 analysis. The existing Qwen results do not determine the outcome. Any PP0 failure needs its own diagnosis before later tickets cite it.

**5. Review handoff.** Inspect `inspect_te_stage` and the scope of its CPU-only metadata fixtures; then follow `prepared_rank_matches` → `validate_control_readiness` → `prepare_plan` to check that foreign evidence cannot admit this case. Review the strict replay comparison for `pre_dp_grads` and the qualification peer pairing for ranks 0 and 1. The five-suite command and private `native-plan.py` above are the shortest end-to-end regression and submission checks. The receipts are bound to the exact source bytes and paths of this worktree; `prepare_plan` should reject drift. The readiness producer creates outputs exclusively, so use fresh diagnostic output paths for a review rerun and preserve the published pair.

The legacy local-only constructor branch, Qwen routing and TP/EP replay, DDP overlap bucket logic for the overlap cases, calibrated Dense preview, simulator implementation, and CP2/CP4 work were deliberately left in place. None supplies a pass status for this control.
