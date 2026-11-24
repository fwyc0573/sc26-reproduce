# Native late-root provenance and residual attribution

## 1. Assignment and outcome

**Outcome: implemented within the assigned CPU/source-evidence scope.** The late-root correction, persistent regression, required tests, and residual diagnosis are complete. This is not Claude acceptance and does not establish zero unknown activities in a new GPU capture.

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.
- Writable project paths: `megatron/profiler` and `tests`. Diagnostic scripts, receipts, and outputs use the supplied private scratch directory, `/data/ycfeng/tmp/codex-implement/08815988-244a-4fda-87b2-eea4a9914527`.
- Reference: the supplied `core_v0.20.0` / `685fb8b` target at `/data/ycfeng/tmp/megatron-target-685fb8b`, read-only.
- Preserved decisions: existing CMD names, trace/config/public interfaces, native call order, arguments, returns, tensor values, gradients, and simulator behavior. No factors, event-gap subtraction, kernel-name classifier, output substitution, added synchronization, or sleeps.
- Read the named requirements, plan, attribution report, residual JSON evidence, zzdc evidence/probe, applicable instructions, and the repository migration skill. The later batch-capture report establishes that the supplied implementation already contains the batch correction absent from the historical GPU capture.
- Pre-existing state: no tracked code changes were reported at entry; numerous untracked `task_memory` artifacts were present. They remain untouched. No target-source edits, Git mutations, task-record changes, dependency installation, GPU/RJob operations, or cloud SQLite retrieval occurred.

The assignment cites loss scaling at `schedules.py:573–574`. In the supplied local file it is at `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:570` and line 571. Its SHA-256, `4d1c5904df165b8917029602466ebb0f5409db591b912e6969f4561ecc385171`, matches both the zzdc evidence and retained GPU submission receipt. This is a line-reference correction, not a source retargeting.

## 2. Changes

| Changed file | Behavior and reason |
| --- | --- |
| `megatron/profiler/core020_capture.py::CoarseCapture._backward_provenance` | Adds private `_backward_provenance`. Temporarily observes both actual native engine entry paths: `torch.autograd.backward` and `schedules.custom_backward`. It walks their actual input graphs immediately before execution, after native loss scaling has created the new root. Original functions receive their original arguments and supply their original returns. Temporary patches restore on exit. When phase labeling is disabled, neither engine entry is patched. |
| `megatron/profiler/core020_capture.py::CoarseCapture.installed.backward` | Changes the installed backward wrapper to open its existing `backward_step` CMD and use the engine-entry observer. Removes the premature output binding/traversal and now-unused backward signature. Native `backward_step` still owns scaling, input retention, standard/custom backward selection, and gradient collection. |
| `megatron/profiler/cmd.py:346` | Accepts tuple roots as well as list/scalar roots in the existing provenance context. This supports normal autograd tensor-sequence inputs and preserves graph deduplication and hook cleanup. No method signature or label format changes. |
| `tests/unit_tests/profiler/test_core020_backward_provenance.py:1` — **new** | Six persistent cases exercise the installed capture seam: late scaling with standard/custom backward and labeling on/off; exact `[32, 48]` gradients and returned-gradient identity; matching CMD UID and compute labels; balanced pushes/pops; successful hook removal by repeating a retained graph; engine restoration; phase-disabled operation with CMD NVTX still enabled; and cleanup when engine entry raises. Graph retention exists only in the test harness to inspect cleanup, not production. |
| `tests/integration/megatron_fidelity/probe_target_loss_scale_provenance.py:1` — **new** | Runs the actual pinned native `backward_step` and `custom_backward` through the installed capture. Checks each executing node using prehooks registered after provenance registration, records active NVTX labels, validates exact gradients, and writes source-bound CPU evidence. It does not invoke CUDA work. |

No simulator or DeepSpeed source was changed. The correction wraps engine entry rather than changing or replacing `config.grad_scale_func`.

### Before/after regression

The initial five-case regression run, before the production fix, produced **2 failed, 3 passed**. Both labeling-enabled late-root cases emitted six node labels instead of eight: the existing nodes were covered, but `MulBackward0` was absent. Gradients were already correct.

After the fix those five cases passed. After adding the explicit phase-disabled guard, the final standalone regression is **6 passed**.

The pinned native probe passes four cases: `off`/`nvtx` × standard/custom backward. Every case executes `MulBackward0`, `SumBackward0`, `PowBackward0`, and `torch::autograd::AccumulateGrad`, with exact `[32, 48]` input gradients. NVTX cases have **10 pushes / 10 pops**; off cases have **0 / 0**. No CUDA events or synchronization calls occur in the probe.

## 3. Residual activity diagnosis

### Evidence boundary

The GPU evidence remains the historical repetition 0, sample 5 JSON. I did not recapture CUDA activity. CPU probes execute the pinned native backward, native PP2 schedule, native `train_step`, native rerun state machine, and native scalar-reporting helpers, with the explicitly documented CPU transport/model/factory substitutions needed for CPU execution.

The pinned `pretrain_gpt.py` and `training.py` hashes also match the retained GPU submission receipt. Activity-to-call correspondence below uses the recorded enclosing ATen/NVTX ranges, ordered correlations, native source, and CPU call/count/scope evidence. Memcpy directions follow those call semantics; the residual JSON itself does not retain copy-kind or byte-count fields.

All 32 memcpy per rank launch on that rank's main thread, stream 7. The eight late-root activities on ranks 2/3 launch on their separate autograd engine threads. Thus memcpy loss is not explained by an autograd-thread problem.

### Ranks 0/1

Counts are **per rank, per selected sample**.

| Activity group | Count | Native source file:line | Enclosing CMD natively | Cause of missing label | Fixed now | Recommendation |
| --- | ---: | --- | --- | --- | --- | --- |
| `FillFunctor<int>` | 1 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:2357` | None | Schedule allocates `total_num_tokens` before the microbatch operations. Only the sample range encloses it. | No | Keep explicitly unscoped; do not assign to forward/backward. |
| `CUDAFunctorOnSelf_add<int>` | 4 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:2397`; `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:2444` | None | Schedule accumulates each returned microbatch token count after `forward_step` returns. Non-last-stage default counts are CPU scalar zeros from `schedules.py:329`, consistent with the scalar/self-add variant. | No | Same bookkeeping-policy decision as the allocation. |
| Batch copies | 20 | `/data/ycfeng/tmp/megatron-target-685fb8b/pretrain_gpt.py:147` | `get_batch` | Historical capture did not wrap the batch call. These precede the model-forward CMD; no thread defect is needed. | Already fixed in supplied code; not a new hunk | Confirm coverage in the next source-bound GPU capture. |
| Scalar/statistics copies | 12 | Expanded in the all-rank memcpy table below | None | Native bookkeeping and observer metadata reads occur outside CMD ranges. | No | Retain their real ownership; decide bookkeeping and observer-I/O handling explicitly. |

The token-total hypothesis is now supported by actual native CPU schedule execution: four logical ranks each execute **one initialization and four additions**, all with no current CMD. Evidence: `native_schedule_sources.json` in the scratch directory.

### Ranks 2/3

| Activity group | Count | Native source file:line | Enclosing CMD natively | Cause of missing label | Fixed now | Recommendation |
| --- | ---: | --- | --- | --- | --- | --- |
| Integer fill | 1 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:2357` | None | Schedule token-total initialization. | No | Preserve as unscoped bookkeeping. |
| Integer add | 4 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:2397`; `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:2444` | None | Schedule token-total accumulation. Last-stage GPT returns CUDA token counts from `/data/ycfeng/tmp/megatron-target-685fb8b/pretrain_gpt.py:264`, consistent with the binary integer-add variant. | No | Do not attach to adjacent loss/forward CMDs. |
| Float multiply | 4 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py:571`; `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/optimizer/optimizer.py:490` | `backward_step` | Native scaling creates a new `MulBackward0` after the old traversal. It executes on the engine thread without a node label. | Yes, CPU verified | Check the four corresponding engine evaluations in the GPU recapture. |
| Float sum-reduce, 512-thread variant | 4 | Same scaling call; backward reduction associated with the size-one scale × scalar-loss broadcast | `backward_step` | Each recorded activity encloses `autograd::engine::evaluate_function: MulBackward0`. Some reduction work lies in the engine envelope rather than the inner node range. Before the fix that envelope has no labeled child. | Yes at the provenance seam; CUDA coverage pending | Verify the existing engine-envelope projection now sees the labeled root and attributes its reduction. |
| Cat + reporting sum-reduce + divide | 3 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/training.py:3601`; `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/training.py:3603` | None | End-of-step loss reporting runs `torch.vstack(val).sum(dim=0)`, then divides numerator by denominator after the optimizer CMD. It is not the microbatch `loss_func` scope. | No | Keep these three reporting kernels unscoped pending an explicit policy decision. |
| Batch copies | 20 | `/data/ycfeng/tmp/megatron-target-685fb8b/pretrain_gpt.py:147` | `get_batch` | Same historical missing batch wrapper as ranks 0/1. | Already fixed in supplied code | GPU recapture required. |
| Scalar/statistics copies | 12 | Table below | None | Same all-rank scalar paths. | No | Same bookkeeping/observer-I/O decision. |

The late-root fix explains **8 of the 11 excess kernels** on each last-stage rank, or **72.7% of the excess**, not all 16 unknown kernels. It accounts for four multiplications plus four associated reductions. The remaining last-stage kernel count is **8 = 1 fill + 4 adds + 3 reporting kernels**.

The existing analyzer already projects a uniquely labeled node onto its containing engine evaluation at `tests/integration/megatron_fidelity/analyze_nsys_launches.py:117-127`. The new root supplies the missing CMD identity for that mechanism; no analyzer classifier or attribution rule was added.

### All-rank memcpy: all 32 accounted for

| Activity group | Count | Native/capture source file:line | Enclosing CMD natively | Cause of missing label | Fixed now | Recommendation |
| --- | ---: | --- | --- | --- | --- | --- |
| Five batch fields × four microbatches | 20 | `/data/ycfeng/tmp/megatron-target-685fb8b/pretrain_gpt.py:147`; mock/GPT field schema at `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/datasets/gpt_dataset.py:372` | `get_batch` | `.cuda(non_blocking=True)` for tokens, labels, attention mask, loss mask, and position IDs. Historical capture omitted this scope. | Already fixed at `megatron/profiler/core020_capture.py:571` | Confirm the 20 copies carry get_batch/compute labels in the new capture. |
| Rerun decision scalar creation/read | 2 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/rerun_state_machine.py:268`; line 270; called from line 329 | None | Default `validate_results` performs the scalar all-reduce decision after forward/backward completes. Creation and `.item()` lie outside the separately observed collective call. | No | Preserve bookkeeping ownership. |
| Samples-seen sentinel creation/read | 2 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/training.py:3287`; line 3294; invoked at line 3486 | None | GPT reporting here lacks `_samples_seen`, so native code creates the sentinel, broadcasts it, then reads it. These operations precede the optimizer CMD. | No | Preserve bookkeeping ownership. |
| Capture-only norm reads | 2 | `megatron/profiler/core020_capture.py::CoarseCapture.installed.step.optimizer_step` | None — observer work, not a native call | The observer calls `float(norm)` twice after closing the optimizer CMD. The installed tensor-scale norm backend permits Tensor-valued norms at `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/optimizer/clip_grads.py:139`. | No, per restriction against assigning outside-CMD work | Separate observer-overhead cleanup from native attribution. At minimum cache one conversion; reusing a later native-normalized statistic could remove both but needs metadata-semantics review. |
| Update-success scalar creation/read | 2 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/utils/common_utils.py:402`; line 404; invoked at `training.py:3531` | None | Native model-parallel success reporting occurs after optimizer return. Only the all-reduce itself receives the collective observer's range. | No | Preserve bookkeeping ownership. |
| Gradient-norm statistic conversion, creation, and two reads | 4 | `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/utils/common_utils.py:379`; line 381; line 385; invoked at `training.py:3534` | None | Constructing `torch.tensor([stat], ...)` converts the Tensor norm to a scalar; the new device scalar is then checked and returned through two `.item()` calls. | No | Preserve native call order and ownership; do not label as neighboring optimizer compute. |

**Important finding:** two of the 32 residual copies are created by capture metadata conversion, not upstream native training work.

The final scalar CPU probe executes the actual pinned `train_step`, actual `RerunStateMachine` in `VALIDATE_RESULTS`, and actual reporting helpers. Model/optimizer/transport work is stubbed; device factories and CUDA RNG-state access are redirected to CPU. A Tensor-valued optimizer norm exercises the verified tensor-scale return path. Each pipeline stage records exactly **four device scalar constructors and eight scalar reads**, with no CMD labels. The default mode is sourced from `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/config/resilience_config.py:21`; assuming rerun disabled incorrectly leaves one creation/read pair unexplained.

Ordered source correspondence also matches the retained rank-0 scalar correlations:

| Source group | Correlation IDs |
| --- | --- |
| Rerun decision | 639013, 639079 |
| Samples seen | 639097, 639141 |
| Observer norm conversions | 645024, 645065 |
| Update-success reporting | 645085, 645129 |
| Norm-stat reporting | 645137, 645156, 645200, 645206 |

The other ranks have the same ordered grouping. This is source/CPU correspondence with recorded CUDA correlations, not a new CUDA launch-stack capture.

### Cost scale and coverage implications

From the retained sample's per-activity GPU durations, not a new measurement:

- Integer initialization/additions total approximately **6.3–6.8 µs per rank**; count grows with microbatches, not model size.
- Late-root activities total approximately **14.1–14.3 µs per last-stage rank**.
- Last-stage loss-reporting kernels total approximately **6.0–6.1 µs**; they aggregate four two-value reports.
- The 20 batch copies total approximately **28.7–33.4 µs**. Payload grows with batch/sequence dimensions and, for the explicit attention mask, sequence squared.
- The 12 scalar copies total approximately **20.8–22.2 µs**. Their active copy cost is small and essentially per-step bookkeeping/metadata cost. Scalar reads can also wait for queued work; these GPU-duration sums are not host wait time, interval unions, or a causal estimate of observer/Nsight perturbation.

With both the supplied batch fix and this late-root fix, the predicted selected-sample residue is **5 kernels + 12 memcpy on ranks 0/1**, and **8 kernels + 12 memcpy on ranks 2/3**. This remains nonzero. Do not declare complete attribution PASS or assign the residue to adjacent CMDs merely because its active cost is small.

## 4. Verification

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, Torch 2.11.0+cu130, CPU execution only. Bytecode writes were disabled. Simulator tests use the supplied `H800_SXM` setting without GPU execution.

### Persistent regression

Exact command, run before and after the fix:

```bash
PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_core020_backward_provenance.py
```

- Before production fix, initial five cases: **expected FAIL; observed 2 failed, 3 passed**. Both late-root labeling cases saw six instead of eight node labels.
- Final six cases: **expected PASS; observed 6 passed in 1.66s**.

### Affected and observer-projection tests

```bash
PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_core020_backward_provenance.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_native_cmd_activity.py tests/unit_tests/profiler/test_native_event_activity.py
```

**PASS: 56 passed in 2.22s.** The required three existing profiler files plus the new regression also passed separately: **48 passed in 2.00s**.

### Required 41-test command

```bash
PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py
```

**PASS: expected 41; observed 41 passed in 2.48s.**

### Pinned native backward and existing capture probes

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_loss_scale_provenance.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/codex-implement/08815988-244a-4fda-87b2-eea4a9914527/late_root_native_cpu.json

PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python tests/integration/megatron_fidelity/probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/codex-implement/08815988-244a-4fda-87b2-eea4a9914527/existing_capture_cpu.json
```

- **PASS:** `TARGET_LATE_ROOT_PROVENANCE_PASS 4`, exact gradients and live node labels as described above.
- **PASS:** `TARGET_CAPTURE_CPU_PASS 8`, existing native forward/loss/backward and capture restoration cases.
- These probes intentionally use exclusive-create output files; reruns require fresh output paths.

### CPU residual-source probes

Scratch-only diagnostic scripts, not additional production changes:

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/codex-implement/08815988-244a-4fda-87b2-eea4a9914527 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/codex-implement/08815988-244a-4fda-87b2-eea4a9914527/native_schedule_sources.py

PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/codex-implement/08815988-244a-4fda-87b2-eea4a9914527/native_scalar_sources.py
```

- **PASS:** actual pinned PP2 schedule, four logical ranks, four microbatches/rank; `TARGET_PIPELINE_SCHEDULE_PASS 4`, `NATIVE_SCHEDULE_SOURCES_PASS 20`. Four initializations and sixteen additions, all outside current CMD.
- **PASS:** actual pinned scalar/rerun/reporting control flow on both stages; four device constructors and eight scalar reads per stage, all outside CMD ranges. Output: `native_scalar_sources_validate_results.json`.
- Scratch probe development corrected missing toy argument fields and a scope guard that initially treated the enclosing sample range as a CMD. The final assertions and outputs pass; no production workaround was introduced.

Other outputs: `native_schedule_sources.json`, `native_pipeline_source_probe/`, and `native_scalar_sources_validate_results.log`, all under the supplied scratch directory.

### Optional broad collection failure

```bash
PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider tests/unit_tests/profiler

PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider --collect-only --ignore=tests/unit_tests/profiler/test_core020_backward_provenance.py tests/unit_tests/profiler
```

**FAIL during collection, not an assigned-path test failure:** `test_scaling_replay_cache_paths.py:1` cannot import `megatron.profiler.utils` because `megatron.profiler` is a non-package module. The failure reproduces with the new regression excluded: 313 tests collected, one error. Existing module-stub creation is visible at `tests/unit_tests/profiler/test_interception_comm_scaling_mode.py:25` and line 26. This unrelated collection problem was not changed. Reproduction log: `profiler_collection_without_new_test.log` in scratch.

- Python source compilation check: **PASS**, four changed files, using `compile()` without bytecode output.
- isort/black: **NOT_RUN**, neither is installed in the supplied interpreter; no dependency was installed.
- CUDA confirmation, company readiness job, full zero-unknown qualification, and formal timing acceptance: **NOT_RUN**, intentionally left to Claude.

## 5. Remaining decisions and review handoff

### Decisions for Claude

1. **Unscoped native bookkeeping:** decide whether the broader goal authorizes explicit bookkeeping measurement identities or a separately reported coverage criterion. Either would require an explicit scope/policy decision. Under the present zero-unknown-CMD rule, complete attribution remains FAIL. Do not silently exclude the activities or alias them to neighboring CMDs.
2. **Observer-only norm copies:** authorize a separate overhead cleanup if desired. Caching the existing conversion removes one redundant read without changing metadata values. Reusing an already native-normalized statistic could remove both reads, but the statistic's reporting origin should be reviewed. No such behavior change was made here because these reads occur outside CMD scopes.
3. **CUDA confirmation:** the source/count correspondence is complete at CPU/source level, but next-run CUDA evidence must verify projected labels, actual copy kinds/bytes, and residual counts. No new GPU success is claimed.

### CPU readiness and GPU recapture

Inspect the four-file diff, especially engine-entry patch lifetime, actual-root binding, disabled-phase behavior, and the test-only graph-retention harness. Rerun the six-case regression, affected/projection suite, required 41-test command, and pinned-native probe with a fresh output path.

Both GPU-launcher-pinned production files changed. Rebind readiness and launcher source hashes to:

| File | Final SHA-256 |
| --- | --- |
| `megatron/profiler/core020_capture.py` | `d9d0b54dca4ec6f0f1721c3b130ef80662987f09703b8b5bad58fb6590cc6ec9` |
| `megatron/profiler/cmd.py` | `24724f6b4930acc3582eb1706377035d33ebdb63b74cefc7bb79ecd0f275e2ba` |

Include the two new test/probe files in the source-bound readiness bundle. The target files themselves are unchanged.

For GPU recapture, check every last-stage microbatch's late `MulBackward0` and its engine-envelope reduction, all 20 batch copies per selected rank/sample, balanced node NVTX ranges, and the predicted remaining unscoped groups. Preserve exact outputs/gradients and the existing native protocol. Formal simulator/real 5% compute and 10% step-time acceptance remains outside this assignment.
