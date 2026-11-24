# 1. Assignment and outcome

Prepare the formal Dense B timing matrix for operator submission, preserving Q6 thresholds and the agreed protocol: 5 warmup + 10 measured complete steps, three independent repetitions, four logical ranks, and off/on/nvtx/on_nvtx observation modes. Formal simulator inputs remain exclusively the no-Nsight `on` captures; Nsight modes remain attribution-only. No trimming, scaling, operand substitution or tolerance changes were introduced.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.

Allowed writes were limited to non-frozen integration files, profiler unit tests, the new matrix JSON, and private scratch. Applicable instructions and the named requirements, plan, progress, timing artifacts and working launcher/worker/release patterns were inspected. No applicable AGENTS.md or CLAUDE.md files were found. Task records, frozen sources, Git history/commits, simulator implementation, dependencies and platform state were not modified. No delegation, submission, stop, release or other platform write occurred.

**Outcome: partial.** Implementation and required CPU regressions are finished, but the real-environment dry-run exposes two prerequisites outside the writable scope:

- Thirty historical GPU jobs whose receipts lack a recorded terminal phase return `NotFoundException`, HTTP 404. Their allocations cannot safely be classified from live state, so the aggregate is reported as unknown rather than guessed.
- The installed StepMind backend accepts the `ResourceConfig.node_selectors` attribute but drops it during RJob serialization. A non-empty NotIn canary serializes to an empty affinity. The launcher refuses submission instead of restoring the prohibited `Task.to_k8s_template` patch.

Final acceptance remains with Claude.

# 2. Changes

All six assignment files are new; no pre-existing source file was edited.

| New file | Behavior and rationale |
|---|---|
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py::expected_counts` | Defines mode/rank-specific expectations, deterministic per-rank command order, recursive imported-task-module discovery, source hashing/readability checks, prerequisite validation and strict capture validation. Uses the released zzdj fits and do admission instead of stale counts. |
| `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py::account_gpus` | Discovers name/gpu receipts from the task directory, skips recorded terminal jobs, deduplicates names, queries live phases, counts Pending/Starting/Running allocations, excludes every bound task node and refuses unbound/unknown jobs or allocations above eight GPUs. Serializes and checks node selectors before submission. Dry-run never calls submission. Future submitted receipts record commands, excluded nodes, hashes, terminal replica statuses, exit codes and restart counts. |
| `tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py::run_commands` | Runs a rank's twelve commands sequentially as fresh subprocesses with separate output directories, logs and temporary/cache directories. Verifies startup hashes and published operand/qualification aliases; records KUBEBRAIN_NODE_NAME and one H800 identity. Strictly checks samples, reductions, coarse/PP trace counts and non-empty Nsight profiles. Writes cloud/task per-rank business JSONs. Stops at the first failure, retaining the child return code and log path and marking remaining commands NOT_RUN. |
| `tests/integration/megatron_fidelity/release_target_dense_timing_matrix.py::verify_release` | Provides a future operator-run release check: approved owner, matching live/saved terminal phases, terminated container, zero restarts, owner/container exit agreement, image/NFS identity, current source/matrix hashes and complete business PASS for successful owners. Sets freeze_released and owner_exit_code only after verification. Not executed against any job. |
| `tests/unit_tests/profiler/test_target_dense_timing_matrix.py:49` | Adds 46 CPU cases covering all rank/mode counts, 48 unique outputs, command order, terminal receipt skipping, deduplication, live phase accounting, refusal at nine GPUs, node exclusion, unbound jobs, HTTP 404 refusal, malformed possible receipts, strict command failures, fresh-process execution, profile checks, source/readability checks, release checks and supported/unsupported backend serialization. Platform calls and GPU commands are mocked. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_timing_plan_20261119formal.json:1` | Refreshed matrix, status prepared_not_submitted, with 48 exact commands, expected counts, mode roles, submission rules/environment, twelve formal on-mode trace paths and 1,678 source hashes. Includes the actual blocked dry-run snapshot under `submission_preflight`. The old 20261119k matrix remains intact. |

Matrix cloud root: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/`.

Each rank uses `rank<rank>/repetition<repetition>_rank<rank>_<mode>/`, with separate samples, fake.log and optional capture.nsys-rep. Each rank's order is repetition 0..2 × off, on, nvtx, on_nvtx. Total planned work is 720 rank-steps, 3,840 coarse records and 1,920 PP records.

## Expected counts

Counts are per command's ten measured steps:

| Logical ranks | Mode | Coarse | PP | Raw trace | Profile |
|---|---|---:|---:|---:|---|
| 0/1 | off, nvtx | 0 | 0 | 0 | Required only for nvtx |
| 0/1 | on, on_nvtx | 140 | 80 | 220 | Required only for on_nvtx |
| 2/3 | off, nvtx | 0 | 0 | 0 | Required only for nvtx |
| 2/3 | on, on_nvtx | 180 | 80 | 260 | Required only for on_nvtx |

Every mode must complete 15 samples, 60 original pipeline receives and 15 non-empty strict reduction-step verdicts with exact local inputs and outputs. Every sample must have forward/backward/optimizer counts 4/4/1. Timed measured samples contain get_batch 4, forward_step 4, backward_step 4, dp_allreduce 1 and optimizer_step 1; ranks 2/3 additionally contain loss_func 4. Warmup samples contain no measured commands.

These expectations follow `CoarseCapture.cmd_args.do_trace`, `CMD._is_timing_enabled` and `CMD.no_trace_update`, together with the released zzdj counts and do admission. Both coarse and PP trace recording are disabled in off/nvtx, even though nvtx still produces attribution ranges.

## Source bindings and engineering choices

The 1,678 frozen sources comprise all 1,652 Python files under the pinned target tree, ten recursively discovered task modules, the four new implementation scripts, core020_capture.py/cmd.py, operand/qualification artifacts and prerequisite business/admission/readiness artifacts. Startup checks verify every manifest hash and the cloud operand/qualification aliases. All files the worker is instructed to read, including the new matrix, passed world-readability and parent traversal checks. New files are mode 0644.

The zzdj receipt/release files are host-side prerequisite evidence, not worker source inputs; several are mode 0600. They were inspected without changing their permissions. Required operand/qualification/readiness artifacts remain frozen in the worker manifest.

The old readiness manifest has two changed sources outside the fake capture dependency set: measure_dense_allreduce.py and megatron-sim-engine/src/core/comm_sim/nccl_comm.py. The implementation verifies unchanged readiness bindings for the capture-source intersection, freezes the readiness artifact itself and explicitly records those outside-capture changes in the matrix. This avoids claiming the entire historical readiness manifest is unchanged or interfering with the parallel simulator assignment. Claude should review this scoped readiness choice.

Pre-existing work encountered includes the simulator nccl_comm.py modification, two untracked simulator broadcast regressions, and numerous existing task artifacts. These remain untouched. No frozen capture/workload/runtime file was changed.

# 3. Verification

All CPU checks ran from the working root using `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12), `PYTHONDONTWRITEBYTECODE=1`, scratch TMPDIR, and pytest cache disabled. Simulator checks additionally used `SIMULATOR_HARDWARE_TYPE=H800_SXM`.

The exact pytest argument lists were:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_timing_matrix.py --basetemp=/data/ycfeng/tmp/codex-implement/5c604270-0407-47e5-b80e-5d140d6c13dc/pytest/46-new

/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py --basetemp=/data/ycfeng/tmp/codex-implement/5c604270-0407-47e5-b80e-5d140d6c13dc/pytest/41-set

/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py tests/unit_tests/profiler/test_core020_backward_provenance.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_native_cmd_activity.py tests/unit_tests/profiler/test_native_event_activity.py tests/unit_tests/profiler/test_target_dense_timing_matrix.py --basetemp=/data/ycfeng/tmp/codex-implement/5c604270-0407-47e5-b80e-5d140d6c13dc/pytest/acceptance
```

Observed results:

- PASS: new regressions, **46 passed in 0.27s**.
- PASS: the progress.md 41-test set, **41 passed in 1.99s**.
- PASS: the existing 97-test related set plus the 46 new cases, **143 passed in 2.84s**.
- PASS: generated matrix validation checked deterministic command equality, 48 unique outputs, twelve on-only formal inputs, exact source-set equality, all 1,678 current hashes, world readability and absence of formal submission/business receipts. Output: `MATRIX_FINAL_VALIDATION_PASS 48 1678`.
- PASS: `git diff --check`; new-file `git diff --no-index --check /dev/null <file>` checks produced no whitespace diagnostics. The wrapper treats no-index return code 1 as the expected file-difference result, not a whitespace failure.
- NOT_RUN: actual GPU workload execution, Nsight capture, job terminal observation and release. Submission was explicitly forbidden.

An additional, non-required whole-profiler-suite attempt failed during collection. Its exact selection was `tests/unit_tests/profiler` plus the seven files in the 41-test command, with basetemp ending `/pytest/full`. Error: `No module named 'megatron.profiler.utils'; 'megatron.profiler' is not a package` in the existing test_scaling_replay_cache_paths.py. An isolated check of that existing file, with basetemp ending `/pytest/cache-isolated`, also failed collection, instead exposing a circular import of trace_decorator through megatron/profiler/__init__.py and tensor_parallel/layers.py. Neither legacy file was modified, and the isolated check does not load the new tests. This optional suite issue was left outside scope; it does not affect the passing required 143-test selection.

## Real StepMind dry-run

Executed from `/data/ycfeng` using the supplied environment setup and Python 3.10 StepMind interpreter:

```bash
export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export TMPDIR=/data/ycfeng/tmp/codex-implement/5c604270-0407-47e5-b80e-5d140d6c13dc
"$STEPMIND_PYTHON" -B /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py --rank 0 --dry-run > "$TMPDIR/dense_rank0_dry_run.stdout" 2> "$TMPDIR/dense_rank0_dry_run.stderr"
```

Observed exit code: **2**, intentionally refusing admission. Resource serialization and command printing succeeded, but submission readiness did not. No job was created. Thirty of 33 queried jobs were unresolved; the three resolved jobs were terminal. Known active GPUs were zero, but the aggregate including the requested GPU remains unknown.

Exact stdout is retained at `/data/ycfeng/tmp/codex-implement/5c604270-0407-47e5-b80e-5d140d6c13dc/dense_rank0_dry_run.stdout`, SHA256 `af31363bc7ecb714d84ef2c45353b38842dfdb84fbf3874efbe2ca2f801f82e2`. Its contents are:

```json
{
  "dry_run": true,
  "job_created": false,
  "rank": 0,
  "resources": {
    "limits": {
      "cpu": "8",
      "nvidia.com/gpu": "1",
      "memory": "128000Mi"
    },
    "requests": {
      "cpu": "8",
      "nvidia.com/gpu": "1",
      "memory": "128000Mi"
    }
  },
  "replicas": 1,
  "positive_tags": [
    "H800"
  ],
  "node_selectors": [],
  "affinity": {},
  "backend_node_selector_check": {
    "supported": false,
    "probe_node_selectors": [
      {
        "key": "kubernetes.io/hostname",
        "operator": "NotIn",
        "values": [
          "dense-timing-selector-probe"
        ]
      }
    ],
    "serialized_probe_affinity": {}
  },
  "command": [
    "/bin/bash",
    "-c",
    "export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b\nexport LD_LIBRARY_PATH=/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat:/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cusparselt/lib:/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cu13/lib:/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/nvshmem/lib:/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/nccl/lib:/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\nexport NVRTC_PATH=/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cu13/lib\nexport CURAND_PATH=/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cu13/lib\nexport CUDNN_PATH=/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/nvidia/cudnn/lib\nexport CUDA_DEVICE_MAX_CONNECTIONS=1\nexport PYTHONDONTWRITEBYTECODE=1\nmkdir -p /workspace/tmp/target_dense_timing_20261119formal_rank0\nexport TMPDIR=/workspace/tmp/target_dense_timing_20261119formal_rank0\nexport PATH=/data/ycfeng/envs/megatron-core020-cu130/bin:/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin:$PATH\nexport TRITON_LIBCUDA_PATH=/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat\nexport TRITON_CACHE_DIR=/workspace/tmp/target_dense_timing_20261119formal_rank0/triton\nexport TORCHINDUCTOR_CACHE_DIR=/workspace/tmp/target_dense_timing_20261119formal_rank0/inductor\nexport OMP_NUM_THREADS=8\nexport MKL_NUM_THREADS=8\nexec /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py --matrix /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_timing_plan_20261119formal.json --rank 0"
  ],
  "worker_commands": [
    "/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition0_rank0_off/samples --rank 0 --timing-mode off --warmup-steps 5",
    "/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition0_rank0_on/samples --rank 0 --timing-mode on --warmup-steps 5",
    "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition0_rank0_nvtx/capture /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition0_rank0_nvtx/samples --rank 0 --timing-mode nvtx --warmup-steps 5",
    "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition0_rank0_on_nvtx/capture /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition0_rank0_on_nvtx/samples --rank 0 --timing-mode on_nvtx --warmup-steps 5",
    "/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition1_rank0_off/samples --rank 0 --timing-mode off --warmup-steps 5",
    "/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition1_rank0_on/samples --rank 0 --timing-mode on --warmup-steps 5",
    "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition1_rank0_nvtx/capture /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition1_rank0_nvtx/samples --rank 0 --timing-mode nvtx --warmup-steps 5",
    "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition1_rank0_on_nvtx/capture /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition1_rank0_on_nvtx/samples --rank 0 --timing-mode on_nvtx --warmup-steps 5",
    "/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition2_rank0_off/samples --rank 0 --timing-mode off --warmup-steps 5",
    "/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition2_rank0_on/samples --rank 0 --timing-mode on --warmup-steps 5",
    "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition2_rank0_nvtx/capture /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition2_rank0_nvtx/samples --rank 0 --timing-mode nvtx --warmup-steps 5",
    "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition2_rank0_on_nvtx/capture /data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal/rank0/repetition2_rank0_on_nvtx/samples --rank 0 --timing-mode on_nvtx --warmup-steps 5"
  ],
  "source_count": 1678,
  "gpu_admission": {
    "known_active_task_gpu": 0,
    "requested_gpu": 1,
    "aggregate_task_gpu": null,
    "gpu_limit": 8,
    "excluded_nodes": [],
    "node_selectors": [],
    "blockers": [
      "Cannot establish live phase/nodes: exp-1112-205901-316857 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-210017-855427 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-203336-451018 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-192445-539525 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-233310-179776 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-213218-624360 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-212345-058213 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-221217-950958 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-195840-687430 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-200939-008355 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-214723-250070 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-193954-713351 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-003119-326045 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-214608-486217 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-215429-462576 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-001906-468817 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-230128-180401 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-211529-053082 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-224742-549175 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-222228-752127 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-194701-226668 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-200544-974918 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-201951-282928 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-203202-589310 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-140114-427555 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-162740-083100 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-125007-491543 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1113-133727-836985 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-191356-660772 (NotFoundException, status=404)",
      "Cannot establish live phase/nodes: exp-1112-211837-709477 (NotFoundException, status=404)",
      "StepMind RJob serialization drops ResourceConfig.node_selectors; backend support is required (no template patch allowed)"
    ],
    "ignored_malformed_nonreceipt_json": [
      "dense_allreduce_profile_red_1115in.json"
    ],
    "queried_job_count": 33,
    "unresolved_job_count": 30
  }
}
```

Exact stderr is retained at `/data/ycfeng/tmp/codex-implement/5c604270-0407-47e5-b80e-5d140d6c13dc/dense_rank0_dry_run.stderr`, SHA256 `b23283e546b33a60b5a902133dc27ff842198fd12f8ee99248d44c951f42f369`. It contains:

```text
/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/paramiko/pkey.py:82: CryptographyDeprecationWarning: TripleDES has been moved to cryptography.hazmat.decrepit.ciphers.algorithms.TripleDES and will be removed from cryptography.hazmat.primitives.ciphers.algorithms in 48.0.0.
  "cipher": algorithms.TripleDES,
/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/paramiko/transport.py:253: CryptographyDeprecationWarning: TripleDES has been moved to cryptography.hazmat.decrepit.ciphers.algorithms.TripleDES and will be removed from cryptography.hazmat.primitives.ciphers.algorithms in 48.0.0.
  "class": algorithms.TripleDES,
2026-11-19 19:12:41.280 | INFO     | steptron.exp.base_exp:find_leaf_task_specs:4512 - Get TaskSpecs from entire config tree:
- @ResourceConfig: default
2026-11-19 19:12:41.287 | INFO     | steptron.exp.base_exp:find_leaf_task_specs:4512 - Get TaskSpecs from entire config tree:
- @ResourceConfig: default
```

# 4. Remaining work and decisions for Claude

1. **Resolve historical receipt accounting.** The observation is thirty HTTP 404 responses, not proof of their terminal phases. Reconcile the receipts using authoritative existing terminal/history evidence. Do not silently treat a missing object as Succeeded or discard its GPU allocation. If sufficient evidence is unavailable, a policy decision belongs to Claude.
2. **Provide actual backend node-selector support.** The real canary returns empty serialized affinity. Inspection of `/data/ycfeng/steptron/steptron/utils/stepmind.py::RJob.add` corroborates that RJob.add forwards positive/negative tags and task affinities but not node selectors. Recommended action: arrange proper ResourceConfig-to-RJob node-selector propagation in the StepMind environment, outside this assignment's write scope. Restoring a template monkey patch would require an explicit change to the agreed decision; it was not done.
3. Rerun the real dry-run after those prerequisites are resolved. It must exit zero, show a known aggregate at most eight, retain H800 resources, and prove non-empty selector serialization when exclusions are required. Update the matrix's preflight snapshot; refresh source hashes if any frozen assignment file changes.
4. Operator submission, monitoring, GPU execution, terminal/source release, formal simulator consumption and Q6 comparisons remain unexecuted. Per-rank task/cloud business JSONs will be created only by future workers.
5. The historical readiness changes outside capture sources are disclosed, not claimed unchanged. Review that dependency-scoped readiness treatment and any separate simulator qualification requirements with the parallel assignment.

Runtime observation: zzdj container durations from recorded startedAt/finishedAt are rank0 1019s, rank1 921s, rank2 967s, rank3 982s. A simple twelve-command extrapolation is approximately **3.1–3.4 hours per rank job**, excluding queue time. This is an inference, not a measured formal-matrix duration: zzdj used on_nvtx and all four jobs shared a node, whereas formal jobs must be isolated. Strict replay I/O and repeated initialization can dominate runtime, so do not budget these jobs as only 180 × fake step latency.

# 5. Review handoff

Inspect the six new files, particularly receipt discovery/unknown-state refusal, the node-selector serialization guard, fail-fast command reporting, source/readability checks, and mode-specific coarse/PP counts. Confirm that the readiness intersection and attribution-only Nsight roles preserve the agreed scope.

Rerun the 46 new cases, 41-test set and 143-test combined command above. Then rerun the real StepMind dry-run after repairing its two external prerequisites; do not submit from the currently blocked preflight.

The staged matrix validates all 48 unique outputs and 1,678 current source hashes. No formal job or business receipt exists. The known whole-profiler collection failures remain outside this patch. No GPU timing accuracy or final acceptance is claimed.
